"""Simulate twin cells of two genes whose promoter activation rate (k_on) drifts after the division."""
# %% Imports
import ast
import os
import uuid
import json
from datetime import datetime
import re
import numpy as np
import pandas as pd
import numba
from numba import prange, set_num_threads, get_num_threads
import argparse
import glob

from twinfer.simulation.gillespie_simulations import _relaxation_steady_state_fit
# %% Input utilities

def read_input_matrix(path_to_matrix: str) -> (int, np.ndarray):
    """
    Reads an input matrix from a specified file path and returns its dimensions and content.

    Args:
        path_to_matrix (str): The file path to the matrix file. The file should contain
                              a comma-separated matrix of integers.

    Returns:
        tuple: A tuple containing:
            - int: The number of rows in the matrix.
            - np.ndarray: The matrix as a NumPy array. If the matrix is a single value,
                          it is reshaped into a 1x1 array.

    Raises:
        ValueError: If the file cannot be loaded.
    """
    try:
        matrix = np.loadtxt(path_to_matrix, dtype=int, delimiter=',')
        if matrix.ndim == 0:
            matrix = matrix.reshape((1,1))
        return matrix.shape[0], matrix
    except Exception as e:
        raise ValueError(f"Error loading matrix from {path_to_matrix}: {e}")


def assign_parameters_to_genes(csv_path, gene_list, rows=None):
    """
    Assigns parameters to a list of genes based on values from a CSV file.

    This function reads a CSV file containing parameter values, selects rows 
    either randomly or based on the provided indices, and assigns the parameters 
    to the specified genes. It calculates additional parameters such as 
    degradation rates for mRNA and protein based on their respective half-lives.

    Args:
        csv_path (str): Path to the CSV file containing parameter values. 
                        The file should have columns including 'mrna_half_life' 
                        and 'protein_half_life'.
        gene_list (list): List of gene names to which parameters will be assigned.
        rows (list, optional): List of row indices to select from the CSV file. 
                               If None, rows are randomly selected with replacement. 
                               Defaults to None.

    Returns:
            param_dict (dict): A dictionary mapping parameter names (formatted 
                                 as "{parameter_gene}") to their values.
    """
    try:
        df = pd.read_csv(csv_path, index_col=0)
    except FileNotFoundError:
        raise ValueError(f"Parameter csv file not found at path: {csv_path}")
    param_dict = {}
    for i,row in enumerate(rows):
        gene = gene_list[i]
        if int(row) in df.index:
            vals = df.loc[int(row)].copy()
        else:
            raise KeyError(f"Row index {int(row)} not found in the DataFrame.")
        if 'k_off' not in vals:
            if "pi_on" in vals:
                vals['k_off'] = vals['k_on']*(1/vals['pi_on'] - 1)
            else:
                raise ValueError("Either pi_on or k_off must be specified!")
        vals["k_deg_mRNA"] = np.log(2)/vals["mrna_half_life"]
        vals["k_deg_protein"] = np.log(2)/vals["protein_half_life"]
        vals.drop(["mrna_half_life","protein_half_life"],axis=0,inplace=True,errors="ignore")
        for k, v in vals.items():
            if "_to_" in k:
                param_dict[f"{{{k}}}"] = float(v)  # Interaction parameter: keep as is
            else:
                param_dict[f"{{{k}_{gene}}}"] = float(v)  # Gene-specific parameter
    return param_dict


def _default_k_add(connectivity_matrix, i, j):
    """Regulation strength k_add when none is given: 6.0 for activation, 0.8 for repression, as in `gillespie_simulations`."""
    return 6.0 if connectivity_matrix[i, j] > 0 else 0.8


def _signed_share(connectivity_matrix, i, j):
    """Sign of the regulation of gene j by gene i, divided by the number of regulators of j with that sign.

    Regulators of one gene that act in the same direction are averaged, as in gillespie_simulations:
    k_on_eff = max(0, k_on + sum(sign * k_add * H / n_same_sign)).
    """
    sign = int(np.sign(connectivity_matrix[i, j]))
    n_same_sign = int((np.sign(connectivity_matrix[:, j]) == sign).sum())
    return sign / n_same_sign


def generate_reaction_network_from_matrix(connectivity_matrix: np.ndarray):
    """
    Generate a reaction network from a given connectivity matrix.

    This function constructs a reaction network based on gene interactions defined 
    in the input connectivity matrix. It generates reactions for gene activation/inactivation, 
    regulation, mRNA production/degradation, and protein production/degradation 
    for each gene in the network.

    Args:
        connectivity_matrix (np.ndarray): A square matrix representing gene interactions. 
            Each element connectivity_matrix[i, j] indicates the regulatory effect of gene i 
            on gene j. Positive values represent activation, negative values represent 
            repression, and zero indicates no interaction.

    Returns:
        Tuple[pd.DataFrame, List[str]]:
            - reactions_df (pd.DataFrame): A DataFrame containing the reaction network. 
              Each row represents a reaction with the following columns:
                - 'species1': The species involved in the reaction.
                - 'change1': The change in the count of 'species1'.
                - 'species2': The second species involved in the reaction (if applicable).
                - 'change2': The change in the count of 'species2'.
                - 'time': Placeholder for reaction time (currently set to "-").
                - 'propensity': The propensity function for the reaction.
            - gene_list (List[str]): A list of gene names generated from the connectivity matrix.

    Notes:
        - The propensity functions for reactions are defined using a set of predefined templates.
        - Parameters for each reaction are dynamically generated based on the gene and interaction 
          matrix information.
        - Every regulator adds a switch-on reaction of its own; they are not merged with the k_on reaction,
          so that the drift can scale k_on alone. The simulation combines them (see `_floor_activation_rates`).
    """
    n_genes = connectivity_matrix.shape[0]
    gene_list = [f"gene_{i+1}" for i in range(n_genes)]
    prop = {
        "regulatory": "(({share}*{k_add})*({tf}_protein**{n})/({k}**{n}+{tf}_protein**{n}))*{curr_gene}_I",
        "activation": "{k_on}*{curr_gene}_I",
        "inactivation": "{k_off}*{curr_gene}_A",
        "mRNA_prod": "{k_prod_mRNA}*{curr_gene}_A",
        "mRNA_deg": "{k_deg_mRNA}*{curr_gene}_mRNA",
        "protein_prod": "{k_prod_protein}*{curr_gene}_mRNA",
        "protein_deg": "{k_deg_protein}*{curr_gene}_protein"
    }

    reactions = []
    for j, curr_gene in enumerate(gene_list):
        param = lambda k: f"{{{k}_{curr_gene}}}"
        # activation
        expr = prop["activation"].replace("{k_on}", param("k_on")).replace("{curr_gene}", curr_gene)
        reactions.append({"species1":f"{curr_gene}_A","change1":1,
                        "species2":f"{curr_gene}_I","change2":-1,
                        "propensity":expr,"time":"-"})
        # regulation
        regulators_index = np.where(connectivity_matrix[:,j]!=0)[0]
        for i in regulators_index:
            regulator = gene_list[i]
            share = _signed_share(connectivity_matrix, i, j)
            edge = f"{regulator}_to_{curr_gene}"
            expr = prop["regulatory"]\
                .replace("{share}",repr(share))\
                .replace("{k_add}",f"{{k_add_{edge}}}")\
                .replace("{n}",f"{{n_{edge}}}")\
                .replace("{k}",f"{{k_{edge}}}")\
                .replace("{tf}",regulator)\
                .replace("{curr_gene}",curr_gene)
            reactions.append({"species1":f"{curr_gene}_A","change1":1,
                            "species2":f"{curr_gene}_I","change2":-1,
                            "propensity":expr,"time":"-"})
    
        # inactivation
        expr = prop["inactivation"].replace("{k_off}",param("k_off")).replace("{curr_gene}",curr_gene)
        reactions.append({"species1":f"{curr_gene}_I","change1":1,
                        "species2":f"{curr_gene}_A","change2":-1,
                        "propensity":expr,"time":"-"})
        # production/degradation
        for label,suffix,chg in [
            ("mRNA_prod","mRNA",1),("mRNA_deg","mRNA",-1),
            ("protein_prod","protein",1),("protein_deg","protein",-1)
        ]:
            expr = prop[label].replace("{curr_gene}",curr_gene)
            for k in ["k_prod_mRNA","k_deg_mRNA","k_prod_protein","k_deg_protein"]:
                expr = expr.replace(f"{{{k}}}",param(k))
            reactions.append({"species1":f"{curr_gene}_{suffix}","change1":chg,
                            "species2":"-","change2":"-",
                            "propensity":expr,"time":"-"})
    df = pd.DataFrame(reactions)
    df['propensity'] = df['propensity'].astype(str)
    return df, gene_list

def generate_initial_state_from_genes(gene_list):
    """
    Generate the initial state for a list of genes.

    This function creates a DataFrame representing the initial state of species
    associated with each gene in the provided list. For each gene, the following
    species are initialized:
    - `<gene>_A`: Active state, initialized with a count of 0.
    - `<gene>_I`: Inactive state, initialized with a count of 1.
    - `<gene>_mRNA`: Messenger RNA, initialized with a count of 0.
    - `<gene>_protein`: Protein, initialized with a count of 0.

    Args:
        gene_list (list of str): A list of gene names for which the initial states
                                 are to be generated.

    Returns:
        pandas.DataFrame: A DataFrame containing the initial states of the species
                          for each gene. Each row represents a species with its
                          name (`species`) and initial count (`count`).
    """
    states = []
    for g in gene_list:
        states += [
            {"species":f"{g}_A","count":0},
            {"species":f"{g}_I","count":1},
            {"species":f"{g}_mRNA","count":0},
            {"species":f"{g}_protein","count":0},
        ]
    return pd.DataFrame(states)

def generate_k_from_steady_state_calc(param_dict, connectivity_matrix, gene_list,
                                      target_hill=0.5, scale_k=None):
    """
    Calculate steady-state protein levels and assign rate constants (k values) 
    for gene interactions based on the provided parameters and interaction matrix.

    Args:
        param_dict (dict): Dictionary containing parameters for gene regulation, 
            including burst probabilities, production rates, degradation rates, 
            and interaction strengths.
        connectivity_matrix (numpy.ndarray): Matrix representing gene interactions, 
            where non-zero values indicate regulatory relationships and their signs 
            (positive for activation, negative for repression).
        gene_list (list): List of gene names corresponding to the rows and columns 
            of the connectivity matrix.
        target_hill (float, optional): Hill coefficient used to scale regulatory 
            effects. Default is 0.5.
        scale_k (numpy.ndarray, optional): Scaling matrix for rate constants. If 
            None, defaults to a matrix of ones with the same dimensions as the 
            interaction 
    Returns:
        tuple: A tuple containing:
            - protein_levels (numpy.ndarray): Array of steady-state protein levels 
              for each gene.
            - param_dict (dict): Updated dictionary with assigned rate constants 
              (k values) for gene interactions.
    Notes:
        - The function calculates steady-state protein levels based on burst 
          probabilities and production/degradation rates.
        - Regulatory effects are computed using the connectivity matrix and scaled 
          by the target Hill coefficient (default is 0.5).
        - Rate constants (k values) are assigned based on steady-state protein 
          levels and multiplied by the scaling matrix.
    """
    n_genes = len(gene_list)
    if scale_k is None:
        scale_k = np.ones((n_genes, n_genes))
    protein_levels = np.zeros(n_genes)
    for i,gene in enumerate(gene_list):
        k_on = param_dict[f'{{k_on_{gene}}}']
        k_off = param_dict[f'{{k_off_{gene}}}']
        k_prod_mRNA = param_dict[f'{{k_prod_mRNA_{gene}}}']
        k_deg_mRNA  = param_dict[f'{{k_deg_mRNA_{gene}}}']
        k_prod_prot = param_dict[f'{{k_prod_protein_{gene}}}']
        k_deg_prot  = param_dict[f'{{k_deg_protein_{gene}}}']
        regs = np.where(connectivity_matrix[:,i]!=0)[0]

        reg_eff = 0.0
        for r in regs:
            edge = f"{gene_list[r]}_to_{gene}"
            k_add = param_dict.get(f"{{k_add_{edge}}}", 0.0)
            reg_eff += target_hill * k_add * _signed_share(connectivity_matrix, r, i)
        
        k_on_eff = max(k_on + reg_eff, 0.0)  # strong repression switches the gene off, as in the simulation
        burst_prob = k_on_eff/(k_on_eff+k_off)
        m = k_prod_mRNA * burst_prob / k_deg_mRNA
        protein_levels[i] = max(m * k_prod_prot / k_deg_prot, 0.1)
    
    # assign k values
    for i, src in enumerate(gene_list):
        for j, tgt in enumerate(gene_list):
            if connectivity_matrix[i,j]!=0:
                key = f"{{k_{src}_to_{tgt}}}"
                param_dict[key] = protein_levels[i]*scale_k[i,j]
    return protein_levels, param_dict

def add_interaction_terms(param_dict, connectivity_matrix, gene_list,
                          n_matrix=None, k_add_matrix=None, scale_k=None):
    """
    Adds interaction terms to the parameter dictionary based on the connectivity matrix 
    and gene list, and calculates steady-state parameters.
    Parameters:
        param_dict (dict): Dictionary to store the interaction parameters.
        connectivity_matrix (numpy.ndarray): Matrix representing interactions between genes.
                                            Non-zero values indicate an interaction.
        gene_list (list): List of gene names corresponding to the rows and columns of 
                          the connectivity matrix.
        n_matrix (numpy.ndarray, optional): Matrix specifying the 'n' parameter for each 
                                            interaction. Defaults to a matrix filled with 2.0.
        k_add_matrix (numpy.ndarray, optional): Matrix specifying the 'k_add' parameter for 
                                                each interaction. Defaults to 6.0 for activation
                                                and 0.8 for repression
    Returns:
        dict: Updated parameter dictionary with interaction terms added.
    """
    n = len(gene_list)
    if n_matrix is None:
        n_matrix = np.full((n,n),2.0)
    if k_add_matrix is None:
        k_add_matrix = np.array([[_default_k_add(connectivity_matrix, i, j) for j in range(n)] for i in range(n)])
    for i in range(n):
        for j in range(n):
            if connectivity_matrix[i,j]!=0:
                edge = f"{gene_list[i]}_to_{gene_list[j]}"
                param_dict[f"{{n_{edge}}}"]     = float(n_matrix[i,j])
                param_dict[f"{{k_add_{edge}}}"] = float(k_add_matrix[i,j])
    return generate_k_from_steady_state_calc(param_dict, connectivity_matrix, gene_list, scale_k=scale_k)

def setup_gillespie_params_from_reactions(init_states: pd.DataFrame,
                                          reactions: pd.DataFrame,
                                          param_dictionary: dict):
    """
    Sets up the parameters required for Gillespie simulation based on initial states, reaction definitions, 
    and a parameter dictionary. This function generates the initial population, update matrix, 
    and a compiled function for updating propensities.
    Args:
        init_states (pd.DataFrame): A DataFrame containing the initial states of species. 
                                    Must include columns 'species' and 'count'.
        reactions (pd.DataFrame): A DataFrame defining the reactions. 
                                  Must include columns 'species1', 'species2', 'change1', 'change2', and 'propensity'.
        param_dictionary (dict): A dictionary mapping parameter names to their values, 
                                 used for substituting placeholders in propensity formulas.
    Returns:
        tuple: A tuple containing:
            - pop0 (np.ndarray): Initial population counts as a NumPy array of integers.
            - update_matrix (np.ndarray): A matrix defining the changes in species counts for each reaction.
            - update_propensities (function): A compiled function for updating propensities using numba.
            - species_index (dict): A dictionary mapping species names to their indices.
    Raises:
        ValueError: If any placeholders in the propensity formulas are missing from the parameter dictionary.
    Notes:
        - The function dynamically generates and compiles a propensity update function using numba for performance.
        - Species names and parameters in the propensity formulas are replaced with their respective indices and values.
    """
    species_index = {s:i for i,s in enumerate(init_states['species'])}
    pop0 = init_states['count'].values.astype(np.int64)
    update_matrix = []
    prop_formulas = []
    missing = []
    for i,row in reactions.iterrows():
        delta = [0]*len(species_index)
        a1,a2 = row['species1'], row['species2']
        delta[species_index[a1]] = int(row['change1'])
        if a2!='-':
            delta[species_index[a2]] = int(row['change2'])
        update_matrix.append(delta)
        expr = row['propensity']
        # inject species
        for s in species_index:
            expr = expr.replace(s, f"pop[idx_{s}]")
        # inject params
        placeholders = set(re.findall(r"{[^}]+}", expr))
        miss = placeholders - set(param_dictionary.keys())
        if miss:
            missing.append((i, miss))
            continue
        for k,v in param_dictionary.items():
            expr = expr.replace(k, str(v))
        line = f"prop[{i}] = {expr}"
        prop_formulas.append(line)
    if missing:
        raise ValueError(f"Missing params in propensities: {missing}")
    # build update function
    src = ["@numba.njit(fastmath=True)",
           "def update_propensities(prop, pop, t):"]
    for s,i in species_index.items():
        src.append(f"    idx_{s} = {i}")
    for L in prop_formulas:
        src.append("    " + L)
    ns = "\n".join(src)
    loc = {}
    exec(ns, {'numba':numba}, loc)
    return pop0, np.array(update_matrix, dtype=np.int64), loc['update_propensities'], species_index

# %% Vectorized extraction

def convert_samples_to_df(samples: np.ndarray, species_index: dict,
                              types=('mRNA','protein'), time_points=None) -> pd.DataFrame:
    """
    Extracts mRNA and protein data from simulation samples and organizes it into a pandas DataFrame.
    Parameters:
        samples (np.ndarray): A 3D numpy array of shape (n_cells, n_time, n_species) containing simulation data.
                              Each entry represents the count of a species at a given cell and time step.
        species_index (dict): A dictionary mapping species names to their respective indices in the samples array.
        types (tuple, optional): A tuple of strings specifying the types of species to extract (e.g., 'mRNA', 'protein').
                                 Defaults to ('mRNA', 'protein').
        time_points (np.ndarray, optional): Time of every measurement in hours, one per entry of the second axis of samples.
    Returns:
        pd.DataFrame: A pandas DataFrame containing the extracted data. The DataFrame includes the following columns:
                      - 'cell_id': The ID of the cell (integer).
                      - 'time_step': The time of the measurement in hours (time_points); without time_points, 0, 1, 2, ...
                      - Columns for each extracted species, named according to the species_index keys.
    """
    n_cells, n_time, _ = samples.shape
    sel = [(name,idx) for name,idx in species_index.items()
           if any(name.endswith(t) for t in types)]
    names, idxs = zip(*sel)
    data = samples[:,:,idxs].reshape(n_cells*n_time, len(idxs))
    cell_ids   = np.repeat(np.arange(n_cells), n_time)
    if time_points is None:
        time_points = np.arange(n_time)
    elif len(time_points) != n_time:
        raise ValueError(f"samples has {n_time} time points, but time_points has {len(time_points)}")
    time_steps = np.tile(time_points, n_cells)
    df = pd.DataFrame(data, columns=names)
    df.insert(0,'time_step',time_steps)
    df.insert(0,'cell_id',cell_ids)
    return df

@numba.njit
def _first_reaction_with_same_change(update_matrix):
    """For every reaction, the index of the first reaction with the same species changes.

    A gene's promoter is switched on by several reactions, its own k_on and one per regulator. They all
    make the same change (inactive -> active), so they share one index.
    """
    n_rxns = update_matrix.shape[0]
    first = np.arange(n_rxns)
    for r in range(n_rxns):
        for q in range(r):
            if np.all(update_matrix[q] == update_matrix[r]):
                first[r] = q
                break
    return first


@numba.njit
def _floor_activation_rates(prop, first_same):
    """Apply k_on_eff = max(0, k_on + regulation), the rule of gillespie_simulations, to ``prop`` in place.

    Repression is a negative rate of its own here, so that the drift can scale k_on without scaling the
    regulation. A negative rate cannot be drawn as a reaction: all switch-on rates of the gene are added
    up in one reaction, and the sum is floored at 0. Without repression nothing is changed.
    """
    if prop.min() >= 0.0:
        return
    for r in range(prop.shape[0]):
        if first_same[r] != r:
            prop[first_same[r]] += prop[r]
            prop[r] = 0.0
    for r in range(prop.shape[0]):
        if prop[r] < 0.0:
            prop[r] = 0.0


@numba.njit(parallel=True, fastmath=True)
def gillespie_meanfield_K_all_cells(base_update, update_matrix, pop0_mat, time_points, verbose_flags,
                                    k_on_idx, reg_idx, g1_prot_idx, g2_I_idx,
                                    k_add, sign, hill_n, kon_factor_final,
                                    t_start, tau, t_offset, dt_K):
    """
    Like gillespie_simulation_all_cells, but every dt_K hours all cells are
    synchronised, the gene_1->gene_2 Hill K is set to the CURRENT population-mean
    gene_1 protein, and the k_on ramp factor is updated -- i.e. a live mean-field
    feedback.  ``sign`` is +1 for activation and -1 for repression, divided by the
    number of regulators of gene_2 with that sign.  Exact SSA within each dt_K window (constant K, k_on); the residual
    waiting time is discarded at the window edge (memoryless -> unbiased).
    """
    n_species, n_cells = pop0_mat.shape
    n_time = time_points.shape[0]
    n_rxns = update_matrix.shape[0]
    first_same = _first_reaction_with_same_change(update_matrix)
    samples = np.empty((n_cells, n_time, n_species), dtype=np.int64)

    pop = np.empty((n_cells, n_species), dtype=np.int64)
    for c in range(n_cells):
        for s in range(n_species):
            pop[c, s] = pop0_mat[s, c]

    t0 = time_points[0]
    t_final = time_points[n_time - 1]
    i_time = 0
    while i_time < n_time and time_points[i_time] <= t0 + 1e-12:
        for c in range(n_cells):
            for s in range(n_species):
                samples[c, i_time, s] = pop[c, s]
        i_time += 1

    t = t0
    while t < t_final - 1e-12:
        t_next = t + dt_K
        if t_next > t_final:
            t_next = t_final

        acc = 0.0
        for c in range(n_cells):
            acc += pop[c, g1_prot_idx]
        Kn = (acc / n_cells) ** hill_n

        tg = t + t_offset
        if tg < t_start:
            frac = 0.0
        elif tg < t_start + tau:
            frac = (tg - t_start) / tau
        else:
            frac = 1.0
        kf = 1.0 + (kon_factor_final - 1.0) * frac

        for c in prange(n_cells):
            prop = np.zeros(n_rxns, dtype=np.float64)
            tc = t
            stuck = 0
            while tc < t_next:
                base_update(prop, pop[c], tc)
                for j in range(k_on_idx.shape[0]):
                    prop[k_on_idx[j]] *= kf
                if reg_idx >= 0:
                    x = float(pop[c, g1_prot_idx])
                    xn = x ** hill_n
                    prop[reg_idx] = (sign * k_add) * xn / (Kn + xn) * float(pop[c, g2_I_idx])
                _floor_activation_rates(prop, first_same)
                total = prop.sum()
                if total <= 0.0:
                    stuck += 1
                    if stuck > 10000:
                        verbose_flags[c] = 1
                    break
                dt_evt = np.random.exponential(1.0 / total)
                if tc + dt_evt >= t_next:
                    break
                tc += dt_evt
                cum = np.cumsum(prop)
                r = np.searchsorted(cum, np.random.rand() * total)
                for s in range(n_species):
                    pop[c, s] += update_matrix[r, s]

        t = t_next
        while i_time < n_time and time_points[i_time] <= t + 1e-9:
            for c in range(n_cells):
                for s in range(n_species):
                    samples[c, i_time, s] = pop[c, s]
            i_time += 1

    while i_time < n_time:
        for c in range(n_cells):
            for s in range(n_species):
                samples[c, i_time, s] = pop[c, s]
        i_time += 1
    return samples


@numba.njit(parallel=True, fastmath=True)
def gillespie_simulation_all_cells(update_propensities, update_matrix, pop0_mat, time_points, verbose_flags):
    """Gillespie simulation of every cell (numba, parallel over cells): at each of ``time_points`` the molecule counts of the cell are stored.

    Parameters
    ----------
    update_propensities : numba function ``(prop, pop, t)`` that fills the reaction propensities.
    update_matrix : (n_reactions, n_species) change of each species per reaction.
    pop0_mat : (n_species, n_cells) starting counts.
    time_points : sorted times at which the state is recorded.
    verbose_flags : (n_cells,) array set to 1 for a cell whose propensities stayed zero (stuck cell).

    Returns
    -------
    (n_cells, n_time_points, n_species) integer counts.
    """
    n_species, n_cells = pop0_mat.shape
    n_time = time_points.shape[0] #Number of time points to sample
    n_rxns = update_matrix.shape[0]
    first_same = _first_reaction_with_same_change(update_matrix)
    samples = np.empty((n_cells, n_time, n_species), dtype=np.int64)

    for cell in prange(n_cells):
        pop = pop0_mat[:, cell].copy()
        t = time_points[0]
        i_time = 0 #This is the index of current time point in the time_points array (starts at 0)
        stuck_counter = 0
        max_attempts = 10000
        prop = np.zeros(n_rxns, dtype=np.float64)
        next_tp = time_points[0] #This is the next time point where sample will be measured

        while i_time < n_time:
            update_propensities(prop, pop, t)
            _floor_activation_rates(prop, first_same)
            total = prop.sum()

            if total <= 0:  # no events possible
                stuck_counter += 1
                if stuck_counter > max_attempts:
                    verbose_flags[cell] = 1
                    samples[cell, i_time:, :] = pop
                    break
                samples[cell, i_time, :] = pop
                continue

            stuck_counter = 0
            reaction_time = np.random.exponential(1.0 / total)
            t += reaction_time


            while i_time < n_time and t >= next_tp: #Check if we crossed a sampling time - save as needed
                samples[cell, i_time, :] = pop
                i_time += 1
                if i_time < n_time: #updating next time point only if simulation total time is not over
                    next_tp = time_points[i_time]

            # Vectorized reaction selection
            cum_props = np.cumsum(prop)
            r = np.searchsorted(cum_props, np.random.rand() * total)
            pop += update_matrix[r]
    return samples


# %% Steady state

def is_steady_state(samples, time_points, window_frac=0.1, param_dict=None, interaction_matrix=None,
                    gene_list=None, verbose=True):
    """
    Check if the simulation has reached steady state.

    The two tests of gillespie_simulations.is_steady_state: a gene is steady if its mean protein level
      1. is within 1% of the level expected from its rate constants for >= 80% of the last 100 time points, or
      2. is flat or has relaxed to a stable level over the full trajectory (_relaxation_steady_state_fit).
    The simulation is steady if every gene is.

    Args:
        samples (np.ndarray): Shape (n_cells, n_time, n_species)
        time_points (np.ndarray): Time values
        window_frac: Fraction of final time over which the printed mean/std changes are measured
        param_dict: dict with all kinetic + interaction params (already has k-values)
        interaction_matrix: np.ndarray (n_genes, n_genes)
        gene_list: ordered list of gene names
        verbose: whether to print diagnostics
    """
    def hill_fn(x, n, k):
        """Hill activation x^n / (x^n + k^n)."""
        x = np.asarray(x)
        return x ** n / (x ** n + k ** n)

    _, n_time, n_species = samples.shape
    window = int(n_time * window_frac)
    if window < 2:
        raise ValueError("Window too small for steady state check.")

    # protein index: every 4th species, offset 3
    protein_species_idx = np.arange(3, n_species, 4)
    n_genes = len(gene_list)

    # --- Step 1: mean/std change over the last window (printed only) ---
    data = samples[:, -window:, :]
    mean_traj = data.mean(axis=0)
    std_traj  = data.std(axis=0)

    rel_mean_change = np.abs(mean_traj[-1] - mean_traj[0]) / (mean_traj[0] + 1e-6)
    rel_std_change  = np.abs(std_traj[-1] - std_traj[0]) / (std_traj[0] + 1e-6)

    # --- Step 2: compare expected vs simulated proteins at each t in last N steps ---
    last_n = min(100, n_time)
    rel_error_tp = []  # shape (last_n, n_genes)

    for t_idx in range(n_time - last_n, n_time):
        # empirical mean protein levels per gene at this time point
        mean_at_t_prot = samples[:, t_idx, protein_species_idx].mean(axis=0)

        # expected protein levels per gene
        protein_expected_gene_order = np.zeros(n_genes)

        # regulation uses per-cell protein values of regulators at this time point
        proteins_at_t = samples[:, t_idx, protein_species_idx]  # shape (n_cells, n_genes)

        for i, gene in enumerate(gene_list):
            p_on = param_dict[f'{{k_on_{gene}}}']
            p_off = param_dict[f'{{k_off_{gene}}}']
            p_prod_mRNA = param_dict[f'{{k_prod_mRNA_{gene}}}']
            p_deg_mRNA = param_dict[f'{{k_deg_mRNA_{gene}}}']
            p_prod_prot = param_dict[f'{{k_prod_protein_{gene}}}']
            p_deg_prot = param_dict[f'{{k_deg_protein_{gene}}}']

            reg_eff = 0.0
            regulators = np.where(interaction_matrix[:, i] != 0)[0]
            for r in regulators:
                src_gene = gene_list[r]
                edge = f"{src_gene}_to_{gene}"
                p_add = param_dict.get(f"{{k_add_{edge}}}", 0.0)
                n_val = param_dict.get(f"{{n_{edge}}}", 1.0)
                k_val = param_dict.get(f"{{k_{edge}}}", 1.0)
                x_vals = proteins_at_t[:, r]
                hill_vals = hill_fn(x_vals, n_val, k_val)
                reg_eff += p_add * hill_vals * _signed_share(interaction_matrix, r, i)

            
            p_on_eff = np.maximum(p_on + reg_eff, 0.0)          # the same floor as in the simulation
            denom = np.where(p_on_eff + p_off <= 0, 1e-12, p_on_eff + p_off)
            burst_prob = float(np.mean(p_on_eff / denom))
            
            m = p_prod_mRNA * burst_prob / max(p_deg_mRNA, 1e-12)
            protein = max(m * p_prod_prot / max(p_deg_prot, 1e-12), 0.1)
            protein_expected_gene_order[i] = protein

        # per-gene relative error
        rel_err = np.abs(mean_at_t_prot - protein_expected_gene_order) / (protein_expected_gene_order)
        rel_error_tp.append(rel_err)

    rel_error_tp = np.vstack(rel_error_tp)  # shape (last_n, n_genes)

    # --- Step 3: per-gene success fraction ---
    frac_within_1pct_per_gene = np.mean(rel_error_tp < 0.01, axis=0)
    match_per_gene = frac_within_1pct_per_gene >= 0.8

    # --- Step 4: per-gene relaxation-curve check on the full trajectory ---
    full_mean_protein_traj = samples[:, :, protein_species_idx].mean(axis=0)  # (n_time, n_genes)
    relaxation_results = [_relaxation_steady_state_fit(full_mean_protein_traj[:, i], time_points) for i in range(n_genes)]
    relaxation_per_gene = np.array([r["Steady State?"] for r in relaxation_results])

    steady_match_per_gene = match_per_gene | relaxation_per_gene
    steady_match = bool(np.all(steady_match_per_gene))

    # --- Verbose output ---
    if verbose:
        print("\n🧪 Steady-state check:")
        print(f"  ➤ Max rel mean change over last {window} steps: {rel_mean_change.max():.4e}")
        print(f"  ➤ Max rel std change  over last {window} steps: {rel_std_change.max():.4e}")
        print(f"  ➤ Steady by param-based match OR relaxation fit: {steady_match}")
        print("  ➤ Per-gene fraction of time points within 1% of expected protein:")
        for gene, frac, matched, relaxation in zip(gene_list, frac_within_1pct_per_gene, match_per_gene, relaxation_results):
            if matched:
                status = "pass (theory match)"
            else:
                status = f"{'pass' if relaxation['Steady State?'] else 'fail'} ({relaxation['Method']})"
            print(f"     {gene:>15}: {frac*100:6.2f}%  {status}")

    return steady_match



# %% Wrapping functions 
def run_simulation(update_propensities, update_matrix, pop0, time_points, n_cells=1000):
    """
    Simulates the dynamics of a population of cells using the Gillespie algorithm.

    Parameters:
        update_propensities (callable): A function to compute the propensities for reactions.
        update_matrix (numpy.ndarray): The stoichiometry matrix defining the system's reactions.
        pop0 (numpy.ndarray): Initial population vector for all species (shape: [n_species]).
        time_points (numpy.ndarray): Array of time points at which to sample the population.
        n_cells (int, optional): Number of cells to simulate. Defaults to 1000.
        

    Returns:
        numpy.ndarray: A 3D array containing the simulated population data. 
                       Shape: [n_species, len(time_points), n_cells].

    Notes:
        - The function uses a JIT-compiled helper function `gillespie_simulation_all_cells` for efficient simulation.
        - Warnings are printed for cells that encounter issues during simulation:
            - Cell stuck due to zero propensities for too long.
    """
    pop0_mat = np.tile(pop0[:, None], (1, n_cells))
    verbose_flags = np.zeros(n_cells, dtype=np.int64)
    samples = gillespie_simulation_all_cells(update_propensities, update_matrix, pop0_mat, time_points, verbose_flags)
    for cell in range(n_cells):
        if verbose_flags[cell] == 1:
            print(f"⚠️ WARNING: Cell {cell} got stuck (zero propensities).")
    return samples
#%%
def process_param_set(rows, label, base_config):
    """
    Simulate twins of two genes whose k_on drifts after division, half of the clones to a low and half to a high level.

    1. Burn-in: all mother cells keep the k_on of the parameter table. The Hill constant K of gene_1 -> gene_2 is fixed.
    2. Division: every mother cell gives two sisters with its final state. The first half of the clones goes low, the second half high.
    3. Drift: k_on of both genes changes linearly to its new level over drift_tau hours. K follows the current mean gene_1 protein of
       the half (`gillespie_meanfield_K_all_cells`).

    Parameters
    ----------
    rows : list of int
        Row of the parameter table for each gene. The genes must have the same k_on.
    label : str
        Used in the file names.
    base_config : dict
        path_to_connectivity_matrix, param_csv, n_cells, simulation_time_before_division, twin_simulation_time_after_division,
        twin_measurement_resolution, output_folder, log_file, type and, optionally, scale_k. Settings of the drift (optional):
        drift_k_on_low (0.12) and drift_k_on_high (1.66), the k_on reached; drift_tau (10), length of the ramp in hours;
        drift_dt_K (0.05), hours between two updates of K.
        The network may only have the edge gene_1 -> gene_2 (or no edge), because only this K follows the drift.

    Returns
    -------
    str
        Path of the twin table. The cells before division are saved next to it.
    """
    n_cells = base_config['n_cells']
    time_points = np.arange(0, base_config['simulation_time_before_division'], 1)
    step = base_config['twin_measurement_resolution']
    twin_time_points = np.arange(0, base_config['twin_simulation_time_after_division'] + step, step)
    k_on_final = {"low": float(base_config.get("drift_k_on_low", 0.12)), "high": float(base_config.get("drift_k_on_high", 1.66))}
    tau, dt_K = float(base_config.get("drift_tau", 10)), float(base_config.get("drift_dt_K", 0.05))

    # ---- network and parameters
    n_genes, connectivity_matrix = read_input_matrix(base_config['path_to_connectivity_matrix'])
    assert len(rows) >= n_genes, "The number of parameter rows entered is less than the number of genes"
    if n_genes != 2 or any(edge != (0, 1) for edge in zip(*np.nonzero(connectivity_matrix))):
        raise ValueError("The drift simulation needs two genes with no edge other than gene_1 -> gene_2: only the K of this edge follows the drift.")
    reactions_df, gene_list = generate_reaction_network_from_matrix(connectivity_matrix)
    param_dict = assign_parameters_to_genes(base_config['param_csv'], gene_list, rows)
    k_on_start = {float(param_dict[f"{{k_on_{gene}}}"]) for gene in gene_list}
    if len(k_on_start) != 1:
        raise ValueError(f"The genes must have the same k_on before the drift, got {sorted(k_on_start)}.")
    k_on_start = k_on_start.pop()
    n_matrix, k_add_matrix = np.zeros((n_genes, n_genes)), np.zeros((n_genes, n_genes))
    n_matrix[0, 1] = hill_n = float(param_dict.get("{n_gene_1_to_gene_2}", 2.0))
    k_add_matrix[0, 1] = k_add = float(param_dict.get("{k_add_gene_1_to_gene_2}", _default_k_add(connectivity_matrix, 0, 1)))
    steady_state, full_param_dict = add_interaction_terms(param_dict, connectivity_matrix, gene_list, n_matrix=n_matrix,
                                                          k_add_matrix=k_add_matrix, scale_k=base_config.get("scale_k"))
    pop0, update_matrix, update_prop, species_index = setup_gillespie_params_from_reactions(
        generate_initial_state_from_genes(gene_list), reactions_df, full_param_dict)
    k_on_reactions = np.where(reactions_df['propensity'].str.contains("k_on"))[0].astype(np.int64)
    regulation = np.where(reactions_df['propensity'].str.contains("{k_gene_1_to_gene_2}", regex=False))[0]
    regulation = int(regulation[0]) if len(regulation) else -1                                    # -1: no edge
    sign = _signed_share(connectivity_matrix, 0, 1) if regulation >= 0 else 1.0                    # negative for repression

    # ---- 1. burn-in
    print("Starting base simulation")
    base_samples = run_simulation(update_prop, update_matrix, pop0, time_points, n_cells)
    if not is_steady_state(samples=base_samples, time_points=time_points, param_dict=full_param_dict, interaction_matrix=connectivity_matrix, gene_list=gene_list):
        print(f"⚠️ Base simulation for {label} may not be steady. Please check it and increase simulation_time_before_division if needed.")

    # ---- 2. division, 3. drift
    print("Simulating twins")
    clones = {"low": np.arange(n_cells // 2), "high": np.arange(n_cells // 2, n_cells)}
    samples, clone_ids, replicate_ids, states = [], [], [], []
    for state, ids in clones.items():
        final = base_samples[ids, -1, :].T
        samples.append(gillespie_meanfield_K_all_cells(
            update_prop, update_matrix, np.concatenate([final, final], axis=1), twin_time_points, np.zeros(2 * len(ids), dtype=np.int64),
            k_on_reactions, regulation, species_index["gene_1_protein"], species_index["gene_2_I"],
            k_add, float(sign), hill_n, k_on_final[state] / k_on_start, 0.0, tau, 0.0, dt_K))
        clone_ids.append(np.tile(ids, 2))
        replicate_ids.append(np.repeat([1, 2], len(ids)))
        states.append(np.repeat(state, 2 * len(ids)))
    df_twins = convert_samples_to_df(np.concatenate(samples), species_index, time_points=twin_time_points)
    for column, values in (("clone_id", clone_ids), ("replicate", replicate_ids), ("state", states)):
        df_twins[column] = np.concatenate(values)[df_twins['cell_id']]
    df_base = convert_samples_to_df(base_samples, species_index, time_points=time_points)
    df_base['state'] = np.where(df_base['cell_id'] < n_cells // 2, "low", "high")

    # ---- save
    timestamp = datetime.now().strftime("%d%m%Y_%H%M%S")
    run_id = uuid.uuid4().hex[:8]
    prefix = f"{label}_{timestamp}_ncells_{n_cells}_{base_config['type']}_{run_id}"
    path = f"{base_config['output_folder']}/df_{prefix}.csv"
    df_twins.to_csv(path, index=False)
    df_base.to_csv(f"{base_config['output_folder']}/simulation_before_division_df_{prefix}.csv", index=False)
    record = {"id": run_id, "rows": rows, "n_cells": n_cells, "type": base_config['type'], "timestamp": timestamp, "param_dict": full_param_dict,
              "steady_state": steady_state.tolist(), "k_on_final": k_on_final, "drift_tau": tau, "drift_dt_K": dt_K}
    os.makedirs(os.path.dirname(base_config['log_file']), exist_ok=True)
    with open(base_config['log_file'], "a") as f:
        f.write(json.dumps(record) + "\n")
    return path


#%%
def check_if_file_exists(rows, output_folder, type_name):
    """
    Check if a file for the given parameter set already exists
    """
    # Create the pattern that matches your existing filename format
    row_pattern = "_".join(map(str, rows))
    pattern = f"{output_folder}/df_row_{row_pattern}_*_{type_name}_*.csv"
    
    # Check if any files match this pattern
    existing_files = glob.glob(pattern)
    
    if existing_files:
        return True
    return False

#%%
# --- Main execution with parallel parameter sets ---
if __name__ == "__main__":
    # Base configuration - the commented out lines can be used instead of providing arguments to the file (e.g. if using it as ipynb notebook)
    base_config = {
        'time_points':    np.arange(0, 2500, 1), #Time to reach steady state
        'n_cells':        10000, #Before division
        # "path_to_matrix":  "/path/to/interaction/matrix.txt",
        # "param_csv":      "/path/to/parameters.csv",
        # "row_to_start":      0,
        # "output_folder":      "/path/to/output/folder/",
        # "log_file":      "/path/to/log.jsonl",
        # "type":      "X_to_Y",
        
    }

    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Run Gillespie simulation with specified inputs.")
    parser.add_argument("--path_to_connectivity_matrix", type=str, required=True, help="Path to the connectivity matrix file specifying the GRN to simulate.")
    parser.add_argument("--param_csv", type=str, required=True, help="Path to the parameters for all genes and interaction terms.")
    parser.add_argument("--row_to_start", type=int, required=True, help="Row of parameter file to start for this batch of simulations.")
    parser.add_argument("--row_to_end", type=int, required=False, default = None, help="Last parameter set to simulate (pair_id, included). Default: only --row_to_start.")
    parser.add_argument("--output_folder", type=str , required=True, help="Path to output folder to store simulation.")
    parser.add_argument("--log_file", type=str , required=True, help="Json file to save log.")
    parser.add_argument("--type", type=str , required=True, help="Name of the network used -- will be in the filename.")
    parser.add_argument("--number_parallel_processes", type=int, default=1, required=False, help="Number of parallel parameter sets to be run at once (default: 1).")
    parser.add_argument("--number_of_cores_per_parameter", type=int, default=4, required=False, help="Number of cores to be used per parameter (default: 4).")
    parser.add_argument("--n_genes", type=int, default=2, required=False, help="Number of genes in the system (default: 2).")
    parser.add_argument("--n_cells", type=int, default=5000, required=False, help="Number of cells in the system (default: 5000).")
    parser.add_argument("--simulation_time_before_division", type=int, default=2500, required=False, help="Number of hours to run to achieve steady state (default: 2500h).")
    parser.add_argument("--twin_simulation_time_after_division", type=int, default=48, required=False, help="Number of hours to run after cell division for collecting twin data (default: 48h).")
    parser.add_argument("--twin_measurement_resolution", type=int, default=1, required=False, help="The time duration between every twin measurement (default: 1). For example, if it is 1h, then, data is stored every hour.")
    parser.add_argument("--scale_k", type=str, default=None, required=False, help="The matrix of values to scale Hill constant K for each interaction. "
                        "Provide as string representation of nested list, e.g., '[[0,1],[0,0]]'. "
                        "Default is matrix of 1s for all interactions.")    
    
    args = parser.parse_args()

    # Update base configuration with parsed arguments
    base_config["path_to_connectivity_matrix"] = args.path_to_connectivity_matrix
    base_config["param_csv"] = args.param_csv
    base_config["row_to_start"] = int(args.row_to_start)
    if args.row_to_end is not None:
        base_config["row_to_end"] = int(args.row_to_end)
    else:
        base_config["row_to_end"] = base_config["row_to_start"]
        print(f"row_to_end not specified: simulating only parameter set {base_config['row_to_start']}")
    base_config["output_folder"] = args.output_folder
    base_config["log_file"] = args.log_file
    base_config["type"] = args.type
    base_config["number_parallel_processes"] = args.number_parallel_processes
    base_config["n_genes"] = args.n_genes
    base_config["n_cells"] = args.n_cells
    base_config["number_of_cores_per_parameter"] = args.number_of_cores_per_parameter
    base_config["simulation_time_before_division"] = args.simulation_time_before_division
    base_config["twin_simulation_time_after_division"] = args.twin_simulation_time_after_division
    base_config["twin_measurement_resolution"] = args.twin_measurement_resolution
    base_config['scale_k'] = args.scale_k
    os.makedirs(base_config["output_folder"], exist_ok = True)
    try:
        df = pd.read_csv(base_config['param_csv'])
    except FileNotFoundError:
        print(f"Error: The file {base_config['param_csv']} was not found.")
        raise
    except pd.errors.EmptyDataError:
        print("Error: The file is empty.")
        raise
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        raise
    
    # Read the connectivity matrix before using it
    path_to_connectivity_matrix = base_config["path_to_connectivity_matrix"]
    n_genes, _ = read_input_matrix(path_to_connectivity_matrix)
    
    if args.scale_k is not None:
        try:
            # Parse the string representation into nested list, then convert to numpy array
            parsed_matrix = ast.literal_eval(args.scale_k)
            base_config["scale_k"] = np.array(parsed_matrix)
            print(f"Using provided scale_k matrix: {base_config['scale_k']}")
        except (ValueError, SyntaxError) as e:
            print(f"Error parsing scale_k matrix: {e}")
            print("Expected format: '[[0,1],[0,0]]' (include the quotes)")
            raise
        except Exception as e:
            print(f"Error converting to numpy array: {e}")
            raise
        expected_shape = (base_config["n_genes"], base_config["n_genes"])
        
        if base_config["scale_k"].shape != expected_shape:
            print(f"Warning: scale_k matrix shape {base_config['scale_k'].shape} doesn't match expected {expected_shape}")
    
    
    start_pair = base_config["row_to_start"]  # row_to_start now refers to pair_id
    end_pair = base_config["row_to_end"]
    print(f"start_pair: {start_pair}, end_pair: {end_pair}")
    row_list = []
    labels = []

    # Group by pair_id and collect rows for each group
    for pair in range(start_pair, end_pair + 1):
        subset = df[df["pair_id"] == pair].sort_values("gene_id")
        rows = subset.index.tolist()

        # Ensure only complete groups are taken
        if len(rows) >= n_genes:
            rows_to_use = rows[:n_genes]
            if not check_if_file_exists(rows_to_use, base_config["output_folder"], base_config["type"]):
                row_list.append(rows_to_use)
                labels.append(f"row_{'_'.join(map(str, rows_to_use))}")
        else:
            print(f"pair {pair}: only {len(rows)} rows found, need {n_genes}. Stopping.")
            break
    param_sets = list(zip(row_list, labels))
    # Modified function wrapper for joblib that sets numba threads internally
    def process_param_set_with_numba_config(rows, label, config):
        """
        Wrapper function that configures numba threads and then processes the parameter set
        """
        set_num_threads(base_config['number_of_cores_per_parameter'])
        print(f"Worker process - Numba threads set to: {get_num_threads()}")
        
        # Call your original processing function
        return process_param_set(rows, label, config)

    # Use joblib instead of concurrent.futures
    from joblib import Parallel, delayed
    from tqdm import tqdm

    print(f"Starting joblib with {base_config['number_parallel_processes']} parallel processes")

    # Run parallel processing with joblib
    results = Parallel(
        n_jobs=base_config['number_parallel_processes'], 
        backend='multiprocessing',
        verbose=0  # Set to 10 for more verbose output
    )(
        delayed(process_param_set_with_numba_config)(rows, label, base_config) 
        for rows, label in tqdm(param_sets, desc="Param sets")
    )

    # Process results
    for result in results:
        if result:
            print(f"Completed simulation: {result}")
