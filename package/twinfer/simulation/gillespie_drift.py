"""Simulate twin cells of two genes whose promoter rate k_on drifts after the division.

The model is that of `gillespie_simulations`, with at most one regulation (gene_1 -> gene_2). After the division, k_on of both genes changes
steadily to a low level in half of the clones and to a high level in the other half. The two halves so become two cell states. K of the
regulation follows the current mean protein level of gene_1, so that the regulation keeps working while the levels change.

Example
    from twinfer.simulation.gillespie_drift import process_param_set
    path = process_param_set([0, 0], "rows_0_0", settings)      # settings: see process_param_set

Command line
    python3 -m twinfer.simulation.gillespie_drift --help
"""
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

from twinfer.simulation.gillespie_simulations import (
    _relaxation_steady_state_fit, check_one_row_per_gene, compared_settings, select_parameter_sets)
# %% Input utilities

def read_input_matrix(path_to_matrix: str) -> (int, np.ndarray):
    """Read a connectivity matrix from a text file.

    Parameters
    ----------
    path_to_matrix : str
        File with one row and one column per gene, separated by commas, in whole numbers. ``matrix[i, j]`` is the effect of gene i on gene j:
        positive = activation, negative = repression, 0 = none.

    Returns
    -------
    n_genes : int
    matrix : array, genes x genes

    Raises
    ------
    ValueError
        If the file cannot be read.
    """
    try:
        matrix = np.loadtxt(path_to_matrix, dtype=int, delimiter=',')
        if matrix.ndim == 0:
            matrix = matrix.reshape((1,1))
        return matrix.shape[0], matrix
    except Exception as e:
        raise ValueError(f"Error loading matrix from {path_to_matrix}: {e}")


def assign_parameters_to_genes(csv_path, gene_list, rows):
    """Give every gene one row of the parameter sheet.

    The half-lives are turned into degradation rates, ln(2) / half-life. If the sheet has pi_on instead of k_off (pi_on = fraction of time the
    promoter is on without regulation), k_off is computed from it.

    Parameters
    ----------
    csv_path : str
        The parameter sheet. Its first column is the row number; the others are k_on, k_off or pi_on, mrna_half_life, protein_half_life,
        k_prod_mRNA, k_prod_protein and, for the regulation, n_<gene>_to_<gene> and k_add_<gene>_to_<gene>.
    gene_list : list of str
    rows : list of int
        Row number for each gene, in the order of ``gene_list``. A row can be used for several genes. Rows beyond the number of genes
        are ignored.

    Returns
    -------
    dict {"{name}": value}
        The names keep their braces, as in the reaction rates: "{k_on_gene_1}" for a gene, "{n_gene_1_to_gene_2}" for a regulation.

    Raises
    ------
    ValueError
        If the file does not exist or has neither k_off nor pi_on.
    KeyError
        If a row number is not in the sheet.
    """
    try:
        df = pd.read_csv(csv_path, index_col=0)
    except FileNotFoundError:
        raise ValueError(f"Parameter csv file not found at path: {csv_path}")
    param_dict = {}
    n = len(gene_list)
    for i,row in enumerate(rows):
        if i >= n:
            print(f"Using the first {n} parameters out of {len(rows)} rows")
            break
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
    """k_add of the effect of gene i on gene j if none is given: 6.0 for activation, 0.8 for repression, as in `gillespie_simulations`."""
    return 6.0 if connectivity_matrix[i, j] > 0 else 0.8


def _signed_share(connectivity_matrix, i, j):
    """Sign of the effect of gene i on gene j (+1 or -1), divided by the number of regulators of gene j with the same sign.

    Regulators with the same sign are averaged, as in `gillespie_simulations`:
    k_on_eff = max(0, k_on + sum of sign k_add H / number of regulators with that sign).
    """
    sign = int(np.sign(connectivity_matrix[i, j]))
    n_same_sign = int((np.sign(connectivity_matrix[:, j]) == sign).sum())
    return sign / n_same_sign


def generate_reaction_network_from_matrix(connectivity_matrix: np.ndarray):
    """List the reactions of a network.

    Six per gene: promoter on, promoter off, and production and degradation of mRNA and of protein. Every regulator adds one more "promoter on"
    reaction, with a negative rate for repression. It is kept separate so that the drift can change k_on alone; `_floor_activation_rates` adds
    the rates up during the simulation.

    Parameters
    ----------
    connectivity_matrix : array, genes x genes
        ``matrix[i, j]`` is the effect of gene i on gene j: positive = activation, negative = repression, 0 = none.

    Returns
    -------
    reactions_df : pandas.DataFrame
        One row per reaction:
        species1, change1, species2, change2 = the species that change and by how much ("-" if there is only one);
        propensity = the rate as text, with parameter names in braces, e.g. "{k_off_gene_1}*gene_1_A"; time = not used.
    gene_list : list of str
        gene_1, gene_2, ... in the order of the matrix.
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
    """Molecules of one cell at the start: every promoter off, no mRNA, no protein.

    Returns
    -------
    pandas.DataFrame
        Columns species and count, with four species per gene: <gene>_A (promoter on), <gene>_I (promoter off), <gene>_mRNA and <gene>_protein.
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
    """Set K of every regulation to the expected protein level of the regulator, so that regulators work in the middle of their range.

    The expected level is the mean protein count at steady state if all regulators of the gene have the fraction ``target_hill`` of their
    full effect. In this file the parameter is called k_<gene>_to_<gene>, with a small k.

    Parameters
    ----------
    param_dict : dict {"{name}": value}
        Changed in place. Needs k_add of every regulation.
    connectivity_matrix : array, genes x genes
    gene_list : list of str
    target_hill : float
        Between 0 and 1.
    scale_k : array, genes x genes, optional
        Factors by which the values of K are multiplied. Default: 1.

    Returns
    -------
    protein_levels : array
        Expected protein level of every gene, at least 0.1.
    param_dict : dict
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
    """Add the Hill exponent n, k_add and K of every regulation to ``param_dict``.

    Parameters
    ----------
    param_dict : dict {"{name}": value}
        From `assign_parameters_to_genes`. Changed in place; its values of n and k_add are replaced.
    connectivity_matrix : array, genes x genes
    gene_list : list of str
    n_matrix : array, genes x genes, optional
        Hill exponents. Default: 2.
    k_add_matrix : array, genes x genes, optional
        Always positive. Default: 6.0 for activation, 0.8 for repression.
    scale_k : array, genes x genes, optional
        Factors for the calculated values of K.

    Returns
    -------
    protein_levels : array
        Expected protein level of every gene.
    param_dict : dict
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
    """Turn the reaction table into the arrays and the compiled function that the simulation needs.

    Parameters
    ----------
    init_states : pandas.DataFrame
        From `generate_initial_state_from_genes`.
    reactions : pandas.DataFrame
        From `generate_reaction_network_from_matrix`.
    param_dictionary : dict {"{name}": value}
        A number for every name in braces in the reaction rates.

    Returns
    -------
    pop0 : array of int
        Molecules of each species at the start.
    update_matrix : array, reactions x species
        Change of each species in each reaction.
    update_propensities : function (prop, pop, t)
        Compiled with numba. Writes the rate of every reaction into ``prop``, for the molecule counts ``pop`` at time ``t``.
    species_index : dict {species: position}
        Position of every species in ``pop``.

    Raises
    ------
    ValueError
        If a name in a reaction rate has no value.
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
    """Turn the simulated counts into a table with one row per cell and time point.

    Parameters
    ----------
    samples : array, cells x times x species
    species_index : dict {species: position}
    types : tuple of str
        Which species to keep, by the end of their name. Default: mRNA and protein.
    time_points : array, optional
        Time of each measurement in hours. Default: 0, 1, 2, ...

    Returns
    -------
    pandas.DataFrame
        Columns cell_id, time_step (hours) and one per species.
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
    """For every reaction, the position of the first reaction that changes the same species in the same way.

    The promoter of a gene is switched on by several reactions: its own k_on and one per regulator. They all get the position of the first.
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
    """Combine the "promoter on" rates of every gene into one that is never below 0: max(0, k_on + regulation), as in `gillespie_simulations`.

    A repressor has a negative rate here, and a reaction with a negative rate cannot happen. All rates of a gene are therefore added up in its
    first reaction, and the sum is set to 0 if it is negative. Without repression nothing changes.

    Parameters
    ----------
    prop : array
        Rate of every reaction. Changed in place.
    first_same : array
        From `_first_reaction_with_same_change`.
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


@numba.njit
def _next_uniform(states, cell):
    """Next random number of one cell, from 0 up to but not including 1 (SplitMix64 generator).

    Every cell has its own generator, because all cells stop at every update of K and may continue in another thread.

    Parameters
    ----------
    states : array of unsigned 64-bit integers
        State of the generator of every cell. The one of ``cell`` moves on.
    cell : int
    """
    states[cell] += np.uint64(0x9E3779B97F4A7C15)
    z = states[cell]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) * 2.0 ** -53


@numba.njit(parallel=True, fastmath=True)
def gillespie_meanfield_K_all_cells(base_update, update_matrix, pop0_mat, time_points, verbose_flags,
                                    k_on_idx, reg_idx, g1_prot_idx, g2_I_idx,
                                    k_add, sign, hill_n, kon_factor_final,
                                    t_start, tau, t_offset, dt_K, cell_seeds):
    """Simulate twins while k_on drifts and K follows the mean protein level of gene_1. Cells run in parallel (numba).

    Every ``dt_K`` hours all cells stop, K is set to the current mean of gene_1 protein over these cells, and k_on moves on along its ramp.
    Between two stops K and k_on are constant, and every cell runs with the exact Gillespie algorithm. The waiting time that is cut off at a
    stop does not bias the result, because waiting times have no memory.

    Parameters
    ----------
    base_update, update_matrix
        ``update_propensities`` and ``update_matrix`` from `setup_gillespie_params_from_reactions`.
    pop0_mat : array, species x cells
        Molecules of every cell at the start.
    time_points : array
        Times to record, in hours and in increasing order.
    verbose_flags : array, one value per cell
    k_on_idx : array of int
        Reactions whose rate is k_on.
    reg_idx : int
        Reaction of the regulation gene_1 -> gene_2; -1 = no regulation.
    g1_prot_idx, g2_I_idx : int
        Positions of gene_1_protein and gene_2_I in the species.
    k_add : float
        Strength of the regulation.
    sign : float
        From `_signed_share`: positive = activation, negative = repression.
    hill_n : float
        Hill exponent.
    kon_factor_final : float
        k_on at the end of the ramp, divided by k_on before it.
    t_start, tau : float
        Start and length of the ramp in hours.
    t_offset : float
        Added to the time before it is compared with ``t_start``.
    dt_K : float
        Hours between two updates of K and k_on.
    cell_seeds : array of unsigned 64-bit integers
        One random number per cell; the result does not depend on the number of threads.

    Returns
    -------
    array of int, cells x times x species
    """
    n_species, n_cells = pop0_mat.shape
    n_time = time_points.shape[0]
    n_rxns = update_matrix.shape[0]
    first_same = _first_reaction_with_same_change(update_matrix)
    samples = np.empty((n_cells, n_time, n_species), dtype=np.int64)

    states = cell_seeds.copy()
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
                dt_evt = -np.log(1.0 - _next_uniform(states, c)) / total
                if tc + dt_evt >= t_next:
                    break
                tc += dt_evt
                cum = np.cumsum(prop)
                r = np.searchsorted(cum, _next_uniform(states, c) * total)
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
def gillespie_simulation_all_cells(update_propensities, update_matrix, pop0_mat, time_points, verbose_flags, cell_seeds=None):
    """Simulate every cell with the Gillespie algorithm and record its molecules at the given times. Cells run in parallel (numba).

    Parameters
    ----------
    update_propensities, update_matrix
        From `setup_gillespie_params_from_reactions`.
    pop0_mat : array, species x cells
        Molecules of every cell at the start.
    time_points : array
        Times to record, in hours and in increasing order. The simulation starts at the first one.
    verbose_flags : array, one value per cell
        Set to 1 for a cell in which no reaction is possible any more; its last state is then used for the remaining times.
    cell_seeds : array of unsigned 32-bit integers, optional
        One random seed per cell; the result then does not depend on the number of threads. Default: a different result in every run.

    Returns
    -------
    array of int, cells x times x species
    """
    n_species, n_cells = pop0_mat.shape
    n_time = time_points.shape[0] #Number of time points to sample
    n_rxns = update_matrix.shape[0]
    first_same = _first_reaction_with_same_change(update_matrix)
    samples = np.empty((n_cells, n_time, n_species), dtype=np.int64)

    for cell in prange(n_cells):
        if cell_seeds is not None:
            np.random.seed(cell_seeds[cell])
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
    """Check whether the mother cells have reached steady state. Every gene has to pass one of two tests.

        1. Expected level: in at least 80 % of the last 100 time points, the mean protein level is within 1 % of the level expected from the rate
           constants and the regulators in each cell.
        2. No more change: the mean protein level over the whole simulation is flat or has reached its final value
           (`gillespie_simulations._relaxation_steady_state_fit`).

    Parameters
    ----------
    samples : array, cells x times x species
    time_points : array
        In hours.
    window_frac : float
        Last part of the simulation for which the change of mean and spread is printed. It does not affect the result.
    param_dict : dict {"{name}": value}
    interaction_matrix : array, genes x genes
        The connectivity matrix.
    gene_list : list of str
    verbose : bool
        Print the result of every gene.

    Returns
    -------
    bool
        True if all genes are at steady state.
    """
    def hill_fn(x, n, k):
        """Fraction of its full effect that a regulator has at protein level ``x``: x^n / (x^n + k^n)."""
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
        print("\nSteady-state check:")
        print(f"  - Max rel mean change over last {window} steps: {rel_mean_change.max():.4e}")
        print(f"  - Max rel std change  over last {window} steps: {rel_std_change.max():.4e}")
        print(f"  - Steady by param-based match OR relaxation fit: {steady_match}")
        print("  - Per-gene fraction of time points within 1% of expected protein:")
        for gene, frac, matched, relaxation in zip(gene_list, frac_within_1pct_per_gene, match_per_gene, relaxation_results):
            if matched:
                status = "pass (theory match)"
            else:
                status = f"{'pass' if relaxation['Steady State?'] else 'fail'} ({relaxation['Method']})"
            print(f"     {gene:>15}: {frac*100:6.2f}%  {status}")

    return steady_match



# %% Wrapping functions 
def random_seeds(n_cells, *numbers):
    """Random seeds of one simulation.

    Parameters
    ----------
    n_cells : int
        Number of mother cells.
    *numbers : int
        The same numbers give the same seeds, e.g. the seed of the run and the parameter rows. A single None gives new seeds every time.

    Returns
    -------
    mother_seeds : array of unsigned 32-bit integers, one per mother cell
    twin_seeds : array of unsigned 64-bit integers, one per twin
        First sister 1 of every clone, then sister 2.
    """
    mothers, twins = np.random.SeedSequence(None if numbers == (None,) else numbers).spawn(2)
    return mothers.generate_state(n_cells), twins.generate_state(2 * n_cells, np.uint64)


def run_simulation(update_propensities, update_matrix, pop0, time_points, n_cells=1000, cell_seeds=None):
    """Simulate cells that all start in the same state.

    Prints a warning for every cell in which no reaction is possible any more.

    Parameters
    ----------
    update_propensities, update_matrix, pop0
        From `setup_gillespie_params_from_reactions`.
    time_points : array
        Times to record, in hours and in increasing order.
    n_cells : int
    cell_seeds : array of unsigned 32-bit integers, optional
        One random seed per cell. Default: a different result in every run.

    Returns
    -------
    array of int, cells x times x species
    """
    pop0_mat = np.tile(pop0[:, None], (1, n_cells))
    verbose_flags = np.zeros(n_cells, dtype=np.int64)
    samples = gillespie_simulation_all_cells(update_propensities, update_matrix, pop0_mat, time_points, verbose_flags, cell_seeds)
    for cell in range(n_cells):
        if verbose_flags[cell] == 1:
            print(f"WARNING: Cell {cell} got stuck (zero propensities).")
    return samples
#%%
def process_param_set(rows, label, base_config):
    """Simulate twins of two genes whose k_on drifts after the division, and save them as a table.

        1. Before the division, all mother cells have the k_on of the parameter sheet, and K is constant.
        2. Every mother cell divides into two sisters with exactly its state. The first half of the clones will go to the low level, the second
           half to the high level.
        3. k_on of both genes changes linearly to the new level over ``drift_tau`` hours, while K follows the mean gene_1 protein of the same half
           (`gillespie_meanfield_K_all_cells`).

    Parameters
    ----------
    rows : list of int
        Row of the parameter sheet for each gene. Both genes need the same k_on.
    label : str
        Start of the file name, e.g. "rows_0_0".
    base_config : dict
        Always needed::

            path_to_connectivity_matrix, param_csv           the network and the parameter sheet
            n_cells                                          number of mother cells = number of twin pairs
            simulation_time_before_division                  hours until the division; long enough to reach steady state
            twin_simulation_time_after_division              hours after the division
            twin_measurement_resolution                      hours between two recorded times after the division
            output_folder, log_file                          the output folder has to exist
            type                                             name of the network, used in the file names

        Optional::

            seed (None)                                      whole number >= 0 for a repeatable run
            scale_k                                          factors for K (genes x genes)
            drift_k_on_low (0.12), drift_k_on_high (1.66)    k_on at the end of the drift, per hour
            drift_tau (10)                                   length of the drift in hours
            drift_dt_K (0.05)                                hours between two updates of K and k_on

    Returns
    -------
    str
        Path of the twin table, <output_folder>/df_<label>_<time>_ncells_<n_cells>_<type>_<id>.csv. One row per cell and time point: cell_id,
        time_step (hours after the division), mRNA and protein counts, clone_id (the twin pair), replicate (1 or 2 = which sister) and state
        ("low" or "high"). The mother cells are saved next to it, and the settings and all parameters are added to ``log_file`` as one line.

    Raises
    ------
    ValueError
        If the network has another edge than gene_1 -> gene_2 or not two genes, if there are fewer rows than genes, or if the genes differ in k_on.
    """
    n_cells = base_config['n_cells']
    time_points = np.arange(0, base_config['simulation_time_before_division'], 1)
    step = base_config['twin_measurement_resolution']
    twin_time_points = np.arange(0, base_config['twin_simulation_time_after_division'] + step, step)
    k_on_final = {"low": float(base_config.get("drift_k_on_low", 0.12)), "high": float(base_config.get("drift_k_on_high", 1.66))}
    tau, dt_K = float(base_config.get("drift_tau", 10)), float(base_config.get("drift_dt_K", 0.05))

    # ---- network and parameters
    n_genes, connectivity_matrix = read_input_matrix(base_config['path_to_connectivity_matrix'])
    check_one_row_per_gene(rows, n_genes, base_config['path_to_connectivity_matrix'])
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

    # ---- random seeds
    seed = base_config.get("seed")
    mother_seeds, twin_seeds = random_seeds(n_cells, *((None,) if seed is None else (seed, *(int(row) for row in rows))))

    # ---- 1. burn-in
    print("Starting base simulation")
    base_samples = run_simulation(update_prop, update_matrix, pop0, time_points, n_cells, mother_seeds)
    if not is_steady_state(samples=base_samples, time_points=time_points, param_dict=full_param_dict, interaction_matrix=connectivity_matrix, gene_list=gene_list):
        print(f"WARNING: Base simulation for {label} may not be steady. Please check it and increase simulation_time_before_division if needed.")

    # ---- 2. division, 3. drift
    print("Simulating twins")
    clones = {"low": np.arange(n_cells // 2), "high": np.arange(n_cells // 2, n_cells)}
    samples, clone_ids, replicate_ids, states = [], [], [], []
    for state, ids in clones.items():
        final = base_samples[ids, -1, :].T
        samples.append(gillespie_meanfield_K_all_cells(
            update_prop, update_matrix, np.concatenate([final, final], axis=1), twin_time_points, np.zeros(2 * len(ids), dtype=np.int64),
            k_on_reactions, regulation, species_index["gene_1_protein"], species_index["gene_2_I"],
            k_add, float(sign), hill_n, k_on_final[state] / k_on_start, 0.0, tau, 0.0, dt_K,
            np.concatenate([twin_seeds[ids], twin_seeds[n_cells + ids]])))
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
    record = {"id": run_id, "rows": rows, "n_cells": n_cells, "type": base_config['type'], "timestamp": timestamp, "seed": seed,
              "settings": compared_settings(base_config), "param_dict": full_param_dict,
              "steady_state": steady_state.tolist(), "k_on_final": k_on_final, "drift_tau": tau, "drift_dt_K": dt_K}
    os.makedirs(os.path.dirname(base_config['log_file']), exist_ok=True)
    with open(base_config['log_file'], "a") as f:
        f.write(json.dumps(record) + "\n")
    return path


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
    parser = argparse.ArgumentParser(description="Simulate twins of two genes whose promoter activation rate (k_on) drifts after the division.")
    parser.add_argument("--path_to_connectivity_matrix", type=str, required=True, help="Path to the connectivity matrix file specifying the GRN to simulate.")
    parser.add_argument("--param_csv", type=str, required=True, help="Path to the parameters for all genes and interaction terms.")
    parser.add_argument("--row_to_start", type=int, required=True, help="First parameter set to simulate (its pair_id in the parameter file).")
    parser.add_argument("--row_to_end", type=int, required=False, default = None, help="Last parameter set to simulate (pair_id, included). Default: only --row_to_start.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (integer >= 0) for a reproducible run. Default: a different result in every run.")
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
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be an integer >= 0")
    base_config["seed"] = args.seed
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
    
    
    start_pair = base_config["row_to_start"]  # row_to_start and row_to_end are values of pair_id
    end_pair = base_config["row_to_end"]
    print(f"start_pair: {start_pair}, end_pair: {end_pair}")
    param_sets = select_parameter_sets(df, n_genes, base_config)

    def process_param_set_with_numba_config(rows, label, config):
        """Set the number of threads of this process, then simulate one parameter set."""
        set_num_threads(base_config['number_of_cores_per_parameter'])
        print(f"Worker process - Numba threads set to: {get_num_threads()}")
        
        # Call simulation function
        return process_param_set(rows, label, config)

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
