"""Simulate twin cells of a gene regulatory network with the Gillespie algorithm.

Each gene has a promoter that switches on and off, mRNA and protein. The protein of a regulator changes the rate at which the promoter of
its target switches on. One simulation has three steps:
    1. mother cells run until gene expression is at steady state
    2. every mother cell divides into two sisters (twins)
    3. both sisters run on independently, and their molecules are recorded

Example
    from twinfer.simulation.gillespie_simulations import process_param_set
    path = process_param_set([0, 0], "rows_0_0", settings)      # row of the parameter sheet for each gene; settings: see process_param_set

Command line, for many parameter sets
    python3 -m twinfer.simulation.gillespie_simulations --help

Names used below
    k_on, k_off    rates at which the promoter switches on and off, per hour
    k_add          largest change of k_on by a regulator, per hour
    K, n           protein level at which a regulator has half of its effect, and the Hill exponent (steepness)
"""
# %% Imports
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
import gc 
from numba.typed import List
from joblib import Parallel, delayed
from tqdm import tqdm
import ast
from scipy.optimize import curve_fit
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
    n = len(gene_list)

    param_dict = {}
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


def _k_on_eff_expression(connectivity_matrix, gene_list, j, combinatorial_interaction_type="additive"):
    """Rate at which the promoter of one gene switches on, including its regulators, as text.

    This is the only definition of the regulation: the reactions, the calculation of K and `is_steady_state` all use it, so they cannot
    disagree.

    With H = protein^n / (K^n + protein^n) for a regulator, and h = (protein / K)^n:
        no regulator                                   k_on
        one regulator                                  k_on +/- k_add H
        two regulators of the same sign, "OR"          k_on +/- (2/3) k_add (h1 + h2 + h1 h2) / (1 + h1 + h2 + h1 h2)
        two regulators of the same sign, "AND"         k_on +/- 2 k_add (h1 h2) / (1 + h1 + h2 + h1 h2)
        all other cases with two or more ("additive")  k_on + sum over the regulators of (sign k_add H / number of regulators with that sign)

    In the additive case, regulators of the same sign together reach the mean of their k_add. A regulated rate is never below 0; this limit is
    applied to the whole sum, so that repression can also lower k_on itself.

    Parameters
    ----------
    connectivity_matrix : array, genes x genes
    gene_list : list of str
    j : int
        Position of the gene.
    combinatorial_interaction_type : {"additive", "OR", "AND"}

    Returns
    -------
    str
        With parameter names in braces and the protein counts as <gene>_protein.
    """
    curr_gene = gene_list[j]
    kon_term = f"{{k_on_{curr_gene}}}"
    regulators_index = np.where(connectivity_matrix[:, j] != 0)[0]

    if len(regulators_index) == 0:
        return kon_term

    if len(regulators_index) == 1:
        i = regulators_index[0]
        regulator = gene_list[i]
        sign = int(np.sign(connectivity_matrix[i, j]))
        edge = f"{regulator}_to_{curr_gene}"
        reg_term = (f"({sign}*{{k_add_{curr_gene}}})*({regulator}_protein**{{n_{edge}}})"
                    f"/({{K_{edge}}}**{{n_{edge}}}+{regulator}_protein**{{n_{edge}}})")
        return f"max(0.0, {kon_term} + ({reg_term}))"

    if len(regulators_index) == 2:
        i1, i2 = regulators_index
        sign1 = int(np.sign(connectivity_matrix[i1, j]))
        sign2 = int(np.sign(connectivity_matrix[i2, j]))
        mode = combinatorial_interaction_type.lower()
        if sign1 == sign2 and mode != "additive":
            if mode == "or":
                r1, r2, r12, pre_factor = "1", "1", "1", "(0.5*4.0/3.0)"
            elif mode == "and":
                r1, r2, r12, pre_factor = "0", "0", "1", "(0.5*4.0)"
            else:
                raise ValueError(f"Unknown combinatorial_interaction_type: {combinatorial_interaction_type}")
            reg1, reg2 = gene_list[i1], gene_list[i2]
            edge1, edge2 = f"{reg1}_to_{curr_gene}", f"{reg2}_to_{curr_gene}"
            comb_term = (
                f"(({sign1}*{{k_add_{curr_gene}}}*{pre_factor}) * ("
                f"{r1} * ({reg1}_protein**{{n_{edge1}}}) / ({{K_{edge1}}}**{{n_{edge1}}})"
                f"+ {r2} * ({reg2}_protein**{{n_{edge2}}}) / ({{K_{edge2}}}**{{n_{edge2}}})"
                f"+ {r12} * (({reg1}_protein**{{n_{edge1}}}) * ({reg2}_protein**{{n_{edge2}}})) "
                f"/ (({{K_{edge1}}}**{{n_{edge1}}}) * ({{K_{edge2}}}**{{n_{edge2}}}))"
                f")) / ("
                f"1 + ({reg1}_protein**{{n_{edge1}}}) / ({{K_{edge1}}}**{{n_{edge1}}})"
                f"+ ({reg2}_protein**{{n_{edge2}}}) / ({{K_{edge2}}}**{{n_{edge2}}})"
                f"+ (({reg1}_protein**{{n_{edge1}}}) * ({reg2}_protein**{{n_{edge2}}})) "
                f"/ (({{K_{edge1}}}**{{n_{edge1}}}) * ({{K_{edge2}}}**{{n_{edge2}}}))"
                f")"
            )
            return f"max(0.0, {kon_term} + ({comb_term}))"

    # additive: opposite-sign pair, same-sign pair, or more than two regulators
    n_activators = int((connectivity_matrix[regulators_index, j] > 0).sum())
    n_repressors = int((connectivity_matrix[regulators_index, j] < 0).sum())
    terms = []
    for i in regulators_index:
        regulator = gene_list[i]
        sign = int(np.sign(connectivity_matrix[i, j]))
        edge = f"{regulator}_to_{curr_gene}"
        n_same_sign = n_activators if sign > 0 else n_repressors
        terms.append(
            f"({sign}*{{k_add_{edge}}}/{n_same_sign}"
            f"*({regulator}_protein**{{n_{edge}}})"
            f"/({{K_{edge}}}**{{n_{edge}}}+{regulator}_protein**{{n_{edge}}}))"
        )
    reg_sum = " + ".join(terms)
    return f"max(0.0, {kon_term} + ({reg_sum}))"


def _compile_k_on_eff(expression, param_dict, overrides=None):
    """Fill the numbers into the text of `_k_on_eff_expression` and compile it, for `_evaluate_k_on_eff`.

    Parameters
    ----------
    expression : str
    param_dict : dict {"{name}": value}
        If missing, k_add counts as 0, n as 2 and K as 1; any other missing parameter raises KeyError.
    overrides : dict {start of a name: value}, optional
        Use this value for all names that start like this, e.g. ``{"{K_": 1.0}`` for every K.
    """
    defaults = {"{k_add_": 0.0, "{n_": 2.0, "{K_": 1.0}
    overrides = overrides or {}

    def value(match):
        """The number for one name in braces: from ``overrides``, otherwise from ``param_dict``, otherwise the default."""
        key = match.group(0)
        for prefix, number in overrides.items():
            if key.startswith(prefix):
                return repr(float(number))
        if key in param_dict:
            return repr(float(param_dict[key]))
        for prefix, number in defaults.items():
            if key.startswith(prefix):
                return repr(float(number))
        raise KeyError(f"{key} is missing from param_dict")

    return compile(re.sub(r"\{[^{}]+\}", value, expression), "k_on_eff", "eval")


def _evaluate_k_on_eff(compiled_expression, proteins):
    """Value of a rate compiled by `_compile_k_on_eff`. ``proteins``: {"<gene>_protein": number, or array with one value per cell}."""
    return eval(compiled_expression, {"max": np.maximum}, proteins)


def generate_reaction_network_from_matrix(connectivity_matrix: np.ndarray,
                                          combinatorial_interaction_type:str = "additive"):
    """List the reactions of a network: six per gene.

    They are: promoter on (its rate includes the regulators, see `_k_on_eff_expression`), promoter off, and production and degradation of mRNA
    and of protein.

    Parameters
    ----------
    connectivity_matrix : array, genes x genes
        ``matrix[i, j]`` is the effect of gene i on gene j: positive = activation, negative = repression, 0 = none.
    combinatorial_interaction_type : {"additive", "OR", "AND"}
        How two regulators of the same sign act together.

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

        # inactivation
        expr = prop["inactivation"].replace("{k_off}", param("k_off")).replace("{curr_gene}", curr_gene)
        reactions.append({"species1": f"{curr_gene}_I", "change1": 1,
                        "species2": f"{curr_gene}_A", "change2": -1,
                        "propensity": expr, "time": "-"})

        # production/degradation
        for label, suffix, chg in [
            ("mRNA_prod", "mRNA", 1), ("mRNA_deg", "mRNA", -1),
            ("protein_prod", "protein", 1), ("protein_deg", "protein", -1)
        ]:
            expr = prop[label].replace("{curr_gene}", curr_gene)
            for k in ["k_prod_mRNA", "k_deg_mRNA", "k_prod_protein", "k_deg_protein"]:
                expr = expr.replace(f"{{{k}}}", param(k))
            reactions.append({"species1": f"{curr_gene}_{suffix}", "change1": chg,
                            "species2": "-", "change2": "-",
                            "propensity": expr, "time": "-"})

        regulators_index = np.where(connectivity_matrix[:, j] != 0)[0]
        k_on_eff = _k_on_eff_expression(connectivity_matrix, gene_list, j, combinatorial_interaction_type)
        expr = f"{k_on_eff}*{curr_gene}_I" if len(regulators_index) == 0 else f"{k_on_eff} * {curr_gene}_I"
        reactions.append({"species1": f"{curr_gene}_A", "change1": 1,
                        "species2": f"{curr_gene}_I", "change2": -1,
                        "propensity": expr, "time": "-"})

    df = pd.DataFrame(reactions)
    df['propensity'] = df['propensity'].astype(str)
    reactions_df = (
        df.assign(propensity=df['propensity'].str.strip())
        .query("propensity != ''")
        .groupby(['species1','change1','species2','change2','time'])['propensity']
        .agg(lambda x: ' + '.join(x) if len(x) > 1 else x.iloc[0])
        .reset_index()
    )                                   
    return reactions_df, gene_list                                      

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

def assign_k_values_matrix(param_dict, connectivity_matrix, gene_list, K_to_use):
    """Use given values of K, one for every regulation.

    Parameters
    ----------
    param_dict : dict {"{name}": value}
        Changed in place.
    connectivity_matrix : array, genes x genes
    gene_list : list of str
    K_to_use : array, genes x genes
        ``K_to_use[i, j]`` belongs to the effect of gene i on gene j. Other entries are ignored.

    Returns
    -------
    K_values : array
        The values used, one per regulation.
    param_dict : dict

    Raises
    ------
    ValueError
        If the matrix has the wrong shape, or a K is missing, 0 or negative.
    """

    n_genes = len(gene_list)
    K_to_use = np.asarray(K_to_use, dtype=float)

    # -----------------------------------------------------------
    # 1) Validate matrix shape
    # -----------------------------------------------------------
    if K_to_use.shape != (n_genes, n_genes):
        raise ValueError(
            f"K_to_use must have shape ({n_genes},{n_genes}), "
            f"but got {K_to_use.shape}"
        )

    # -----------------------------------------------------------
    # 2) Validate that every TRUE edge has a specified K value
    # -----------------------------------------------------------
    for i in range(n_genes):
        for j in range(n_genes):
            if connectivity_matrix[i, j] != 0:
                if np.isnan(K_to_use[i, j]):
                    raise ValueError(
                        f"K-value missing (NaN) for interaction "
                        f"{gene_list[i]} -> {gene_list[j]} at index [{i},{j}]"
                    )

                if K_to_use[i, j] <= 0:
                    raise ValueError(
                        f"K-value for {gene_list[i]} -> {gene_list[j]} "
                        f"must be > 0, got {K_to_use[i, j]}"
                    )

    # -----------------------------------------------------------
    # 3) Assign K-values into param_dict
    # -----------------------------------------------------------
    protein_levels = []
    for i, src in enumerate(gene_list):
        for j, tgt in enumerate(gene_list):

            if connectivity_matrix[i, j] != 0:
                key = f"{{K_{src}_to_{tgt}}}"
                param_dict[key] = float(K_to_use[i, j])
                protein_levels.append(float(K_to_use[i, j]))
    print("Assigned K from input matrix.")
    return np.array(protein_levels), param_dict

def generate_K_from_steady_state_calc(param_dict, connectivity_matrix, gene_list,
                                      target_hill=0.5, scale_K=None,
                                      combinatorial_interaction_type="additive"):
    """Set K of every regulation to the expected protein level of the regulator, so that regulators work in the middle of their range.

    The expected level is the mean protein count at steady state if all regulators of the gene have the fraction ``target_hill`` of their
    full effect.

    Parameters
    ----------
    param_dict : dict {"{name}": value}
        Changed in place. Needs k_add (`resolve_all_k_add`).
    connectivity_matrix : array, genes x genes
    gene_list : list of str
    target_hill : float
        Between 0 and 1.
    scale_K : array, genes x genes, optional
        Factors by which the values of K are multiplied. Default: 1.
    combinatorial_interaction_type : {"additive", "OR", "AND"}

    Returns
    -------
    protein_levels : array
        Expected protein level of every gene, at least 0.1.
    param_dict : dict
    """
    n_genes = len(gene_list)
    if scale_K is None:
        scale_K = np.ones((n_genes, n_genes))

    protein_levels = np.zeros(n_genes)

    for i, gene in enumerate(gene_list):
        k_off       = param_dict[f'{{k_off_{gene}}}']
        k_prod_mRNA = param_dict[f'{{k_prod_mRNA_{gene}}}']
        k_deg_mRNA  = param_dict[f'{{k_deg_mRNA_{gene}}}']
        k_prod_prot = param_dict[f'{{k_prod_protein_{gene}}}']
        k_deg_prot  = param_dict[f'{{k_deg_protein_{gene}}}']

        # k_on_eff with every Hill term at target_hill: a Hill term depends only on (protein/K)**n,
        # so K = 1, n = 1 and protein = target_hill/(1 - target_hill) give exactly that value.
        k_on_eff = float(_evaluate_k_on_eff(
            _compile_k_on_eff(_k_on_eff_expression(connectivity_matrix, gene_list, i, combinatorial_interaction_type),
                              param_dict, overrides={"{K_": 1.0, "{n_": 1.0}),
            {f"{g}_protein": target_hill / (1.0 - target_hill) for g in gene_list}))

        # clamp k_on_eff to avoid negative burst probability
        k_on_eff_clamped = max(k_on_eff, 0.0)
        denom             = k_on_eff_clamped + k_off
        burst_prob        = k_on_eff_clamped / denom if denom > 0 else 0.0
        m                 = k_prod_mRNA * burst_prob / max(k_deg_mRNA, 1e-12)
        protein_levels[i] = max(m * k_prod_prot / max(k_deg_prot, 1e-12), 0.1)

    # assign K values
    for i, src in enumerate(gene_list):
        for j, tgt in enumerate(gene_list):
            if connectivity_matrix[i, j] != 0:
                param_dict[f"{{K_{src}_to_{tgt}}}"] = protein_levels[i] * scale_K[i, j]

    return protein_levels, param_dict

def validate_k_add_matrix(k_add_matrix, connectivity_matrix, gene_list):
    """Check a matrix of k_add values and return it as an array of floats.

    Parameters
    ----------
    k_add_matrix : array, genes x genes
        ``k_add_matrix[i, j]`` belongs to the effect of gene i on gene j. It is always positive: the sign of the effect comes from the
        connectivity matrix. Entries without a regulation are not checked.
    connectivity_matrix : array, genes x genes
    gene_list : list of str
        For the error messages.

    Raises
    ------
    ValueError
        If the matrix has the wrong shape, or a value is missing, 0 or negative.
    """
    n = len(gene_list)
    k_add_matrix = np.asarray(k_add_matrix, dtype=float)

    if k_add_matrix.shape != (n, n):
        raise ValueError(
            f"k_add_matrix must have shape ({n},{n}), but got {k_add_matrix.shape}"
        )

    for i in range(n):
        for j in range(n):
            if connectivity_matrix[i, j] != 0:
                val = k_add_matrix[i, j]
                if np.isnan(val):
                    raise ValueError(
                    f"k_add_matrix cannot have NaN values (in {gene_list[i]} -> {gene_list[j]})"
                )
                if val <= 0:
                    raise ValueError(
                        f"k_add_matrix value for {gene_list[i]} -> {gene_list[j]} "
                        f"must be > 0, got {val}"
                    )
    return k_add_matrix

def resolve_all_k_add(param_dict, connectivity_matrix, gene_list,
                      k_add_list=None, k_add_matrix=None, use_csv_k_add=True,
                      default_pos=6.0, default_neg=0.8, verbose=True,
                      combinatorial_interaction_type="additive"):
    """Decide which k_add every regulation gets, and write it into ``param_dict``.

    A value can come from several places; the first one found is used.
        genes with one regulator, or two of the same sign with "OR" / "AND" (one value per gene)
            k_add_list, k_add_matrix (mean of the regulators), k_add_<gene> in the sheet, k_add_<gene>_to_<gene> in the sheet (mean), default
        two regulators of the same sign with "additive" (one value per regulation)
            k_add_list, k_add_matrix, k_add_<gene> in the sheet, k_add_<gene>_to_<gene> in the sheet, default
        all other genes (one value per regulation)
            k_add_matrix, k_add_<gene>_to_<gene> in the sheet, default

    Values of k_add that are not used are removed from ``param_dict``, so that it shows what was simulated.

    Parameters
    ----------
    param_dict : dict {"{name}": value}
        From `assign_parameters_to_genes`. Changed in place.
    connectivity_matrix : array, genes x genes
    gene_list : list of str
    k_add_list : list of float, optional
        One value per gene. NaN = not given.
    k_add_matrix : array, genes x genes, optional
        One value for every regulation, see `validate_k_add_matrix`.
    use_csv_k_add : bool
        False: ignore the values of the parameter sheet.
    default_pos, default_neg : float
        Default for activation and for repression.
    verbose : bool
        Print where every value came from.
    combinatorial_interaction_type : {"additive", "OR", "AND"}

    Returns
    -------
    dict
        ``param_dict``
    """
    n = len(gene_list)
    k_add_list = np.full(n, np.nan) if k_add_list is None else np.array(k_add_list, dtype=float)
    if k_add_matrix is not None:
        k_add_matrix = validate_k_add_matrix(k_add_matrix, connectivity_matrix, gene_list)

    pre_existing_k_add_keys = {k for k in param_dict if k.startswith("{k_add_")}
    used_keys = set()
    log = []  # (target, scope, source, value)

    for j in range(n):
        curr_gene = gene_list[j]
        regulators = np.where(connectivity_matrix[:, j] != 0)[0]
        n_regs = len(regulators)
        if n_regs == 0:
            continue

        same_sign_pair = (
            n_regs == 2 and
            np.sign(connectivity_matrix[regulators[0], j]) ==
            np.sign(connectivity_matrix[regulators[1], j])
        )
        additive_same_sign_pair = same_sign_pair and combinatorial_interaction_type.lower() == "additive"
        same_sign_or_single = n_regs == 1 or (same_sign_pair and not additive_same_sign_pair)

        if same_sign_or_single:
            key = f"{{k_add_{curr_gene}}}"
            if not np.isnan(k_add_list[j]):
                value, source = float(k_add_list[j]), "k_add_list"
            elif k_add_matrix is not None and not np.any(np.isnan(k_add_matrix[regulators, j])):
                matrix_edge_values = k_add_matrix[regulators, j]
                value = float(np.mean(matrix_edge_values))
                source = "k_add_matrix avg" if n_regs > 1 else "k_add_matrix"
            elif use_csv_k_add and key in param_dict:
                value, source = param_dict[key], "CSV (direct)"
            else:
                csv_edge_values = (
                    [param_dict[f"{{k_add_{gene_list[i]}_to_{curr_gene}}}"] for i in regulators
                     if f"{{k_add_{gene_list[i]}_to_{curr_gene}}}" in param_dict]
                    if use_csv_k_add else []
                )
                if csv_edge_values:
                    value = float(np.mean(csv_edge_values))
                    source = "CSV avg" if len(csv_edge_values) > 1 else "CSV"
                    # the per-edge keys that fed this average are not used downstream
                else:
                    sign = int(np.sign(connectivity_matrix[regulators[0], j]))
                    value, source = (default_pos if sign > 0 else default_neg), "default"
            param_dict[key] = value
            used_keys.add(key)
            scope = "per-gene" if n_regs == 1 else "per-gene (same-sign)"
            log.append((curr_gene, scope, source, value))

        else:
            # per-edge regime: opposing-sign 2-regulator, or >2 regulators
            for i in regulators:
                edge = f"{gene_list[i]}_to_{curr_gene}"
                key = f"{{k_add_{edge}}}"
                gene_key = f"{{k_add_{curr_gene}}}"
                if additive_same_sign_pair and not np.isnan(k_add_list[j]):
                    value, source = float(k_add_list[j]), "k_add_list"
                elif k_add_matrix is not None and not np.isnan(k_add_matrix[i, j]):
                    value = float(k_add_matrix[i, j])
                    source = "k_add_matrix"
                elif additive_same_sign_pair and use_csv_k_add and gene_key in param_dict:
                    value, source = param_dict[gene_key], "CSV (direct)"
                elif use_csv_k_add and key in param_dict:
                    value, source = param_dict[key], "CSV"
                else:
                    sign = int(np.sign(connectivity_matrix[i, j]))
                    value, source = (default_pos if sign > 0 else default_neg), "default"
                param_dict[key] = value
                used_keys.add(key)
                log.append((edge, "per-edge", source, value))

    # remove any pre-existing k_add key that was never selected as a final value
    unused_keys = pre_existing_k_add_keys - used_keys
    for key in unused_keys:
        del param_dict[key]

    if verbose:
        print("\nk_add resolution summary")
        print(f"{'Target':<20}{'Scope':<24}{'Source':<12}{'Value':>8}")
        print("-" * 64)
        for name, scope, source, value in log:
            print(f"{name:<20}{scope:<24}{source:<12}{value:>8.4f}")
        if unused_keys:
            print(f"\nRemoved {len(unused_keys)} unused k_add key(s): {sorted(unused_keys)}")
        print()

    return param_dict

def add_interaction_terms(param_dict, connectivity_matrix, gene_list,
                          n_matrix=None, scale_K=None,
                          use_given_K=None, K_to_use=None,
                          combinatorial_interaction_type="additive"):
    """Add the Hill exponent n and K of every regulation to ``param_dict``. k_add has to be there already (`resolve_all_k_add`).

    Parameters
    ----------
    param_dict : dict {"{name}": value}
        Changed in place.
    connectivity_matrix : array, genes x genes
    gene_list : list of str
    n_matrix : array, genes x genes, optional
        Hill exponents. Default: 2.
    scale_K : array, genes x genes, optional
        Factors for the calculated values of K.
    use_given_K : bool, optional
        True: take K from ``K_to_use``. Otherwise, or if ``K_to_use`` is missing, K is calculated (`generate_K_from_steady_state_calc`).
    K_to_use : array, genes x genes, optional
    combinatorial_interaction_type : {"additive", "OR", "AND"}

    Returns
    -------
    levels : array
        Expected protein level of every gene or, with given K, the values of K.
    param_dict : dict
    """
    n = len(gene_list)
    if n_matrix is None:
        n_matrix = np.full((n, n), 2.0)

    for j in range(n):
        curr_gene = gene_list[j]
        regulators = np.where(connectivity_matrix[:, j] != 0)[0]
        for i in regulators:
            edge = f"{gene_list[i]}_to_{curr_gene}"
            param_dict[f"{{n_{edge}}}"] = float(n_matrix[i, j])

    if use_given_K and K_to_use is not None:
        return assign_k_values_matrix(param_dict, connectivity_matrix, gene_list, K_to_use)
    else:
        return generate_K_from_steady_state_calc(param_dict, connectivity_matrix, gene_list, scale_K=scale_K,
                                                 combinatorial_interaction_type=combinatorial_interaction_type)

def validate_reactions_against_species(reactions_df, species_index):
    """Raise ValueError if a reaction changes a species that is not in ``species_index``."""
    known = set(species_index.keys())
    missing = set()
    for _, row in reactions_df.iterrows():
        for col in ("species1", "species2"):
            s = row[col]
            if s != "-" and s not in known:
                missing.add(s)
    if missing:
        raise ValueError(f"Reactions reference unknown species: {sorted(missing)}")
    return True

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
    validate_reactions_against_species(reactions, species_index)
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
    exec(ns, {'numba':numba, 'np':np}, loc)          # np: for rates with sin(...)
    return pop0, np.array(update_matrix, dtype=np.int64), loc['update_propensities'], species_index

# %% Vectorized extraction

def convert_samples_to_df(samples: np.ndarray, species_index: dict,
                              types=('mRNA','protein', "_A", "_I"), time_points=None) -> pd.DataFrame:
    """Turn the simulated counts into a table with one row per cell and time point.

    Parameters
    ----------
    samples : array, cells x times x species
    species_index : dict {species: position}
    types : tuple of str
        Which species to keep, by the end of their name. Default: mRNA, protein and the two promoter states.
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

@numba.njit(parallel=True, fastmath=True)
def gillespie_simulation_all_cells(update_propensities, update_matrix,
                                   pop0_mat, time_points, verbose_flags, cell_seeds=None):
    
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
    n_time = time_points.shape[0]
    n_rxns = update_matrix.shape[0]

    samples = np.empty((n_cells, n_time, n_species), dtype=np.int64)

    for cell in prange(n_cells):

        if cell_seeds is not None:
            np.random.seed(cell_seeds[cell])
        pop = pop0_mat[:, cell].copy()
        t = time_points[0]
        i_time = 0
        stuck_counter = 0
        max_attempts = 10000
        prop = np.zeros(n_rxns, dtype=np.float64)
        next_tp = time_points[0]

        while i_time < n_time:

            update_propensities(prop, pop, t)
            total = prop.sum()

            if total <= 0:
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

            # Sampling at timepoints
            while i_time < n_time and t >= next_tp:
                samples[cell, i_time, :] = pop
                i_time += 1
                if i_time < n_time:
                    next_tp = time_points[i_time]

            # Reaction selection
            cum_props = np.cumsum(prop)
            r = np.searchsorted(cum_props, np.random.rand() * total)
            pop += update_matrix[r]

    return samples

@numba.njit(parallel=False, fastmath=True)
def gillespie_simulation_all_cells_with_event_log(update_propensities, update_matrix,
                                   pop0_mat, time_points, verbose_flags,
                                   promoter_indices,
                                   event_times_all, event_genes_all, event_states_all,
                                   log_pi_on, cell_seeds=None):
    """As `gillespie_simulation_all_cells`, and also record every time a promoter switches on or off. Cells run one after the other, so it is slower.

    Parameters
    ----------
    update_propensities, update_matrix, pop0_mat, time_points, verbose_flags, cell_seeds
        See `gillespie_simulation_all_cells`.
    promoter_indices : array
        From `get_promoter_indices`.
    event_times_all, event_genes_all, event_states_all : numba lists
        Empty lists from `allocate_event_logs`; filled here with the time of every switch, the position of the gene and the new state (1 = on).
    log_pi_on : bool
        False: record no switches.

    Returns
    -------
    samples : array of int, cells x times x species
    event_times_all, event_genes_all, event_states_all
    """
    n_species, n_cells = pop0_mat.shape
    n_time = time_points.shape[0]
    n_rxns = update_matrix.shape[0]
    n_genes = promoter_indices.shape[0]

    samples = np.empty((n_cells, n_time, n_species), dtype=np.int64)

    for cell in range(n_cells):

        if cell_seeds is not None:
            np.random.seed(cell_seeds[cell])
        pop = pop0_mat[:, cell].copy()
        t = time_points[0]
        i_time = 0
        stuck_counter = 0
        max_attempts = 10000
        prop = np.zeros(n_rxns, dtype=np.float64)
        next_tp = time_points[0]

        # references if we will log
        if log_pi_on:
            event_times  = event_times_all[cell]
            event_genes  = event_genes_all[cell]
            event_states = event_states_all[cell]

        while i_time < n_time:

            update_propensities(prop, pop, t)
            total = prop.sum()

            if total <= 0:
                stuck_counter += 1
                if stuck_counter > max_attempts:
                    verbose_flags[cell] = 1
                    samples[cell, i_time:, :] = pop
                    break
                samples[cell, i_time, :] = pop
                continue

            stuck_counter = 0

            old_pop = pop.copy()
            reaction_time = np.random.exponential(1.0 / total)
            t += reaction_time

            # Sampling at timepoints
            while i_time < n_time and t >= next_tp:
                samples[cell, i_time, :] = pop
                i_time += 1
                if i_time < n_time:
                    next_tp = time_points[i_time]

            # Reaction selection
            cum_props = np.cumsum(prop)
            r = np.searchsorted(cum_props, np.random.rand() * total)
            pop += update_matrix[r]

            # === Log promoter ON/OFF if flag is set ===
            if log_pi_on:
                for g in range(n_genes):
                    A = promoter_indices[g]
                    if old_pop[A] != pop[A]:
                        event_times.append(t)
                        event_genes.append(g)
                        event_states.append(pop[A])   # 0 or 1
                        break

    # ============================
    # RETURN LOGIC
    # ============================
    return samples, event_times_all, event_genes_all, event_states_all



# %% Steady state

def _relaxation_steady_state_fit(y, time_points, steady_tol=0.01, flat_tol=0.01, min_r2=0.80):
    """Check whether the mean level of one gene has stopped changing.

    The gene is at steady state if one of these is true:
        1. the level is flat: highest minus lowest value is at most ``flat_tol`` of the mean
        2. the level approaches a final value and is already close to it. The curve P_inf + (P0 - P_inf) exp(-(t / tau)^beta) is fitted; the fit
           must be good (R2 >= min_r2) and be within ``steady_tol`` of P_inf before the last time point

    Parameters
    ----------
    y : array
        Mean level at each time point.
    time_points : array
        In hours.
    steady_tol, flat_tol : float
        Tolerances, as fractions.
    min_r2 : float

    Returns
    -------
    dict
        "Steady State?" (bool), "Method" ("flat window", "fit" or "fit failed"), the fitted values "P_inf", "Tau", "Beta" and "R2", "t_steady"
        (time at which steady state is reached), "Relative Range" and "Final Distance" (from P_inf, as a fraction). Values without a fit are NaN.
    """
    y = np.asarray(y, dtype=float)
    time_points = np.asarray(time_points, dtype=float)

    mean_level = float(np.mean(y))
    min_level = float(np.min(y))
    max_level = float(np.max(y))
    relative_range = (max_level - min_level) / max(abs(mean_level), 1e-12)

    # --- Case 1: observed trajectory is already flat ---
    if relative_range <= flat_tol:
        return {
            "Method": "flat window", "P_inf": np.nan, "Tau": np.nan, "Beta": np.nan,
            "R2": np.nan, "t_steady": time_points[0], "Relative Range": relative_range,
            "Final Distance": np.nan, "Steady State?": True,
        }

    # --- Case 2: fit and extrapolate ---
    t = time_points - time_points[0]
    P0 = float(y[0])

    def relaxation_model(t_fit, P_inf, tau, beta):
        """Level at time ``t_fit``: from ``P0`` at the start to ``P_inf``, with time constant ``tau`` and shape ``beta`` (1 = exponential)."""
        return P_inf + (P0 - P_inf) * np.exp(-np.power(np.maximum(t_fit, 0.0) / tau, beta))

    tail_n = max(3, len(y) // 5)
    tail_mean = float(np.mean(y[-tail_n:]))
    median_dt = float(np.median(np.diff(t)))
    tau_guess = max(float(t[-1]) / 4.0, median_dt)
    observed_scale = max(abs(min_level), abs(max_level), abs(mean_level), 1.0)

    try:
        popt, _ = curve_fit(
            relaxation_model, t, y,
            p0=[max(tail_mean, 0.0), tau_guess, 1.0],
            bounds=([0.0, 1e-8, 0.2], [10.0 * observed_scale, 100.0 * max(float(t[-1]), median_dt), 5.0]),
            maxfev=50000,
        )
        P_inf, tau, beta = map(float, popt)
        fitted = relaxation_model(t, P_inf, tau, beta)

        ss_res = float(np.sum((y - fitted) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

        initial_distance = abs(P0 - P_inf)
        allowed_distance = steady_tol * max(abs(P_inf), 1e-12)
        if initial_distance <= allowed_distance:
            t_steady_relative = 0.0
        else:
            ratio = initial_distance / allowed_distance
            t_steady_relative = tau * np.power(np.log(ratio), 1.0 / beta)
        t_steady = time_points[0] + t_steady_relative

        final_distance = abs(fitted[-1] - P_inf) / max(abs(P_inf), 1e-12)
        gene_steady = bool(
            np.isfinite(t_steady) and np.isfinite(r2)
            and r2 >= min_r2 and t_steady <= time_points[-1]
        )
        return {
            "Method": "fit", "P_inf": P_inf, "Tau": tau, "Beta": beta, "R2": r2,
            "t_steady": t_steady, "Relative Range": relative_range,
            "Final Distance": final_distance, "Steady State?": gene_steady,
        }
    except (RuntimeError, ValueError, FloatingPointError):
        return {
            "Method": "fit failed", "P_inf": np.nan, "Tau": np.nan, "Beta": np.nan,
            "R2": np.nan, "t_steady": np.nan, "Relative Range": relative_range,
            "Final Distance": np.nan, "Steady State?": False,
        }


def is_steady_state(samples, time_points, param_dict=None, interaction_matrix=None,
                    gene_list=None, verbose=True, combinatorial_interaction_type="additive",
                    flat_tol=0.01, steady_tol=0.01, min_r2=0.80):
    """Check whether the mother cells have reached steady state. Every gene has to pass one of two tests.

        1. Expected level: in at least 80 % of the last 100 time points, the mean protein level is within 1 % of the level expected from the rate
           constants and the regulators in each cell.
        2. No more change: the mean protein level over the whole simulation is flat or has reached its final value
           (`_relaxation_steady_state_fit`). This finds genes that are stable at a level that the approximate formula of test 1 misses.

    Parameters
    ----------
    samples : array, cells x times x species
    time_points : array
        In hours.
    param_dict : dict {"{name}": value}
    interaction_matrix : array, genes x genes
        The connectivity matrix.
    gene_list : list of str
    verbose : bool
        Print the result of every gene.
    combinatorial_interaction_type : {"additive", "OR", "AND"}
    flat_tol, steady_tol, min_r2 : float
        Settings of test 2.

    Returns
    -------
    bool
        True if all genes are at steady state.
    """
    _, n_time, n_species = samples.shape

    protein_species_idx = np.arange(3, n_species, 4)
    n_genes = len(gene_list)

    # Full-trajectory population-mean protein level per gene, for the
    # relaxation-curve check below (needs to see the actual relaxation from
    # P0, not just the tail window used by the param-based check).
    full_mean_protein_traj = samples[:, :, protein_species_idx].mean(axis=0)  # (n_time, n_genes)

    # --- Step 1: compare expected vs simulated proteins ---
    last_n = min(100, n_time)
    rel_error_tp = []
    k_on_eff_per_gene = [
        _compile_k_on_eff(_k_on_eff_expression(interaction_matrix, gene_list, i, combinatorial_interaction_type), param_dict)
        for i in range(n_genes)
    ]

    for t_idx in range(n_time - last_n, n_time):

        proteins_at_t    = samples[:, t_idx, protein_species_idx]  # (n_cells, n_genes)
        mean_at_t_prot   = proteins_at_t.mean(axis=0)              # (n_genes,)
        protein_expected = np.zeros(n_genes)
        proteins_by_gene = {f"{g}_protein": proteins_at_t[:, k] for k, g in enumerate(gene_list)}

        for i, gene in enumerate(gene_list):
            k_off       = param_dict[f'{{k_off_{gene}}}']
            k_prod_mRNA = param_dict[f'{{k_prod_mRNA_{gene}}}']
            k_deg_mRNA  = param_dict[f'{{k_deg_mRNA_{gene}}}']
            k_prod_prot = param_dict[f'{{k_prod_protein_{gene}}}']
            k_deg_prot  = param_dict[f'{{k_deg_protein_{gene}}}']

            p_on_eff = _evaluate_k_on_eff(k_on_eff_per_gene[i], proteins_by_gene)  # scalar or (n_cells,)

            # clamp and compute expected protein
            p_on_eff_clamped = np.maximum(p_on_eff, 0.0)
            denom_burst      = p_on_eff_clamped + k_off
            denom_burst      = np.where(denom_burst <= 0, 1e-12, denom_burst)
            burst_prob       = float(np.mean(p_on_eff_clamped / denom_burst))
            m                = k_prod_mRNA * burst_prob / max(k_deg_mRNA, 1e-12)
            protein_expected[i] = max(m * k_prod_prot / max(k_deg_prot, 1e-12), 0.1)

        rel_err = np.abs(mean_at_t_prot - protein_expected) / (protein_expected + 1e-12)
        rel_error_tp.append(rel_err)

    rel_error_tp = np.vstack(rel_error_tp)  # (last_n, n_genes)

    # --- Step 2: per-gene success fraction (param-based match) ---
    frac_within_tol   = np.mean(rel_error_tp < 0.01, axis=0)
    match_per_gene    = frac_within_tol >= 0.8

    # --- Step 3: per-gene relaxation-curve check on the full trajectory (_relaxation_steady_state_fit) ---
    relaxation_results = [
        _relaxation_steady_state_fit(
            full_mean_protein_traj[:, i], time_points,
            steady_tol=steady_tol, flat_tol=flat_tol, min_r2=min_r2,
        )
        for i in range(n_genes)
    ]
    relaxation_per_gene = np.array([r["Steady State?"] for r in relaxation_results])

    # A gene counts as steady if it matches theory OR the relaxation check passes.
    steady_match_per_gene = match_per_gene | relaxation_per_gene
    steady_match          = bool(np.all(steady_match_per_gene))

    # --- Verbose output ---
    if verbose:
        print("\n Steady-state check:")
        print(f"  Steady by param-based match OR relaxation fit: {steady_match}")
        print("  Per-gene fraction of time points within 1% of expected protein,"
              " plus relaxation-curve fit over the full trajectory:")
        for gene, frac, matched, rel_res in zip(
            gene_list, frac_within_tol, match_per_gene, relaxation_results
        ):
            if matched:
                status = "pass (theory match)"
            elif rel_res["Steady State?"]:
                status = f"pass ({rel_res['Method']})"
            else:
                status = f"fail ({rel_res['Method']})"
            r2_str = f"{rel_res['R2']:.3f}" if np.isfinite(rel_res["R2"]) else "n/a"
            print(
                f"     {gene:>15}: {frac*100:6.2f}%  "
                f"rel_range={rel_res['Relative Range']:.4e}  R2={r2_str}  "
                f"t_steady={rel_res['t_steady']:.1f}  {status}"
            )

    return steady_match

# %% Wrapping functions 
def run_simulation(update_propensities, update_matrix, pop0, time_points, n_cells=1000, pop0_mat = None, cell_seeds = None):
    """Simulate cells that all start in the same state, or each in its own.

    Prints a warning for every cell in which no reaction is possible any more.

    Parameters
    ----------
    update_propensities, update_matrix, pop0
        From `setup_gillespie_params_from_reactions`.
    time_points : array
        Times to record, in hours and in increasing order.
    n_cells : int
    pop0_mat : array, species x cells, optional
        Start state of every cell, used instead of ``pop0``.
    cell_seeds : array of unsigned 32-bit integers, optional
        One random seed per cell. Default: a different result in every run.

    Returns
    -------
    array of int, cells x times x species
    """
    n_species = pop0.shape[0]
    # Allow a caller-supplied per-cell initial population (n_species, n_cells) to
    # seed sub-populations across different basins; fall back to the tiled single IC.
    if pop0_mat is None:
        pop0_mat = np.tile(pop0[:, None], (1, n_cells))
    else:
        pop0_mat = np.asarray(pop0_mat)
        if pop0_mat.shape != (n_species, n_cells):
            raise ValueError(
                f"pop0_mat must have shape ({n_species}, {n_cells}), got {pop0_mat.shape}"
            )
    pop0_mat = np.ascontiguousarray(pop0_mat, dtype=np.int64)
    verbose_flags = np.zeros(n_cells, dtype=np.int64)

    samples = gillespie_simulation_all_cells(update_propensities, update_matrix,
                                   pop0_mat, time_points, verbose_flags, cell_seeds)
                                   
    for cell in range(n_cells):
        if verbose_flags[cell] == 1:
            print(f"WARNING: Cell {cell} got stuck (zero propensities).")
    return samples

def get_promoter_indices(species_index, gene_list):
    """Positions of the switched-on promoter (<gene>_A) of every gene in ``species_index``, as an array."""
    promoter_indices = []
    for g in gene_list:
        key = f"{g}_A"   # the active/ON promoter state
        promoter_indices.append(species_index[key])
    return np.array(promoter_indices, dtype=np.int64)

def save_promoter_events(event_times, event_genes, event_states):
    """Turn the recorded promoter switches into a table. Nothing is written to disk.

    Parameters
    ----------
    event_times, event_genes, event_states : lists with one list per cell
        From `gillespie_simulation_all_cells_with_event_log`.

    Returns
    -------
    pandas.DataFrame
        One row per switch: cell, gene (position, from 0), time (hours) and new_state (1 = on, 0 = off).
    """
    
    rows = []
    n_cells = len(event_times)

    for cell in range(n_cells):
        times  = event_times[cell]
        genes  = event_genes[cell]
        states = event_states[cell]

        for k in range(len(times)):
            rows.append({
                "cell": cell,
                "gene": genes[k],
                "time": times[k],
                "new_state": states[k],   # 0 or 1
            })

    df = pd.DataFrame(rows)
    return df

def allocate_event_logs(n_cells):
    """Three numba lists for `gillespie_simulation_all_cells_with_event_log` (times, genes, states), each with one empty list per cell."""
    event_times_all  = List()
    event_genes_all  = List()
    event_states_all = List()

    for _ in range(n_cells):
        event_times_all.append(List.empty_list(numba.float64))
        event_genes_all.append(List.empty_list(numba.int64))
        event_states_all.append(List.empty_list(numba.int64))

    return event_times_all, event_genes_all, event_states_all

def divide_mother_cell_content(
    mother_states,
    species_index,
    seed=None,
    partition_suffixes=("_mRNA", "_protein"),
    p_major=0.5,          # 0.6 means 60/40, 0.7 means 70/30
    randomize_polarity=True,
):
    """Divide mother cells into two sisters by sharing out their mRNA and protein at random.

    Every mother first doubles its molecules, and each molecule then goes to one of the sisters by chance (binomial). With equal shares, both
    sisters have the count of the mother on average. The promoter states are copied.

    Parameters
    ----------
    mother_states : array, species x cells
    species_index : dict {species: position}
    seed : int, optional
    partition_suffixes : tuple of str
        End of the names of the species that are shared out.
    p_major : float
        Share of one of the sisters. 0.5 = equal division; 0.6 = one sister gets 60 % on average.
    randomize_polarity : bool
        True: chance decides for every mother which sister gets ``p_major``. False: always the first.

    Returns
    -------
    twin_1, twin_2 : arrays, species x cells
    """
    rng = np.random.default_rng(seed)

    mother_states = mother_states.astype(np.int64)
    n_species, n_cells = mother_states.shape

    twin_1 = np.empty_like(mother_states)
    twin_2 = np.empty_like(mother_states)

    # partition only mRNA + protein explicitly
    partition_indices = np.array(
        [idx for name, idx in species_index.items()
         if name.endswith(partition_suffixes)],
        dtype=np.int64
    )
    copy_indices = np.setdiff1d(np.arange(n_species), partition_indices)

    # copy everything else (promoters, etc.)
    twin_1[copy_indices] = mother_states[copy_indices]
    twin_2[copy_indices] = mother_states[copy_indices]

    # twice the mother's molecules are split, so each daughter has the mother's count on average
    doubled = 2 * mother_states[partition_indices]  # shape: (n_part, n_cells)

    # per-cell probability for twin_1
    if randomize_polarity:
        # mask[j] = True => twin_1 is the major daughter for cell j
        mask = rng.random(n_cells) < 0.5
        p_cell = np.where(mask, p_major, 1.0 - p_major)  # shape: (n_cells,)
    else:
        p_cell = np.full(n_cells, p_major)

    # broadcast p_cell across partitioned species rows
    draw = rng.binomial(doubled, p_cell[None, :])

    twin_1[partition_indices] = draw
    twin_2[partition_indices] = doubled - draw

    return twin_1, twin_2

def validate_no_stuck_cells(verbose_flags, label=""):
    """Raise RuntimeError if no reaction was possible any more in some cells (``verbose_flags`` = 1). ``label`` names the run in the message."""
    n_stuck = int(verbose_flags.sum())
    if n_stuck > 0:
        stuck_ids = np.where(verbose_flags == 1)[0].tolist()
        raise RuntimeError(f"{label}: {n_stuck} cell(s) got stuck during simulation: {stuck_ids}")
    return True
def validate_connectivity_matrix(connectivity_matrix):
    """Raise ValueError if the matrix is not square or has missing or infinite values. Autoregulation (diagonal entries) is allowed."""
    if connectivity_matrix.ndim != 2 or connectivity_matrix.shape[0] != connectivity_matrix.shape[1]:
        raise ValueError(f"connectivity_matrix must be square, got shape {connectivity_matrix.shape}")
    if not np.isfinite(connectivity_matrix).all():
        raise ValueError("connectivity_matrix contains NaN or infinite values")
    return True

def validate_simulation_inputs(connectivity_matrix, full_param_dict, pop0,
                               update_prop, update_matrix, reactions_df, species_index):
    """Run all checks of the input before a simulation. Raises ValueError at the first problem, otherwise returns True."""
    validate_connectivity_matrix(connectivity_matrix)
    validate_param_dict(full_param_dict)
    validate_pop0(pop0, species_index)
    validate_reactions_against_species(reactions_df, species_index)
    validate_propensities_nonnegative(update_prop, pop0, n_rxns=update_matrix.shape[0])
    return True

def validate_param_dict(param_dict, required_positive_prefixes=("k_on_", "k_off_",
                        "k_prod_mRNA_", "k_deg_mRNA_", "k_prod_protein_", "k_deg_protein_")):
    """Raise ValueError if a parameter is NaN or if a rate constant is 0 or negative.

    ``required_positive_prefixes``: start of the names of the rate constants.
    """
    for key, val in param_dict.items():
        if isinstance(val, (int, float)) and np.isnan(val):
            raise ValueError(f"param_dict[{key}] is NaN")
    for key, val in param_dict.items():
        stripped = key.strip("{}")
        if stripped.startswith(required_positive_prefixes) and val <= 0:
            raise ValueError(f"param_dict[{key}] = {val}, expected strictly positive")
    return True

def validate_propensities_nonnegative(update_propensities, pop0, n_rxns, n_perturbations=20, seed=0):
    """Raise ValueError if a reaction rate is negative.

    The rates are computed for the start state and for ``n_perturbations`` random states with more molecules, because a wrong sign in the
    regulation only shows when the regulators are present.

    Parameters
    ----------
    update_propensities : function
    pop0 : array of int
    n_rxns : int
        Number of reactions.
    n_perturbations, seed : int
    """
    rng = np.random.default_rng(seed)
    prop = np.zeros(n_rxns, dtype=np.float64)

    update_propensities(prop, pop0, 0.0)
    if (prop < 0).any():
        bad = np.where(prop < 0)[0]
        raise ValueError(f"Negative propensity at pop0 for reaction index(es) {bad.tolist()}: {prop[bad]}")

    for _ in range(n_perturbations):
        pop_test = pop0.copy()
        # perturb a random subset of species up, to exercise regulator-dependent terms
        idx = rng.choice(len(pop0), size=max(1, len(pop0) // 4), replace=False)
        pop_test[idx] += rng.integers(1, 50, size=len(idx))
        update_propensities(prop, pop_test, 0.0)
        if (prop < 0).any():
            bad = np.where(prop < 0)[0]
            raise ValueError(f"Negative propensity for reaction index(es) {bad.tolist()}: {prop[bad]} "
                            f"at perturbed population {pop_test}")
    return True
def validate_pop0(pop0, species_index):
    """Raise ValueError if the start state has negative counts or is not made of whole numbers."""
    if (pop0 < 0).any():
        bad = [name for name, idx in species_index.items() if pop0[idx] < 0]
        raise ValueError(f"pop0 has negative counts for species: {bad}")
    if not np.issubdtype(pop0.dtype, np.integer):
        raise ValueError(f"pop0 must be integer-typed, got dtype {pop0.dtype}")
    return True
    
def check_one_row_per_gene(rows, n_genes, matrix_path):
    """Raise ValueError if there are fewer parameter rows than genes in the network. ``matrix_path`` names the network in the message."""
    if len(rows) < n_genes:
        raise ValueError(f"too few parameter rows: the network {os.path.basename(str(matrix_path))} has {n_genes} genes, but only {len(rows)} row(s) "
                         f"were given: {list(rows)}. Give one row of the parameter file per gene; a row can be used more than once, "
                         f"for example {[0] * n_genes}")

# --- Worker for a single parameter set ---
def process_param_set(rows, label, base_config):
    """Simulate twins for one parameter set and save them as a table.

    The number of threads is set beforehand with ``numba.set_num_threads``.

    Parameters
    ----------
    rows : list of int
        Row of the parameter sheet for each gene, e.g. [0, 0] for two genes with the parameters of row 0.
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
            combinatorial_interaction_type ("additive")      or "OR", "AND": how two regulators of the same sign act together
            k_add_list, k_add_matrix, use_csv_k_add (True)   regulation strengths, see `resolve_all_k_add`
            n_matrix                                         Hill exponents; 0 = from the sheet, or 2
            use_given_K (False), K_to_use, scale_K           values of K, see `add_interaction_terms`
            divide_binomial (False), p_major (0.5)           share out the molecules at random (`divide_mother_cell_content`) instead of
                                                             giving both sisters an exact copy of the mother
            pop0_mat                                         start state of every mother cell (species x cells), or a function
                                                             (species_index, gene_list, n_cells) that returns it
            save_before_division (True)                      also save the mother cells (large file); "if_not_steady" = only if the steady-state
                                                             check fails
            log_pi_on (False)                                also save every promoter switch after the division (slower)

    Returns
    -------
    str
        Path of the twin table, <output_folder>/df_<label>_<time>_ncells_<n_cells>_<type>_<id>.csv. One row per cell and time point: cell_id,
        time_step (hours after the division), the molecule counts, replicate (1 or 2 = which sister) and clone_id (the twin pair).

        The settings and all parameters are added to ``log_file`` as one line. If the mother cells are not at steady state, a warning is printed
        and written to error_log.jsonl in the same folder; the simulation continues.

    Raises
    ------
    ValueError
        If there are fewer rows than genes, or a setting or parameter is not valid.
    RuntimeError
        If no reaction is possible any more in one of the twins.
    """
    # base_config contains common parameters: paths, k_add_list, n_matrix, time_points
    # Unpack base_config
    path_to_connectivity_matrix = base_config['path_to_connectivity_matrix']
    param_csv      = base_config['param_csv']
    k_add_list    = base_config.get("k_add_list", None)     #defaults to None
    k_add_matrix  = base_config.get("k_add_matrix", None)    #defaults to None
    use_csv_k_add = base_config.get("use_csv_k_add", True)   #defaults to True
    n_matrix      = base_config.get("n_matrix", None)
    time_points    = np.arange(0, base_config['simulation_time_before_division'], 1)
    sample_twins_time_points = np.arange(0, base_config['twin_simulation_time_after_division'] + base_config['twin_measurement_resolution'], base_config['twin_measurement_resolution']) 
    n_cells = base_config['n_cells']
    scale_K = base_config.get("scale_K", None)
    log_pi_on = base_config.get("log_pi_on", False)
    use_given_K = base_config.get("use_given_K", False)
    divide_binomial = base_config.get("divide_binomial", False)
    p_major = base_config.get("p_major", 0.5)
    K_to_use = base_config.get("K_to_use", None)

    if use_given_K and K_to_use is not None:
        print("Using given hill Constants.")
    combinatorial_interaction_type = base_config.get("combinatorial_interaction_type", "additive")
    if combinatorial_interaction_type not in ['additive', 'AND', 'OR']:
        raise ValueError("The three options for combinatorial interaction type are: 'additive', 'AND', 'OR' ")
    print(f"Log pi on is set to {log_pi_on}")
    print(f"Combinatorial interaction type: {combinatorial_interaction_type}")
    # Build reactions and parameters for this row set
    n_genes, connectivity_matrix = read_input_matrix(path_to_connectivity_matrix)
    check_one_row_per_gene(rows, n_genes, path_to_connectivity_matrix)
    reactions_df, gene_list = generate_reaction_network_from_matrix(connectivity_matrix, combinatorial_interaction_type=combinatorial_interaction_type)
    
    init_states = generate_initial_state_from_genes(gene_list)
    param_dict = assign_parameters_to_genes(param_csv, gene_list, rows)

    # A copy, because missing values are filled in below and the settings are used again for the next parameter set.
    n_matrix = np.zeros((n_genes, n_genes)) if n_matrix is None else np.array(n_matrix, dtype=float)

    # fill n_matrix per edge from param_dict, if values were pre-supplied (e.g. via CSV)
    for j in range(n_genes):
        regulators = np.where(connectivity_matrix[:, j] != 0)[0]
        for i in regulators:
            edge = f"{gene_list[i]}_to_{gene_list[j]}"
            # Respect a Hill exponent handed in via the n_matrix arg (non-zero entry);
            # otherwise take the CSV value, otherwise the default of 2.0.
            if n_matrix[i, j] == 0:
                n_matrix[i, j] = param_dict.get(f"{{n_{edge}}}", 2.0)

    param_dict = resolve_all_k_add(
        param_dict=param_dict, connectivity_matrix=connectivity_matrix, gene_list=gene_list,
        k_add_list=k_add_list, k_add_matrix=k_add_matrix, use_csv_k_add=use_csv_k_add,
        combinatorial_interaction_type=combinatorial_interaction_type
    )

    steady_state, full_param_dict = add_interaction_terms(
        param_dict=param_dict, connectivity_matrix=connectivity_matrix, gene_list=gene_list,
        n_matrix=n_matrix, scale_K=scale_K,
        use_given_K=use_given_K, K_to_use=K_to_use,
        combinatorial_interaction_type=combinatorial_interaction_type
    )

    pop0, update_matrix, update_prop, species_index = setup_gillespie_params_from_reactions(
        init_states, reactions_df, full_param_dict)
    promoter_indices = get_promoter_indices(species_index, gene_list)
    validate_simulation_inputs(connectivity_matrix, full_param_dict, pop0,
                               update_prop, update_matrix, reactions_df, species_index)
                               
    # Random seeds: one per mother cell, one for the division, one per twin; None = a different result in every run
    seed = base_config.get("seed", None)
    mother_seeds, division_seed, twin_seeds = None, 101010, None
    if seed is not None:
        all_seeds = np.random.SeedSequence([seed, *(int(row) for row in rows)]).generate_state(3 * n_cells + 1)
        mother_seeds, division_seed, twin_seeds = all_seeds[:n_cells], int(all_seeds[n_cells]), all_seeds[n_cells + 1:]

    print("Starting base simulation")
    # 1) Run base simulation
    # Optional per-cell seeded initial population, e.g. sub-populations placed in
    # different basins to get balanced multi-state occupancy. When a callable is
    # given it is called as f(species_index, gene_list, n_cells) -> (n_species, n_cells).
    pop0_mat_override = base_config.get("pop0_mat", None)
    if callable(pop0_mat_override):
        pop0_mat_override = pop0_mat_override(species_index, gene_list, n_cells)
    base_samples = run_simulation(update_prop, update_matrix, pop0, time_points, n_cells,
                                  pop0_mat=pop0_mat_override, cell_seeds=mother_seeds)
    flag = 0
    if not is_steady_state(samples = base_samples, time_points =  time_points, param_dict = full_param_dict, interaction_matrix = connectivity_matrix, gene_list = gene_list,
                           combinatorial_interaction_type = combinatorial_interaction_type):
        print(f"WARNING: Base simulation (basal) for {label} may not be steady. Please manually verify and increase pre-division time if it has not reached steady state.")
        # Log the issue in a separate file
        error_record = {
            "id": uuid.uuid4().hex[:8],
            "rows": rows,
            "timestamp": datetime.now().strftime("%d%m%Y_%H%M%S"),
            "issue": "Base simulation not steady",
            "label": label
        }
        flag = 1
        log_folder = os.path.join(os.path.dirname(base_config['log_file']))
        os.makedirs(log_folder, exist_ok=True)
        log_file_path = os.path.join(log_folder, "error_log.jsonl")
        with open(log_file_path, "a") as log_file:
            log_file.write(json.dumps(error_record) + "\n")
        
    df_base = convert_samples_to_df(base_samples, species_index, time_points=time_points)
    
    # 2) Replicate into two to create daughter cells
    final_states = base_samples[:, -1, :]
    del base_samples
    gc.collect()
    timestamp = datetime.now().strftime("%d%m%Y_%H%M%S")
    id = uuid.uuid4().hex[:8]
    prefix = f"{label}_{timestamp}_ncells_{n_cells}_{base_config['type']}_{id}"
    save_before_division = base_config.get("save_before_division", True)
    if (flag == 1) if save_before_division == "if_not_steady" else save_before_division:
        df_base.to_csv(f"{base_config['output_folder']}/simulation_before_division_df_{prefix}.csv", index=False)
    rep_time = sample_twins_time_points
    if divide_binomial:
        twin_1, twin_2 = divide_mother_cell_content(final_states.T, species_index=species_index,seed=division_seed, p_major=p_major)
        pop0_rep = np.concatenate([twin_1, twin_2], axis=1)
    else:
        pop0_rep = np.concatenate([final_states.T, final_states.T], axis=1)
    verbose_flags = np.zeros(2*n_cells, dtype=np.int64)

    if log_pi_on:
        # ---- allocate logging lists outside numba ----
        event_times_all, event_genes_all, event_states_all = allocate_event_logs(2 * n_cells)

        # ---- run simulation with logging ----
        rep_samples, event_times_all, event_genes_all, event_states_all = gillespie_simulation_all_cells_with_event_log(
            update_prop, update_matrix, pop0_rep, rep_time,
            verbose_flags, promoter_indices,
            event_times_all, event_genes_all, event_states_all,
            log_pi_on=True, cell_seeds=twin_seeds
        )

        # ---- flatten events and save csv ----
        event_log = save_promoter_events(event_times_all, event_genes_all, event_states_all)

        event_log_file_name = (
            f"event_log_{label}_{timestamp}_ncells_{n_cells}_{base_config['type']}_{id}"
        )
        event_log.to_csv(f"{base_config['output_folder']}/{event_log_file_name}.csv", index=False)

    else:
        # ---- still allocate empty lists to satisfy Numba return type ----

        rep_samples = gillespie_simulation_all_cells(
            update_prop, update_matrix, pop0_rep, rep_time, verbose_flags, twin_seeds
        )
    validate_no_stuck_cells(verbose_flags, label=label)
    # 3) Extract from simulation and label
    df_rep = convert_samples_to_df(rep_samples, species_index, time_points=rep_time)
    replicate_ids = np.repeat([1, 2], n_cells)
    clone_ids = np.tile(np.arange(n_cells), 2)

    df_rep['replicate'] = replicate_ids[df_rep['cell_id']]
    df_rep['clone_id'] = clone_ids[df_rep['cell_id']]
    df_rep['cell_id'] = df_rep.index // len(rep_time) 
    
    # 4) Save
    df_rep.to_csv(f"{base_config['output_folder']}/df_{prefix}.csv", index=False)

    record = {
        "id": id,
        "rows": rows,
        "n_cells": n_cells,
        "type": base_config['type'],
        "timestamp": timestamp,
        "seed": seed,
        "settings": compared_settings(base_config),
        "param_dict": full_param_dict,
        "steady_state": steady_state.tolist() if hasattr(steady_state, 'tolist') else list(steady_state)

    }
    os.makedirs(os.path.dirname(base_config['log_file']), exist_ok=True)
    with open(base_config['log_file'],"a") as f:
        f.write(json.dumps(record) + "\n")
    return f"{base_config['output_folder']}/df_{prefix}.csv"

#%%
# --- Choosing the parameter sets to simulate (command line) ---
# Settings that must be the same for a finished simulation to count as the one asked for, with their defaults
COMPARED_SETTINGS = {"simulation_time_before_division": None, "twin_simulation_time_after_division": None, "twin_measurement_resolution": None,
                     "param_csv": None, "path_to_connectivity_matrix": None, "combinatorial_interaction_type": "additive", "divide_binomial": False,
                     "p_major": 0.5, "log_pi_on": False, "use_csv_k_add": True, "use_given_K": False, "k_add_list": None, "k_add_matrix": None,
                     "n_matrix": None, "K_to_use": None, "scale_K": None, "scale_k": None}


def compared_settings(config):
    """The settings that `find_finished_simulations` compares, ready for the log file. Of the two input files, only the name is kept."""
    settings = {}
    for name, default in COMPARED_SETTINGS.items():
        value = config.get(name)
        value = default if value is None else value
        if name in ("param_csv", "path_to_connectivity_matrix") and value is not None:
            value = os.path.basename(str(value))
        settings[name] = np.asarray(value).tolist() if isinstance(value, (list, tuple, np.ndarray, np.generic)) else value
    return settings


def find_finished_simulations(config):
    """Find simulations in the output folder that were made with the same settings.

    The network name (type) and the number of cells are taken from the file name; the seed and the settings in `COMPARED_SETTINGS` from the
    line of the run in the log file. If that line is missing, the seed counts as not set. A setting that the line does not have is not compared.

    Parameters
    ----------
    config : dict
        Settings of the new run, as for `process_param_set`.

    Returns
    -------
    dict {label: path}
        The label names the parameter rows, e.g. "row_0_1".
    """
    records = {}
    if os.path.exists(config["log_file"]):
        with open(config["log_file"]) as log:
            for line in log:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:         # a line that another process is still writing
                    continue
                records[record.get("id")] = {"seed": record.get("seed"), "settings": record.get("settings", {})}
    wanted = compared_settings(config)
    name = re.compile(rf"df_(row(?:_\d+)+)_\d{{8}}_\d{{6}}_ncells_{config['n_cells']}_{re.escape(config['type'])}_([0-9a-f]{{8}})\.csv")
    finished = {}
    for file in sorted(os.listdir(config["output_folder"])):
        match = name.fullmatch(file)
        if match is None:
            continue
        record = records.get(match.group(2), {"seed": None, "settings": {}})
        same_settings = all(wanted[key] == value for key, value in record["settings"].items() if key in wanted)
        if record["seed"] == config.get("seed") and same_settings:
            finished[match.group(1)] = os.path.join(config["output_folder"], file)
    return finished


def select_parameter_sets(parameters, n_genes, config):
    """Choose the parameter sets that still have to be simulated.

    Left out, with a message: sets that are already simulated with the same settings, and sets with too few rows or not in the sheet.

    Parameters
    ----------
    parameters : pandas.DataFrame
        The parameter sheet with one row per gene: pair_id = number of the set, gene_id = position of the gene in the set.
    n_genes : int
        Number of genes in the network. Further rows of a set are ignored.
    config : dict
        Settings as for `process_param_set`, and row_to_start and row_to_end: the first and last pair_id, both included.

    Returns
    -------
    list of (rows, label)
        Input of `process_param_set`.

    Raises
    ------
    SystemExit
        If no set can be simulated because of too few or missing rows.
    """
    finished = find_finished_simulations(config)
    selected, too_few, missing, done = [], [], [], []
    for pair in range(config["row_to_start"], config["row_to_end"] + 1):
        rows = parameters[parameters["pair_id"] == pair].sort_values("gene_id").index.tolist()[:n_genes]
        label = f"row_{'_'.join(map(str, rows))}"
        if not rows:
            missing.append(pair)
        elif len(rows) < n_genes:
            too_few.append(pair)
        elif label in finished:
            done.append(pair)
            print(f"parameter set {pair}: already simulated with these settings, skipped: {finished[label]}")
        else:
            selected.append((rows, label))
    # Say what is wrong with the sets that cannot be simulated.
    sheet, network = (os.path.basename(str(config[name])) for name in ("param_csv", "path_to_connectivity_matrix"))
    listed = lambda pairs: ", ".join(map(str, pairs[:20])) + (", ..." if len(pairs) > 20 else "")
    problems = []
    if too_few:
        problems.append(f"too few genes in parameter set(s) {listed(too_few)}: the network {network} has {n_genes} genes, so a set needs {n_genes} rows "
                        f"in {sheet} (gene_id 1 to {n_genes}), one per gene")
    if missing:
        problems.append(f"parameter set(s) {listed(missing)} not found: {sheet} has no row with this pair_id")
    if problems and not selected and not done:
        raise SystemExit("ERROR: nothing to simulate.\n  " + "\n  ".join(problems))
    for problem in problems:
        print(f"WARNING, skipped: {problem}")
    print(f"{len(selected)} parameter set(s) to simulate, {len(done)} already simulated, {len(too_few) + len(missing)} skipped")
    return selected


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
    parser.add_argument("--scale_K", type=str, default=None, required=False, help="The matrix of values to scale Hill constant K for each interaction. "
                        "Provide as string representation of nested list, e.g., '[[0,1],[0,0]]'. "
                        "Default is matrix of 1s for all interactions.")    
    parser.add_argument("--log_pi_on", action="store_true", default=False, help="If set, the activity of promoter (A/I) and their timing will be recorded and saved for every genes.")   
    parser.add_argument("--k_add_list", type=str, default=None,
                    help="Comma-separated k_add per gene, e.g. '6.0,0.8'")
    parser.add_argument("--n_matrix", type=str, default=None,
                        help="Nested list string for n_matrix, e.g. '[[2,2],[2,2]]'")
    parser.add_argument("--use_given_K", action="store_true", default=False,
                        help="Use provided K_to_use matrix instead of steady-state calc.")
    parser.add_argument("--K_to_use", type=str, default=None,
                        help="Nested list string for K matrix, e.g. '[[0,100],[50,0]]'")
    parser.add_argument("--divide_binomial", action="store_true", default=False,
                        help="Use binomial partitioning at cell division.")
    parser.add_argument("--p_major", type=float, default=0.5,
                        help="Major daughter fraction for binomial division (default: 0.5).")
    parser.add_argument("--combinatorial_interaction_type", type=str, default="additive",
                        choices=["additive", "AND", "OR"],
                        help="Combinatorial logic for two-regulator genes (default: additive).")
    parser.add_argument("--use_csv_k_add", action="store_true", default=True,
                        help="Use CSV-provided k_add values when available (default: on).")
    parser.add_argument("--no_csv_k_add", dest="use_csv_k_add", action="store_false")
    parser.add_argument("--no_save_before_division", action="store_true", default=False,
                        help="Do not save the simulation_before_division_* file (the time course of the cells until division; large). Default: saved.")
    args = parser.parse_args()

    # Update base configuration with parsed arguments
    base_config["path_to_connectivity_matrix"] = args.path_to_connectivity_matrix
    base_config["param_csv"] = args.param_csv
    base_config["row_to_start"] = int(args.row_to_start)
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be an integer >= 0")
    base_config["seed"] = args.seed
    base_config["use_csv_k_add"] = args.use_csv_k_add
    base_config["save_before_division"] = not args.no_save_before_division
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
    base_config['scale_K'] = None
    base_config['log_pi_on']= args.log_pi_on

    if args.k_add_list is not None:
        raw = args.k_add_list.strip()
        if raw.startswith("["):
            # handles [6.0,0.8,6.0]
            base_config["k_add_list"] = [float(x) for x in raw.strip("[]").split(",")]
        else:
            # handles 6.0,0.8,6.0
            base_config["k_add_list"] = [float(x) for x in raw.split(",")]
    else:
        base_config["k_add_list"] = None

    base_config["use_given_K"] = args.use_given_K
    base_config["divide_binomial"] = args.divide_binomial
    base_config["p_major"] = args.p_major
    base_config["combinatorial_interaction_type"] = args.combinatorial_interaction_type

    for key, arg_val in [("n_matrix", args.n_matrix), ("K_to_use", args.K_to_use)]:
        if arg_val is not None:
            try:
                base_config[key] = np.array(ast.literal_eval(arg_val))
            except (ValueError, SyntaxError) as e:
                print(f"Error parsing {key}: {e}")
                raise
        else:
            base_config[key] = None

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
    missing_columns = [column for column in ("pair_id", "gene_id") if column not in df.columns]
    if missing_columns:
        parser.error(f"the parameter file {base_config['param_csv']} has no column {' and no column '.join(missing_columns)}. It needs one row per gene: "
                     "pair_id = number of the parameter set, gene_id = order of the genes within the set.")
    if args.row_to_end is not None:
        base_config["row_to_end"] = int(args.row_to_end)
    else:
        base_config["row_to_end"] = base_config["row_to_start"]
        print(f"row_to_end not specified: simulating only parameter set {base_config['row_to_start']}")
    # Read the connectivity matrix before using it
    path_to_connectivity_matrix = base_config["path_to_connectivity_matrix"]
    n_genes, _ = read_input_matrix(path_to_connectivity_matrix)
    
    if args.scale_K is not None:
        try:
            # Parse the string representation into nested list, then convert to numpy array
            parsed_matrix = ast.literal_eval(args.scale_K)
            base_config["scale_K"] = np.array(parsed_matrix)
            print(f"Using provided scale_K matrix: {base_config['scale_K']}")
        except (ValueError, SyntaxError) as e:
            print(f"Error parsing scale_K matrix: {e}")
            print("Expected format: '[[0,1],[0,0]]' (include the quotes)")
            raise
        except Exception as e:
            print(f"Error converting to numpy array: {e}")
            raise
        expected_shape = (base_config["n_genes"], base_config["n_genes"])
        
        if base_config["scale_K"].shape != expected_shape:
            print(f"Warning: scale_K matrix shape {base_config['scale_K'].shape} doesn't match expected {expected_shape}")
    
    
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
