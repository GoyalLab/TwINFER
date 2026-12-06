"""Extended figure drift_simulation (moved here from heterogeneity_vs_regulation/simulation_code, 2026-12-01), drift scenarios: simulate 100 systems of 12,000 clones for A_B and A_to_B and store them as
<output_dir>/drift_<network>.tar.gz, the layout the analyses read (../analysis_code/drift_simulation_analysis.py and
heterogeneity_vs_regulation/analysis_code/twin_covariance_decomposition_z_scores_drift.py).
Separate from the single-state / two-state simulations (simulate_12k_systems.py): every system has its own burn-in.

Model    : the model of simulate_drift_lowhigh_Kramp.py (the 6,000-clone drift set), with 12,000 clones and its own burn-in:
           1. burn-in: 12,000 parent cells, k_on = 0.66 for both genes, 1,000 h (same reactions, parameters and fixed K as the drift run).
           2. division: every parent gives two sisters with its final state; clone c follows the low branch if c % 6000 < 3000, else the
              high branch, so each block of 6,000 clones (the analysis takes N <= 6,000 twin pairs from clones 0-5999) is half low, half high.
           3. after division: k_on of both genes goes linearly from 0.66 to 0.12 (low) or 1.66 (high) over tau = 10 h; A_to_B: the Hill
              constant K of gene_1 -> gene_2 follows the live mean of the branch every 0.05 h. Twins are followed for 48 h, sampled hourly.
Output   : member columns = those of the drift set (cell_id, time_step, gene columns, clone_id, replicate, state).
Settings : drift_settings.json in this folder. Nothing is read from the environment except the SLURM array index.
Run      : sbatch run_simulate_drift_12k_systems.sbatch; by hand: python simulate_drift_12k_systems.py <task>.
Steps    : see paper_analysis/run_12k_systems.py.
Requires : the twinfer package, numba, pandas.
"""
import functools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# sys.path.insert(1, os.path.join(HERE, "..", ".."))                     # paper_analysis/run_12k_systems.py (shared runner)   (old location)
sys.path.insert(1, os.path.join(HERE, "..", "..", ".."))               # paper_analysis/run_12k_systems.py (shared runner)
from run_12k_systems import read_settings, run_task

SETTINGS = read_settings(os.path.join(HERE, "drift_settings.json"),
                         ["input_dir", "output_dir", "n_cells", "n_systems", "systems_per_task", "workers", "cores_per_worker"])
NETWORKS = [("A_B", "connectivity_matrix_A_B.txt"), ("A_to_B", "connectivity_matrix_A_to_B.txt")]
NAMES = [f"drift_{n}" for n, _ in NETWORKS]                            # archive names of the analysis
K_ON = {"burnin": 0.66, "low": 0.12, "high": 1.66}                     # k_on before division and at the end of the two ramps
TAU, BURNIN_HOURS, TWIN_TIME, DT_K = 10.0, 1000, 48, 0.05              # ramp length [h], burn-in [h], twin time [h], live-K update [h]
BLOCK = 6000                                                           # clones 0-5999, 6000-11999: each block half low, half high


def simulate_system(c, k, raw):
    """System k of network c (0 A_B, 1 A_to_B): burn-in, division, drift; returns (csv file in raw, settings)."""
    from datetime import datetime
    from twinfer.simulation.gillespie_drift import (
        read_input_matrix, generate_reaction_network_from_matrix, generate_initial_state_from_genes, assign_parameters_to_genes,
        add_interaction_terms, setup_gillespie_params_from_reactions, make_lowmid_mid_update, gillespie_simulation_all_cells,
        gillespie_meanfield_K_all_cells, convert_samples_to_df)
    net, matrix = NETWORKS[c]
    n_cells = int(SETTINGS["n_cells"])
    # ---- reactions and parameters (as in simulate_drift_lowhigh_Kramp.py)
    n_genes, conn = read_input_matrix(os.path.join(SETTINGS["input_dir"], matrix))
    reactions_df, gene_list = generate_reaction_network_from_matrix(conn)
    init_states = generate_initial_state_from_genes(gene_list)
    pdict = assign_parameters_to_genes(os.path.join(SETTINGS["input_dir"], "median_parameter.csv"), gene_list, [0, 1])
    for g in gene_list:
        pdict[f"{{k_on_{g}}}"] = K_ON["burnin"]
    n_matrix, k_add_matrix = np.zeros((n_genes, n_genes)), np.zeros((n_genes, n_genes))
    for i in range(n_genes):
        for j in range(n_genes):
            if conn[i, j] != 0:
                e = f"{gene_list[i]}_to_{gene_list[j]}"
                n_matrix[i, j], k_add_matrix[i, j] = pdict.get(f"{{n_{e}}}", 2.0), pdict.get(f"{{k_add_{e}}}", 6.0)
    _, fpd = add_interaction_terms(pdict, conn, gene_list, n_matrix=n_matrix, k_add_matrix=k_add_matrix, scale_k=None)
    pop0, update_matrix, update_prop, species_index = setup_gillespie_params_from_reactions(init_states, reactions_df, fpd)
    k_on_idx = np.where(reactions_df["propensity"].str.contains("k_on") & reactions_df["species1"].str.contains("gene_1|gene_2", regex=True))[0]
    reg = np.where(reactions_df["propensity"].str.contains(r"\{k_gene_1_to_gene_2\}", regex=True))[0]
    reg_idx = int(reg[0]) if len(reg) else -1
    k_add_e, hill_n = float(pdict.get("{k_add_gene_1_to_gene_2}", 6.0)), float(pdict.get("{n_gene_1_to_gene_2}", 2.0))
    g1p, g2i = species_index["gene_1_protein"], species_index["gene_2_I"]
    live_K = reg_idx >= 0
    # ---- 1. burn-in of the parents (fixed K, k_on 0.66); only the final state is kept
    parents = np.repeat(np.asarray(pop0, dtype=np.int64).reshape(-1, 1), n_cells, axis=1)
    burn = gillespie_simulation_all_cells(update_prop, update_matrix, parents, np.array([0.0, float(BURNIN_HOURS)]), np.zeros(n_cells, dtype=np.int64))
    final = burn[:, -1, :]                                             # (parents, species) at division
    # ---- 2. division into the two branches, 3. drift
    clones = np.arange(n_cells)
    block = BLOCK if n_cells % BLOCK == 0 else n_cells                 # 12,000 clones: two blocks of 6,000 (small test runs: one block)
    branch_clones = {"low": clones[clones % block < block // 2], "high": clones[clones % block >= block // 2]}
    rep_time = np.arange(0, TWIN_TIME + 1, 1)
    outs, clone_ids, sisters, states = [], [], [], []
    for name, ids in branch_clones.items():
        fin = final[ids]
        pop = np.concatenate([fin.T, fin.T], axis=1)                   # sister 1 of every clone, then sister 2
        factor = K_ON[name] / K_ON["burnin"]
        flags = np.zeros(2 * len(ids), dtype=np.int64)
        if live_K:
            out = gillespie_meanfield_K_all_cells(update_prop, update_matrix, pop, rep_time, flags, np.asarray(k_on_idx, dtype=np.int64),
                                                  int(reg_idx), int(g1p), int(g2i), float(k_add_e), 1.0, float(hill_n), float(factor),
                                                  float(BURNIN_HOURS), float(TAU), float(BURNIN_HOURS), float(DT_K))
        else:
            upd = make_lowmid_mid_update(update_prop, k_on_idx, reg_idx, g1p, g2i, k_add_e, 1.0, hill_n, kon_factor_final=factor,
                                         t_start=BURNIN_HOURS, tau=TAU, t_offset=BURNIN_HOURS)
            out = gillespie_simulation_all_cells(upd, update_matrix, pop, rep_time, flags)
        outs.append(out)
        clone_ids.append(np.tile(ids, 2))
        sisters.append(np.repeat([1, 2], len(ids)))
        states.append(np.array([name] * (2 * len(ids))))
    df = convert_samples_to_df(np.concatenate(outs, axis=0), species_index)
    clone_ids, sisters, states = np.concatenate(clone_ids), np.concatenate(sisters), np.concatenate(states)
    df["clone_id"], df["replicate"], df["state"] = clone_ids[df["cell_id"]], sisters[df["cell_id"]], states[df["cell_id"]]
    path = os.path.join(raw, f"drift_{net}_system_{k}_{datetime.now().strftime('%d%m%Y_%H%M%S')}.csv")
    df.to_csv(path, index=False)
    info = dict(network=net, n_cells=n_cells, k_on=K_ON, tau=TAU, burnin_hours=BURNIN_HOURS, twin_time=TWIN_TIME, dt_K=DT_K, live_K=live_K,
                parameter_rows=[0, 1], connectivity_matrix=matrix)
    return path, info


if __name__ == "__main__":
    task = int(os.environ["SLURM_ARRAY_TASK_ID"]) if len(sys.argv) < 2 else int(sys.argv[1])
    run_task(task, NAMES, lambda c: functools.partial(simulate_system, c), SETTINGS)
