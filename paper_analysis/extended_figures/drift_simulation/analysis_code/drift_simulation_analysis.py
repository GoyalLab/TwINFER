"""Drift simulation (k_on ramp) for the extended figure: state trajectories and the z-scores of the twin statistics, the cross-time
correlation and the hESC direction score L.

Figure   : extended_figures / drift_simulation (plots by plot_code/plot_drift_simulation.py).
Data     : the heterogeneity_vs_regulation drift systems, simulation_data/merged_12k/drift_<network>.tar.gz (12,000 clones per system = two 6,000-clone
           drift_lowhigh_Kramp replicates; burn-in at k_on 0.66, then division and a linear k_on ramp to 0.12 (state "low") or 1.66
           (state "high") over 10 h; A_to_B with the live mean-field K). Networks: drift_A_B (X, Y unconnected), drift_A_to_B (X -> Y).
           X = gene_1_mRNA, Y = gene_2_mRNA.
Per network (one SLURM array task each, settings in drift_settings.json):
  1. trajectories: system `trajectory_system`, every cell (both sisters) at every hour 0-48: mean and SD of X and Y mRNA per state
     -> trajectory_<network>.csv (network, state, gene, time_step, n_cells, mean, sd).
  2. z-scores of every system (t_a = 1 h, t_b = 20 h; clones split 1 : 1 : 2 with seed 101010 + system, as the causal_direction_inference 12k analysis):
     package (infer_with_twinfer, variance "exact", twins only):
       z_rho, z_rho_Delta  at t_b (the twin pairs at 20 h) and at t_a (the twin pairs at 1 h)
       z_dag_xy, z_dag_yx  cross-time correlation X(t_a) -> Y(t_b) and Y(t_a) -> X(t_b) over the cross pairs (exact SD 1 / sqrt(m - 1))
     hESC direction score L (persistence-adjusted cross-correlation):
       k(x -> y) = rho_s(t_a) / h_y(t_a) if Y is heritable at t_a (one-sided p of h_y with s = 1 / sqrt(N_a), BH over the two genes,
                   q <= heritable_fdr), else 0
       L(x -> y) = rho_dag(x -> y) - k(x -> y) rho_dag(y -> y)       (rho_dag(y -> y) = Y(t_a) vs Y(t_b) over the cross pairs)
       z_L_formula = sign(rho(t_b)) L / sqrt(Var_m(e) Var_m(target) / (m - 1)), conditional on fixed k
       z_L_shuffle = sign(rho(t_b)) (L - mean) / SD over n_shuffles re-pairings of the cross group (the t_b cells permuted against the
                     t_a cells, k fixed)
     The same re-pairings give a shuffle z of rho_dag (check of the exact SD; sd_ratio columns).
     -> z_scores_<network>.csv, one row per system.
Checks   : the cross-group cells are rebuilt with the package's split (same rng calls); rho_dag recomputed from them must equal the package's.
Input    : drift_settings.json (this folder). Output: final_figure_data/extended_figures/drift_simulation/analysis_data/.
Usage    : python drift_simulation_analysis.py <network index 0 | 1>   (SLURM: run_drift_simulation_analysis.sbatch, array 0-1)
Requires : the twinfer package, numpy, pandas, scipy.
"""
import io
import os
import re
import sys
import tarfile
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
REPO = os.environ.get("TWINFER_CODE_ROOT") or os.path.join(PROJECT, "code", "TwINFER")        # the repository (set by env.sh)
sys.path.insert(0, os.path.join(REPO, "package"))
sys.path.append(os.path.join(HERE, "..", "..", ".."))                  # paper_analysis/simulate_and_compress.py
from simulate_and_compress import read_settings
from twinfer.inference.analytical_z_scores import average_rank
from twinfer.inference.covariance_decomposition_z_scores import infer_with_twinfer
from twinfer.simulation.sample_cells import sample_cells_once, split_clones
from twinfer.inference.covariance_decomposition_z_scores import benjamini_hochberg

S = read_settings(os.path.join(HERE, "drift_settings.json"), ["simulation_dir"])
OUT = os.path.join(PROJECT, "final_figure_data", "extended_figures", "drift_simulation", "analysis_data")
COLUMNS = ["time_step", "clone_id", "replicate", "state"] + S["genes"]


def standardised_ranks(v):
    """Ranks of v (average ties), centred and divided by their population SD: mean(z z') = Spearman correlation."""
    r = average_rank(v)
    return (r - r.mean()) / r.std()


def fixed_k_sd(residual, target):
    """Permutation SD of mean(residual * target[perm]) for fixed k and ranks."""
    m = len(residual)
    if m < 2 or m != len(target):
        raise ValueError("Expected at least two matching observations.")
    return np.sqrt(np.var(residual, ddof=0) * np.var(target, ddof=0) / (m - 1))


def trajectories(network, table):
    """Mean and SD of X and Y per state and hour over every cell of the system."""
    rows = []
    for gene in S["genes"]:
        g = table.groupby(["state", "time_step"])[gene].agg(["size", "mean", "std"]).reset_index()
        g.columns = ["state", "time_step", "n_cells", "mean", "sd"]
        g.insert(0, "gene", gene)
        g.insert(0, "network", network)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def score(network, system, table):
    """Score one system of a network: the package z-scores at the two times plus the cross-time statistics recomputed from the package's own split; returns one row."""
    t_a, t_b = S["time_points"]
    table = table[table["time_step"].isin([t_a, t_b])]
    cells = sample_cells_once(table, [t_a, t_b], split=tuple(S["split"]), seed=101010 + system)    # every cell measured once
    pkg = infer_with_twinfer(cells, S["genes"], time_points=[t_a, t_b], seed=101010 + system,
                             correction="none", n_permutations=2).iloc[0]
    # the package's split (same rng calls as sample_cells_once): twin pairs at t_a, at t_b, and the cross group
    rows_a = table[table["time_step"] == t_a].set_index(["clone_id", "replicate"])
    rows_b = table[table["time_step"] == t_b].set_index(["clone_id", "replicate"])
    both = sorted(set(rows_a.index.get_level_values(0)) & set(rows_b.index.get_level_values(0)))
    rng = np.random.RandomState(101010 + system)
    twins_a, twins_b, cross = split_clones(both, tuple(S["split"]), rng)
    sister_a = rng.randint(1, 3, len(cross))
    at_a = rows_a.reindex(list(zip(cross, sister_a)))[S["genes"]].to_numpy(float)       # one sister at t_a
    at_b = rows_b.reindex(list(zip(cross, 3 - sister_a)))[S["genes"]].to_numpy(float)   # the other sister at t_b
    m = len(cross)
    z0x, z0y = standardised_ranks(at_a[:, 0]), standardised_ranks(at_a[:, 1])
    z1x, z1y = standardised_ranks(at_b[:, 0]), standardised_ranks(at_b[:, 1])
    rho_dag = {"xy": (z0x * z1y).mean(), "yx": (z0y * z1x).mean(), "xx": (z0x * z1x).mean(), "yy": (z0y * z1y).mean()}
    for d in ("xy", "yx"):
        assert abs(rho_dag[d] - pkg[f"rho_dag_{d}"]) < 1e-9, f"{network} {system}: rho_dag_{d} {rho_dag[d]} vs package {pkg[f'rho_dag_{d}']}"
    # heritability at t_a (twin pairs at t_a): one-sided p of h with s = 1 / sqrt(N_a), BH over the two genes
    n_a = len(twins_a)
    h = {"x": float(pkg["h_x_ta"]), "y": float(pkg["h_y_ta"])}
    p_h = np.array([norm.sf(h["x"] * np.sqrt(n_a)), norm.sf(h["y"] * np.sqrt(n_a))])
    q_h = benjamini_hochberg(p_h)
    heritable = {"x": bool(q_h[0] <= S["heritable_fdr"]), "y": bool(q_h[1] <= S["heritable_fdr"])}
    C = float(pkg["rho_s_ta"])
    k = {"xy": C / h["y"] if heritable["y"] else 0.0, "yx": C / h["x"] if heritable["x"] else 0.0}
    e = {"xy": z0x - k["xy"] * z0y, "yx": z0y - k["yx"] * z0x}                          # L = mean(e z'(target))
    target = {"xy": z1y, "yx": z1x}
    L = {d: (e[d] * target[d]).mean() for d in ("xy", "yx")}
    assert abs(L["xy"] - (rho_dag["xy"] - k["xy"] * rho_dag["yy"])) < 1e-9 and abs(L["yx"] - (rho_dag["yx"] - k["yx"] * rho_dag["xx"])) < 1e-9
    sign_tb = np.sign(pkg["rho_tb"])
    # re-pairings of the cross group: the t_b cells permuted against the t_a cells (k fixed)
    rng_s = np.random.default_rng(S["shuffle_seed"] + system)
    n_sh, batch = int(S["n_shuffles"]), 500
    null = {key: np.empty(n_sh) for key in ("L_xy", "L_yx", "dag_xy", "dag_yx")}
    for start in range(0, n_sh, batch):
        b = min(batch, n_sh - start)
        perm = np.argsort(rng_s.random((b, m)), axis=1)
        null["L_xy"][start:start + b] = z1y[perm] @ e["xy"] / m
        null["L_yx"][start:start + b] = z1x[perm] @ e["yx"] / m
        null["dag_xy"][start:start + b] = z1y[perm] @ z0x / m
        null["dag_yx"][start:start + b] = z1x[perm] @ z0y / m
    row = dict(network=network, system=system, N_a=n_a, N_b=len(twins_b), N_cross=m,
               rho_tb=pkg["rho_tb"], z_rho_tb=pkg["z_rho_tb"], rho_Delta_tb=pkg["rho_Delta_tb"], z_rho_Delta_tb=pkg["z_rho_Delta_tb"],
               rho_ta=pkg["rho_ta"], z_rho_ta=pkg["z_rho_ta"], rho_Delta_ta=pkg["rho_Delta_ta"], z_rho_Delta_ta=pkg["z_rho_Delta_ta"],
               rho_s_ta=C, h_x_ta=h["x"], h_y_ta=h["y"], q_h_x_ta=q_h[0], q_h_y_ta=q_h[1], heritable_x=heritable["x"], heritable_y=heritable["y"],
               rho_dag_xx=rho_dag["xx"], rho_dag_yy=rho_dag["yy"])
    for d in ("xy", "yx"):
        nd, nl = null[f"dag_{d}"], null[f"L_{d}"]
        sd_L = fixed_k_sd(e[d], target[d])
        row.update({f"rho_dag_{d}": rho_dag[d], f"z_dag_{d}": pkg[f"z_dag_{d}"],
                    f"z_dag_{d}_shuffle": (rho_dag[d] - nd.mean()) / nd.std(ddof=1),
                    f"sd_ratio_dag_{d}": nd.std(ddof=1) * np.sqrt(m - 1),            # shuffle SD / exact SD (1 / sqrt(m - 1)) for standardised ranks
                    f"k_{d}": k[d], f"L_{d}": L[d],
                    f"L_{d}_formula_sd": sd_L,
                    f"z_L_{d}_formula": sign_tb * L[d] / sd_L if sd_L > 0 else np.nan,
                    f"L_{d}_null_mean": nl.mean(), f"L_{d}_null_sd": nl.std(ddof=1),
                    f"z_L_{d}_shuffle": sign_tb * (L[d] - nl.mean()) / nl.std(ddof=1) if nl.std(ddof=1) > 0 else np.nan,
                    f"p_L_{d}_shuffle": (1 + np.sum(np.abs(nl - nl.mean()) >= abs(L[d] - nl.mean()))) / (n_sh + 1)})
    row["n_shuffles"] = n_sh
    return row


def main(index):
    """Score the systems of network number ``index`` from its archive (one pass), save the z-scores and the mean trajectory of the trajectory system."""
    network = S["networks"][index]
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(S["simulation_dir"], f"{network}.tar.gz")
    rows, t0 = [], time.time()
    with tarfile.open(path, "r|gz") as tar:                      # one sequential pass over the archive
        for member in tar:
            match = re.search(r"system_(\d+)\.csv$", member.name)
            if match is None or int(match.group(1)) >= S["systems"]:
                continue
            system = int(match.group(1))
            table = pd.read_csv(io.BytesIO(tar.extractfile(member).read()), usecols=COLUMNS)
            if system == S["trajectory_system"]:
                trajectories(network, table).to_csv(os.path.join(OUT, f"trajectory_{network}.csv"), index=False)
            rows.append(score(network, system, table))
            print(f"[{time.time() - t0:.0f}s] {network} system {system}: z_rho_tb {rows[-1]['z_rho_tb']:.2f}, z_dag_xy {rows[-1]['z_dag_xy']:.2f}, "
                  f"z_L_xy shuffle {rows[-1]['z_L_xy_shuffle']:.2f}", flush=True)
            if len(rows) == S["systems"]:
                break
    assert len(rows) == S["systems"], f"{network}: {len(rows)} systems found, {S['systems']} wanted"
    pd.DataFrame(rows).sort_values("system").to_csv(os.path.join(OUT, f"z_scores_{network}.csv"), index=False)
    print("written", os.path.join(OUT, f"z_scores_{network}.csv"))


if __name__ == "__main__":
    main(int(os.environ.get("SLURM_ARRAY_TASK_ID", sys.argv[1] if len(sys.argv) > 1 else 0)))
