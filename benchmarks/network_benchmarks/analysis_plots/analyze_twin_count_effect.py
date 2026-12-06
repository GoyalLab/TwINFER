"""Effect of the number of twin clones on edge recovery in the rule-model real-network simulations (n = 4, K = half the pilot mean protein).

Question : how much does AUPRC x base rate change when 600, 3000, 6000, 8000, 10000 or 12000 twin clones are scored?
Input    : simulation_data/real_networks_rule_model_12k/<net>/<net>_rep<k>_div<T>_twins.csv   (12000 clones; made by simulate_real_networks_rule_model.py --n_cells 12000)
Subsets  : for every network, replicate and division the clone ids are permuted once (seed 101010) and the first N clones are scored, so every subset contains the smaller ones.
Designs  : same_t1, same_t20 : both sisters measured at 1 h (20 h) after the division; z_rho and z_rho_Delta of twinfer.inference.covariance_decomposition_z_scores.twin_stats on mRNA.
           cross_1_20        : sister 1 at 1 h, sister 2 at 20 h of the same clone; score = max(|rho_x(1h)->y(20h)|, |rho_y(1h)->x(20h)|) (Spearman, as in cc_t1_t20 of analyze_real_networks_rule_model.py).
           Note: cc_t1_t20 there used 3000 clones (last 3000 of the permutation), the same-time scores 6000; here every design uses the first N of one permutation.
Metrics  : auprc_x = AUPRC / base rate (1 = chance, undirected pairs); auprc_norm = (AUPRC - base) / (1 - base) (0 = chance, 1 = perfect; no 1/base ceiling);
           sig_<class> = share of pairs of the class above |z| 1.96 (cross design: |cc| above 1.96 / sqrt(N)); classes edge, two_step (non-edge with a shared neighbour), far.
Output   : analysis_data/paper_analysis/real_networks/rule_model_twin_counts/
           twin_counts_<net>.csv        one row per replicate, division, design, score and N
           twin_counts_summary.csv      mean and sd over replicates, then mean over networks (plot data of twin_counts.pdf)
           twin_counts_paired_vs_12000.csv   gain of 12000 clones over each smaller size, paired within network and replicate, with bootstrap CI over networks ("paired")
           twin_counts.pdf              from "plot"
Usage    : source env.sh; python analyze_twin_count_effect.py <net> [--sim_root DIR] [--out_root DIR] [--seed S] [--reps 0,1,2]   (a seed other than 101010 writes twin_counts_<net>_perm<S>.csv)   |   python analyze_twin_count_effect.py summary   |   python analyze_twin_count_effect.py paired   |   python analyze_twin_count_effect.py plot
"""
import argparse
import itertools
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from benchmarks.network_benchmarks.analysis_plots.analyze_real_networks_rule_model import auprc, matrix, read_times
from benchmarks.network_benchmarks.simulate.simulate_real_networks_rule_model import NETWORKS, N_REPLICATES, load_rules
from twinfer.inference.covariance_decomposition_z_scores import twin_stats
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
SIM = ROOT / "simulation_data/real_networks_rule_model_12k"
OUT = ROOT / "analysis_data/paper_analysis/real_networks/rule_model_twin_counts"
# SIZES = (600, 3000, 6000, 8000, 10000, 12000)      # [2026-11-08 replaced: same clone numbers as the BEELINE benchmark]
SIZES = (1500, 3000, 6000, 9000, 12000)
DIVISIONS = (200, 600)
T1, T2, SEED = 1, 20, 101010
from matplotlib import font_manager
import twinfer
for f in (__import__("pathlib").Path(twinfer.__file__).parent / "plotting/assets/fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "Arial"})


def score_net(net, sim, out, divisions=DIVISIONS, sizes=SIZES, seed=SEED, reps=range(N_REPLICATES), tag=""):
    genes, _, edges = load_rules(NETWORKS[net])
    n = len(genes)
    true = {frozenset((a, b)) for a, b, _ in edges if a != b}
    adj = {i: {j for j in range(n) if frozenset((i, j)) in true} for i in range(n)}
    pairs = list(itertools.combinations(range(n), 2))
    y = np.array([frozenset(p) in true for p in pairs])
    cls = np.array(["edge" if t else ("two_step" if adj[a] & adj[b] else "far") for (a, b), t in zip(pairs, y)])
    base = float(y.mean())
    rows = []
    for rep in reps:
        for division in divisions:
            d = read_times(sim / net / f"{net}_rep{rep}_div{division}_twins.csv", (T1, T2), n).sort_values(["time_step", "clone_id", "replicate"])
            order = np.random.default_rng(seed).permutation(d.clone_id.unique())
            at = {(t, r): d[(d.time_step == t) & (d.replicate == r)].set_index("clone_id") for t in (T1, T2) for r in (1, 2)}
            for size in [s for s in sizes if s <= len(order)]:
                ids = order[:size]
                common = dict(network=net, rep=rep, division=division, n_clones=size, base_rate=base)

                def add(design, score, values, threshold):
                    row = dict(common, design=design, score=score, auprc_x=auprc(y, values) / base, auprc_norm=(auprc(y, values) - base) / (1 - base))
                    for c in ("edge", "two_step", "far"):
                        row[f"sig_{c}"] = float((np.abs(values[cls == c]) > threshold).mean()) if (cls == c).any() else np.nan
                    rows.append(row)

                for t in (T1, T2):                     # both sisters at the same time
                    X = np.stack([matrix(at[(t, r)].loc[ids], n, "mRNA") for r in (1, 2)], axis=1)      # clones x sister x genes
                    stats = [twin_stats(X[:, :, a], X[:, :, b]) if X[:, :, a].std() and X[:, :, b].std() else dict(z_rho=np.nan, z_rho_Delta=np.nan) for a, b in pairs]
                    for q in ("z_rho", "z_rho_Delta"):
                        add(f"same_t{t}", q, np.nan_to_num(np.array([s[q] for s in stats], float)), 1.96)
                left, right = at[(T1, 1)].loc[ids], at[(T2, 2)].loc[ids]          # sister 1 at 1 h, sister 2 at 20 h
                R1 = np.column_stack([rankdata(left[f"gene_{g + 1}_mRNA"]) for g in range(n)])
                R2 = np.column_stack([rankdata(right[f"gene_{g + 1}_mRNA"]) for g in range(n)])
                R1, R2 = (R1 - R1.mean(0)) / R1.std(0), (R2 - R2.mean(0)) / R2.std(0)
                C = R1.T @ R2 / size
                cc = np.array([C[a, b] if abs(C[a, b]) >= abs(C[b, a]) else C[b, a] for a, b in pairs])
                add(f"cross_{T1}_{T2}", "cc", cc, 1.96 / np.sqrt(size))
        print(f"{net} rep{rep} scored", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).assign(permutation_seed=seed).to_csv(out / f"twin_counts_{net}{tag}.csv", index=False)


def summary(out):
    table = pd.concat([pd.read_csv(out / f"twin_counts_{net}.csv") for net in NETWORKS if (out / f"twin_counts_{net}.csv").exists()])
    keys = ["network", "division", "design", "score", "n_clones"]
    per_net = table.groupby(keys).agg(auprc_x_mean=("auprc_x", "mean"), auprc_x_sd=("auprc_x", "std"), auprc_norm_mean=("auprc_norm", "mean"), auprc_norm_sd=("auprc_norm", "std"),
                                      sig_edge=("sig_edge", "mean"), sig_far=("sig_far", "mean"), n_replicates=("rep", "nunique")).reset_index()
    across = per_net.groupby(["division", "design", "score", "n_clones"]).agg(auprc_x=("auprc_x_mean", "mean"), auprc_x_sd_between_networks=("auprc_x_mean", "std"),
                                                                           auprc_norm=("auprc_norm_mean", "mean"), sig_edge=("sig_edge", "mean"), sig_far=("sig_far", "mean"), n_networks=("network", "nunique")).reset_index()
    per_net.to_csv(out / "twin_counts_per_network_summary.csv", index=False)
    across.to_csv(out / "twin_counts_summary.csv", index=False)
    print(across.round(3).to_string(index=False))


def paired(out, reference=12000, draws=10000):
    """Difference in AUPRC x base rate between each size and the reference size, paired within network and replicate (same clones, nested subsets).
    Per network: mean of the replicate differences. Across networks: mean, 95% bootstrap CI over networks (percentile, 10000 draws), and the number of networks with a positive difference."""
    table = pd.concat([pd.read_csv(out / f"twin_counts_{net}.csv") for net in NETWORKS if (out / f"twin_counts_{net}.csv").exists()])
    wide = table.pivot_table(index=["network", "rep", "division", "design", "score"], columns="n_clones", values="auprc_x").reset_index()
    rng = np.random.default_rng(0)
    rows = []
    for size in [c for c in wide.columns if isinstance(c, (int, np.integer)) and c != reference]:
        diff = wide.assign(gain=wide[reference] - wide[size]).groupby(["division", "design", "score", "network"]).gain.mean().reset_index()
        for (division, design, score), g in diff.groupby(["division", "design", "score"]):
            values = g["gain"].to_numpy()
            boot = np.array([values[rng.integers(0, len(values), len(values))].mean() for _ in range(draws)])
            rows.append(dict(division=division, design=design, score=score, n_clones=size, reference=reference, mean_gain=values.mean(), ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5),
                             networks_improved=int((values > 0).sum()), n_networks=len(values)))
    result = pd.DataFrame(rows).sort_values(["division", "design", "score", "n_clones"])
    result.to_csv(out / "twin_counts_paired_vs_12000.csv", index=False)
    print(result.round(3).to_string(index=False))


def plot(out):
    per_net = pd.read_csv(out / "twin_counts_per_network_summary.csv")
    across = pd.read_csv(out / "twin_counts_summary.csv")
    combos = [("same_t1", "z_rho"), ("same_t20", "z_rho"), ("same_t20", "z_rho_Delta"), ("cross_1_20", "cc")]
    divisions = sorted(across.division.unique())
    fig, axes = plt.subplots(len(divisions), len(combos), figsize=(4 * len(combos), 3.5 * len(divisions)), sharex=True, squeeze=False)
    for i, division in enumerate(divisions):
        for j, (design, score) in enumerate(combos):
            ax = axes[i, j]
            for net, g in per_net[(per_net.division == division) & (per_net.design == design) & (per_net.score == score)].groupby("network"):
                ax.plot(g.n_clones, g.auprc_x_mean, color="0.75", lw=0.8)
            g = across[(across.division == division) & (across.design == design) & (across.score == score)]
            ax.plot(g.n_clones, g.auprc_x, color="#2a78d6", lw=2, marker="o")
            ax.axhline(1, color="k", lw=0.5, ls=":")
            ax.set_xscale("log")
            ax.set_title(f"{design}, {score}\ndivision {division} h", fontsize=9)
            ax.set_xlabel("twin clones scored") if i == len(divisions) - 1 else None
            ax.set_ylabel("AUPRC x base rate") if j == 0 else None
    fig.tight_layout()
    fig.savefig(out / "twin_counts.pdf", transparent=True)
    print("saved", out / "twin_counts.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what")
    parser.add_argument("--sim_root", default=str(SIM))
    parser.add_argument("--out_root", default=str(OUT))
    parser.add_argument("--seed", type=int, default=SEED, help="seed of the clone permutation (default 101010)")
    # parser.add_argument("--reps", default="0,1,2", help="replicates to score")      # [2026-11-08 replaced: all 10 replicates]
    parser.add_argument("--reps", default="0,1,2,3,4,5,6,7,8,9", help="replicates to score")
    parser.add_argument("--divisions", default="200,600", help="test only")
    parser.add_argument("--sizes", default=",".join(map(str, SIZES)), help="test only")
    a = parser.parse_args()
    from pathlib import Path
    if a.what == "summary":
        summary(Path(a.out_root))
    elif a.what == "paired":
        paired(Path(a.out_root))
    elif a.what == "plot":
        plot(Path(a.out_root))
    else:
        score_net(a.what, Path(a.sim_root), Path(a.out_root), tuple(int(x) for x in a.divisions.split(",")), tuple(int(x) for x in a.sizes.split(",")), a.seed, [int(r) for r in a.reps.split(",")], "" if a.seed == SEED else f"_perm{a.seed}")
