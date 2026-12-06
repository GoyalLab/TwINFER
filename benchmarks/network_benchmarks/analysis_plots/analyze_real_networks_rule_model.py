"""Analysis of simulate_real_networks_rule_model.py: are proteins still changing at the division, which states form, what do the twin z-scores score on mRNA, and the BEELINE-style t-SNE.
Input : simulation_data/real_networks_rule_model/<net>/
Output: analysis_data/paper_analysis/real_networks/rule_model/
        trajectory_<net>.csv    per replicate and time step (every 10 h): protein and mRNA levels, agreement with the 600 h state
        states_<net>.csv        per replicate at 200 and 600 h: states with at least 2% of cells, their fractions, cells at a fixed point of the rules
        twin_scores_<net>.csv   per replicate, division and time after division: AUPRC x base rate (undirected, ranked by |z|), share significant per pair class, sister agreement
        tsne_<net>.csv          replicate 0: 2000 cells at random times over 0-600 h, log1p mRNA, t-SNE coordinates and KMeans cluster (k by silhouette, 2-6)
        tsne_rule_model.png     from "plot"
        gene_trajectory_<net>.csv   per replicate, gene and saved hour: mean mRNA and protein over all cells
        one_cell_trajectory_<net>.csv   per replicate, gene and saved hour: mRNA and protein of the first cell
        cc_t1_t20_<net>.csv     per replicate and division: AUPRC x base rate of the twin cross-correlation (one sister at 1 h, the other at 20 h), split and formula of build_cc_t1_t20_e7_rerun.py
        gene_trajectories_rule_model.pdf/.png, one_cell_trajectories_rule_model.pdf/.png   from "plot_trajectories"
A gene is ON when its protein is above half the fully-on level. Pair classes: edge, two_step (non-edge with a shared neighbour), far.
Usage : source env.sh; python analyze_real_networks_rule_model.py <net>   (one network)  |  python analyze_real_networks_rule_model.py plot
        python analyze_real_networks_rule_model.py trajectories <net>   (one network)  |  python analyze_real_networks_rule_model.py plot_trajectories
        python analyze_real_networks_rule_model.py cc_t1_t20 <net>   (one network)
"""
import io
import itertools
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import auc, precision_recall_curve, silhouette_score

from benchmarks.network_benchmarks.simulate.simulate_real_networks_rule_model import Fuzzy, NETWORKS, N_REPLICATES, P_ON, load_rules
from twinfer.inference.covariance_decomposition_z_scores import twin_stats
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
SIM = ROOT / "simulation_data/real_networks_rule_model"
OUT = ROOT / "analysis_data/paper_analysis/real_networks/rule_model"
THRESH = P_ON / 2
TIME_GRID = list(range(0, 601, 10))
TWIN_TIMES = (5, 20, 48)
CC_T1, CC_T2, CC_SEED = 1, 20, 101010     # the across-time pairs of build_cc_t1_t20_e7_rerun.py
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def read_times(path, times, n_genes):
    """Rows of the given time steps, mRNA and protein columns only (the files are large, so awk selects first)."""
    header = open(path).readline().strip().split(",")
    id_cols = [c for c in ("cell_id", "time_step", "clone_id", "replicate") if c in header]
    keep = id_cols + [c for g in range(n_genes) for c in (f"gene_{g + 1}_mRNA", f"gene_{g + 1}_protein")]
    fields = ",".join(f"${header.index(c) + 1}" for c in keep)
    condition = " || ".join(f"$2=={t}" for t in times)
    out = subprocess.run(["awk", "-F,", "-v", "OFS=,", f"NR>1 && ({condition}) {{print {fields}}}", str(path)], capture_output=True, text=True, check=True).stdout
    return pd.read_csv(io.StringIO(out), header=None, names=keep)


def matrix(table, n_genes, species):
    return table[[f"gene_{g + 1}_{species}" for g in range(n_genes)]].to_numpy(float)


def state_summary(P, code):
    on = (P > THRESH).astype(int)
    counts = np.unique(on, axis=0, return_counts=True)[1]
    H = [Fuzzy(on[:, j].astype(float)) for j in range(on.shape[1])]
    fixed = np.ones(len(on), bool)
    for j in range(on.shape[1]):
        fixed &= (eval(code[j], {"H": H}).v > 0.5) == (on[:, j] == 1)
    return dict(n_states_2pct=int((counts >= 0.02 * len(on)).sum()), fractions=json.dumps((np.sort(counts)[::-1] / len(on)).round(3).tolist()[:8]), at_rule_fixed_point=float(fixed.mean()))


def auprc(y, s):
    p, r, _ = precision_recall_curve(y, np.nan_to_num(np.abs(s)))
    return float(auc(r, p))


def analyse(net):
    genes, code, edges = load_rules(NETWORKS[net])
    n = len(genes)
    folder = SIM / net
    pairs = list(itertools.combinations(range(n), 2))
    true = {frozenset((a, b)) for a, b, _ in edges if a != b}
    adj = {i: {j for j in range(n) if frozenset((i, j)) in true} for i in range(n)}
    y = np.array([frozenset(p) in true for p in pairs])
    cls = np.array(["edge" if t else ("two_step" if adj[a] & adj[b] else "far") for (a, b), t in zip(pairs, y)])
    traj, states, scores = [], [], []
    for rep in range(N_REPLICATES):
        table = read_times(folder / f"{net}_rep{rep}_before_division.csv", TIME_GRID, n).sort_values(["time_step", "cell_id"])
        final_P = matrix(table[table.time_step == 600], n, "protein")
        final_on = final_P > THRESH
        for t in TIME_GRID:
            sub = table[table.time_step == t]
            P, M = matrix(sub, n, "protein"), matrix(sub, n, "mRNA")
            on_levels = (P[final_on] + 1) / (final_P[final_on] + 1)
            traj.append(dict(network=net, rep=rep, time=t, mean_protein_over_on=P.mean() / P_ON, mean_protein_over_final=P.mean() / final_P.mean(), mean_mRNA=M.mean(),
                             on_genes_median_level_over_final=float(np.median(on_levels)) if on_levels.size else np.nan,
                             off_genes_median_level_over_on=float(np.median(P[~final_on])) / P_ON if (~final_on).any() else np.nan,
                             largest_gene_mean_shift_over_on=float(np.abs(P.mean(0) - final_P.mean(0)).max() / P_ON),
                             gene_calls_equal_final=float(((P > THRESH) == final_on).mean()), whole_cell_equal_final=float(((P > THRESH) == final_on).all(1).mean())))
            if t in (200, 600):
                states.append(dict(network=net, rep=rep, time=t, **state_summary(P, code)))
        for division in (200, 600):
            twins = read_times(folder / f"{net}_rep{rep}_div{division}_twins.csv", TWIN_TIMES, n).sort_values(["time_step", "clone_id", "replicate"])
            for t in TWIN_TIMES:
                sub = twins[twins.time_step == t]
                X = matrix(sub, n, "mRNA").reshape(-1, 2, n)
                on = (matrix(sub, n, "protein") > THRESH).reshape(-1, 2, n)
                rows = []
                for a, b in pairs:
                    rows.append(twin_stats(X[:, :, a], X[:, :, b]) if X[:, :, a].std() and X[:, :, b].std() else dict(z_rho=np.nan, z_rho_s=np.nan, z_rho_Delta=np.nan, h_x=np.nan, h_y=np.nan))
                d = pd.DataFrame(rows)
                row = dict(network=net, rep=rep, division=division, time=t, base_rate=float(y.mean()), sisters_same_state=float((on[:, 0] == on[:, 1]).all(1).mean()), median_h=float(np.nanmedian(np.r_[d.h_x, d.h_y])))
                for q in ("z_rho", "z_rho_s", "z_rho_Delta"):
                    row[f"auprc_x_{q}"] = auprc(y, d[q].to_numpy()) / y.mean()
                    for c in ("edge", "two_step", "far"):
                        row[f"sig_{q}_{c}"] = float((d[q].abs().to_numpy()[cls == c] > 1.96).mean()) if (cls == c).any() else np.nan
                        row[f"median_abs_{q}_{c}"] = float(d[q].abs()[cls == c].median()) if (cls == c).any() else np.nan
                rho, delta = np.nan_to_num(d.z_rho.abs().to_numpy()), np.nan_to_num(d.z_rho_Delta.abs().to_numpy())
                both = (rho > 1.96) & (delta > 1.96)
                row.update(both_significant=int(both.sum()), precision_both=float(y[both].mean()) if both.any() else np.nan, precision_top_z_rho=float(y[np.argsort(-rho)[:both.sum()]].mean()) if both.any() else np.nan)
                scores.append(row)
        if rep == 0:
            rng = np.random.default_rng(0)
            cells = table.iloc[rng.choice(len(table), 2000, replace=False)]
            X = np.log1p(matrix(cells, n, "mRNA"))
            X = X[:, X.std(0) > 0]
            Z = TSNE(n_components=2, perplexity=30, random_state=0, init="pca").fit_transform(X)
            sil = {k: silhouette_score(X, KMeans(k, n_init=3, random_state=0).fit_predict(X)) for k in range(2, 7)}
            k = max(sil, key=sil.get)
            pd.DataFrame(dict(network=net, time=cells.time_step.to_numpy(), tsne_1=Z[:, 0], tsne_2=Z[:, 1], cluster=KMeans(k, n_init=5, random_state=0).fit_predict(X), k=k, silhouette=sil[k])).to_csv(OUT / f"tsne_{net}.csv", index=False)
    pd.DataFrame(traj).to_csv(OUT / f"trajectory_{net}.csv", index=False)
    pd.DataFrame(states).to_csv(OUT / f"states_{net}.csv", index=False)
    pd.DataFrame(scores).to_csv(OUT / f"twin_scores_{net}.csv", index=False)
    print("done", net, flush=True)


def plot():
    nets = list(NETWORKS)
    fig, ax = plt.subplots(2, len(nets), figsize=(3 * len(nets), 6))
    for c, net in enumerate(nets):
        d = pd.read_csv(OUT / f"tsne_{net}.csv")
        s = ax[0, c].scatter(d.tsne_1, d.tsne_2, c=d.time, cmap="viridis", s=3, lw=0, vmin=0, vmax=600)
        ax[0, c].set_title(net.replace("_activation", "").replace("_", " "))
        ax[1, c].scatter(d.tsne_1, d.tsne_2, c=[PAL[i] for i in d.cluster], s=3, lw=0)
        ax[1, c].set_xlabel(f"k={d.k.iloc[0]}, silhouette {d.silhouette.iloc[0]:.2f}")
        for r in (0, 1):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    ax[0, 0].set_ylabel("Time (h)"); ax[1, 0].set_ylabel("KMeans cluster")
    fig.colorbar(s, ax=ax[0, -1], fraction=0.05)
    plt.tight_layout()
    fig.savefig(OUT / "tsne_rule_model.png", dpi=85)


def gene_trajectories(net):
    """Gene means per saved hour and the first cell's trace; awk streams the file, so memory stays small."""
    genes = load_rules(NETWORKS[net])[0]
    means, cells = [], []
    for rep in range(N_REPLICATES):
        path = SIM / net / f"{net}_rep{rep}_before_division.csv"
        header = open(path).readline().strip().split(",")
        cols = [header.index(f"gene_{g + 1}_{q}") + 1 for g in range(len(genes)) for q in ("mRNA", "protein")]
        fields = " ".join(map(str, cols))
        program = f"""BEGIN {{ m = split("{fields}", c, " ") }}
NR == 1 {{ next }}
NR == 2 {{ first = $1 }}
{{ n[$2]++; for (i = 1; i <= m; i++) s[$2, i] += $(c[i])
   if ($1 == first) {{ printf "C,%s", $2; for (i = 1; i <= m; i++) printf ",%s", $(c[i]); printf "\\n" }} }}
END {{ for (t in n) {{ printf "M,%s", t; for (i = 1; i <= m; i++) printf ",%.6f", s[t, i] / n[t]; printf ",%d\\n", n[t] }} }}"""
        out = subprocess.run(["awk", "-F,", program, str(path)], capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            kind, t, *values = line.split(",")
            if kind == "M" and int(values[-1]) != 6000:
                raise ValueError(f"{path}: {values[-1]} cells at {t} h")
            for g, gene in enumerate(genes):
                (means if kind == "M" else cells).append((net, rep, int(float(t)), gene, float(values[2 * g]), float(values[2 * g + 1])))
    columns = ["network", "rep", "time", "gene", "mRNA", "protein"]
    pd.DataFrame(means, columns=columns).sort_values(["rep", "gene", "time"]).to_csv(OUT / f"gene_trajectory_{net}.csv", index=False)
    pd.DataFrame(cells, columns=columns).sort_values(["rep", "gene", "time"]).to_csv(OUT / f"one_cell_trajectory_{net}.csv", index=False)
    print("done", net, flush=True)


def cc_t1_t20(net):
    """rho_dagger_{x->y} = Spearman(x at 1 h, y at 20 h) over 3000 sister pairs, as in the benchmark: last 3000 of the permuted clones, sister 1 at 1 h, sister 2 at 20 h."""
    genes, _, edges = load_rules(NETWORKS[net])
    n = len(genes)
    true_dir = {(a, b) for a, b, _ in edges if a != b}
    true = {frozenset(e) for e in true_dir}
    adj = {i: {j for j in range(n) if frozenset((i, j)) in true} for i in range(n)}
    pairs = list(itertools.combinations(range(n), 2))
    y = np.array([frozenset(p) in true for p in pairs])
    cls = np.array(["edge" if t else ("two_step" if adj[a] & adj[b] else "far") for (a, b), t in zip(pairs, y)])
    ordered = [(a, b) for a in range(n) for b in range(n) if a != b]
    y_dir = np.array([e in true_dir for e in ordered])
    one_way = [e for e in true_dir if e[::-1] not in true_dir]
    rows = []
    for rep in range(N_REPLICATES):
        for division in (200, 600):
            d = read_times(SIM / net / f"{net}_rep{rep}_div{division}_twins.csv", (CC_T1, CC_T2), n)
            across = np.random.default_rng(CC_SEED).permutation(d.clone_id.unique())[3000:]
            left = d[(d.replicate == 1) & (d.time_step == CC_T1)].set_index("clone_id").loc[across]
            right = d[(d.replicate == 2) & (d.time_step == CC_T2)].set_index("clone_id").loc[across]
            R1 = np.column_stack([rankdata(left[f"gene_{g + 1}_mRNA"]) for g in range(n)])
            R2 = np.column_stack([rankdata(right[f"gene_{g + 1}_mRNA"]) for g in range(n)])
            R1 = (R1 - R1.mean(0)) / R1.std(0); R2 = (R2 - R2.mean(0)) / R2.std(0)
            C = R1.T @ R2 / len(across)     # C[x, y] = rho_dagger_{x(1 h) -> y(20 h)}
            cc = np.array([C[a, b] if abs(C[a, b]) >= abs(C[b, a]) else C[b, a] for a, b in pairs])
            row = dict(network=net, rep=rep, division=division, base_rate=float(y.mean()), auprc_x=auprc(y, cc) / y.mean(),
                       base_rate_dir=float(y_dir.mean()), auprc_x_dir=auprc(y_dir, np.array([C[e] for e in ordered])) / y_dir.mean(),
                       direction_correct=float(np.mean([abs(C[e]) > abs(C[e[::-1]]) for e in one_way])) if one_way else np.nan,
                       largest_gene_mean_mRNA_shift=float(np.abs(matrix(right, n, "mRNA").mean(0) - matrix(left, n, "mRNA").mean(0)).max()))
            for c in ("edge", "two_step", "far"):
                row[f"sig_{c}"] = float((np.abs(cc[cls == c]) > 1.96 / np.sqrt(len(across))).mean()) if (cls == c).any() else np.nan
                row[f"median_abs_cc_{c}"] = float(np.median(np.abs(cc[cls == c]))) if (cls == c).any() else np.nan
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / f"cc_t1_t20_{net}.csv", index=False)
    print("done", net, flush=True)


def plot_trajectories():
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.sans-serif": ["Arial"], "font.family": "sans-serif", "mathtext.fontset": "cm",
                         "axes.labelsize": 18, "axes.titlesize": 20, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})
    for path in (ROOT / "code/TwINFER/package/twinfer/plotting/assets/fonts").glob("*.ttf"):
        font_manager.fontManager.addfont(str(path))
    nets = list(NETWORKS)
    for prefix, name, ylabel in (("gene_trajectory", "gene_trajectories_rule_model", "Mean over cells"), ("one_cell_trajectory", "one_cell_trajectories_rule_model", "One cell")):
        fig, ax = plt.subplots(2, len(nets), figsize=(3 * len(nets), 6), sharex=True)
        for c, net in enumerate(nets):
            d = pd.read_csv(OUT / f"{prefix}_{net}.csv")
            if prefix == "gene_trajectory":
                d = d.groupby(["time", "gene"], as_index=False)[["mRNA", "protein"]].mean()     # mean of the 3 replicates
            else:
                d = d[d.rep == 0]
            final = d[d.time == 600].set_index("gene").protein / P_ON
            for gene, g in d.groupby("gene"):
                colour = PAL[0] if final[gene] > 0.5 else PAL[1]
                mrna = g.mRNA if prefix == "gene_trajectory" else g.mRNA.rolling(10, min_periods=1).mean()     # one cell: 10 h average, hourly counts hide the trend
                ax[0, c].plot(g.time, mrna, color=colour, lw=0.8, alpha=0.8)
                ax[1, c].plot(g.time, g.protein / P_ON, color=colour, lw=0.8, alpha=0.8)
            ax[0, c].set_title(net.replace("_activation", "").replace("_", " "))
            ax[1, c].set_xlabel("Time (h)")
            ax[0, c].set_ylim(bottom=0); ax[1, c].set_ylim(bottom=0)
            for r in (0, 1):
                ax[r, c].axvline(200, color="#888888", lw=0.8, ls="--")
                ax[r, c].set_xticks([0, 200, 400, 600])
                ax[r, c].spines[["top", "right"]].set_visible(False)
                ax[r, c].set_facecolor("none")
        ax[0, 0].set_ylabel(f"{ylabel}\nmRNA count" if prefix == "gene_trajectory" else f"{ylabel}\nmRNA, 10 h average"); ax[1, 0].set_ylabel(f"{ylabel}\nprotein / on level")
        plt.tight_layout(rect=(0, 0.07, 1, 1))
        fig.legend(handles=[plt.Line2D([], [], color=PAL[0], label="Protein at 600 h > 0.5 on level"), plt.Line2D([], [], color=PAL[1], label="Protein at 600 h < 0.5 on level"), plt.Line2D([], [], color="#888888", ls="--", label="200 h")], frameon=False, loc="lower center", ncol=3)
        for artist in fig.findobj():
            if hasattr(artist, "set_clip_on"):
                artist.set_clip_on(False)
        fig.savefig(OUT / f"{name}.pdf", format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
        fig.savefig(OUT / f"{name}.png", dpi=85, facecolor="white")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "cc_t1_t20":
        cc_t1_t20(sys.argv[2])
    elif sys.argv[1] == "trajectories":
        gene_trajectories(sys.argv[2])
    elif sys.argv[1] == "plot_trajectories":
        plot_trajectories()
    else:
        plot() if sys.argv[1] == "plot" else analyse(sys.argv[1])
