"""Correlated NON-EDGE pairs (Spearman p < 0.01 on one cell per clone, no ground-truth edge in either direction) by class, in the top-k of each method and after the TwINFER scenario filter; precision / recall of the scenario filter.
Classes (from the signed ground-truth network, self-loops ignored; first match):
  fan-out   the two genes share a regulator
  cascade   a directed path of ANY length >= 2 leads from one gene to the other (either direction; a path of 2 steps counts)
  other     neither (fan-in without a path, unconnected)      ; "all" = every correlated non-edge
PDF 1 (counts): grouped bars (not stacked), 3 bars per group = fan-out, cascade, all: all correlated non-edges; the ones TwINFER calls scenario 2/3 (the scenario call is independent of the top-k); in the top-k of TwINFER and of every other method.
PDF 2: precision (true edges / pairs called) and recall (true edges / all true edges) of every method's top-k and of TwINFER's scenario 2/3 calls = all pairs with scenario 2 or 3 (no top-k).
Pairs are pooled over the 10 replicates (top-k / correlated if so in at least half of them; scenario = most frequent); top-k with k = number of true edges of each run.
Inputs  : <plot_data>/nonedge_correlated_pooled_pairs_<set>_oneclone.csv; ground truth as in compute_metrics_undirected_two_time.py (synthetic <input_folder>/<set>/<network>.txt, real <simulation_folder>/<net>/GroundTruthNetwork.csv)
Outputs : final_plots/benchmarks/<set>_network/nonedge_correlated/<set>_nonedge_correlated_counts.pdf and <set>_nonedge_correlated_precision_recall.pdf (no titles; Illustrator-editable) ; plot data <plot_data>/<set>_nonedge_correlated_paths.csv and _paths_precision_recall.csv
Usage   : source env.sh; python plot_nonedge_correlated_paths.py
"""
# %% Imports
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

import twinfer
from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import FIGURE, ROOT

# %% Settings
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "mathtext.fontset": "cm", "font.family": "sans-serif", "font.sans-serif": ["Arial"]})
SCRATCH = Path(os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first")) / "test_plots"   # control images
SCRATCH.mkdir(parents=True, exist_ok=True)
SIM = ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"
METHODS = ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
NAME = {"GRNBOOST2": "GRNBoost2"}


# %% Functions
def bracket(ax, x0, x1, label="top-k", y=-0.17):
    """a bracket under the x tick labels, from x0 to x1 (data units), with one shared label (the methods inside it are all top-k calls)."""
    tr = ax.get_xaxis_transform()
    ax.plot([x0, x1], [y, y], color="black", lw=0.8, transform=tr, clip_on=False)
    ax.text((x0 + x1) / 2, y - 0.03, label, transform=tr, ha="center", va="top", fontsize=6, color="black")


def adjacency(name, set_, network):
    """(genes, A) with A[i, j] = 1 if gene i regulates gene j (no self-loops)."""
    if name == "synthetic":
        m = pd.read_csv(FIGURE / "synthetic_network" / "input_folder" / set_ / f"{network}.txt", header=None).to_numpy()
        genes = [f"gene_{i + 1}" for i in range(len(m))]
        a = (m != 0).astype(int)
    else:
        genes = [f"gene_{i + 1}" for i in range(len(pd.read_csv(SIM / network / "gene_order.txt", sep="\t")))]
        gt = pd.read_csv(SIM / network / "GroundTruthNetwork.csv")
        gt = gt[gt.Gene1 != gt.Gene2]
        idx = {g: i for i, g in enumerate(genes)}
        a = np.zeros((len(genes), len(genes)), int)
        for s, t in zip(gt.Gene1, gt.Gene2):
            a[idx[s], idx[t]] = 1
    np.fill_diagonal(a, 0)
    return genes, a


def classes(name, p):
    """Class of every non-edge pair from the network: common regulator, path through the network, or other."""
    out = {}
    for (set_, network), _ in p.groupby(["set", "network"]):
        genes, a = adjacency(name, set_, network)
        idx = {g: i for i, g in enumerate(genes)}
        reach = a.copy()
        for _ in range(len(genes)):                                   # transitive closure
            reach = ((reach + reach @ a) > 0).astype(int)
        two = (a @ a > 0) | (reach > 0)                               # path of length >= 1; direct edges are excluded below (non-edges only)
        for g1, g2 in p[(p.set == set_) & (p.network == network)][["gene_1", "gene_2"]].itertuples(index=False):
            i, j = idx[g1], idx[g2]
            if (a[:, i] * a[:, j]).sum() > 0:
                c = "fan-out"
            elif reach[i, j] or reach[j, i]:
                c = "cascade"
            else:
                c = "other"
            out[(set_, network, g1, g2)] = c
    return out


def main():
    """Command line entry point of the script: correlated NON-EDGE pairs (Spearman p < 0.01 on one cell per clone, no ground-truth edge in either direction) by class, in the top-k of each method and after the TwINFER scenario filter; precision / recall of the scenario filter."""
    for name, folder in (("synthetic", "synthetic_network"), ("real", "real_network")):
        p = pd.read_csv(FIGURE / folder / "plot_data" / f"nonedge_correlated_pooled_pairs_{name}_oneclone.csv")
        cl = classes(name, p)
        p["path_class"] = [cl[k] for k in zip(p.set, p.network, p.gene_1, p.gene_2)]
        E = int(p.edge.sum())
        c = p[~p.edge & p.correlated]
        s23 = p[p.scenario.isin([2, 3])]
        groups = [("All correlated non-edges", lambda d: d), ("TwINFER regulation", lambda d: d[d.scenario.isin([2, 3])]), ("TwINFER top-k", lambda d: d[d.topk_TwINFER])] \
            + [(NAME.get(m, m) + " top-k", (lambda m: lambda d: d[d[f"topk_{m}"]])(m)) for m in METHODS]
        groups = sorted(groups, key=lambda g: 0 if g[0].startswith("All") else 1 if g[0].startswith("SPEARMAN") else 2)          # SPEARMAN (the correlation baseline) on the extreme left
        panels = [("fan-out", c[c.path_class == "fan-out"]), ("indirect cascade", c[c.path_class == "cascade"]), ("all", c)]
        rows = [dict(panel=pn, group=g.replace("\n", " "), n=len(f(d))) for pn, d in panels for g, f in groups]
        pd.DataFrame(rows).assign(n_true_edges_total=E).to_csv(FIGURE / folder / "plot_data" / f"{name}_nonedge_correlated_paths.csv", index=False)
        pr = []
        for g, t in [("TwINFER", p[p.topk_TwINFER]), ("TwINFER\nregulation", s23)] + [(NAME.get(m, m), p[p[f"topk_{m}"]]) for m in METHODS]:
            pr.append(dict(method=g.replace("\n", " "), called=len(t), true_edges=int(t.edge.sum()), precision=t.edge.mean(), recall=t.edge.sum() / E, label=g))
        pr = sorted(pr, key=lambda r: 0 if r["method"].startswith("SPEARMAN") else 1 if "regulation" in r["method"] else 2)
        pr = pd.DataFrame(pr)
        pr.drop(columns="label").to_csv(FIGURE / folder / "plot_data" / f"{name}_nonedge_correlated_paths_precision_recall.csv", index=False)
        out = ROOT / "final_plots" / "benchmarks" / folder / "nonedge_correlated"
        out.mkdir(parents=True, exist_ok=True)

        def save(fig, stem):
            """Save ``fig`` as a transparent PDF without clip paths and as a check PNG in the scratch folder, with the top and right spines removed, and close it."""
            for a in fig.findobj():                                       # no clips / masks (Illustrator-editable)
                if hasattr(a, "set_clip_on"):
                    a.set_clip_on(False)
            for ax in fig.axes:
                ax.set_facecolor("none")
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)
            fig.savefig(out / f"{name}_{stem}.pdf", format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
            fig.savefig(SCRATCH / f"{name}_{stem}_check.png", dpi=200, bbox_inches="tight", facecolor="white")
            plt.close(fig)

        # PDF 1: correlated non-edge counts, 3 bars (fan-out, cascade, all) per group
        fig, ax = plt.subplots(figsize=(6.6, 2.9))
        w = 0.27
        shade = {"fan-out": "#C97B2E", "indirect cascade": "#285C9A", "all": "#8C8C8C"}
        for k, (pn, d) in enumerate(panels):
            v = [1 - len(f(d)) / len(d) for _, f in groups[1:]]                                      # fraction of the correlated non-edge pairs of the class that the call contains
            xs = np.arange(len(v)) + (k - 1) * w
            ax.bar(xs, v, width=w, color=shade[pn], label=pn)
            for xi, b in zip(xs, v):
                ax.text(xi, b, f"{b:.2f}", ha="center", va="bottom", fontsize=5, rotation=90, color="black")
        ax.set_xticks(range(len(groups) - 1))
        ax.set_xticklabels([g.replace(" top-k", "").replace("TwINFER regulation", "TwINFER\nregulation") for g in [g.replace("SPEARMAN", "co-expression") for g, _ in groups[1:]]], rotation=0, ha="center", fontsize=6)  # 'SPEARMAN' shown as 'co-expression' in every benchmark plot
        bracket(ax, 1.6, len(groups) - 1 - 0.4)
        ax.set_ylabel("fraction of correlated non-edge pairs excluded", fontsize=7, color="black")
        ax.set_ylim(0, 1.15)
        ax.legend(frameon=False, fontsize=6, loc="upper center", ncol=3)
        ax.tick_params(labelsize=6)
        save(fig, "nonedge_correlated_counts")

        # PDF 2: precision / recall of the full top-k calls (TwINFER scenario 2/3: all pairs with scenario 2 or 3)
        fig, ax = plt.subplots(figsize=(6.0, 2.6))
        w = 0.38
        y = np.arange(len(pr))
        ax.bar(y - w / 2, pr.precision, width=w, color="#4FA56B", label="Precision")
        ax.bar(y + w / 2, pr.recall, width=w, color="#285C9A", label="Recall")
        ax.set_xticks(y)
        ax.set_xticklabels([str(s).replace("SPEARMAN", "co-expression") for s in pr.label], rotation=0, ha="center", fontsize=6)  # 'SPEARMAN' shown as 'co-expression' in every benchmark plot
        bracket(ax, 1.6, len(pr) - 1 + 0.4)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Precision / recall", fontsize=7, color="black")
        ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=2)
        ax.tick_params(labelsize=6)
        save(fig, "nonedge_correlated_precision_recall")
        print(name, E, "true edges, correlated non-edges by class:", c.path_class.value_counts().to_dict())


# %% Main
if __name__ == "__main__":
    main()
