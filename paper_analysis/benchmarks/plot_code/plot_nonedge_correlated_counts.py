"""Correlated NON-EDGE pairs (Spearman p < 0.01 on one cell per clone, no ground-truth edge): how many are in each method's top-k, how many survive the TwINFER scenario 2/3 filter; and precision / recall of the TwINFER scenario 2/3 calls against all top-k calls.
One figure for the synthetic and one for the real networks, two panels each.
Left   bars = number of correlated non-edges (split fan-out / cascade / other): all of them; those TwINFER calls scenario 2/3; those in the top-k of TwINFER, of TwINFER restricted to scenario 2/3, and of every other method.
Right  precision (true edges / pairs called) and recall (true edges / all true edges) of the top-k of every method and of TwINFER restricted to scenario 2/3 (the other methods have no scenario).
Pairs are pooled over the 10 replicates (called / correlated if so in at least half of them; scenario = most frequent); k = number of true edges of each run.
Inputs  : <plot_data>/nonedge_correlated_pooled_pairs_<set>_oneclone.csv (nonedge_correlated_pooled.py --one_per_clone)
Outputs : final_plots/benchmarks/<set>_network/nonedge_correlated/<set>_nonedge_correlated_counts.pdf ; plot data <plot_data>/<set>_nonedge_correlated_counts.csv
Usage   : source env.sh; python plot_nonedge_correlated_counts.py
"""
# %% Imports
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

import twinfer
from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import FIGURE, ROOT

# %% Settings
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial"]})
SCRATCH = Path(os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first")) / "test_plots"   # control images
SCRATCH.mkdir(parents=True, exist_ok=True)

METHODS = ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
NAME = {"GRNBOOST2": "GRNBoost2"}
CLASSES = [("fan-out", "#C97B2E"), ("cascade", "#285C9A"), ("other", "#C8C8C8")]


# %% Functions
def main():
    """Command line entry point of the script: correlated NON-EDGE pairs (Spearman p < 0.01 on one cell per clone, no ground-truth edge): how many are in each method's top-k, how many survive the TwINFER scenario 2/3 filter; and precision / recall of the TwINFER scenario 2/3 c"""
    for name, folder in (("synthetic", "synthetic_network"), ("real", "real_network")):
        p = pd.read_csv(FIGURE / folder / "plot_data" / f"nonedge_correlated_pooled_pairs_{name}_oneclone.csv")
        E = int(p.edge.sum())
        c = p[~p.edge & p.correlated]
        s23 = p.scenario.isin([2, 3])
        sets = [("All correlated\nnon-edges", c), ("TwINFER\nscenario 2/3", c[c.scenario.isin([2, 3])]), ("TwINFER\ntop-k", c[c.topk_TwINFER]),
                ("TwINFER top-k\nscenario 2/3", c[c.topk_TwINFER & c.scenario.isin([2, 3])])] + [(NAME.get(m, m) + "\ntop-k", c[c[f"topk_{m}"]]) for m in METHODS]
        rows = [dict(group=g.replace("\n", " "), **{k: int((d["class"] == k).sum()) for k, _ in CLASSES}, total=len(d)) for g, d in sets]
        pr = []
        for g, t in [("TwINFER", p[p.topk_TwINFER]), ("TwINFER\nscenario 2/3", p[p.topk_TwINFER & s23])] + [(NAME.get(m, m), p[p[f"topk_{m}"]]) for m in METHODS]:
            pr.append(dict(method=g.replace("\n", " "), called=len(t), true_edges=int(t.edge.sum()), precision=t.edge.mean(), recall=t.edge.sum() / E, label=g))
        pr = pd.DataFrame(rows).assign(n_true_edges_total=E), pd.DataFrame(pr)
        pr[0].to_csv(FIGURE / folder / "plot_data" / f"{name}_nonedge_correlated_counts.csv", index=False)
        pr[1].drop(columns="label").to_csv(FIGURE / folder / "plot_data" / f"{name}_nonedge_correlated_precision_recall.csv", index=False)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})
        x = list(range(len(sets)))
        bottom = [0] * len(sets)
        for k, col in CLASSES:
            v = [int((d["class"] == k).sum()) for _, d in sets]
            a1.bar(x, v, bottom=bottom, color=col, width=0.7, label=k)
            bottom = [b + w for b, w in zip(bottom, v)]
        for xi, b in zip(x, bottom):
            a1.text(xi, b, str(b), ha="center", va="bottom", fontsize=6)
        a1.set_xticks(x)
        a1.set_xticklabels([g.replace("SPEARMAN", "co-expression") for g, _ in sets], rotation=45, ha="right", fontsize=6)  # 'SPEARMAN' shown as 'co-expression' in every benchmark plot
        a1.set_ylabel("Correlated non-edge pairs", fontsize=7)
        a1.set_title("Correlated, no edge", fontsize=7, loc="left")
        a1.legend(frameon=False, fontsize=6, loc="upper right")
        w = 0.38
        y = list(range(len(pr[1])))
        a2.bar([i - w / 2 for i in y], pr[1].precision, width=w, color="#4FA56B", label="Precision")
        a2.bar([i + w / 2 for i in y], pr[1].recall, width=w, color="#285C9A", label="Recall")
        a2.set_xticks(y)
        a2.set_xticklabels([str(s).replace("SPEARMAN", "co-expression") for s in pr[1].label], rotation=45, ha="right", fontsize=6)  # 'SPEARMAN' shown as 'co-expression' in every benchmark plot
        a2.set_ylim(0, 1.05)
        a2.set_title("Top-k calls vs true edges", fontsize=7, loc="left")
        a2.legend(frameon=False, fontsize=6, loc="upper right", ncol=2)
        for a in (a1, a2):
            a.tick_params(labelsize=6)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
        fig.subplots_adjust(bottom=0.34, wspace=0.28, left=0.08, right=0.99, top=0.9)
        out = ROOT / "final_plots" / "benchmarks" / folder / "nonedge_correlated"
        out.mkdir(parents=True, exist_ok=True)
        for a in fig.findobj():
            if hasattr(a, "set_clip_on"):
                a.set_clip_on(False)
        fig.savefig(out / f"{name}_nonedge_correlated_counts.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
        fig.savefig(SCRATCH / f"{name}_counts_check.png", dpi=200, facecolor="white")
        print(name, E, "true edges"); print(pr[0].to_string(index=False)); print(pr[1].drop(columns="label").round(2).to_string(index=False))


# %% Main
if __name__ == "__main__":
    main()
