"""Bar plot of the calls of every method in its top-k: true edges, correlated non-edges (Spearman p < 0.01, one cell per clone) and other false positives; one plot for the synthetic and one for the real networks.

Pairs are pooled over the 10 replicates (a pair is called if it is in the method's top-k in at least half of the replicates; correlated if Spearman p < 0.01 in at least half), top-k with k = number of true edges of each run.
Extra bar "TwINFER, scenario 2/3": the TwINFER top-k restricted to pairs whose scenario is 2 or 3 (a call only TwINFER has; the other methods have no scenario). Dashed line = number of true edges.
Inputs  : <plot_data>/nonedge_correlated_pooled_pairs_<set>_oneclone.csv   (nonedge_correlated_pooled.py --one_per_clone)
Outputs : final_plots/benchmarks/<set>_network/nonedge_correlated/<set>_nonedge_correlated_bars.pdf ; plot data <plot_data>/<set>_nonedge_correlated_bars.csv
Usage   : source env.sh; python plot_nonedge_correlated_bars.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

import twinfer
# from paper_analysis.benchmarks.compute_spearman_baseline import FIGURE, ROOT      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import FIGURE, ROOT

FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial"]})

METHODS = ["TwINFER", "GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
# LABEL = {"GRNBOOST2": "GRNBoost2", "TwINFER23": "TwINFER\nscenario 2/3"}      [2026-11-25 replaced]
LABEL = {"SPEARMAN": "co-expression", "GRNBOOST2": "GRNBoost2", "TwINFER23": "TwINFER\nscenario 2/3"}      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot
COL = {"true": "#4FA56B", "corr": "#C97B2E", "other": "#C8C8C8"}


def table(p):
    rows = []
    for m in ["TwINFER", "TwINFER23"] + METHODS[1:]:
        t = p[p.topk_TwINFER & p.scenario.isin([2, 3])] if m == "TwINFER23" else p[p[f"topk_{m}"]]
        rows.append(dict(method=m, true_edges=int(t.edge.sum()), false_pos_correlated=int((~t.edge & t.correlated).sum()), false_pos_other=int((~t.edge & ~t.correlated).sum())))
    return pd.DataFrame(rows)


def main():
    for name, folder in (("synthetic", "synthetic_network"), ("real", "real_network")):
        p = pd.read_csv(FIGURE / folder / "plot_data" / f"nonedge_correlated_pooled_pairs_{name}_oneclone.csv")
        t = table(p)
        t.assign(n_true_edges_total=int(p.edge.sum())).to_csv(FIGURE / folder / "plot_data" / f"{name}_nonedge_correlated_bars.csv", index=False)
        fig, ax = plt.subplots(figsize=(3.6, 2.4))
        x = range(len(t))
        ax.bar(x, t.true_edges, color=COL["true"], width=0.7, label="True edges")
        ax.bar(x, t.false_pos_correlated, bottom=t.true_edges, color=COL["corr"], width=0.7, label="False positives: correlated non-edge")
        ax.bar(x, t.false_pos_other, bottom=t.true_edges + t.false_pos_correlated, color=COL["other"], width=0.7, label="False positives: other")
        ax.axhline(p.edge.sum(), color="#8C8C8C", ls=(0, (4, 2)), lw=0.8)
        ax.text(-0.45, p.edge.sum(), f"{int(p.edge.sum())} true edges", ha="left", va="bottom", fontsize=6, color="#555555")
        ax.set_xticks(list(x))
        ax.set_xticklabels([LABEL.get(m, m) for m in t.method], rotation=45, ha="right", fontsize=6)
        ax.set_ylabel("Pairs in top-k (pooled over replicates)", fontsize=7)
        ax.tick_params(labelsize=6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=6, loc="lower right", bbox_to_anchor=(1.0, 1.02))
        fig.subplots_adjust(top=0.72, bottom=0.3)
        out = ROOT / "final_plots" / "benchmarks" / folder / "nonedge_correlated"
        out.mkdir(parents=True, exist_ok=True)
        for a in fig.findobj():
            if hasattr(a, "set_clip_on"):
                a.set_clip_on(False)
        fig.savefig(out / f"{name}_nonedge_correlated_bars.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
        fig.savefig(Path("/gpfs/home/gzu5140/.claude-tmp/claude-2000104/-gpfs-projects-b1255-hzhang-TwINFER-KA/287ee1a0-4f0f-40d0-bcc6-e08ccaee0d3c/scratchpad") / f"{name}_bars_check.png", dpi=200, facecolor="white")
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
