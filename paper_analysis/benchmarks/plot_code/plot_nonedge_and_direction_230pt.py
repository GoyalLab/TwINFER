"""The figure of plot_nonedge_and_direction.py (left + right panel together) exactly 230 pt wide (synthetic and real): 2 PDFs.
  nonedge    fraction of the correlated non-edge pairs of the SPEARMAN top-k that each call corrects = 1 - (number of correlated non-edge pairs in the call / number in the SPEARMAN top-k) of the same replicate set
             (SPEARMAN is the reference, no bar); calls: TwINFER regulation (pairs with scenario 2 or 3) and the top-k of TwINFER and the BEELINE methods
  direction  directed outcomes of the top-k calls of TwINFER, GENIE3, GRNBoost2 and SCODE: true negatives (no-edge pairs with neither orientation called), true both edges inferred (two-sided edge pairs with both called),
             correct direction inferred, no additional edge (one-sided edge pairs with only the true direction called)
Bars = mean over the 10 replicate sets, dots = each replicate set. Illustrator-editable PDF: Arial, fonttype 42, no clips, transparent, page = exactly 230 pt x 125 pt (no tight bounding box); the x labels of the left panel alternate between two rows so that they stay horizontal.
Inputs  : <plot_data>/<set>_nonedge_correlated_counts_by_replicate.csv (plot_nonedge_correlated_by_replicate.py) and <set>_directed_errors_by_pair_type.csv (plot_directed_errors_by_pair_type.py)
Outputs : final_plots/benchmarks/<set>_network/nonedge_correlated/<set>_nonedge_and_direction_230pt.pdf  (no new plot data: drawn from the csv files above)
Usage   : source env.sh; python plot_nonedge_and_direction_230pt.py
Requires: numpy, pandas, matplotlib
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

import twinfer
# from paper_analysis.benchmarks.compute_spearman_baseline import FIGURE, ROOT      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import FIGURE, ROOT
# from paper_analysis.benchmarks.plot_nonedge_correlated_by_replicate import RNG      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_by_replicate import RNG
# from paper_analysis.benchmarks.plot_nonedge_correlated_paths import SCRATCH      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_paths import SCRATCH

FONTS = __import__("pathlib").Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "mathtext.fontset": "cm", "font.family": "sans-serif", "font.sans-serif": ["Arial"]})

WIDTH_PT = 230
ORDER_LEFT = ["TwINFER regulation", "TwINFER top-k", "GENIE3 top-k", "GRNBoost2 top-k", "PIDC top-k", "PPCOR top-k", "SCODE top-k", "SCSGL top-k"]
ORDER_RIGHT = ["TwINFER", "GENIE3", "GRNBoost2", "SCODE"]
RIGHT = (("true negatives", "#EBCBA5", "no_edge_inferred_rate"), ("true both edges inferred", "#D9964E", "both_directions_inferred_two_sided_rate"),
         ("correct direction inferred, no additional edge", "#A9611F", "strict"))
GREY = "#8C8C8C"


def finish(ax):
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="y", labelsize=4, length=1.5, width=0.4, pad=1.5)          # (the x labels keep the size given where they are set)
    ax.tick_params(axis="x", length=1.5, width=0.4, pad=1.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.4)
    ax.set_facecolor("none")


def bracket(ax, x0, x1, y=-0.2):
    tr = ax.get_xaxis_transform()
    ax.plot([x0, x1], [y, y], color="black", lw=0.4, transform=tr, clip_on=False)
    ax.text((x0 + x1) / 2, y - 0.03, "top-k", transform=tr, ha="center", va="top", fontsize=3.8, color="black")


def main():
    for name, folder in (("synthetic", "synthetic_network"), ("real", "real_network")):
        plot_data = FIGURE / folder / "plot_data"
        out = ROOT / "final_plots" / "benchmarks" / folder / "nonedge_correlated"
        counts = pd.read_csv(plot_data / f"{name}_nonedge_correlated_counts_by_replicate.csv")
        counts = counts[counts.cls == "all"]
        spearman_n = counts[counts.group == "SPEARMAN top-k"].set_index("rep").n
        errors = pd.read_csv(plot_data / f"{name}_directed_errors_by_pair_type.csv")
        errors["strict"] = errors["correct direction inferred"] / errors["one-sided"]
        W, H = WIDTH_PT, 125
        fig = plt.figure(figsize=(W / 72, H / 72))
        a1 = fig.add_axes([25 / W, 0.30, 88 / W, 0.55])
        a2 = fig.add_axes([142 / W, 0.30, 84 / W, 0.55])
        # ---- left: fraction of the SPEARMAN top-k correlated non-edge pairs corrected
        for i, g in enumerate(ORDER_LEFT):
            v = 1 - (counts[counts.group == g].set_index("rep").n / spearman_n).to_numpy()
            a1.bar(i, v.mean(), width=0.7, color=GREY)
            a1.scatter(i + RNG.uniform(-0.15, 0.15, len(v)), v, s=1.0, color="black", linewidths=0, zorder=3)
        a1.set_xticks(range(len(ORDER_LEFT)))
        names = [g.replace(" top-k", "").replace("TwINFER regulation", "TwINFER\nregulation") for g in ORDER_LEFT]
        a1.set_xticklabels([("\n\n" + n) if i % 2 else n for i, n in enumerate(names)], rotation=0, ha="center", fontsize=3.4)      # odd labels two lines lower: horizontal names without overlap
        bracket(a1, 0.6, len(ORDER_LEFT) - 1 + 0.4, y=-0.34)
        # a1.set_ylabel("fraction of SPEARMAN top-k correlated\nnon-edge pairs corrected", fontsize=4.2, color="black", labelpad=1.5)      [2026-11-25 replaced]
        a1.set_ylabel("fraction of co-expression top-k correlated\nnon-edge pairs corrected", fontsize=4.2, color="black", labelpad=1.5)
        # ---- right: directed outcomes of the top-k calls
        w = 0.27
        for k, (lab, colour, col) in enumerate(RIGHT):
            for mi, m in enumerate(ORDER_RIGHT):
                v = errors[errors.method == m][col].to_numpy()
                x = mi + (k - 1) * w
                a2.bar(x, v.mean(), width=w, color=colour, label=lab if mi == 0 else None)
                a2.scatter(x + RNG.uniform(-w / 4, w / 4, len(v)), v, s=1.0, color="black", linewidths=0, zorder=3)
        a2.set_xticks(range(len(ORDER_RIGHT)))
        a2.set_xticklabels(ORDER_RIGHT, rotation=0, ha="center", fontsize=3.8)
        bracket(a2, -0.4, len(ORDER_RIGHT) - 1 + 0.4, y=-0.16)
        a2.set_ylabel("fraction of edge pairs of the type", fontsize=4.2, color="black", labelpad=1.5)
        fig.legend(*a2.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False, fontsize=3.6, handlelength=1.0, columnspacing=1.0)
        for ax in (a1, a2):
            finish(ax)
        for a in fig.findobj():                                                       # no clips / masks (Illustrator-editable)
            if hasattr(a, "set_clip_on"):
                a.set_clip_on(False)
        fig.savefig(out / f"{name}_nonedge_and_direction_230pt.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
        fig.savefig(SCRATCH / f"{name}_nonedge_and_direction_230pt_check.png", dpi=500, facecolor="white")
        plt.close(fig)
        print(name, "ok")


if __name__ == "__main__":
    main()
