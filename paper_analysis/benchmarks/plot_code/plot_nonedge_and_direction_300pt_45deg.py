"""plot_nonedge_and_direction_230pt.py, 300 pt wide, with x labels at 45 degrees and every text at 6 pt (same data, bars, colours and dots; 2 PDFs, synthetic and real).
  left   fraction of the co-expression false-positive pairs (correlated non-edge pairs of the SPEARMAN top-k) that each call corrects = 1 - (number in the call / number in the SPEARMAN top-k), same replicate set;
         calls: TwINFER regulation (pairs with scenario 2 or 3) and the top-k of TwINFER and the BEELINE methods
  right  directed outcomes of the top-k calls of TwINFER, GENIE3, GRNBoost2 and SCODE: true negatives, true both edges inferred, correct direction inferred, no additional edge
Bars = mean over the 10 replicate sets, dots = each replicate set. Page exactly 300 x 150 pt (wider and taller than the 230pt version: rotated labels), no legend. Illustrator-editable: Arial, fonttype 42, no clips, transparent.
Inputs  : <plot_data>/<set>_nonedge_correlated_counts_by_replicate.csv and <set>_directed_errors_by_pair_type.csv   (as plot_nonedge_and_direction_230pt.py)
Outputs : final_plots/benchmarks/<set>_network/nonedge_correlated/<set>_nonedge_and_direction_300pt_45deg.pdf  (no new plot data)
Usage   : source env.sh; python plot_nonedge_and_direction_300pt_45deg.py [--png_check DIR]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# from paper_analysis.benchmarks.plot_nonedge_and_direction_230pt import GREY, ORDER_LEFT, ORDER_RIGHT, RIGHT      # also registers Arial / fonttype 42      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_and_direction_230pt import GREY, ORDER_LEFT, ORDER_RIGHT, RIGHT      # also registers Arial / fonttype 42
# from paper_analysis.benchmarks.compute_spearman_baseline import FIGURE, ROOT      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import FIGURE, ROOT
# from paper_analysis.benchmarks.plot_nonedge_correlated_by_replicate import RNG      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_by_replicate import RNG

FONT = 6
W, H = 300.0, 150.0                                      # page in pt [2026-11-15: 230 -> 300 pt wide; no legend]
BOTTOM, HEIGHT = 62.0, 80.0                              # axes bottom and height in pt (rotated labels + top-k bracket below)


def finish(ax):
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="both", labelsize=FONT, length=1.5, width=0.4, pad=1.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.4)
    ax.set_facecolor("none")


def rotated(ax, labels):
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=FONT)


def bracket(ax, x0, x1, y):
    tr = ax.get_xaxis_transform()
    ax.plot([x0, x1], [y, y], color="black", lw=0.4, transform=tr, clip_on=False)
    ax.text((x0 + x1) / 2, y - 0.03, "top-k", transform=tr, ha="center", va="top", fontsize=FONT, color="black")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--png_check", default=None, help="optional folder for a png per set (for looking only)")
    args = parser.parse_args()
    for name, folder in (("synthetic", "synthetic_network"), ("real", "real_network")):
        plot_data = FIGURE / folder / "plot_data"
        out = ROOT / "final_plots" / "benchmarks" / folder / "nonedge_correlated"
        counts = pd.read_csv(plot_data / f"{name}_nonedge_correlated_counts_by_replicate.csv")
        counts = counts[counts.cls == "all"]
        spearman_n = counts[counts.group == "SPEARMAN top-k"].set_index("rep").n
        errors = pd.read_csv(plot_data / f"{name}_directed_errors_by_pair_type.csv")
        errors["strict"] = errors["correct direction inferred"] / errors["one-sided"]
        fig = plt.figure(figsize=(W / 72, H / 72))
        a1 = fig.add_axes([34 / W, BOTTOM / H, 128 / W, HEIGHT / H])
        a2 = fig.add_axes([200 / W, BOTTOM / H, 96 / W, HEIGHT / H])
        for i, g in enumerate(ORDER_LEFT):
            v = 1 - (counts[counts.group == g].set_index("rep").n / spearman_n).to_numpy()
            a1.bar(i, v.mean(), width=0.7, color=GREY)
            a1.scatter(i + RNG.uniform(-0.15, 0.15, len(v)), v, s=1.0, color="black", linewidths=0, zorder=3)
        rotated(a1, [g.replace(" top-k", "") for g in ORDER_LEFT])
        bracket(a1, 0.6, len(ORDER_LEFT) - 1 + 0.4, y=-0.62)
        a1.set_ylabel("fraction of co-expression\nfalse-positive pairs corrected", fontsize=FONT, color="black", labelpad=1.5)
        w = 0.27
        for k, (lab, colour, col) in enumerate(RIGHT):
            for mi, m in enumerate(ORDER_RIGHT):
                v = errors[errors.method == m][col].to_numpy()
                x = mi + (k - 1) * w
                a2.bar(x, v.mean(), width=w, color=colour, label=lab if mi == 0 else None)
                a2.scatter(x + RNG.uniform(-w / 4, w / 4, len(v)), v, s=1.0, color="black", linewidths=0, zorder=3)
        rotated(a2, ORDER_RIGHT)
        bracket(a2, -0.4, len(ORDER_RIGHT) - 1 + 0.4, y=-0.62)      # same height as the left bracket
        a2.set_ylabel("fraction of edge pairs of the type", fontsize=FONT, color="black", labelpad=1.5)
        # fig.legend(*a2.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=1, frameon=False, fontsize=FONT, handlelength=1.0, borderaxespad=0.3)      [2026-11-15 removed: no legend]
        for ax in (a1, a2):
            finish(ax)
        for a in fig.findobj():                                                       # no clips / masks (Illustrator-editable)
            if hasattr(a, "set_clip_on"):
                a.set_clip_on(False)
        fig.savefig(out / f"{name}_nonedge_and_direction_300pt_45deg.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
        if args.png_check:
            fig.savefig(Path(args.png_check) / f"{name}_nonedge_and_direction_300pt_45deg.png", dpi=400, facecolor="white")
        plt.close(fig)
        print(name, "ok")


if __name__ == "__main__":
    main()
