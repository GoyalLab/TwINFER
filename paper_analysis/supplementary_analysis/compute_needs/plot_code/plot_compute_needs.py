"""Supplementary figure: CPU time of the eight methods against the number of genes and against the number of cells.

Left: 24,000 cells. Right: 6 genes. Lines are means over three simulations, dots the single simulations. All axes are logarithmic.

Input     <data>/plot_data/compute_needs.csv    written by measure_compute_needs.py collect
Output    final_plots/supplementary_analysis/compute_needs/compute_needs_cpu_time.pdf
          <data>/plot_data/compute_needs_cpu_time_means.csv    plotted means
Example   source env.sh; python3 plot_compute_needs.py
"""
# %% Imports
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from paper_analysis.benchmarks.plot_code.plot_radar_metric_means import COLOR
from paper_analysis.plot_helpers import figure_style as fs
from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
DATA = ROOT / "final_figure_data/supplementary_analysis/compute_needs/plot_data"
OUT = ROOT / "final_plots/supplementary_analysis/compute_needs"
NAME = {"GENIE3_JITTER": "GENIE3 (jitter)", "GRNBOOST2": "GRNBoost2", "SPEARMAN": "co-expression"}
CELLS, GENES = 24000, 6                                                        # fixed number of cells (left) and genes (right)
TIMES = {1: "1 s", 10: "10 s", 60: "1 min", 600: "10 min", 3600: "1 h"}
LIMITS = (0.7, 20000)
LINE = 0.5
WIDTH, HEIGHT, BOTTOM = 88.0, 110.0, 50.0                                      # panel size and bottom margin in pt
LEFTS, PAGE = (40.0, 172.0), (268.0, 166.0)                                    # left edges of the panels and page size in pt
LEGEND = ["TwINFER", "SCODE", "GENIE3_JITTER", "SCSGL", "PIDC", "GRNBOOST2", "PPCOR", "SPEARMAN"]    # legend order, row by row


# %% Functions
def legend(fig):
    """Legend of the methods in two rows below the panels."""
    ncol = len(LEGEND) // 2
    order = [LEGEND[row * ncol + col] for col in range(ncol) for row in range(2)]    # matplotlib fills the legend column by column
    handles = [Line2D([], [], color=COLOR[m], lw=1.4 if m == "TwINFER" else 0.8, marker="o", ms=2, mew=0, label=NAME.get(m, m)) for m in order]
    box = fig.legend(handles=handles, ncol=ncol, loc="lower center", bbox_to_anchor=(0.5, 2 / PAGE[1]), frameon=False, fontsize=6,
                     handlelength=1.8, handletextpad=0.5, columnspacing=1.6, labelspacing=0.4, borderpad=0, borderaxespad=0)
    for text, m in zip(box.get_texts(), order):
        text.set_fontweight("bold" if m == "TwINFER" else "normal")


def panel(ax, d, x, ticks, xlabel):
    """One line per method; returns the plotted means."""
    means = d.groupby(["method", x]).cpu_seconds.mean().unstack(x)
    for m in means.index:
        main = m == "TwINFER"
        ax.plot(means.columns, means.loc[m], color=COLOR[m], lw=1.4 if main else 0.8, zorder=4 if main else 3)
        s = d[d.method == m]
        ax.scatter(s[x], s.cpu_seconds, s=4, color=COLOR[m], linewidths=0, zorder=5 if main else 3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(ticks[0] / 1.15, ticks[-1] * 1.15)
    ax.set_ylim(*LIMITS)
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.set_yticks(list(TIMES), list(TIMES.values()))
    ax.minorticks_off()
    ax.set_xlabel(xlabel)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return means


def main():
    """Draw both panels and save the figure and the plotted means."""
    fs.illustrator_style({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": LINE, "xtick.major.width": LINE, "ytick.major.width": LINE,
                          "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2})
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(DATA / "compute_needs.csv")
    fig = plt.figure(figsize=(PAGE[0] / 72, PAGE[1] / 72))
    left, right = (fig.add_axes([x / PAGE[0], BOTTOM / PAGE[1], WIDTH / PAGE[0], HEIGHT / PAGE[1]]) for x in LEFTS)
    by_genes = panel(left, d[d.cells == CELLS], "genes", [3, 6, 10, 36], "genes")
    by_cells = panel(right, d[d.genes == GENES], "cells", [3000, 6000, 12000, 24000], "cells")
    left.set_ylabel("CPU time")
    right.set_ylabel("CPU time")
    right.set_xticks([3000, 6000, 12000, 24000], ["3k", "6k", "12k", "24k"])
    pd.concat({"genes (24,000 cells)": by_genes.stack(), "cells (6 genes)": by_cells.stack()}, names=["panel", "method", "x"]).rename("mean_cpu_seconds").to_csv(DATA / "compute_needs_cpu_time_means.csv")
    legend(fig)
    for ax in (left, right):
        ax.set_facecolor("none")
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(OUT / "compute_needs_cpu_time.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


# %% Main
if __name__ == "__main__":
    main()
