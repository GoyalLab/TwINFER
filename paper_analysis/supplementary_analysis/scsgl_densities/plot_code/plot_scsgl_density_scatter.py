"""Scatter plots: SCSGL edge recovery of every network with the default densities (0.45, 0.45; x) and with the
densities from the resampling approach of the scSGL paper (y; named in its section 3.3).
Produces : scsgl_scatter_{real,synthetic}_{same_time,two_time_points}.pdf, in
           final_plots/supplementary_analysis/scsgl_densities.
           and scsgl_scatter_*_topk_f1.pdf: the same with top-k F1 (k = number of true edges, ties kept).
Input    : scsgl_density_scatter_plot_data.csv (make_scatter_plot_data.py); one point = one network (mean over
           replicates), AUPRC × base rate = AUPRC divided by the base rate, 1 = chance (same_time: undirected
           pairs; two_time_points: directed pairs).
Marks    : blue = both settings ran (number in blue); open grey circles below the dotted line = the resampling
           approach failed in every replicate (only the x value has a meaning); dashed line = equal scores.
Usage    : source env.sh; python3 plot_scsgl_density_scatter.py"""

import os
import pathlib
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

P = pathlib.Path(os.environ["TWINFER_PROJECT_ROOT"])
DATA = P / "final_figure_data/supplementary_analysis/scsgl_densities/plot_data"
OUT = P / "final_plots/supplementary_analysis/scsgl_densities"
sys.dont_write_bytecode = True
from paper_analysis.plot_helpers import figure_style as fs

WIDTH_PT, LINE, LOW, HIGH, STRIP = 105.6, 0.5, 0.0, 4.7, 0.25
fs.illustrator_style(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 6,
        "axes.linewidth": LINE,
        "xtick.major.width": LINE,
        "ytick.major.width": LINE,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "axes.labelpad": 2,
    }
)
D = pd.read_csv(DATA / "scsgl_density_scatter_plot_data.csv")
for (group, design), d in D.groupby(["network_set", "time_points"]):
    ran, failed = d[d.replicates_ran > 0], d[d.replicates_ran == 0]
    assert (
        d[["auprc_over_base_default", "auprc_over_base_procedure"]].max().max() < HIGH
        and ran.auprc_over_base_procedure.min() > 2 * STRIP
    )
    fig, ax = plt.subplots()
    ax.set_facecolor("none")
    ax.plot([2 * STRIP, HIGH], [2 * STRIP, HIGH], color="grey", lw=LINE, ls=(0, (4, 3)), zorder=0)
    ax.axhline(2 * STRIP, color="grey", lw=LINE, ls=(0, (1, 2)), zorder=0)
    ax.scatter(
        ran.auprc_over_base_default,
        ran.auprc_over_base_procedure,
        s=5,
        color="#0274b3",
        linewidths=0,
        zorder=3,
    )
    b = ax.scatter(
        failed.auprc_over_base_default,
        [STRIP] * len(failed),
        s=5,
        facecolors="none",
        edgecolors="grey",
        linewidths=LINE,
        zorder=3,
    )
    ax.set_xlim(LOW, HIGH)
    ax.set_ylim(LOW, HIGH)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_yticks([1, 2, 3, 4])
    ax.set_xlabel("AUPRC × base rate,\ndefault densities")
    ax.set_ylabel("AUPRC × base rate,\nresampling approach")
    ax.text(
        0.05,
        0.95,
        f"$n$ = {len(ran)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color="#0274b3",
    )
    leg = ax.legend(
        [b],
        [f"resampling failed ($n$ = {len(failed)})"],
        loc="upper left",
        frameon=False,
        borderpad=0,
        borderaxespad=0,
        handlelength=1,
        handletextpad=0.4,
        labelspacing=0.3,
    )
    fs.save_fixed_width(
        fig, ax, str(OUT / f"scsgl_scatter_{group.lower()}_{design}.pdf"), WIDTH_PT, 6, below=leg
    )

for (group, design), d in D.groupby(["network_set", "time_points"]):  # top-k F1
    ran, failed = d[d.replicates_ran > 0], d[d.replicates_ran == 0]
    fig, ax = plt.subplots()
    ax.set_facecolor("none")
    ax.plot([0, 1], [0, 1], color="grey", lw=LINE, ls=(0, (4, 3)), zorder=0)
    ax.axhline(-0.05, color="grey", lw=LINE, ls=(0, (1, 2)), zorder=0)
    ax.scatter(ran.topk_f1_default, ran.topk_f1_procedure, s=5, color="#0274b3", linewidths=0, zorder=3)
    b = ax.scatter(
        failed.topk_f1_default,
        [-0.11] * len(failed),
        s=5,
        facecolors="none",
        edgecolors="grey",
        linewidths=LINE,
        zorder=3,
    )
    ax.set_xlim(-0.17, 1.05)
    ax.set_ylim(-0.17, 1.05)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("top-k F1,\ndefault densities")
    ax.set_ylabel("top-k F1,\nresampling")
    ax.text(
        0.05,
        0.95,
        f"$n$ = {len(ran)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color="#0274b3",
    )
    leg = ax.legend(
        [b],
        [f"failed ($n$ = {len(failed)})"],
        loc="upper left",
        frameon=False,
        borderpad=0,
        borderaxespad=0,
        handlelength=1,
        handletextpad=0.4,
        labelspacing=0.3,
    )
    fs.save_fixed_width(
        fig, ax, str(OUT / f"scsgl_scatter_{group.lower()}_{design}_topk_f1.pdf"), WIDTH_PT, 6, below=leg
    )
