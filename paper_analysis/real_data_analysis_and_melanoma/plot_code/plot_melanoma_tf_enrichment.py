#!/usr/bin/env python3
"""TF enrichment of the top-1000 melanoma TF-target pair lists: butterfly (unshared | TF | shared) and co-expression bars (Figure 5).

Figure   : real_data_analysis_and_melanoma (Figure 5).
Produces : tf_enrichment_butterfly_unshared_shared_genefilter_nocap.pdf (+ .png), 370 pt wide: per dataset (vemurafenib-treated,
           untreated) the unshared enrichment to the left of the TF names and the shared enrichment to the right; one x axis for all
           four panels (up to 1.25 x the largest value), value printed next to each bar, dashed line at 1 (= as expected).
           tf_enrichment_coexpression_genefilter_nocap.pdf (+ .png), 0.62 x 7.5 in wide: per dataset the 10 TFs with the largest
           co-expression enrichment.
           Enrichment = observed / detection-matched expected pairs of the TF in the list (see build_pair_lists.py).
Input    : plot_data/melanoma_tf_butterfly.csv     columns dataset, row, TF, unshared, shared
           plot_data/melanoma_tf_coexpression.csv  columns dataset, row, TF, coexpression
           (analysis_code/melanoma_tf_enrichment_gsea/build_pair_lists.py). No analysis is done here; rows are drawn in the given order.
Style    : Illustrator-editable (Arial + Computer Modern math, fonttype 42, no clips/masks, transparent PDF), 0.5 pt lines.
Usage    : python plot_melanoma_tf_enrichment.py [--plot-data-dir DIR] [--out-dir DIR]
Requires : matplotlib, numpy, pandas.
"""
# %% Imports
import sys
import argparse
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.ticker import MaxNLocator

matplotlib.use("Agg")
# %% Settings
FONT_DIR = pathlib.Path(__file__).resolve().parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts"   # Arial shipped with the package
for font_file in fm.findSystemFonts(fontpaths=[str(FONT_DIR)]):
    fm.fontManager.addfont(font_file)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"],
                     "mathtext.fontset": "cm", "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 6, "ytick.labelsize": 8,
                     "axes.linewidth": 0.5, "hatch.linewidth": 0.5, "hatch.color": "#666666", "xtick.major.width": 0.5, "xtick.major.size": 2,
                     "xtick.major.pad": 1.5})

ROOT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
PANELS = (("FM01", "vemurafenib-treated"), ("FM06", "untreated"))
PAL = {"unshared": "#ffffbf", "shared": "#fdae61", "coexpression": "#2b83ba"}
EDGE = "#666666"
W = 7.5                                                   # inches (540 pt row)
MS = 8.6                                                  # size of the math titles: subscripts are 0.7 x, so they stay >= 6 pt
TITLE = {"unshared": r"unshared $|z_{\rho_{\Delta}}|$", "shared": r"shared $|z_{\rho_{s}}|$", "coexpression": r"co-expression $|z_{\rho}|$"}


# %% Functions
def save(fig, out_dir, name):
    """Save ``fig`` as a transparent PDF without clip paths (Illustrator-editable) and as a PNG next to it, and print the path."""
    for art in fig.findobj():
        if hasattr(art, "set_clip_on"):
            art.set_clip_on(False)
    f = os.path.join(out_dir, name + ".pdf")
    fig.savefig(f, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    fig.savefig(f.replace(".pdf", ".png"), dpi=200, facecolor="white")
    print("wrote", f)


def bars(ax, y, values, kind, xmax, left):
    """Horizontal bars of one list; the value is printed next to each bar (not for bars < 0.05)."""
    ax.barh(y, values, height=0.74, color=PAL[kind], edgecolor=EDGE, lw=0.5)
    for yi, v in zip(y, values):
        if v >= 0.05:
            ax.text(v + xmax * 0.02, yi, f"{v:.0f}" if v >= 10 else f"{v:.1f}", va="center", ha="right" if left else "left", fontsize=6, color="black")
    ax.axvline(1, color="#888888", lw=0.5, ls=(0, (3, 3)), zorder=0)
    ax.set_yticks([])
    ax.set_facecolor("none")
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["right" if left else "left"].set_visible(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax.set_xlim(xmax, 0) if left else ax.set_xlim(0, xmax)


# %% Run
LOG_MIN, LOG_MAX = 0.1, 400  # log axis of the butterfly (enrichment 0.2-127 in the data)


def bars_log(ax, y, values, kind, left):
    """"log-scale so that both remain the same scale" Bars on a log axis starting at 1 (= as expected): enrichment > 1
    grows outward, < 1 inward; 0 (TF absent from the list) has no bar. The value is printed beyond the bar end (or beyond 1 for < 1)."""
    v = np.asarray(values, float)
    has = v > 0
    ax.barh(y[has], v[has] - 1, left=1, height=0.74, color=PAL[kind], edgecolor=EDGE, lw=0.5)
    for yi, vi in zip(y[has], v[has]):
        ax.text(max(vi, 1) * 1.15, yi, f"{vi:.0f}" if vi >= 10 else f"{vi:.1f}", va="center", ha="right" if left else "left", fontsize=6, color="black")
    ax.axvline(1, color="#888888", lw=0.5, ls=(0, (3, 3)), zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(LOG_MAX, LOG_MIN) if left else ax.set_xlim(LOG_MIN, LOG_MAX)
    ax.set_xticks([0.1, 1, 10, 100])
    ax.set_xticklabels(["0.1", "1", "10", "100"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks([])
    ax.set_facecolor("none")
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["right" if left else "left"].set_visible(True)


def butterfly(d, out_dir):
    """Butterfly plot of the TF enrichment: unshared bars to the left and shared bars to the right of the TF names, one block per dataset (log axis)."""
    n = int(d.groupby("dataset").row.max().max()) + 1
    fig = plt.figure(figsize=(314 / 72, 0.15 * n + 0.61))
    gs = fig.add_gridspec(1, 7, width_ratios=[1, 0.66, 1, 0.1, 1, 0.66, 1], wspace=0, left=0.005, right=0.995,
                          top=1 - 0.36 / fig.get_figheight(), bottom=0.38 / fig.get_figheight())
    for k, (ds, label) in enumerate(PANELS):
        s = d[d.dataset == ds].sort_values("row")
        y = s.row.to_numpy()
        au, al, as_ = (fig.add_subplot(gs[0, 4 * k + j]) for j in range(3))
        bars_log(au, y, s.unshared.to_numpy(float), "unshared", True)
        bars_log(as_, y, s.shared.to_numpy(float), "shared", False)
        al.axis("off")
        for yi, tf in zip(y, s.TF):
            al.text(0.5, yi, tf, ha="center", va="center", fontsize=8, style="italic")
        for a in (au, al, as_):
            a.set_ylim(n - 0.5, -0.5)
        au.set_title(TITLE["unshared"], fontsize=MS, pad=2)
        as_.set_title(TITLE["shared"], fontsize=MS, pad=2)
        au.set_xlabel("pair enrichment")
        as_.set_xlabel("pair enrichment")
        fig.text((au.get_position().x0 + as_.get_position().x1) / 2, 1 - 0.02 / fig.get_figheight(), label, ha="center", va="top", fontsize=8, fontweight="bold")
    save(fig, out_dir, "tf_enrichment_butterfly_unshared_shared_genefilter_nocap")


def coexpression(d, out_dir):
    """Bar plot of the co-expression enrichment of each TF for both datasets."""
    n = int(d.groupby("dataset").row.max().max()) + 1
    xmax = float(np.nanmax(d.coexpression.to_numpy(float))) * 1.3
    fig = plt.figure(figsize=(W * 0.62, 0.15 * n + 0.75))
    gs = fig.add_gridspec(1, 5, width_ratios=[0.5, 1, 0.3, 0.5, 1], wspace=0, left=0.005, right=0.995,
                          top=1 - 0.5 / fig.get_figheight(), bottom=0.38 / fig.get_figheight())
    for k, (ds, label) in enumerate(PANELS):
        s = d[d.dataset == ds].sort_values("row")
        y = s.row.to_numpy()
        al, ac = fig.add_subplot(gs[0, 3 * k]), fig.add_subplot(gs[0, 3 * k + 1])
        bars(ac, y, s.coexpression.to_numpy(float), "coexpression", xmax, False)
        al.axis("off")
        for yi, tf in zip(y, s.TF):
            al.text(0.9, yi, tf, ha="right", va="center", fontsize=8, style="italic")
        for a in (al, ac):
            a.set_ylim(n - 0.5, -0.5)
        ac.set_title(TITLE["coexpression"], fontsize=MS)
        ac.set_xlabel("pair enrichment")
        fig.text((al.get_position().x0 + ac.get_position().x1) / 2, 1 - 0.02 / fig.get_figheight(), label, ha="center", va="top", fontsize=8, fontweight="bold")
    save(fig, out_dir, "tf_enrichment_coexpression_genefilter_nocap")


# %% Main
if __name__ == "__main__":
    figure_data = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma")
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "final_plots", "real_data_analysis_and_melanoma", "tf_enrichment_fm01_fm06"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    butterfly(pd.read_csv(os.path.join(args.plot_data_dir, "melanoma_tf_butterfly.csv")), args.out_dir)
    coexpression(pd.read_csv(os.path.join(args.plot_data_dir, "melanoma_tf_coexpression.csv")), args.out_dir)
