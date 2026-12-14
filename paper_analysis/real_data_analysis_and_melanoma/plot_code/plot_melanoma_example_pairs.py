#!/usr/bin/env python3
"""Shared (rho_s) vs unshared (rho_Delta) part of 16 example TF-target pairs in vemurafenib-treated melanoma: ratio bars and scatter (Figure 5).

Figure   : real_data_analysis_and_melanoma (Figure 5).
Produces : melanoma_example_pairs_ratio_bars.pdf (+ .png): per pair the ratio of the larger to the smaller part on a log axis; rho_Delta pairs
           (ratio = |rho_Delta term| / |rho_s|) above, rho_s pairs (|rho_s| / |rho_Delta term|) below, each formula written above its group;
           the value is printed next to each bar.
           melanoma_example_pairs_scatter.pdf (+ .png): |rho_Delta term| (x) vs |rho_s| (y), the same range on both axes, dashed y = x;
           every pair labelled next to its point (no leader lines).
           rho_Delta term = rho_Delta sqrt((1 - h_x)(1 - h_y)) (column U), the unshared part that adds to rho_s to give the co-expression.
           melanoma_example_pairs_scatter_untreated.pdf (+ .png): the same scatter for the same pairs in untreated cells (FM06); marker and colour
           are the group chosen in vemurafenib-treated cells; smaller axis range (all values < 0.06).
Input    : plot_data/melanoma_example_pairs_FM06.csv (untreated), and
           plot_data/melanoma_example_pairs.csv (analysis_code/melanoma_example_pairs/score_example_pairs.py): columns panel ("unshared" =
           rho_Delta pairs, "shared" = rho_s pairs), pair, rho_s, U, ratio. No analysis is done here.
Style    : Illustrator-editable (Arial + Computer Modern math, fonttype 42, no clips/masks, transparent PDF), 0.5 pt lines.
Usage    : python plot_melanoma_example_pairs.py [--plot-data-dir DIR] [--out-dir DIR]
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

matplotlib.use("Agg")
# %% Settings
FONT_DIR = pathlib.Path(__file__).resolve().parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts"   # Arial shipped with the package
for font_file in fm.findSystemFonts(fontpaths=[str(FONT_DIR)]):
    fm.fontManager.addfont(font_file)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"],
                     "mathtext.fontset": "cm", "font.size": 8, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2})

ROOT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
COL = {"unshared": "#ffffbf", "shared": "#fdae61"}
EDGE = "#666666"
GROUP = {"unshared": "unshared pairs", "shared": "shared pairs"}
DELTA_TERM = r"$|\rho_{\Delta}|\sqrt{(1-h_x)(1-h_y)}$"
RATIO = {"unshared": r"unshared pairs:  $\dfrac{|\rho_{\Delta}|\sqrt{(1-h_x)(1-h_y)}}{|\rho_{s}|}$",
         "shared": r"shared pairs:  $\dfrac{|\rho_{s}|}{|\rho_{\Delta}|\sqrt{(1-h_x)(1-h_y)}}$"}   # what each bar is (as a fraction)
LIM = 0.2                                                  # axis maximum of the scatter (both axes)
# hand-placed label offsets (points) and alignment, so that every label sits next to its own point without leader lines
POS = {"AR–IGFBP7": (4, 0, "left"), "TEAD4–RHNO1": (4, 0, "left"), "VDR–SOX4": (0, -6, "center"), "REST–LAMP1": (4, 3, "left"),
       "REST–APEX1": (4, 4, "left"), "AR–CDH19": (4, -2, "left"), "TEAD1–RAB7A": (4, -3, "left"),
       "FOS–HEBP1": (-4, 0, "right"), "VDR–PPT1": (0, 5, "center"), "REST–SPCS3": (0, 5, "center"), "TEAD4–SHB": (4, 0, "left"),
       "AR–DNAAF10": (10, 3, "left"), "REST–PML": (-2, 5, "center"), "VDR–WRAP53": (0, -8, "center"), "AR–FBXO33": (-2, -8, "right"),
       "TEAD1–RAB6A": (2, -8, "left")}
# untreated (FM06): all values are below 0.06, so the scatter has its own (smaller) range; label positions are in data units (x, y, alignment,
# leader line), thin leader lines only where points crowd near the origin
LIM_UNTREATED = 0.065
POS_UNTREATED = {"TEAD4–RHNO1": (-0.0012, 0.0052, "right", True), "VDR–PPT1": (-0.0012, 0.0096, "right", True),
                 "VDR–SOX4": (-0.0012, 0.0150, "right", True), "REST–SPCS3": (-0.0012, 0.0194, "right", True),
                 "REST–PML": (0.0142, 0.0180, "left", False), "REST–APEX1": (0.0170, 0.0108, "left", True),
                 "VDR–WRAP53": (0.0293, 0.0166, "left", False), "REST–LAMP1": (0.0300, 0.0315, "left", False),
                 "FOS–HEBP1": (0.0104, 0.0430, "left", False), "TEAD1–RAB6A": (0.0571, 0.0213, "center", False),
                 "AR–FBXO33": (0.0262, 0.0082, "left", True), "TEAD4–SHB": (0.0275, 0.0041, "left", True),
                 "TEAD1–RAB7A": (0.0270, 0.0002, "left", True), "AR–DNAAF10": (0.0215, -0.0058, "left", True),
                 "AR–IGFBP7": (0.0075, -0.0090, "left", True), "AR–CDH19": (0.0025, -0.0090, "right", True)}


# %% Functions
def save(fig, out_dir, name):
    """Save ``fig`` as a transparent PDF without clip paths (Illustrator-editable) and as a PNG next to it, and print the path."""
    for art in fig.findobj():
        if hasattr(art, "set_clip_on"):
            art.set_clip_on(False)
    f = os.path.join(out_dir, name + ".pdf")
    fig.savefig(f, format="pdf", facecolor="none", edgecolor="none", transparent=True, bbox_inches="tight")
    fig.savefig(f.replace(".pdf", ".png"), dpi=200, facecolor="white", bbox_inches="tight")
    print("wrote", f)


def ratio_bars(T, out_dir):
    """Bar plot (log axis) of the ratio of the larger to the smaller part of each example pair: |U / rho_s| for the unshared pairs and |rho_s / U| for the shared pairs, each group with its fraction above it."""
    D = pd.concat([T[T.panel == "unshared"], T[T.panel == "shared"]]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(2.6, 3.7))
    y = np.arange(len(D)) + 1.6 + np.where(D.panel == "shared", 2.2, 0)   # room above each group for its fraction
    ax.barh(y, D.ratio - 1, left=1, color=[COL[p] for p in D.panel], edgecolor=EDGE, lw=0.5, height=0.75)   # bars start at 1 (log axis; no clipping)
    for yi, v in zip(y, D.ratio):
        ax.text(v * 1.08, yi, f"×{v:.0f}" if v >= 10 else f"×{v:.1f}", va="center", fontsize=6)
    ax.set_yticks(y)
    ax.set_yticklabels(D.pair, fontsize=7, style="italic")
    ax.set_ylim(y.max() + 0.6, -0.6)
    ax.set_xscale("log")
    ax.set_xlim(1, 600)
    ax.axvline(1, color="black", lw=0.5)
    ax.set_xlabel("ratio")
    for p in ("unshared", "shared"):
        ax.text(600, y[D.panel == p].min() - 1.45, RATIO[p], ha="right", va="center", fontsize=6.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, out_dir, "melanoma_example_pairs_ratio_bars")


def scatter(T, out_dir, lim=LIM, low=-0.012, ticks=(0, 0.05, 0.1, 0.15, 0.2), name="melanoma_example_pairs_scatter", pos=None,
            legend_at=(0.0, 0.25), x_low=None):
    """Scatter of |unshared| against |shared| correlation of the example pairs with the diagonal; the two groups differ in marker and colour."""
    A = T.assign(x=T.U.abs(), y=T.rho_s.abs())
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    ax.plot([0, lim], [0, lim], color="#888888", lw=0.5, ls=(0, (3, 3)), zorder=0)
    for p, marker in (("unshared", "o"), ("shared", "s")):
        s = A[A.panel == p]
        ax.scatter(s.x, s.y, s=22, marker=marker, color=COL[p], edgecolor=EDGE, lw=0.5, label=GROUP[p], zorder=3)
    ax.set_xlim(low if x_low is None else x_low, lim)
    ax.set_ylim(low, lim)
    ax.set_aspect("equal")
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    for x, yv, lab in zip(A.x, A.y, A.pair):
        if pos is None:
            dx, dy, ha = POS[lab]
            ax.annotate(lab, (x, yv), xytext=(dx, dy), textcoords="offset points", fontsize=5, style="italic", ha=ha, va="center")
        else:
            tx, ty, ha, line = pos[lab]
            ax.annotate(lab, (x, yv), xytext=(tx, ty), textcoords="data", fontsize=5, style="italic", ha=ha, va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.3, color="#999999", shrinkA=0.5, shrinkB=3) if line else None)
    ax.set_xlabel(DELTA_TERM)
    ax.set_ylabel(r"$|\rho_{s}|$")
    ax.legend(frameon=False, fontsize=6, loc="center left", bbox_to_anchor=legend_at)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, out_dir, name)


# %% Main
if __name__ == "__main__":
    figure_data = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma")
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "final_plots", "real_data_analysis_and_melanoma", "example_pairs_fm01"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    T = pd.read_csv(os.path.join(args.plot_data_dir, "melanoma_example_pairs.csv"))
    assert set(T.pair) == set(POS), "label positions do not match the pairs"
    ratio_bars(T, args.out_dir)
    scatter(T, args.out_dir)
    U = pd.read_csv(os.path.join(args.plot_data_dir, "melanoma_example_pairs_FM06.csv"))     # the same pairs in untreated cells
    assert set(U.pair) == set(POS_UNTREATED), "label positions do not match the pairs"
    scatter(U, args.out_dir, lim=LIM_UNTREATED, ticks=(0, 0.02, 0.04, 0.06), name="melanoma_example_pairs_scatter_untreated",
            pos=POS_UNTREATED, legend_at=(0.62, 0.82), x_low=-0.019)
