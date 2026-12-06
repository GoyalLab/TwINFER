#!/usr/bin/env python3
"""Transcriptomic distance of clonal pairs vs random pairs for hPSC_2timepoint_endo_20261024 (T0, T15, T0 vs T15). NOT FINAL.
Copy of paper_analysis/real_data_analysis_and_melanoma/plot_code/plot_transcriptomic_distance.py; changed: width 150 pt, left margin, font path,
output name, PNG preview, default folders = analysis_data/hPSC_2timepoint_endo_20261024. Original docstring:

Transcriptomic distance of clonal pairs vs random pairs, one narrow panel per dataset (Figure 5).

Figure   : real_data_analysis_and_melanoma (Figure 5).
Produces : transcriptomic_distance_clonal_vs_random.pdf, 365 pt x 1.72 inch, all text 6 pt. Below each dataset label its lineage tracing technology.
           One axis; per dataset a box of clonal pairs and a box of random pairs side by side (distances divided by the dataset's median clonal-pair
           distance, outliers not drawn); above each dataset the two-sided Mann-Whitney
           significance (ns / * / ** / *** / ****) and the number of clonal pairs shown (n; the same number of random pairs).
Input    : plot_data/transcriptomic_distance_pairs.csv.gz    columns panel, pair_type, dist_K, dist_norm
           plot_data/transcriptomic_distance_panels.csv      columns panel, label, technology, n_pairs_plotted, p_value_mannwhitney_two_sided
           (both made by analysis_code/transcriptomic_distance_analysis/build_distance_plot_data.py). No analysis is done here; panel order = row order.
Style    : Illustrator-editable (Arial, fonttype 42, no clips/masks, transparent PDF). Light grey = clonal pairs, grey = random pairs.
Usage    : python plot_transcriptomic_distance.py [--plot-data-dir DIR] [--out-dir DIR]
Requires : matplotlib, seaborn, numpy, pandas (twinfer-code environment).
"""
import argparse
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns                                   # only for despine
from matplotlib import font_manager as fm

matplotlib.use("Agg")                                   # draw to files only, no display needed
FONT_DIR = "/gpfs/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/package/twinfer/plotting/assets/fonts/"   # Arial shipped with the package
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(FONT_DIR + font_file)
FONT = 6                                                # pt, every text of the figure
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": ["Arial"], "font.family": "sans-serif", "svg.fonttype": "none",
                     "mathtext.fontset": "cm", "font.size": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT, "ytick.labelsize": FONT,
                     "legend.fontsize": FONT, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2})

WIDTH_IN, HEIGHT_IN = 150 / 72, 1.72                    # [endo2 copy] 150 pt wide for 3 panels
OFFSET, BOX_WIDTH = 0.21, 0.38                          # clonal box at x - OFFSET, random box at x + OFFSET (one x position per dataset, 1 apart)
COLOURS = {"clonal": "lightgray", "random": "gray"}
LINE_PT = FONT * 1.2                                    # height of one text line (pt)
LEFT, RIGHT, TOP = 0.25, 0.99, 0.92                  # axes position in figure fractions; BOTTOM is computed from the number of label lines
LEGEND = {"clonal": "clonal pairs", "random": "random pairs"}
YLABEL = "Transcriptomic distance\n[median clonal pair distance]"
ROOT = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")


def significance_symbol(p):
    """ns / * / ** / *** / **** for p > 0.05, <= 0.05, <= 0.01, <= 0.001, <= 0.0001."""
    if p > 0.05:
        return "ns"
    for threshold, symbol in ((0.0001, "****"), (0.001, "***"), (0.01, "**"), (0.05, "*")):
        if p <= threshold:
            return symbol


def upper_whisker(values):
    """Q3 + 1.5 IQR capped at the maximum: where the bracket of a panel starts."""
    q1, q3 = np.percentile(values, [25, 75])
    return min(q3 + 1.5 * (q3 - q1), values.max())


if __name__ == "__main__":
    figure_data = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma")
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-data-dir", default=os.path.join(ROOT, "analysis_data", "hPSC_2timepoint_endo_20261024", "plot_data"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "analysis_data", "hPSC_2timepoint_endo_20261024"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    pairs = pd.read_csv(os.path.join(args.plot_data_dir, "transcriptomic_distance_pairs.csv.gz"))
    panels = pd.read_csv(os.path.join(args.plot_data_dir, "transcriptomic_distance_panels.csv"))

    lines = max(str(l).count("\n") + 1 for l in panels["label"])        # dataset label lines (+ 1 line for the technology row)
    bottom = ((lines + 2) * LINE_PT + 8) / (HEIGHT_IN * 72)          # + technology row + one line of the row title below it
    axes_pt = HEIGHT_IN * 72 * (TOP - bottom)                          # axes height in points
    fig, ax = plt.subplots(figsize=(WIDTH_IN, HEIGHT_IN))
    fig.subplots_adjust(left=LEFT, right=RIGHT, bottom=bottom, top=TOP)
    positions = np.arange(len(panels))
    tops = []
    for kind, shift in (("clonal", -OFFSET), ("random", OFFSET)):          # one boxplot call per pair type, all datasets at once
        values = [pairs.loc[(pairs["panel"] == p) & (pairs["pair_type"] == kind), "dist_norm"].to_numpy() for p in panels["panel"]]
        tops.append([upper_whisker(v) for v in values])
        ax.boxplot(values, positions=positions + shift, widths=BOX_WIDTH, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=COLOURS[kind], linewidth=0.5), medianprops=dict(color="k", linewidth=0.5),
                   whiskerprops=dict(linewidth=0.5), capprops=dict(linewidth=0.5))
    tops = np.max(tops, axis=0)
    headroom_pt = 3 + 2 * LINE_PT + 2                                  # bracket tick + symbol + n above the highest whisker
    ymax = tops.max() * 1.03 / (1 - headroom_pt / axes_pt)
    tick = ymax * 2 / axes_pt                                          # 2 pt bracket ticks
    for x, (_, row), top in zip(positions, panels.iterrows(), tops):
        bracket = top * 1.03 + ymax * 1 / axes_pt                      # bracket 1 pt above this dataset's boxes
        ax.plot([x - OFFSET, x - OFFSET, x + OFFSET, x + OFFSET], [bracket, bracket + tick, bracket + tick, bracket], lw=0.5, color="black")
        ax.annotate(significance_symbol(row["p_value_mannwhitney_two_sided"]), (x, bracket + tick), xytext=(0, 0), textcoords="offset points",
                    ha="center", va="bottom", fontsize=FONT)
        ax.annotate(f"n={int(row['n_pairs_plotted']):,}", (x, bracket + tick), xytext=(0, LINE_PT), textcoords="offset points",
                    ha="center", va="bottom", fontsize=FONT)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(l).replace("\\n", "\n") for l in panels["label"]], fontsize=FONT)
    ax.tick_params(axis="x", length=0, pad=2)
    edge = OFFSET + BOX_WIDTH / 2 + 0.05                               # half width of a dataset's pair of boxes + a small pad
    ax.set_xlim(-edge, len(panels) - 1 + edge)                         # no empty margin at the ends: the width is shared equally between the datasets
    ax.set_ylim(0, ymax)
    ax.set_ylabel(YLABEL, labelpad=2)
    # lineage tracing technology: one row below the dataset labels; its row title sits under the y axis, vertically centred on the row
    y_row = -(lines * LINE_PT + 4) / axes_pt                           # axes fraction just below the longest dataset label
    for x, tech in zip(positions, panels["technology"]):
        ax.text(x, y_row, tech, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FONT, style="italic")
    ax.text(-0.012, y_row - 0.5 * LINE_PT / axes_pt, "Lineage\ntracing\ntechnology", transform=ax.transAxes, ha="right", va="center",
            multialignment="center", fontsize=FONT, linespacing=1.2)
    sns.despine(ax=ax, right=True, top=True)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=COLOURS[k], ec="black", lw=0.5) for k in COLOURS]
    ax.legend(handles, [LEGEND[k] for k in COLOURS], loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.2, ncol=2,
              borderaxespad=0.2, columnspacing=1.5)
    for artist in fig.findobj():                         # no clips/masks (Illustrator-editable)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    out = os.path.join(args.out_dir, "endo2_transcriptomic_distance_T0_T15.pdf")
    fig.savefig(out, format="pdf", facecolor="none", edgecolor="none", transparent=True)      # fixed size: no bbox_inches="tight", so the page stays 180 mm wide
    fig.savefig(out.replace(".pdf", "_preview.png"), dpi=300, facecolor="white")      # [endo2 copy] preview for viewing
    print("saved", out)
