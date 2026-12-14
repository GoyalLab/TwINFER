#!/usr/bin/env python3
"""GSEA NES heatmaps of the melanoma target rankings, horizontal layout (Figure 5).

Figure   : real_data_analysis_and_melanoma (Figure 5).
Produces : gsea_nes_heatmap_hallmark_5pct_common_coexpr_genefilter_horizontal.pdf (+ .png) and the same for melanoma_specific
           (standard preranked GSEA null; see gsea_target_sets.py).
           Gene sets along x (clustered: average linkage, Euclidean distance on NES with NaN = 0; dendrogram on top, set names below),
           rankings as rows grouped by condition (vemurafenib-treated: co-expression, unshared, shared; untreated: the same). Cell colour = NES
           (purple negative - white - brown positive, capped at +-4); stars = BH q within library and ranking (* <= 0.05, ** <= 0.01, *** <= 0.001).
Input    : plot_data/melanoma_gsea_heatmap_<library>.csv (analysis_code/melanoma_tf_enrichment_gsea/gsea_target_sets.py): columns Term, label,
           panel, NES, q, row. No analysis is done here except the clustering of the drawn order.
Style    : Illustrator-editable (Arial, fonttype 42, no clips/masks, transparent PDF), text 6 pt, 0.5 pt lines.
Usage    : python plot_melanoma_gsea_heatmap.py [--plot-data-dir DIR] [--out-dir DIR]
Requires : matplotlib, numpy, pandas, scipy.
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
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage

matplotlib.use("Agg")
# %% Settings
FONT_DIR = pathlib.Path(__file__).resolve().parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts"   # Arial shipped with the package
for font_file in fm.findSystemFonts(fontpaths=[str(FONT_DIR)]):
    fm.fontManager.addfont(font_file)
FS = 6                                                    # pt, every text
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"],
                     "mathtext.fontset": "cm", "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "font.size": FS, "axes.linewidth": 0.5})

ROOT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
LIBRARIES = ("hallmark", "melanoma_specific")
VMAX = 4                                                  # colour cap of NES
CW, RH, DEND, KEY = 9.0, 9.0, 14.0, 22.0                  # cell width, row height, dendrogram height, key band (pt)
RANKING_NAME = {"coexpression": "co-expression", "unshared": "unshared", "shared": "shared"}
GROUP = {"FM01": "vemurafenib-\ntreated", "FM06": "untreated"}
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("purple_brown", ["#4b3f8f", "#9d93c9", "#f7f7f7", "#d6a07a", "#8c3f12"])


# %% Functions
def stars(q):
    """Star label of a q-value: none above 0.05, then *, ** and ***."""
    return "" if not q <= 0.05 else "***" if q <= 0.001 else "**" if q <= 0.01 else "*"


def text_width(texts):
    """Widest rendered width (pt) of these texts at FS."""
    f0 = plt.figure()
    ts = [f0.text(0, 0, t, fontsize=FS, linespacing=1.0) for t in texts]
    f0.canvas.draw()
    w = max(t.get_window_extent().width for t in ts) * 72 / f0.dpi
    plt.close(f0)
    return w


def heatmap(long, out_pdf):
    """Heat map of the NES of every term for each condition and ranking (rows clustered by average linkage, stars for q), saved to ``out_pdf``."""
    panels = [f"{ds}_{r}" for ds in GROUP for r in RANKING_NAME]   # rows: per condition co-expression, unshared, shared
    nes = long.pivot(index="row", columns="panel", values="NES").sort_index()[panels]
    q = long.pivot(index="row", columns="panel", values="q").sort_index()[panels]
    labels = long.drop_duplicates("row").set_index("row").sort_index()["label"].to_numpy()
    zr = linkage(nes.fillna(0).to_numpy(), "average", metric="euclidean")
    rows = leaves_list(zr)
    N, Q, labels = nes.to_numpy()[rows], q.to_numpy()[rows], labels[rows]
    nr, nc = N.shape
    names = [RANKING_NAME[p.split("_", 1)[1]] for p in panels]
    setlab, ranklab, grplab = text_width(labels) + 3, text_width(names) + 3, text_width(GROUP.values()) + 2
    LEFT = grplab + 4 + ranklab
    WPT, HPT = LEFT + nr * CW + 2, KEY + DEND + nc * RH + setlab + 2
    fig = plt.figure(figsize=(WPT / 72, HPT / 72))
    y0 = setlab + 2                                       # bottom of the cells (pt)
    ax = fig.add_axes([LEFT / WPT, y0 / HPT, nr * CW / WPT, nc * RH / HPT])
    cmap = CMAP.copy()
    cmap.set_bad("0.85")
    im = ax.pcolormesh(np.arange(nr + 1), np.arange(nc + 1), np.ma.masked_invalid(N.T), cmap=cmap, vmin=-VMAX, vmax=VMAX, edgecolors="white", linewidth=0.5)
    for i in range(nr):
        for j in range(nc):
            if stars(Q[i, j]):
                ax.text(i + 0.5, j + 0.72, stars(Q[i, j]), ha="center", va="center", fontsize=FS * 0.85)
    ax.set_xlim(0, nr)
    ax.set_ylim(nc, 0)
    ax.set_xticks(np.arange(nr) + 0.5)
    ax.set_xticklabels(labels, rotation=90, fontsize=FS, ha="center", va="top")
    ax.tick_params(axis="x", length=1.5, width=0.5, pad=1)
    ax.set_yticks(np.arange(nc) + 0.5)
    ax.set_yticklabels(names, fontsize=FS)
    ax.tick_params(axis="y", length=0, pad=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    axd = fig.add_axes([LEFT / WPT, (y0 + nc * RH + 1) / HPT, nr * CW / WPT, (DEND - 2) / HPT])
    d = dendrogram(zr, no_plot=True)
    for xs, ys in zip(d["icoord"], d["dcoord"]):
        axd.plot(np.asarray(xs) / 10.0, ys, color="k", lw=0.5)
    axd.set_xlim(0, nr)
    axd.axis("off")
    for ds, txt in GROUP.items():                         # condition: vertical 0.5 pt line beside its rankings, name left of it
        js = [j for j, p in enumerate(panels) if p.startswith(ds)]
        ya, yb = y0 + (nc - min(js) - 0.1) * RH, y0 + (nc - max(js) - 0.9) * RH
        xl = grplab + 2
        fig.add_artist(Line2D([xl / WPT] * 2, [ya / HPT, yb / HPT], color="black", lw=0.5))
        fig.text((xl - 2) / WPT, (ya + yb) / 2 / HPT, txt, ha="right", va="center", fontsize=FS, linespacing=1.0)
    cax = fig.add_axes([LEFT / WPT, (HPT - 11) / HPT, 40 / WPT, 4 / HPT])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-VMAX, 0, VMAX])
    cbar.ax.tick_params(labelsize=FS, length=1.5, width=0.5, pad=1)
    cbar.outline.set_linewidth(0.5)
    fig.text((LEFT + 43) / WPT, (HPT - 9) / HPT, "NES", fontsize=FS, ha="left", va="center")
    fig.text((LEFT + 66) / WPT, (HPT - 4) / HPT, "* q ≤ 0.05  ** ≤ 0.01  *** ≤ 0.001", fontsize=FS, ha="left", va="top")
    for art in fig.findobj():
        if hasattr(art, "set_clip_on"):
            art.set_clip_on(False)
    fig.savefig(out_pdf, format="pdf", facecolor="none", edgecolor="none", transparent=True, bbox_inches="tight", pad_inches=0.5 / 72)
    fig.savefig(out_pdf.replace(".pdf", ".png"), dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.5 / 72)
    print("wrote", out_pdf, round(WPT, 1), "x", round(HPT, 1), "pt")


# %% Main
if __name__ == "__main__":
    figure_data = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma")
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "final_plots", "real_data_analysis_and_melanoma", "gsea_fm01_fm06"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for library in LIBRARIES:
        heatmap(pd.read_csv(os.path.join(args.plot_data_dir, f"melanoma_gsea_heatmap_{library}.csv")),
                os.path.join(args.out_dir, f"gsea_nes_heatmap_{library}_5pct_common_coexpr_genefilter_horizontal.pdf"))
