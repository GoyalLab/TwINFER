#!/usr/bin/env python3
"""Box plots of the PCA distance of twin pairs vs random pairs, hPSC endo2, 0 h and 15 h: raw and normalized (distance / median twin distance).

Figure   : final_plots/hpsc_data_analysis/endo2_pca_distance_twins_vs_random_normalized.pdf (+ .png preview, 300 dpi).
           Also written, not a final figure: analysis_data/hpsc_final_plots_moved_20261204/endo2_pca_distance_twins_vs_random_raw.pdf.
           Illustrator-editable: Arial, fonttype 42, no clips, transparent PDF.
Input    : plot data written by analysis_code/pca_distance_twins_vs_random.py: final_figure_data/hpsc_data_analysis/plot_data/endo2_pca_distance_pairs.csv.gz
           and endo2_pca_distance_summary.csv (n pairs and Mann-Whitney p of each time point). No analysis happens here.
Usage    : python plot_pca_distance_twins_vs_random.py [PLOT_DATA_DIR] [OUT_DIR]      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires : numpy, pandas, matplotlib, seaborn.      Runtime: seconds.
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager as fm

ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", Path(__file__).resolve().parents[5]))
PD = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "final_figure_data/hpsc_data_analysis/plot_data"
OUTDIR = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "final_plots/hpsc_data_analysis"; OUTDIR.mkdir(parents=True, exist_ok=True)
NOT_FINAL = ROOT / "analysis_data/hpsc_final_plots_moved_20261204"; NOT_FINAL.mkdir(parents=True, exist_ok=True)
pairs = pd.read_csv(PD / "endo2_pca_distance_pairs.csv.gz")
summ = pd.read_csv(PD / "endo2_pca_distance_summary.csv")

FONT_DIR = str(ROOT / "code/TwINFER/package/twinfer/plotting/assets/fonts") + "/"
for f in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(FONT_DIR + f)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"],
                     "mathtext.fontset": "cm", "font.size": 8, "legend.fontsize": 6, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     # "axes.titlesize": 8,                     # as the original: the comment below swallows axes.linewidth / xtick.major.width (KNOWN, see 2026-11-27 note) "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                     "axes.titlesize": 8,                     # [2026-11-27 fixed: the comment above swallowed axes.linewidth and xtick.major.width, so axes were 0.8 pt]
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2})
COL = {"twin": "lightgray", "random": "gray"}
LEG = {"twin": "twin pairs", "random": "random pairs"}


def stars(p):
    return "ns" if p > 0.05 else next(s for th, s in ((1e-4, "****"), (1e-3, "***"), (1e-2, "**"), (0.05, "*")) if p <= th)


def whisker(v):
    q1, q3 = np.percentile(v, [25, 75])
    return min(q3 + 1.5 * (q3 - q1), v.max())


for col, tag, ylab in (("dist_K", "raw", "PCA distance (50 PCs)"), ("dist_norm", "normalized", "PCA distance\n[median twin pair distance]")):
    fig, ax = plt.subplots(figsize=(1.9, 1.9))
    fig.subplots_adjust(left=0.30, right=0.98, bottom=0.14, top=0.82)
    pos = np.arange(len(summ)); off, w = 0.21, 0.38
    tops = []
    for kind, sh in (("twin", -off), ("random", off)):
        vals = [pairs.loc[(pairs.timepoint == t) & (pairs.pair_type == kind), col].to_numpy() for t in summ.timepoint]
        tops.append([whisker(v) for v in vals])
        ax.boxplot(vals, positions=pos + sh, widths=w, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=COL[kind], linewidth=0.5), medianprops=dict(color="k", linewidth=0.5),
                   whiskerprops=dict(linewidth=0.5), capprops=dict(linewidth=0.5))
    tops = np.max(tops, axis=0); ymax = tops.max() * 1.25; tick = ymax * 0.015
    for x, (_, s), top in zip(pos, summ.iterrows(), tops):
        y = top * 1.03
        ax.plot([x - off, x - off, x + off, x + off], [y, y + tick, y + tick, y], lw=0.5, color="k")
        ax.annotate(stars(s.p_mannwhitney_two_sided), (x, y + tick), ha="center", va="bottom", fontsize=6)
        ax.annotate(f"n={int(s.n_pairs_used):,}", (x, y + tick), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(pos); ax.set_xticklabels(summ.timepoint); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-off - w / 2 - 0.05, len(summ) - 1 + off + w / 2 + 0.05); ax.set_ylim(0, ymax); ax.set_ylabel(ylab, labelpad=2)
    sns.despine(ax=ax)
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=COL[k], ec="k", lw=0.5) for k in COL], [LEG[k] for k in COL], loc="lower center",
              bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, handlelength=1.2, columnspacing=1.0, borderaxespad=0)
    for a in fig.findobj():
        if hasattr(a, "set_clip_on"):
            a.set_clip_on(False)
    # [2026-12-04 replaced: only the normalized plot is final; the raw one goes to analysis_data/hpsc_final_plots_moved_20261204]
    # out = OUTDIR / f"endo2_pca_distance_twins_vs_random_{tag}.pdf"
    folder = OUTDIR if tag == "normalized" else NOT_FINAL
    out = folder / f"endo2_pca_distance_twins_vs_random_{tag}.pdf"
    fig.savefig(out, transparent=True); fig.savefig(out.with_suffix(".png"), dpi=300, facecolor="white")
    plt.close(fig); print("saved", out)
