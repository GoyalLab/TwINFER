"""Triangle heatmaps of the twin cross-correlation for every pair of measurement times t1 < t2 (extended figure: effect_time_cross_correlation).

Figure   : extended_figures / effect_time_cross_correlation. Remake of the old extended-figure panel (old plot: _archive/nonfinal_code_20261129/
           paper_analysis/extended_figures/plot.ipynb cells 17-18, direction_matrix.pdf): left repression (x -| y), right activation (x -> y),
           x axis t1 [h], y axis t2 [h], colour = z of rho_dag x(t1) -> y(t2) (RdBu, -12 ... 12; [2026-11-29] was rho_dag, -0.2 ... 0.2), grey = not significant, upper-left half (t2 <= t1) empty.
Produces : final_plots/extended_figures/effect_time_cross_correlation/cross_correlation_time_pairs.pdf
Input    : final_figure_data/extended_figures/effect_time_cross_correlation/analysis_data/cross_correlation_time_pairs.csv
           (analysis_code/cross_correlation_time_pairs.py). No analysis is done here.
Significance: |z| >= 1.96 (z = rho_dag sqrt(N_cross - 1), the package's z_dag; user 2026-11-29: z-score 1.96, not the old p < 0.01 shuffle test).
Plot data: final_figure_data/extended_figures/effect_time_cross_correlation/plot_data/cross_correlation_time_pairs_plot_data.csv
           (panel, scenario, t1, t2, rho_dag_xy, z_dag_xy, significant, colour): every drawn cell.
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF), 8 pt axis text, 0.5 pt lines; every cell is a vector
           rectangle (one collection per panel) with a thin white edge, as the seaborn heatmap of the old plot.
Notation : twin cross-correlation rho-hat-dagger with the subscript x(t1) -> y(t2), lowercase italic x, y as in the paper.
Usage    : python plot_cross_correlation_time_pairs.py
"""
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize, to_hex
from matplotlib.patches import Patch, Rectangle

matplotlib.use("Agg")
HERE = pathlib.Path(__file__).resolve().parent
FONT_DIR = HERE.parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts"
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(str(FONT_DIR / font_file))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.sans-serif": ["Arial"], "font.family": "sans-serif",
                     "mathtext.fontset": "cm", "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "lines.linewidth": 0.5})

PROJECT = os.environ.get("TWINFER_PROJECT_ROOT", str(HERE.parents[5]))
DATA_DIR = os.path.join(PROJECT, "final_figure_data", "extended_figures", "effect_time_cross_correlation")
IN_CSV = os.path.join(DATA_DIR, "analysis_data", "cross_correlation_time_pairs.csv")
PLOT_DATA = os.path.join(DATA_DIR, "plot_data", "cross_correlation_time_pairs_plot_data.csv")
OUT_DIR = os.path.join(PROJECT, "final_plots", "extended_figures", "effect_time_cross_correlation")

PANELS = [("A_rep_B", "repression"), ("A_to_B", "activation")]
Z_THRESHOLD = 1.96                                   # grey when |z| < 1.96
# VMIN, VMAX = -0.2, 0.2                               # colour range of the old plot   # [2026-11-29 replaced: colour = z (user)]
VALUE = "z_dag_xy"                                   # [2026-11-29] the coloured value: z of rho_dag x(t1) -> y(t2) (was rho_dag_xy)
VMIN, VMAX = -12.0, 12.0                             # symmetric z range (data: -10.0 ... 12.3; beyond +-12 the end colour)
BAR_TICKS = np.arange(-12, 13, 4)
CMAP = plt.cm.RdBu
GREY = "#d9d9d9"                                     # not significant (the old plot's grey 0.85)
CELL_EDGE = 0.25                                     # white edge of every cell (pt)
TICK_STEP = 5                                        # ticks every 5 h
# COLORBAR_LABEL = r"twin cross-correlation $\hat{\rho}^{\dagger}_{x(t_1) \rightarrow y(t_2)}$"   # [2026-11-29 replaced: z (user)]
# COLORBAR_LABEL = r"$z$-score of twin cross-correlation $z_{\hat{\rho}^{\dagger}_{x(t_1) \rightarrow y(t_2)}}$"   # [2026-11-30 replaced: plain "z-score", as the other extended plots]
COLORBAR_LABEL = r"z-score of twin cross-correlation $z_{\hat{\rho}^{\dagger}_{x(t_1) \rightarrow y(t_2)}}$"

# layout in points: two square panels side by side, the colour bar above
PT = 1 / 72
# PANEL, LEFT, GAP, RIGHT = 190.0, 30.0, 40.0, 8.0   # [2026-11-30 replaced (user): total width 500 pt]
TOTAL_W = 500.0
LEFT, GAP, RIGHT = 30.0, 40.0, 8.0
PANEL = (TOTAL_W - LEFT - GAP - RIGHT) / 2                       # 211 pt square panels
BOTTOM, TITLE, BAR_GAP, BAR_H, TOP = 26.0, 14.0, 10.0, 7.0, 30.0
FIG_W = LEFT + 2 * PANEL + GAP + RIGHT
FIG_H = BOTTOM + PANEL + TITLE + BAR_GAP + BAR_H + TOP


def main():
    os.makedirs(os.path.dirname(PLOT_DATA), exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    data = pd.read_csv(IN_CSV)
    norm = Normalize(VMIN, VMAX)
    cells = []
    for scenario, panel in PANELS:
        d = data[data.scenario == scenario].copy()
        d["significant"] = d.z_dag_xy.abs() >= Z_THRESHOLD
        # d["colour"] = [to_hex(CMAP(norm(r))) if s else GREY for r, s in zip(d.rho_dag_xy, d.significant)]   # [2026-11-29 replaced: colour = z]
        d["colour"] = [to_hex(CMAP(norm(v))) if s else GREY for v, s in zip(d[VALUE], d.significant)]
        d.insert(0, "panel", panel)
        cells.append(d[["panel", "scenario", "t1", "t2", "rho_dag_xy", "z_dag_xy", "significant", "colour"]])
    cells = pd.concat(cells, ignore_index=True)
    cells.to_csv(PLOT_DATA, index=False)                           # exactly what is drawn

    fig = plt.figure(figsize=(FIG_W * PT, FIG_H * PT))
    fig.patch.set_alpha(0)
    t_max = int(max(cells.t2.max(), cells.t1.max()))
    for k, (scenario, panel) in enumerate(PANELS):
        d = cells[cells.panel == panel]
        x0 = LEFT + k * (PANEL + GAP)
        ax = fig.add_axes([x0 / FIG_W, BOTTOM / FIG_H, PANEL / FIG_W, PANEL / FIG_H])
        ax.set_facecolor("none")
        rects = [Rectangle((t1 - 0.5, t2 - 0.5), 1, 1) for t1, t2 in zip(d.t1, d.t2)]
        ax.add_collection(PatchCollection(rects, facecolors=list(d.colour), edgecolors="white", linewidths=CELL_EDGE))
        ax.set_xlim(-0.5, t_max + 0.5)
        ax.set_ylim(-0.5, t_max + 0.5)
        ax.set_aspect("equal")
        ticks = np.arange(0, t_max + 1, TICK_STEP)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks[ticks >= 1])
        ax.set_xlabel(r"$t_1$ [h]", labelpad=1.5)
        ax.set_ylabel(r"$t_2$ [h]", labelpad=1.5)
        ax.set_title(panel, fontsize=8, pad=3)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_linewidth(0.5)
    # colour bar above the panels, centred, with the 'not significant' key next to it
    bar_w = 1.2 * PANEL
    cax = fig.add_axes([(FIG_W - bar_w) / 2 / FIG_W, (BOTTOM + PANEL + TITLE + BAR_GAP) / FIG_H, bar_w / FIG_W, BAR_H / FIG_H])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation="horizontal", ticks=BAR_TICKS)
    bar.outline.set_linewidth(0.5)
    bar.ax.tick_params(labelsize=6, width=0.5, length=2, pad=1)
    bar.ax.xaxis.set_ticks_position("bottom")
    bar.set_label(COLORBAR_LABEL, fontsize=8, labelpad=6)
    bar.ax.xaxis.set_label_position("top")
    fig.legend(handles=[Patch(facecolor=GREY, edgecolor="none", label=rf"$|z| < {Z_THRESHOLD:g}$")], loc="center left", frameon=False,
               bbox_to_anchor=(((FIG_W + bar_w) / 2 + 8) / FIG_W, (BOTTOM + PANEL + TITLE + BAR_GAP + BAR_H / 2) / FIG_H), handlelength=1.2)
    for artist in fig.findobj():                                   # no clips/masks (Illustrator)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    path = os.path.join(OUT_DIR, "cross_correlation_time_pairs.pdf")
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
