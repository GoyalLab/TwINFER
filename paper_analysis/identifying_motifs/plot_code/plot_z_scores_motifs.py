"""Box plots of the pair X,Y in the three motifs (fan-out, feed-forward loop, regulated mutual); genes 1, 2, 3 are called Z, X, Y.

Makes  : z_rho_and_z_rho_dag_minus_rho_s_XY.pdf              z_rho at t2 = 20 h, and the z-score of |rho_dag| - |rho_s| with the sign of rho_dag, in one panel
         z_rho_and_z_rho_dag_minus_rho_s_XY_two_panels.pdf   the same values in two panels
         One box per motif and direction (X -> Y orange, Y -> X green), 100 replicates; dashed = the motif has no edge in that direction.
Input  : analysis_data/twin_cross_correlation_z_scores_motifs.csv, simulation_example_input_data/connectivity_matrix_<motif>.txt
Output : final_plots/identifying_motifs/, and the plotted values in plot_data/z_rho_and_z_rho_dag_minus_rho_s_XY_plot_data.csv
Run    : python3 plot_z_scores_motifs.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR]
"""
# %% Imports
import argparse
import io
import os
import pathlib
import re
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

matplotlib.use("Agg")                                   # draw to files only, no display needed
from paper_analysis.plot_helpers import figure_style as fs
from paper_analysis.plot_helpers.figure_style import content_box
fs.illustrator_style({})

# %% Settings
THRESHOLD = 1.96                                  # dashed lines at +-THRESHOLD
MOTIFS = ["fan_out", "feed_forward", "mutual_regulation"]
PAPER_MOTIF_NAMES = ["Fan-out", "Feed-forward\nloop", "Regulated\nmutual"]  # two lines: one line overlaps at 220 pt
X, Y = "gene_2_mRNA", "gene_3_mRNA"
XY_DIRECTIONS = [("xy", r"X$\rightarrow$Y"), ("yx", r"Y$\rightarrow$X")]
DIRECTION_COLOURS = {"xy": "#d26127", "yx": "#029d74"}
XY_DASHES = (2.5, 1.2)                            # dash pattern of the boxes without an edge (pt on, pt off)
LINE_PT, BOX_WIDTH_PT, BOX_TOTAL_H_PT = 0.5, 220, 110      # line width; width and height of the whole PDF incl. all text
FLIERPROPS = {"marker": "o", "markersize": 1.5, "markerfacecolor": "none", "markeredgewidth": 0.5}  # outliers: open circles beyond 1.5 IQR
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6, "legend.title_fontsize": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2, "lines.linewidth": 0.5, "patch.linewidth": 0.5})
TWO_PANEL_W_PT, TWO_PANEL_GAP_PT = 440, 58               # whole PDF width; space between the panels (room for the right panel's y label and ticks)
TWO_PANEL_YLABELS = ["co-expression\n$z$-score $z_{\\hat{\\rho}}$",
                     "sign $\\hat{\\rho}^{\\dagger}$ x $z$-score\nof $|\\hat{\\rho}^{\\dagger}| - |\\hat{\\rho}_s|$"]

project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
figure_data = os.path.join(project, "final_figure_data", "identifying_motifs")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "twin_cross_correlation_z_scores_motifs.csv"))
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "identifying_motifs"))
ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data"))
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

# the wiring the motifs were simulated with (rows = regulator, columns = target)
CONNECTIVITY_DIR = pathlib.Path(__file__).resolve().parents[3] / "simulation_example_input_data"
WIRING = {m: np.loadtxt(CONNECTIVITY_DIR / f"connectivity_matrix_{m}.txt", delimiter=",") for m in MOTIFS}


# %% Functions
def has_edge(m, direction):
    """True if motif ``m`` has the edge X -> Y (direction "xy") or Y -> X ("yx"); X = gene 2, Y = gene 3."""
    regulator, target = (1, 2) if direction == "xy" else (2, 1)
    return WIRING[MOTIFS[m]][regulator, target] != 0


def dashed_box(box, i):
    """Dashed outline, median, whiskers and caps of box i."""
    for line in [box["boxes"][i], box["medians"][i]] + box["whiskers"][2 * i:2 * i + 2] + box["caps"][2 * i:2 * i + 2]:
        line.set_linestyle((0, XY_DASHES))


def pdf_size(fig):
    """Width and height in points of the PDF that ``fig`` would be saved as (cropped to its content)."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf", bbox_inches=content_box(fig), pad_inches=0, transparent=True)
    box = re.search(rb"MediaBox \[ *0 0 ([\d.]+) ([\d.]+)", buffer.getvalue())
    return float(box.group(1)), float(box.group(2))


def save_box_plot(fig, ax, path):
    """Axes width and height corrected until the written PDF is BOX_WIDTH_PT wide and BOX_TOTAL_H_PT high."""
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fw, fh = 6.0, 5.0
    fig.set_size_inches(fw, fh)
    w, h = BOX_WIDTH_PT - 40.0, BOX_TOTAL_H_PT - 30.0
    for _ in range(40):
        ax.set_position([1.2 / fw, 1.5 / fh, w / 72 / fw, h / 72 / fh])
        width, height = pdf_size(fig)
        if abs(width - BOX_WIDTH_PT) < 0.1 and abs(height - BOX_TOTAL_H_PT) < 0.1:
            break
        w += BOX_WIDTH_PT - width
        h += BOX_TOTAL_H_PT - height
    fs.save_checked(fig, path)
    print(f"{os.path.basename(path)}: {width:.2f} x {height:.2f} pt, axes {w:.1f} x {h:.1f} pt")


def save_two_panels(fig, axes, path):
    """Both axes the same size; width and height corrected until the written PDF is TWO_PANEL_W_PT x BOX_TOTAL_H_PT."""
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fw, fh = 9.0, 5.0
    fig.set_size_inches(fw, fh)
    w, h = (TWO_PANEL_W_PT - 40.0 - TWO_PANEL_GAP_PT) / 2, BOX_TOTAL_H_PT - 30.0
    for _ in range(40):
        axes[0].set_position([1.2 / fw, 1.5 / fh, w / 72 / fw, h / 72 / fh])
        axes[1].set_position([(1.2 + (w + TWO_PANEL_GAP_PT) / 72) / fw, 1.5 / fh, w / 72 / fw, h / 72 / fh])
        width, height = pdf_size(fig)
        if abs(width - TWO_PANEL_W_PT) < 0.1 and abs(height - BOX_TOTAL_H_PT) < 0.1:
            break
        w += (TWO_PANEL_W_PT - width) / 2
        h += BOX_TOTAL_H_PT - height
    fs.save_checked(fig, path)
    print(f"{os.path.basename(path)}: {width:.2f} x {height:.2f} pt, each axes {w:.1f} x {h:.1f} pt")


# %% Run
data = pd.read_csv(args.data)
xy_rows = data[(data.gene_x == X) & (data.gene_y == Y)].copy()
for d in ("xy", "yx"):
    xy_rows[f"z_rho_dag_minus_rho_s_signed_{d}"] = np.sign(xy_rows[f"rho_dag_{d}"]) * xy_rows[f"z_rho_dag_minus_rho_s_{d}"]

# one panel: z_rho next to the signed z-score of |rho_dag| - |rho_s| for every motif
fig, ax = plt.subplots()
fig.patch.set_alpha(0)
for y in (THRESHOLD, -THRESHOLD):
    ax.axhline(y, linestyle="--", color="black", linewidth=LINE_PT, alpha=0.7, dashes=(6, 2))
METRICS_XY = [("z_rho", "z_rho_t2", r"$z_{\hat{\rho}}$"), ("z_rho_dag_minus_rho_s_signed", "z_rho_dag_minus_rho_s_signed_{}", r"$z_{\hat{\rho}^{\dagger} - \hat{\rho}_s}$")]
rows, ticks, tick_labels, centres = [], [], [], []
for m, motif in enumerate(MOTIFS):
    d = xy_rows[xy_rows.motif == motif]
    centres.append(1 + 3.0 * m + 0.6)
    for s, (statistic, column_pattern, metric_label) in enumerate(METRICS_XY):
        x0 = 1 + 3.0 * m + 1.2 * s                                             # metric centre; X->Y left, Y->X right
        for k, (direction, label) in enumerate(XY_DIRECTIONS):
            column = column_pattern.format(direction)
            v = d[column].dropna().values
            box = ax.boxplot([v], positions=[x0 + (k - 0.5) * 0.46], patch_artist=True, showfliers=True, flierprops=FLIERPROPS, widths=0.38)
            fs.paper_box(box, 0, DIRECTION_COLOURS[direction], line_pt=LINE_PT)
            if not has_edge(m, direction):
                dashed_box(box, 0)
            rows += [dict(motif=motif, direction=label.replace(r"$\rightarrow$", "->"), true_edge=has_edge(m, direction), statistic=statistic, column=column, replicate=r, value=x)
                     for r, x in zip(d.loc[d[column].notna(), "replicate"], v)]
        ticks.append(x0)
        tick_labels.append(metric_label)
pd.DataFrame(rows).to_csv(os.path.join(args.plot_data_dir, "z_rho_and_z_rho_dag_minus_rho_s_XY_plot_data.csv"), index=False)      # exactly what is plotted
ax.set_xticks(ticks, tick_labels)
ax.set_xlim(ticks[0] - 0.8, ticks[-1] + 0.8)
for m in range(len(MOTIFS)):
    ax.annotate(PAPER_MOTIF_NAMES[m], (centres[m], 0), xycoords=("data", "axes fraction"), xytext=(0, -12), textcoords="offset points",
                ha="center", va="top", fontsize=8, annotation_clip=False, linespacing=1.0)
handles = [Line2D([0], [0], color=DIRECTION_COLOURS["xy"], linewidth=LINE_PT), Line2D([0], [0], color=DIRECTION_COLOURS["yx"], linewidth=LINE_PT),
           Line2D([0], [0], color="black", linewidth=LINE_PT, linestyle=(0, XY_DASHES)),
           Line2D([], [], linestyle="none")]
ax.legend(handles, [XY_DIRECTIONS[0][1], XY_DIRECTIONS[1][1], "no edge",
                    r"$z_{\hat{\rho}^{\dagger} - \hat{\rho}_s} = \mathrm{sign}(\hat{\rho}^{\dagger})\;z(|\hat{\rho}^{\dagger}| - |\hat{\rho}_s|)$"], frameon=False, ncol=4,
          loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2, borderpad=0, handlelength=1.6, handletextpad=0.3, columnspacing=0.8)
ax.set_ylabel("$z$-score")
ax.set_facecolor("none")
ax.tick_params(axis="both", which="both", top=False, right=False)
ax.spines[["top", "right"]].set_visible(False)
save_box_plot(fig, ax, os.path.join(args.out_dir, "z_rho_and_z_rho_dag_minus_rho_s_XY.pdf"))

# two panels: z_rho (left), signed z-score of |rho_dag| - |rho_s| (right)
fig, axes = plt.subplots(1, 2)
fig.patch.set_alpha(0)
centres = [1 + 1.5 * m for m in range(len(MOTIFS))]
for ax, (statistic, column_pattern, _), ylabel in zip(axes, METRICS_XY, TWO_PANEL_YLABELS):
    for y in (THRESHOLD, -THRESHOLD):
        ax.axhline(y, linestyle="--", color="black", linewidth=LINE_PT, alpha=0.7, dashes=(6, 2))
    for m, motif in enumerate(MOTIFS):
        d = xy_rows[xy_rows.motif == motif]
        for k, (direction, label) in enumerate(XY_DIRECTIONS):
            box = ax.boxplot([d[column_pattern.format(direction)].dropna().values], positions=[centres[m] + (k - 0.5) * 0.46], patch_artist=True,
                             showfliers=True, flierprops=FLIERPROPS, widths=0.38)
            fs.paper_box(box, 0, DIRECTION_COLOURS[direction], line_pt=LINE_PT)
            if not has_edge(m, direction):
                dashed_box(box, 0)
    ax.set_xticks(centres, PAPER_MOTIF_NAMES)
    for t in ax.get_xticklabels():
        t.set_linespacing(1.0)
    ax.set_xlim(centres[0] - 0.75, centres[-1] + 0.75)
    ax.set_ylabel(ylabel, linespacing=1.1)
    ax.set_facecolor("none")
    ax.tick_params(axis="both", which="both", top=False, right=False)
    ax.spines[["top", "right"]].set_visible(False)
handles = [Line2D([0], [0], color=DIRECTION_COLOURS["xy"], linewidth=LINE_PT), Line2D([0], [0], color=DIRECTION_COLOURS["yx"], linewidth=LINE_PT),
           Line2D([0], [0], color="black", linewidth=LINE_PT, linestyle=(0, XY_DASHES))]
axes[0].legend(handles, [XY_DIRECTIONS[0][1], XY_DIRECTIONS[1][1], "no edge"], frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0),
               borderaxespad=0.2, borderpad=0, handlelength=1.6, handletextpad=0.3, columnspacing=0.8)
save_two_panels(fig, axes, os.path.join(args.out_dir, "z_rho_and_z_rho_dag_minus_rho_s_XY_two_panels.pdf"))
