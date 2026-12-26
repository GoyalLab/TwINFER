"""Box plots of the cross-time correlations of the three motifs (fan-out, feed-forward loop, regulated mutual).

Makes  : rho_cross.pdf (rho_dag_xy, rho_dag_yx; dotted lines at +-1.96 / sqrt(N_cross - 1)) and rho_cross_minus_rho_s.pdf (|rho_dag| - |rho_s|, rho_s at t2).
         One pair of boxes per motif and gene pair (1-2, 1-3, 2-3): xy = X(t1) with Y(t2) solid, yx = Y(t1) with X(t2) dashed; 100 systems.
         Colour = true edge in that direction: blue activation, red repression, grey none.
Input  : analysis_data/twin_cross_correlation_z_scores_motifs_12k.csv, simulation_example_input_data/connectivity_matrix_<motif>.txt
Output : final_plots/identifying_motifs/12k_clones/, and the plotted values in plot_data/12k_clones/cross_correlation_scores_motifs_plot_data.csv
Run    : python plot_cross_correlation_scores_motifs.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR]
"""
# %% Imports
import argparse
import os
import pathlib
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from paper_analysis.plot_helpers import figure_style as fs
# %% Settings
fs.illustrator_style({"axes.labelsize": 18, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})

MOTIFS = ["fan_out", "feed_forward", "mutual_regulation"]
MOTIF_NAMES = ["Fan-out", "Feed-forward loop", "Regulated mutual"]
COLOURS = ["#2a6fb0", "#ee8d39", "#7b4fa3"]
PAIRS = [("gene_1_mRNA", "gene_2_mRNA"), ("gene_1_mRNA", "gene_3_mRNA"), ("gene_2_mRNA", "gene_3_mRNA")]
PAIR_LABELS = [r"$1,\ 2$", r"$1,\ 3$", r"$2,\ 3$"]

project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
figure_data = os.path.join(project, "final_figure_data", "identifying_motifs")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "twin_cross_correlation_z_scores_motifs_12k.csv"))
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "identifying_motifs", "12k_clones"))
ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "12k_clones"))
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

data = pd.read_csv(args.data)
data["gene_pair"] = data["gene_x"].str.extract(r"gene_(\d)")[0] + "," + data["gene_y"].str.extract(r"gene_(\d)")[0]
data["rho_cross_xy"], data["rho_cross_yx"] = data["rho_dag_xy"], data["rho_dag_yx"]
for d in ("xy", "yx"):
    data[f"abs_rho_cross_{d}_minus_abs_rho_s"] = data[f"rho_dag_{d}"].abs() - data["rho_s_tb"].abs()
N_CROSS = int(data["N_cross"].median())           # cross pairs per system
THRESHOLD = 1.96 / (N_CROSS - 1) ** 0.5
PLOTS = {"rho_cross": (["rho_cross_xy", "rho_cross_yx"], r"cross-time correlation $\hat{\rho}^{\dagger}$", "rho_cross.pdf"),
         "minus": (["abs_rho_cross_xy_minus_abs_rho_s", "abs_rho_cross_yx_minus_abs_rho_s"],
                   r"$|\hat{\rho}^{\dagger}| - |\hat{\rho}_s|$", "rho_cross_minus_rho_s.pdf")}
used = [c for columns, _, _ in PLOTS.values() for c in columns]
data.melt(id_vars=["motif", "gene_pair", "rep"], value_vars=used, var_name="statistic", value_name="value").to_csv(
    os.path.join(args.plot_data_dir, "cross_correlation_scores_motifs_plot_data.csv"), index=False)       # exactly what is plotted


FLIERPROPS = {"marker": "o", "markersize": 3, "markerfacecolor": "none", "markeredgewidth": 1}  # outliers: open circles beyond 1.5 IQR


# %% Functions
def style_box(box, i, colour, dashed=False):
    """Colour box ``i`` of a box plot (edge, median, whiskers, caps and outliers; dashed if asked) and remove its fill."""
    box["fliers"][i].set_markeredgecolor(colour)  # outliers in the box colour
    box["fliers"][i].set_visible(len(box["fliers"][i].get_xdata()) > 0)          # an empty flier line sits at the origin and would widen the crop box
    box["boxes"][i].set_facecolor("none")
    box["boxes"][i].set_edgecolor(colour)
    box["boxes"][i].set_linewidth(2)
    if dashed:
        box["boxes"][i].set_linestyle("--")
    box["medians"][i].set_color(colour)
    box["medians"][i].set_linewidth(2)
    for line in box["whiskers"][2 * i:2 * i + 2] + box["caps"][2 * i:2 * i + 2]:
        line.set_color(colour)
        line.set_linewidth(2)


# colour of the true edge of a direction, read from the connectivity matrices the motifs were simulated with (rows = regulator)
# %% Run
ACTIVATION, REPRESSION, NO_EDGE = "#2c52a0", "#d03031", "#8C8C8C"
CONNECTIVITY_DIR = pathlib.Path(__file__).resolve().parents[3] / "simulation_example_input_data"
WIRING = {m: np.loadtxt(CONNECTIVITY_DIR / f"connectivity_matrix_{m}.txt", delimiter=",") for m in MOTIFS}


def true_edge_colour(m, q, direction):
    """Colour of the true edge between the pair ``q`` in motif ``m`` for one direction: activation, repression or no edge."""
    x, y = (int(g.split("_")[1]) - 1 for g in PAIRS[q])
    w = WIRING[MOTIFS[m]][x, y] if direction == "xy" else WIRING[MOTIFS[m]][y, x]
    return ACTIVATION if w > 0 else (REPRESSION if w < 0 else NO_EDGE)


cells = [(m, p) for m in range(len(MOTIFS)) for p in range(len(PAIRS))]       # motifs are groups of three pairs
positions = [1 + 3.6 * m + 1.2 * p for m, p in cells]

for name, (columns, ylabel, pdf_name) in PLOTS.items():
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.set_facecolor("none")
    fig.patch.set_alpha(0)
    ax.axhline(0, linestyle="--", color="black", linewidth=1, alpha=0.7, dashes=(12, 4))
    if name == "rho_cross":
        for sign in (1, -1):
            ax.axhline(sign * THRESHOLD, linestyle=":", color="black", linewidth=1, alpha=0.7)
    for k, column in enumerate(columns):
        shift = -0.22 if k == 0 else 0.22
        values = [data.loc[(data.motif == MOTIFS[m]) & (data.gene_x == PAIRS[p][0]) & (data.gene_y == PAIRS[p][1]), column].dropna().values for m, p in cells]
        box = ax.boxplot(values, positions=[x + shift for x in positions], patch_artist=True, showfliers=True, flierprops=FLIERPROPS, widths=0.34)
        for i, (m, p) in enumerate(cells):
            style_box(box, i, true_edge_colour(m, p, ("xy", "yx")[k]), dashed=(k == 1))
    ax.plot([], [], color="black", linestyle="-", label=r"$\mathrm{X}(t_1) \to \mathrm{Y}(t_2)$")
    ax.plot([], [], color="black", linestyle="--", label=r"$\mathrm{Y}(t_1) \to \mathrm{X}(t_2)$")
    ax.legend(frameon=False)
    ax.set_xticks(positions)
    ax.set_xticklabels([PAIR_LABELS[p] for m, p in cells])
    for m, motif_name in enumerate(MOTIF_NAMES):    # motif names under the pair labels
        ax.text(1 + 3.6 * m + 1.2, -0.1, motif_name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=14, color=COLOURS[m])
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", which="both", bottom=True, top=False, left=True, right=False, length=4, width=1)
    for artist in fig.findobj():                  # no clips/masks (Illustrator)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(os.path.join(args.out_dir, pdf_name), format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(pdf_name)
