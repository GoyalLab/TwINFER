"""Box plots of the cross-time correlation scores for the three triplet motifs (fan-out, feed-forward loop, regulated mutual).

Figure   : identifying_motifs (companion of plot_z_scores_motifs.py and of causal_direction_inference/plot_code/plot_cross_correlation_scores.py).
           One box per motif and gene pair (1-2, 1-3, 2-3); xy (X(t1) vs Y(t2), X before Y in the pair label) solid, yx dashed; one colour per motif.
Produces : rho_cross.pdf                     rho_dag_xy / rho_dag_yx, with dotted +-1.96/sqrt(N_cross - 1) lines (95% null range of a Spearman correlation)
           rho_cross_minus_rho_s.pdf         |rho_dag| - |rho_s|, rho_s at t2 (zero line only)
           test_rho_cross_plus_rho_delta.pdf TEST: |rho_dag| + |rho_Delta|, rho_Delta at t2 (zero line only)
           z_rho_cross_minus_rho_s.pdf       [2026-11-17] z-score of |rho_dag| - |rho_s|: (|rho_dag| - |rho_s|) / sqrt((1 - rho_dag^2)^2 / (N_cross - 1)
                                             + (1 - C^2)^2 (1 + h_x h_y) / (2 N_twins)), h_corrected_z of causal_direction_inference/analysis_code/
                                             directed_score_z_scores.py (h_x, h_y = h_x_tb, h_y_tb; N_twins = N_b); dashed lines at +-1.96 (p < 0.05)
Input    : analysis_data/twin_cross_correlation_z_scores_motifs.csv (6000 clones) or ..._motifs_12k.csv (12,000 clones, merged replicate pairs);
           columns rho_dag_xy, rho_dag_yx, rho_s_tb, rho_Delta_tb, N_cross. No analysis is done here.
Also saves the exact plotted values to plot_data/cross_correlation_scores_motifs_plot_data.csv (long format: motif, gene_pair, rep, statistic, value).
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF), unfilled boxes without outliers.

Variants : default folders are the 6k_clones ones; for 12,000 clones pass --data ..._motifs_12k.csv --out-dir final_plots/identifying_motifs/12k_clones --plot-data-dir final_figure_data/identifying_motifs/plot_data/12k_clones.
Usage    : python plot_cross_correlation_scores_motifs.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR]
"""
import argparse
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager as fm

import sys                                         # [2026-11-17] the z-score function is shared with causal_direction_inference
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "causal_direction_inference" / "analysis_code"))
from directed_score_z_scores import h_corrected_z

matplotlib.use("Agg")
FONT_DIR = str(pathlib.Path(__file__).resolve().parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts") + "/"
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(FONT_DIR + font_file)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": ["Arial"], "font.family": "sans-serif",
                     "svg.fonttype": "none", "mathtext.fontset": "cm", "axes.labelsize": 18, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 12})

MOTIFS = ["fan_out", "feed_forward", "mutual_regulation"]
MOTIF_NAMES = ["Fan-out", "Feed-forward loop", "Regulated mutual"]
COLOURS = ["#2a6fb0", "#ee8d39", "#7b4fa3"]
PAIRS = [("gene_1_mRNA", "gene_2_mRNA"), ("gene_1_mRNA", "gene_3_mRNA"), ("gene_2_mRNA", "gene_3_mRNA")]
PAIR_LABELS = [r"$1,\ 2$", r"$1,\ 3$", r"$2,\ 3$"]

project = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
figure_data = os.path.join(project, "final_figure_data", "identifying_motifs")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "twin_cross_correlation_z_scores_motifs.csv"))
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "identifying_motifs", "6k_clones"))
ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "6k_clones"))
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

data = pd.read_csv(args.data)
data["gene_pair"] = data["gene_x"].str.extract(r"gene_(\d)")[0] + "," + data["gene_y"].str.extract(r"gene_(\d)")[0]
data["rho_cross_xy"], data["rho_cross_yx"] = data["rho_dag_xy"], data["rho_dag_yx"]
for d in ("xy", "yx"):
    # data[f"abs_rho_cross_{d}_minus_abs_rho_s"] = data[f"rho_dag_{d}"].abs() - data["C_tb"].abs()   # [2026-11-18 renamed: C -> rho_s]
    data[f"abs_rho_cross_{d}_minus_abs_rho_s"] = data[f"rho_dag_{d}"].abs() - data["rho_s_tb"].abs()
    data[f"abs_rho_cross_{d}_plus_abs_rho_Delta"] = data[f"rho_dag_{d}"].abs() + data["rho_Delta_tb"].abs()
    # [2026-11-17] z-score of |rho_cross| - |rho_s| with the h-corrected variance (the direction test of causal_direction_inference, same function)
    data[f"z_abs_rho_cross_{d}_minus_abs_rho_s"] = [h_corrected_z(r, C, hx, hy, nc, nt)[2] for r, C, hx, hy, nc, nt in
                                                    # zip(data[f"rho_dag_{d}"], data["C_tb"], data["h_x_tb"], data["h_y_tb"], data["N_cross"], data["N_b"])]   # [2026-11-18 renamed: C -> rho_s]
                                                    zip(data[f"rho_dag_{d}"], data["rho_s_tb"], data["h_x_tb"], data["h_y_tb"], data["N_cross"], data["N_b"])]
N_CROSS = int(data["N_cross"].median())           # cross-group pairs (3000 at 6000 clones, 6000 at 12,000 clones)
THRESHOLD = 1.96 / (N_CROSS - 1) ** 0.5
PLOTS = {"rho_cross": (["rho_cross_xy", "rho_cross_yx"], r"cross-time correlation $\hat{\rho}^{\dagger}$", "rho_cross.pdf"),
         "minus": (["abs_rho_cross_xy_minus_abs_rho_s", "abs_rho_cross_yx_minus_abs_rho_s"],
                   r"$|\hat{\rho}^{\dagger}| - |\hat{\rho}_s|$", "rho_cross_minus_rho_s.pdf"),
         "plus": (["abs_rho_cross_xy_plus_abs_rho_Delta", "abs_rho_cross_yx_plus_abs_rho_Delta"],
                  r"$|\hat{\rho}^{\dagger}| + |\hat{\rho}_\Delta|$ (test)", "test_rho_cross_plus_rho_delta.pdf"),
         "z_minus": (["z_abs_rho_cross_xy_minus_abs_rho_s", "z_abs_rho_cross_yx_minus_abs_rho_s"],          # [2026-11-17]
                     r"$z$-score of $|\hat{\rho}^{\dagger}| - |\hat{\rho}_s|$", "z_rho_cross_minus_rho_s_h_corrected.pdf")}   # [2026-11-17] renamed: z_rho_cross_minus_rho_s.pdf is now the sandwich z_sw (plot_z_scores_motifs.py)
Z_THRESHOLD = 1.96                                 # [2026-11-17] z plot: dashed lines at +-1.96 (p < 0.05 two-sided)
used = [c for columns, _, _ in PLOTS.values() for c in columns]
data.melt(id_vars=["motif", "gene_pair", "rep"], value_vars=used, var_name="statistic", value_name="value").to_csv(
    os.path.join(args.plot_data_dir, "cross_correlation_scores_motifs_plot_data.csv"), index=False)       # exactly what is plotted


FLIERPROPS = {"marker": "o", "markersize": 3, "markerfacecolor": "none", "markeredgewidth": 1}   # [2026-11-19] outliers: open circles beyond 1.5 IQR


def style_box(box, i, colour, dashed=False):
    box["fliers"][i].set_markeredgecolor(colour)                                # [2026-11-19] outliers in the box colour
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


# [2026-11-19] (user) boxes coloured by the TRUE edge of that direction (blue activation, red repression, grey no edge) instead of the motif colour;
# xy of (gene_x, gene_y) = gene_x(t1) -> gene_y(t2); wiring = the connectivity matrices the motifs were simulated with (rows = regulator).
import numpy as np
ACTIVATION, REPRESSION, NO_EDGE = "#2c52a0", "#d03031", "#8C8C8C"
# [2026-12-06 repointed] CONNECTIVITY_DIR = pathlib.Path(__file__).resolve().parents[3] / "simulation_example_input_data"
CONNECTIVITY_DIR = pathlib.Path(__file__).resolve().parents[5] / "final_figure_data" / "identifying_motifs" / "input_folder"
WIRING = {m: np.loadtxt(CONNECTIVITY_DIR / f"connectivity_matrix_{m}.txt", delimiter=",") for m in MOTIFS}


def true_edge_colour(m, q, direction):
    x, y = (int(g.split("_")[1]) - 1 for g in PAIRS[q])
    w = WIRING[MOTIFS[m]][x, y] if direction == "xy" else WIRING[MOTIFS[m]][y, x]
    return ACTIVATION if w > 0 else (REPRESSION if w < 0 else NO_EDGE)


cells = [(m, p) for m in range(len(MOTIFS)) for p in range(len(PAIRS))]       # motifs are groups of three pairs
positions = [1 + 3.6 * m + 1.2 * p for m, p in cells]

for name, (columns, ylabel, pdf_name) in PLOTS.items():
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.set_facecolor("none")
    fig.patch.set_alpha(0)
    # ax.axhline(0, linestyle="--", color="black", linewidth=1, alpha=0.7, dashes=(12, 4))   # [2026-11-17 replaced: z plot gets +-1.96 instead]
    if name == "z_minus":
        for sign in (1, -1):
            ax.axhline(sign * Z_THRESHOLD, linestyle="--", color="black", linewidth=1, alpha=0.7, dashes=(12, 4))
    else:
        ax.axhline(0, linestyle="--", color="black", linewidth=1, alpha=0.7, dashes=(12, 4))
    if name == "rho_cross":
        for sign in (1, -1):
            ax.axhline(sign * THRESHOLD, linestyle=":", color="black", linewidth=1, alpha=0.7)
    for k, column in enumerate(columns):
        shift = -0.22 if k == 0 else 0.22
        values = [data.loc[(data.motif == MOTIFS[m]) & (data.gene_x == PAIRS[p][0]) & (data.gene_y == PAIRS[p][1]), column].dropna().values for m, p in cells]
        # box = ax.boxplot(values, positions=[x + shift for x in positions], patch_artist=True, showfliers=False, widths=0.34)   # [2026-11-19 replaced (user): outliers shown]
        box = ax.boxplot(values, positions=[x + shift for x in positions], patch_artist=True, showfliers=True, flierprops=FLIERPROPS, widths=0.34)
        for i, (m, p) in enumerate(cells):
            # style_box(box, i, COLOURS[m], dashed=(k == 1))   # [2026-11-19 replaced: true-edge colours]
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
