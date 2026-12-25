"""Bar plot: inferred scenario (1-4) of every gene pair (edge) of the three triplet motifs (fan-out, feed-forward loop, regulated mutual).

Figure   : identifying_motifs. One panel per motif; in each panel one group of four bars per gene pair (1-2, 1-3, 2-3) = number of replicates assigned to
           inferred scenario 1 no regulation, 2 regulation, 3 regulation + heterogeneity, 4 heterogeneity (twin statistics at t2 = 20 h, inference_scenario_tb).
           Under each pair: the true connection (regulator -> target) of the simulated network.
Produces : scenario_assignment_bars.pdf
Input    : analysis_data/twin_cross_correlation_z_scores_motifs.csv (6000 clones, default) or ..._motifs_12k.csv (12,000 clones); no analysis is done here.
Also saves plot_data/<variant>/scenario_assignment_counts.csv (motif, gene_pair, inferred_scenario, n_replicates).
Variants : default folders are the 6k_clones ones; for 12,000 clones pass --data ..._motifs_12k.csv --out-dir final_plots/identifying_motifs/12k_clones
           --plot-data-dir final_figure_data/identifying_motifs/plot_data/12k_clones.
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF), colours of the motifs as in plot_z_scores_motifs.py.

The scenario is recomputed here with thresholds 1.96 / 1.96 / 1.96 (p < 0.05 two-sided everywhere; --thresholds), not read from
           inference_scenario_tb (1.96 / 2.326 / 1.96).

Usage    : python plot_scenario_assignment_motifs.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR] [--thresholds 1.96 1.96 1.96]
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

from twinfer.inference.covariance_decomposition_z_scores import classify_inference_scenario

matplotlib.use("Agg")
# %% Settings
FONT_DIR = str(pathlib.Path(__file__).resolve().parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts") + "/"
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(FONT_DIR + font_file)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": ["Arial"], "font.family": "sans-serif",
                     "svg.fonttype": "none", "mathtext.fontset": "cm", "axes.labelsize": 18, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 12})

MOTIFS = ["fan_out", "feed_forward", "mutual_regulation"]
MOTIF_NAMES = ["Fan-out", "Feed-forward loop", "Regulated mutual"]
COLOURS = ["#2a6fb0", "#ee8d39", "#7b4fa3"]
PAIRS = ["1,2", "1,3", "2,3"]
# true connection of each pair (regulator -> target), from the motif definitions in analysis_code/twin_cross_correlation_z_scores_motifs.py
TRUE_EDGE = {"fan_out": [r"$1 \rightarrow 2$", r"$1 \rightarrow 3$", "no edge"],
             "feed_forward": [r"$1 \rightarrow 2$", r"$1 \rightarrow 3$", r"$2 \rightarrow 3$"],
             "mutual_regulation": [r"$1 \rightarrow 2$", r"$1 \rightarrow 3$", r"$2 \leftrightarrow 3$"]}
INFERENCE = {1: "1 no regulation", 2: "2 regulation", 3: "3 regulation + heterogeneity", 4: "4 heterogeneity"}
TINTS = [1.0, 0.7, 0.45, 0.22]                      # fill strength of inferred scenario 1..4 (opaque blend with white)

project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
figure_data = os.path.join(project, "final_figure_data", "identifying_motifs")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "twin_cross_correlation_z_scores_motifs.csv"))
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "identifying_motifs", "6k_clones"))
ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "6k_clones"))
ap.add_argument("--thresholds", type=float, nargs=3, default=[1.96, 1.96, 1.96], help="z_rho, z_rho_s, z_rho_Delta (p < 0.05 two-sided)")
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

data = pd.read_csv(args.data)
data["gene_pair"] = data["gene_x"].str.extract(r"gene_(\d)")[0] + "," + data["gene_y"].str.extract(r"gene_(\d)")[0]
# scenario recomputed with p < 0.05 two-sided for z_rho, z_rho_s and z_rho_Delta (--thresholds 1.96 1.96 1.96, as the other heterogeneity_vs_regulation panels);
# the stored column inference_scenario_tb (1.96 / 2.326 / 1.96) is overwritten here
data["inference_scenario_tb"] = classify_inference_scenario(data.z_rho_tb.to_numpy(), data.z_rho_s_tb.to_numpy(), data.z_rho_Delta_tb.to_numpy(),
                                                            thresholds=tuple(args.thresholds), correction="none")
counts = data.groupby(["motif", "gene_pair", "inference_scenario_tb"]).size().rename("n_replicates").reset_index()
counts = counts.rename(columns={"inference_scenario_tb": "inferred_scenario"})
full = pd.MultiIndex.from_product([MOTIFS, PAIRS, list(INFERENCE)], names=["motif", "gene_pair", "inferred_scenario"])
counts = counts.set_index(["motif", "gene_pair", "inferred_scenario"]).reindex(full, fill_value=0).reset_index()
counts.to_csv(os.path.join(args.plot_data_dir, "scenario_assignment_counts.csv"), index=False)        # exactly what is plotted
n_rep = int(data.groupby(["motif", "gene_pair"]).size().iloc[0])

tint = lambda colour, t: tuple(1 - t * (1 - c) for c in matplotlib.colors.to_rgb(colour))
width = 0.19
fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), sharey=True)
fig.patch.set_alpha(0)
for m, (ax, motif, colour) in enumerate(zip(axes, MOTIFS, COLOURS)):
    ax.set_facecolor("none")
    for g, pair in enumerate(PAIRS):
        positions = g + 1 + (np.arange(4) - 1.5) * width * 1.1
        c = counts[(counts.motif == motif) & (counts.gene_pair == pair)].sort_values("inferred_scenario").n_replicates.values
        ax.bar(positions, c, width=width, color=[tint(colour, t) for t in TINTS], edgecolor=colour, linewidth=1)
        for p, v in zip(positions, c):
            ax.text(p, v + 1, str(v), ha="center", va="bottom", fontsize=9)
        ax.text(g + 1, -0.1, r"$" + pair.replace(",", ",\\ ") + r"$", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=12)
        ax.text(g + 1, -0.17, TRUE_EDGE[motif][g], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=11, color=colour)
    ax.set_xticks([g + 1 + (k - 1.5) * width * 1.1 for g in range(3) for k in range(4)])
    ax.set_xticklabels([str(k) for g in range(3) for k in INFERENCE])
    ax.set_title(MOTIF_NAMES[m], color=colour, fontsize=15, pad=10)
    ax.set_ylim(0, 1.08 * n_rep)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", which="both", bottom=True, top=False, left=True, right=False, length=4, width=1)
axes[0].set_ylabel(f"replicates (out of {n_rep})")
handles = [plt.Rectangle((0, 0), 1, 1, facecolor=tint("#555555", t), edgecolor="#555555") for t in TINTS]
fig.legend(handles, list(INFERENCE.values()), title="inferred scenario (bars left to right)", frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.08))
for artist in fig.findobj():                          # no clips/masks (Illustrator)
    if hasattr(artist, "set_clip_on"):
        artist.set_clip_on(False)
fig.savefig(os.path.join(args.out_dir, "scenario_assignment_bars.pdf"), format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
print("scenario_assignment_bars.pdf")
