"""Summary bar plots of the parameter scan: inferred scenario of the single-state systems and correct direction among scenarios 2 and 3.

Figure   : parameter_scan (A -> B and A -| B, 25,000 single-state parameter sets each, 6,000 twin pairs split 1500 : 3000 : 1500 = t1 : cross group : t2).
NOW: input analysis_data/twin_covariance_decomposition_z_scores_3000_twins_direction.csv (twin_covariance_decomposition_z_scores.py
           --n-twins 3000 --direction): z_rho, z_rho_s, z_rho_Delta from 3,000 twin pairs at t2 = 20 h, z_dag_xy / z_dag_yx from all 6,000 clones (one
           sister at 1 h, the other at 20 h); single-state systems; scenario thresholds 1.96 / 1.96 / 1.96 (p < 0.05 two-sided, package classifier);
           direction only for scenario 2 (|z_rho| > 1.96, |z_rho_s| < 1.96), each direction tested on its own (|z_dag| > 1.96), no z_gamma.
           Two 100 pt wide PDFs (no text below 6 pt): scenario_bars.pdf and direction_bars.pdf. The text below describes the old version.
Produces : scenario_and_direction_bars.pdf, two panels:
             left   percentage of the systems of each topology assigned to inference scenario 1 (no regulation), 2 (regulation), 3 (regulation +
                    heterogeneity) or 4 (heterogeneity): z_rho, z_rho_s, z_rho_Delta at t2, thresholds 1.96 / 2.326 / 1.96, no correction.
             right  percentage of the systems in scenario 2 and in scenario 3 whose direction (true answer: X -> Y) was identified correctly.
Direction: |z| > 1.96 is significant.
             both z_dag_xy and z_dag_yx significantly negative (mutual inhibition) -> both directions (wrong here: a single edge);
             scenario 2  each direction tested independently: only z_dag_xy -> X -> Y, only z_dag_yx -> Y -> X, both -> both, neither -> none;
             scenario 3  z_gamma only (z-score of |rho_dag_xy| - |rho_dag_yx| against its permutation null): > 1.96 -> X -> Y, < -1.96 -> Y -> X,
                         otherwise no direction.
Input    : analysis_data/twin_cross_correlation_z_scores.csv (analysis_code/twin_cross_correlation_z_scores.py): topology, inference_scenario_tb,
           z_dag_xy, z_dag_yx, z_gamma. Systems without a scenario label (a gene without variance at t2) are left out.
Also saves plot_data/scenario_fractions.csv and plot_data/direction_correct_fractions.csv (the plotted numbers).
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF); colours of the two topologies as in causal_direction_inference.
Usage    : python plot_scenario_and_direction_bars.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR] [--z-threshold 1.96]
"""
# %% Imports
import sys
import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from paper_analysis.plot_helpers import figure_style as fs
from paper_analysis.plot_helpers.figure_style import clear_of_diagonal, unit_square
fs.illustrator_style({"axes.labelsize": 16, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})

# %% Settings
TOPOLOGIES = ["A_to_B", "A_rep_B"]
LABELS = [r"$\mathrm{A} \rightarrow \mathrm{B}$", r"$\mathrm{A} \dashv \mathrm{B}$"]
COLOURS = ["#754c29", "#ee8d39"]                                                  # as in causal_direction_inference
INFERENCE = {1: "1\nno regulation", 2: "2\nregulation", 3: "3\nregulation +\nheterogeneity", 4: "4\nheterogeneity"}
TINTS = [1.0, 0.7, 0.45, 0.22]
tint = lambda colour, t: tuple(1 - t * (1 - c) for c in matplotlib.colors.to_rgb(colour))

project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
figure_data = os.path.join(project, "final_figure_data", "parameter_scan")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "twin_covariance_decomposition_z_scores_3000_twins_direction.csv"))
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "parameter_scan"))
ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data"))
ap.add_argument("--z-threshold", type=float, default=1.96)
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

#     ax.spines[["top", "right"]].set_visible(False)

# ================================================================================================================================
# size rule of the user: every plot exactly 100 pt wide (all text included) and no text smaller than 6 pt.
# The panel is resized until the tight PDF is WIDTH_PT wide; legends (with the AUROC / AUPRC values) go under the panel.
# ================================================================================================================================
import matplotlib.text
from matplotlib.transforms import IdentityTransform
WIDTH_PT, MIN_FONT_PT = 100, 6
plt.rcParams.update({"font.size": 6, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "legend.title_fontsize": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2})


# %% Functions
def save_100pt(fig, ax, path, height_ratio=1.0, below=None):
    """One panel of exactly WIDTH_PT (paper_analysis.plot_helpers.figure_style.save_fixed_width)."""
    fs.save_fixed_width(fig, ax, path, WIDTH_PT, MIN_FONT_PT, height_ratio, below, below_ref="axes")


# %% Run
LEGEND = dict(loc="upper left", frameon=False, handlelength=2.2, borderaxespad=0, borderpad=0, labelspacing=0.3, handletextpad=0.5, alignment="left")

from twinfer.inference.covariance_decomposition_z_scores import classify_inference_scenario

t = args.z_threshold
data = pd.read_csv(args.data)
data = data[(data.system == "single_state") & data.topology.isin(TOPOLOGIES)].copy()
data["inference_scenario"] = classify_inference_scenario(data.z_rho, data.z_rho_s, data.z_rho_Delta, thresholds=(t, t, t))
data = data[data.inference_scenario.notna()]
counts = pd.crosstab(data.topology, data.inference_scenario.astype(int)).reindex(index=TOPOLOGIES, columns=list(INFERENCE), fill_value=0)
fractions = counts.div(counts.sum(axis=1), axis=0) * 100
pd.concat([counts.stack().rename("n_systems"), fractions.stack().rename("percent")], axis=1).rename_axis(["topology", "inference_scenario"]) \
    .reset_index().to_csv(os.path.join(args.plot_data_dir, "scenario_fractions.csv"), index=False)

# direction: only scenario 2 (|z_rho| > t, |z_rho_s| < t); each direction tested on its own with z_dag (all 6,000 clones); true answer X -> Y
x_sig, y_sig = data.z_dag_xy.abs() > t, data.z_dag_yx.abs() > t
data["call"] = np.select([x_sig & ~y_sig, ~x_sig & y_sig, x_sig & y_sig], ["X->Y", "Y->X", "both"], "none")
rows = []
for topology in TOPOLOGIES:
    d = data[(data.topology == topology) & (data.inference_scenario == 2)]
    rows.append(dict(topology=topology, inference_scenario=2, n_systems=len(d), n_correct=int((d.call == "X->Y").sum()), n_reverse=int((d.call == "Y->X").sum()),
                     n_both=int((d.call == "both").sum()), n_none=int((d.call == "none").sum())))
correct = pd.DataFrame(rows)
correct["percent_correct"] = correct.n_correct / correct.n_systems * 100
correct.to_csv(os.path.join(args.plot_data_dir, "direction_correct_fractions.csv"), index=False)
SMALL_LABELS = [r"$\mathrm{X} \rightarrow \mathrm{Y}$", r"$\mathrm{X} \dashv \mathrm{Y}$"]

# scenario_bars.pdf: per topology 4 bars (inferred scenario 1..4)
fig, ax = plt.subplots()
fig.patch.set_alpha(0)
width = 0.19
for g, colour in enumerate(COLOURS):
    positions = g + 1 + (np.arange(4) - 1.5) * width * 1.1
    for p, k, tt in zip(positions, INFERENCE, TINTS):
        value = fractions.loc[TOPOLOGIES[g], k]
        ax.bar(p, value, width=width, color=tint(colour, tt), edgecolor=colour, linewidth=0.5)
        ax.text(p, value + 2, f"{value:.1f}", ha="center", va="bottom", fontsize=6, rotation=90)
ax.set_xticks([g + 1 + (k - 1.5) * width * 1.1 for g in range(2) for k in range(4)], [str(k) for g in range(2) for k in INFERENCE])
for g, label in enumerate(SMALL_LABELS):
    ax.annotate(label, (g + 1, 0), xycoords=("data", "axes fraction"), xytext=(0, -11), textcoords="offset points", ha="center", va="top", fontsize=7)
ax.set_ylabel("systems (%)")
ax.set_ylim(0, 100)
ax.set_facecolor("none")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="both", which="both", top=False, right=False)
handles = [plt.Rectangle((0, 0), 1, 1, facecolor=tint("#555555", tt), edgecolor="#555555", linewidth=0.5) for tt in TINTS]
legend = ax.legend(handles, ["1 no regulation", "2 regulation", "3 regulation +\n   heterogeneity", "4 heterogeneity"], title="inferred scenario", handlelength=1.2, **{k: v for k, v in LEGEND.items() if k != "handlelength"})
save_100pt(fig, ax, os.path.join(args.out_dir, "scenario_bars.pdf"), height_ratio=1.0, below=legend)

# direction_bars.pdf: scenario-2 systems, outline = 100 %, filled = correct direction (X -> Y only)
fig, ax = plt.subplots()
fig.patch.set_alpha(0)
for g, colour in enumerate(COLOURS):
    row = correct.iloc[g]
    ax.bar(g + 1, 100, width=0.55, facecolor="none", edgecolor=colour, linewidth=0.8)
    ax.bar(g + 1, row.percent_correct, width=0.55, color=tint(colour, TINTS[1]), edgecolor=colour, linewidth=0.5)
    ax.text(g + 1, row.percent_correct - 2, f"{row.percent_correct:.1f}", ha="center", va="top", fontsize=6)
ax.set_xticks([1, 2], [f"{label}\n{r.n_correct}/{r.n_systems}" for label, r in zip(SMALL_LABELS, correct.itertuples())])
ax.set_xlim(0.4, 2.6)
ax.set_ylim(0, 100)
ax.set_ylabel("correct direction (%)")
ax.set_xlabel("scenario 2 systems")
ax.set_facecolor("none")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="both", which="both", top=False, right=False)
save_100pt(fig, ax, os.path.join(args.out_dir, "direction_bars.pdf"), height_ratio=1.1)
print(fractions.round(1).to_string()); print(correct.round(1).to_string(index=False))
