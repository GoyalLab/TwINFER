"""Summary bar plots for causal_direction_inference: inferred scenario of the 100 replicates and correct direction among scenario 2/3.

Figure   : causal_direction_inference (same six scenarios and colours as plot_z_scores_cross_correlation.py).
Produces : scenario_and_direction_bars.pdf, two panels:
             left   out of 100 replicates of each network, how many were assigned to inference scenario 1 (no regulation), 2 (regulation),
                    3 (regulation + heterogeneity) or 4 (heterogeneity); one group per network (coloured as in the box plots), 4 bars per group, scenario 1 to 4 with decreasing tint; the inferred scenario number is the tick label under each bar.
             right  of the replicates assigned to scenario 2 or 3 (open bar), how many had the direction identified correctly by the
                    cross-time correlation (filled bar). No bar for A,B (no regulation, no direction to find).
[2026-11-17] CURRENT RULES (p < 0.05 two-sided everywhere, as figure 2):
Scenario : recomputed here with twinfer's classify_inference_scenario from z_rho_tb, z_rho_s_tb, z_rho_Delta_tb with thresholds 1.96 / 1.96 / 1.96
           (--thresholds; no multiple-testing correction). The stored column inference_scenario_tb (1.96 / 2.326 / 1.96) is not used.
Direction: [2026-11-17: z_dir (exact variance) replaces z_h] z_h_xy and z_h_yx (directed_score_z_scores.py: z of |rho_cross| - |rho_s| with the h-corrected variance), each direction tested on its own:
           z_h_xy > 1.96 -> X -> Y, z_h_yx > 1.96 -> Y -> X, both -> both, neither -> none. Same rule in every scenario (no z_gamma, no mutual-inhibition rule).
           Right panel: of the replicates assigned to scenario 2 or 3 (open bar), how many get exactly the true direction (filled bar).
Input    : --data (z-score table, twin_cross_correlation_z_scores*.csv) and --directed-data (directed_score_z_scores*.csv), joined on scenario, rep.
The rules below were used until 2026-11-17 (kept for reference):
Direction: from the cross-time z-scores of the cross group (|z| > 1.96 is significant) with a rule that depends on the inferred scenario,
           because several states make both cross-time correlations significant even for a single edge:
             both z_dag_xy and z_dag_yx significantly negative (mutual inhibition) -> both directions (each direction tested independently);
             scenario 2 (single state)   each direction tested independently: only z_dag_xy -> X -> Y, only z_dag_yx -> Y -> X, both -> both, neither -> none;
             scenario 3 (heterogeneity)  z_gamma only (z-score of delta = |rho_dag_xy| - |rho_dag_yx| against its permutation null, computed for
                                         scenario 3 only): z_gamma > 1.96 -> X -> Y, z_gamma < -1.96 -> Y -> X, otherwise no direction (both dropped).
           Correct = X -> Y for A -> B and A -| B; both directions for the three networks with two links.
Input    : analysis_data/twin_cross_correlation_z_scores.csv (made by analysis_code/twin_cross_correlation_z_scores.py): scenario, rep,
           inference_scenario_tb (z_rho, z_rho_s, z_rho_Delta at t2 with thresholds 1.96 / 2.326 / 1.96, no multiple-testing correction), z_dag_xy, z_dag_yx, z_gamma.
Also saves plot_data/scenario_assignment_counts.csv and plot_data/direction_counts.csv (the plotted numbers).
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF).
Usage    : python plot_scenario_and_direction_bars.py [--data CSV] [--directed-data CSV] [--out-dir DIR] [--plot-data-dir DIR] [--z-threshold 1.96]
                                                      [--thresholds 1.96 1.96 1.96]
           12,000 clones: --data analysis_data/merged_12k_100systems/twin_cross_correlation_z_scores_12k.csv
                          --directed-data analysis_data/merged_12k_100systems/directed_score_z_scores_12k.csv --out-dir .../12k_clones --plot-data-dir .../12k_clones
"""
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
FONT_DIR = str(pathlib.Path(__file__).resolve().parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts") + "/"
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(FONT_DIR + font_file)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": ["Arial"], "font.family": "sans-serif",
                     "svg.fonttype": "none", "mathtext.fontset": "cm", "axes.labelsize": 16, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 12})

SCENARIOS = ["A_B", "A_to_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A", "A_and_B"]
LABELS = [r"$\mathrm{A,\ B}$", r"$\mathrm{A} \rightarrow \mathrm{B}$", r"$\mathrm{A} \dashv \mathrm{B}$",
          r"$\mathrm{A} \dashv \mathrm{B}$" "\n" r"$\mathrm{B} \dashv \mathrm{A}$",
          r"$\mathrm{A} \dashv \mathrm{B}$" "\n" r"$\mathrm{B} \rightarrow \mathrm{A}$",
          r"$\mathrm{A} \rightarrow \mathrm{B}$" "\n" r"$\mathrm{B} \rightarrow \mathrm{A}$"]
COLOURS = ["#bc2462", "#754c29", "#ee8d39", "#006838", "#2a6fb0", "#7b4fa3"]          # same as plot_z_scores_cross_correlation.py
INFERENCE = {1: "1\nno regulation", 2: "2\nregulation", 3: "3\nregulation +\nheterogeneity", 4: "4\nheterogeneity"}
TRUE_DIRECTION = {"A_to_B": "X->Y", "A_rep_B": "X->Y", "A_and_B_both_repress": "both", "A_rep_B_B_to_A": "both", "A_and_B": "both"}

project = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
figure_data = os.path.join(project, "final_figure_data", "causal_direction_inference")
ap = argparse.ArgumentParser()
# ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "twin_cross_correlation_z_scores.csv"))   # [2026-12-06 replaced: defaults now the 12,000-clone figure (tables in merged_12k_100systems)]
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "merged_12k_100systems", "twin_cross_correlation_z_scores_12k.csv"))
# ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "causal_direction_inference", "6k_clones"))   # [2026-12-06 replaced: defaults now the 12,000-clone figure (tables in merged_12k_100systems)]
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "causal_direction_inference", "12k_clones"))
# ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "6k_clones"))   # [2026-12-06 replaced: defaults now the 12,000-clone figure (tables in merged_12k_100systems)]
ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data", "12k_clones"))
ap.add_argument("--z-threshold", type=float, default=1.96)
# ap.add_argument("--directed-data", default=os.path.join(figure_data, "analysis_data", "directed_score_z_scores.csv"))   # [2026-12-06 replaced: defaults now the 12,000-clone figure (tables in merged_12k_100systems)]
ap.add_argument("--directed-data", default=os.path.join(figure_data, "analysis_data", "merged_12k_100systems", "directed_score_z_scores_12k.csv"))      # [2026-11-17]
ap.add_argument("--thresholds", type=float, nargs=3, default=[1.96, 1.96, 1.96], help="z_rho, z_rho_s, z_rho_Delta (two-sided p < 0.05)")
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

data = pd.read_csv(args.data)
# [2026-11-17] scenario recomputed with p < 0.05 two-sided for all three statistics; direction z_h from the directed-score table
data["inference_scenario_tb"] = classify_inference_scenario(data.z_rho_tb.to_numpy(), data.z_rho_s_tb.to_numpy(), data.z_rho_Delta_tb.to_numpy(),
                                                            thresholds=tuple(args.thresholds), correction="none")
# data = data.merge(pd.read_csv(args.directed_data)[["scenario", "rep", "z_h_xy", "z_h_yx"]], on=["scenario", "rep"], how="left", validate="one_to_one")   # [2026-11-17 replaced: sandwich z_sw]
# assert data[["z_h_xy", "z_h_yx"]].notna().all().all(), "z_h missing for some replicates: rerun the directed-score analysis"
# data = data.merge(pd.read_csv(args.directed_data)[["scenario", "rep", "z_sw_xy", "z_sw_yx"]], on=["scenario", "rep"], how="left", validate="one_to_one")      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
# data = data.merge(pd.read_csv(args.directed_data)[["scenario", "rep", "z_dir_xy", "z_dir_yx"]], on=["scenario", "rep"], how="left", validate="one_to_one")      [2026-12-03 replaced: --data has its own z_dir (same values to 4e-16); the directed-score table stays the source, as before]
data = data.drop(columns=["z_dir_xy", "z_dir_yx"], errors="ignore").merge(pd.read_csv(args.directed_data)[["scenario", "rep", "z_dir_xy", "z_dir_yx"]],
                                                                         on=["scenario", "rep"], how="left", validate="one_to_one")
# assert data[["z_sw_xy", "z_sw_yx"]].notna().all().all(), "z_sw missing for some replicates: rerun the directed-score analysis"      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
assert data[["z_dir_xy", "z_dir_yx"]].notna().all().all(), "z_dir missing for some replicates: rerun the directed-score analysis"
n_rep = data.groupby("scenario").size()
assigned = pd.crosstab(data.scenario, data.inference_scenario_tb).reindex(index=SCENARIOS, columns=list(INFERENCE), fill_value=0)
assigned.rename_axis(index="network", columns="inference_scenario").stack().rename("n_replicates").reset_index() \
    .to_csv(os.path.join(args.plot_data_dir, "scenario_assignment_counts.csv"), index=False)

regulated = data[data.inference_scenario_tb.isin([2, 3])].copy()
# [2026-11-17 replaced: z_dag / z_gamma / mutual-inhibition rules -> z_h of |rho_cross| - |rho_s|, each direction on its own, same rule in every scenario]
# x_sig, y_sig = regulated.z_dag_xy.abs() > args.z_threshold, regulated.z_dag_yx.abs() > args.z_threshold
# independent = np.select([x_sig & ~y_sig, ~x_sig & y_sig, x_sig & y_sig], ["X->Y", "Y->X", "both"], "none")
# # difference = np.where(regulated.p_delta < 0.05, np.where(regulated.delta > 0, "X->Y", "Y->X"), "undetermined")   # [2026-11-01 replaced by z_gamma]
# difference = np.where(regulated.z_gamma.abs() > args.z_threshold, np.where(regulated.z_gamma > 0, "X->Y", "Y->X"), "none")
# mutual_inhibition = (regulated.z_dag_xy < -args.z_threshold) & (regulated.z_dag_yx < -args.z_threshold)
# regulated["call"] = np.where(mutual_inhibition, "both", np.where(regulated.inference_scenario_tb == 2, independent, difference))
# x_sig, y_sig = regulated.z_h_xy > args.z_threshold, regulated.z_h_yx > args.z_threshold   # [2026-11-17 replaced: sandwich z_sw (directed_score_z_scores.py header)]
# x_sig, y_sig = regulated.z_sw_xy > args.z_threshold, regulated.z_sw_yx > args.z_threshold      [2026-12-03 renamed: z_sw -> z_dir, sandwich variance removed]
x_sig, y_sig = regulated.z_dir_xy > args.z_threshold, regulated.z_dir_yx > args.z_threshold
regulated["call"] = np.select([x_sig & ~y_sig, ~x_sig & y_sig, x_sig & y_sig], ["X->Y", "Y->X", "both"], "none")
direction = pd.DataFrame({"network": [s for s in SCENARIOS if s != "A_B"]})
direction["n_scenario_2_or_3"] = [int((regulated.scenario == s).sum()) for s in direction.network]
direction["n_correct_direction"] = [int(((regulated.scenario == s) & (regulated.call == TRUE_DIRECTION[s])).sum()) for s in direction.network]
direction.to_csv(os.path.join(args.plot_data_dir, "direction_counts.csv"), index=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 6), gridspec_kw=dict(width_ratios=[1.6, 1]))
fig.patch.set_alpha(0)
TINTS = [1.0, 0.7, 0.45, 0.22]                                             # fill strength of inferred scenario 1..4 (opaque blend with white)
tint = lambda colour, t: tuple(1 - t * (1 - c) for c in matplotlib.colors.to_rgb(colour))
width = 0.19
for g, (scenario, colour) in enumerate(zip(SCENARIOS, COLOURS)):          # left: one group per network, 4 bars (inferred scenario 1..4)
    positions = g + 1 + (np.arange(4) - 1.5) * width * 1.1
    counts = assigned.loc[scenario].values
    ax1.bar(positions, counts, width=width, color=[tint(colour, t) for t in TINTS], edgecolor=colour, linewidth=1)
    for p, c, k in zip(positions, counts, INFERENCE):
        ax1.text(p, c + 1, str(c), ha="center", va="bottom", fontsize=9)
ax1.set_xticks([g + 1 + (k - 1.5) * width * 1.1 for g in range(len(SCENARIOS)) for k in range(4)])      # under every bar: its inferred scenario
ax1.set_xticklabels([str(k) for g in range(len(SCENARIOS)) for k in INFERENCE])
for g, label in enumerate(LABELS):                                          # under each group: the network
    ax1.text(g + 1, -0.1, label, transform=ax1.get_xaxis_transform(), ha="center", va="top", fontsize=12)
ax1.set_ylabel(f"replicates (out of {int(n_rep.iloc[0])})")
ax1.set_ylim(0, 105)
handles = [plt.Rectangle((0, 0), 1, 1, facecolor=tint("#555555", t), edgecolor="#555555") for t in TINTS]
ax1.legend(handles, [l.replace("\n", " ") for l in INFERENCE.values()], title="inferred scenario (bars left to right)", frameon=False, ncol=4,
           loc="upper center", bbox_to_anchor=(0.5, 1.2))

for i, row in direction.iterrows():                                        # right: one open (total) and one filled (correct) bar per network
    colour = COLOURS[SCENARIOS.index(row.network)]
    ax2.bar(i + 1, row.n_scenario_2_or_3, width=0.6, facecolor="none", edgecolor=colour, linewidth=2)
    ax2.bar(i + 1, row.n_correct_direction, width=0.6, color=colour)
    ax2.text(i + 1, row.n_scenario_2_or_3 + 1, f"{row.n_correct_direction}/{row.n_scenario_2_or_3}", ha="center", va="bottom", fontsize=11)
ax2.set_xticks(range(1, len(direction) + 1))
ax2.set_xticklabels([LABELS[SCENARIOS.index(s)] for s in direction.network])
ax2.set_ylabel("replicates in scenario 2 or 3")
# ax2.set_title("correct direction from cross-correlation (filled)", fontsize=13)   # [2026-11-17 replaced]
ax2.set_title(r"correct direction from $|\hat{\rho}^{\dagger}| - |\hat{\rho}_s|$ (filled)", fontsize=13)
ax2.set_ylim(0, 105)
for ax in (ax1, ax2):
    ax.set_facecolor("none")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", which="both", bottom=True, top=False, left=True, right=False, length=4, width=1)
for artist in fig.findobj():                                              # no clips/masks (Illustrator)
    if hasattr(artist, "set_clip_on"):
        artist.set_clip_on(False)
fig.savefig(os.path.join(args.out_dir, "scenario_and_direction_bars.pdf"), format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
print(assigned.to_string()); print(direction.to_string(index=False))
