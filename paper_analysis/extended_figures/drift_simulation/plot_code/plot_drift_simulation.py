"""Drift simulation (k_on ramp) extended figure: state trajectories (mean +- SD) and the z-scores of the drift systems.

Figure   : extended_figures / drift_simulation (new 2026-12-01).
Produces : final_plots/extended_figures/drift_simulation/
             trajectory_mRNA_y_<network>.pdf, trajectory_mRNA_x_<network>.pdf  mean +- SD of Y (X) mRNA per state over 0-48 h, system 0
                 (state alpha = the low k_on branch, state beta = the high branch; dashed line t1 = 1 h, dash-dot t2 = 20 h), as the
                 earlier drift figure (archived plot.ipynb, plot_state_dynamics)
             z_rho_drift.pdf  z-score of the gene co-expression rho (twin pairs at t2 = 20 h, N = 3000): the heterogeneity_vs_regulation two-state scenarios
                 (X,Y and X->Y, heterogeneity_vs_regulation colours, from the heterogeneity_vs_regulation table) next to the two drift systems (X,Y teal, X->Y olive); 250 x 125 pt
             z_rho_Delta_drift.pdf  the same for the z-score of the twin-difference correlation rho_Delta (column z_rho_Delta / z_rho_Delta_tb)
             z_adjusted_cross_drift.pdf + legend_z_adjusted_cross_drift.pdf  z-score of the persistence-adjusted cross-correlation of the
                 two-state and drift systems (column z_L_<d>_shuffle; the abbreviation L is not used in the figure): per network two boxes,
                 x(t1)->y(t2): rho_dag(x->y) - k_y rho_dag(y->y) (solid) and y(t1)->x(t2): rho_dag(y->x) - k_x rho_dag(x->x) (dashed).
                 k_y = rho_s(t1) / h_y(t1) if Y is heritable at t1 (one-sided test of h_y, BH over the two genes), else 0 (k_x likewise).
                 z = sign(rho(t2)) (value - mean of null) / SD of null over 10,000 re-pairings of the t2 cells against the t1 cells (k fixed).
                 Two-state scenarios (heterogeneity_vs_regulation colours; 6,000 + 6,000 clones of the low / high k_on simulations, analysis_code/two_state_zL_analysis.py) next to the drift systems (teal, olive).
             z_scores_drift.pdf  box plots over the 100 systems per network: z_rho and z_rho_Delta (twin pairs at t2 = 20 h),
                 z_dag X(t1) -> Y(t2) and Y(t1) -> X(t2), and the hESC direction score z_L (both directions; shuffle z of 10,000
                 re-pairings); dashed lines at +-1.96 (p = 0.05 two-sided)
           [2026-12-15, user] z_rho_drift, z_rho_Delta_drift and z_adjusted_cross_drift now show the two drift systems only (no two-state groups),
             each 162.7 x 125 pt incl. text: the three make one 494 pt row with 3 pt gaps; legend_z_adjusted_cross_drift 494 pt wide.
             y labels: "co-expression / z-score z_rho", "twin-difference correlation / z-score z_rho_Delta", "z-score of cross-correlation / adjusted for persistence".
Input    : final_figure_data/extended_figures/drift_simulation/analysis_data/{trajectory,z_scores}_<network>.csv
           (analysis_code/drift_simulation_analysis.py). No analysis here.
Plot data: final_figure_data/extended_figures/drift_simulation/plot_data/{trajectory_plot_data.csv, z_scores_plot_data.csv}
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF); 8 pt axes, 6 pt legends, 0.5 pt lines;
           234 x 189 pt per trajectory panel, 468 x 189 pt for the z-scores.
Usage    : python plot_drift_simulation.py
"""
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.patches import Patch
from paper_analysis.plot_helpers import figure_style as fs

matplotlib.use("Agg")
HERE = pathlib.Path(__file__).resolve().parent
FONT_DIR = HERE.parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts"
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(str(FONT_DIR / font_file))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.sans-serif": ["Arial"], "font.family": "sans-serif",
                     "mathtext.fontset": "cm", "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
                     "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "lines.linewidth": 0.5})

PROJECT = os.environ.get("TWINFER_PROJECT_ROOT", str(HERE.parents[5]))
DATA = os.path.join(PROJECT, "final_figure_data", "extended_figures", "drift_simulation")
ANALYSIS_DIR, PLOT_DATA_DIR = os.path.join(DATA, "analysis_data"), os.path.join(DATA, "plot_data")
OUT_DIR = os.path.join(PROJECT, "final_plots", "extended_figures", "drift_simulation")

NETWORKS = ["drift_A_B", "drift_A_to_B"]
NETWORK_TITLES = {"drift_A_B": "X, Y", "drift_A_to_B": r"X$\!\rightarrow\!$Y"}           # Arial letters, CM arrow
NETWORK_COLOURS = {"drift_A_B": "#bc2462", "drift_A_to_B": "#754c29"}                    # heterogeneity_vs_regulation colours of the two networks
GENES = {"gene_1_mRNA": "x", "gene_2_mRNA": "y"}
STATES = {"high": dict(label=r"state $\beta$ mean", colour="#6BAED6", fill_alpha=0.25, z=1),   # colours of the earlier drift figure
          "low": dict(label=r"state $\alpha$ mean", colour="#08519C", fill_alpha=0.25, z=2)}
T1, T2 = 1, 20
# z-score panel: (column, tick label)
Z_COLUMNS = [("z_rho_tb", r"$z_\rho$"), ("z_rho_Delta_tb", r"$z_{\hat{\rho}_\Delta}$"),
             ("z_dag_xy", r"$z^{\dagger}_{x \rightarrow y}$"), ("z_dag_yx", r"$z^{\dagger}_{y \rightarrow x}$"),
             ("z_L_xy_shuffle", r"$z_{L,\,x \rightarrow y}$"), ("z_L_yx_shuffle", r"$z_{L,\,y \rightarrow x}$")]
THRESHOLD = 1.96
BOX_W, BOX_GAP = 0.32, 0.36                                   # box width, distance of the two network boxes from the group centre (x2)

PANEL_W, PANEL_H = 234.0, 189.0                               # pt
LEFT, RIGHT, BOTTOM, TOP = 36.0, 6.0, 28.0, 14.0
Z_W = 2 * PANEL_W


def finish(fig, path):
    """Save ``fig`` as a transparent PDF without clip paths (Illustrator) and close it."""
    for artist in fig.findobj():                              # no clips/masks (Illustrator)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)   # fixed page size
    plt.close(fig)
    print(path)


FIG2_TABLE = os.path.join(PROJECT, "final_figure_data", "heterogeneity_vs_regulation", "analysis_data", "twin_covariance_decomposition_z_scores.csv")
FIG2_N = 3000                                                  # twin pairs of the heterogeneity_vs_regulation two-state scenarios (= N_b of the drift systems)
DRIFT_COLOURS = {"drift_A_B": "#1aa6a6", "drift_A_to_B": "#9a9a1f"}     # drift: own colours (X,Y teal, X->Y olive), none of the heterogeneity_vs_regulation / sign colours; the two-state scenarios keep their heterogeneity_vs_regulation colours
# z_rho plot groups: (x tick label, colour, scenario of the heterogeneity_vs_regulation table or the drift network)
Z_RHO_GROUPS = [("X, Y\n2 states", "#ee8d39", "A_B (two states)"), (r"X$\!\rightarrow\!$Y" + "\n2 states", "#006838", "A_to_B (two states)"),
                ("X, Y\ndrift", DRIFT_COLOURS["drift_A_B"], "drift_A_B"), (r"X$\!\rightarrow\!$Y" + "\ndrift", DRIFT_COLOURS["drift_A_to_B"], "drift_A_to_B")]
# z_L plot: the exact quantity is defined in the legend (no abbreviation L in the figure)
RHO_XY, RHO_YX = r"\hat{\rho}^{\dagger}_{x(t_1) \rightarrow y(t_2)}", r"\hat{\rho}^{\dagger}_{y(t_1) \rightarrow x(t_2)}"
RHO_YY, RHO_XX = r"\hat{\rho}^{\dagger}_{y(t_1) \rightarrow y(t_2)}", r"\hat{\rho}^{\dagger}_{x(t_1) \rightarrow x(t_2)}"
Z_ADJ_SERIES = [("z_L_xy_shuffle", "-", f"x$\\!\\rightarrow\\!$y: ${RHO_XY} - k_y {RHO_YY}$"),
                ("z_L_yx_shuffle", (0, (3, 2)), f"y$\\!\\rightarrow\\!$x: ${RHO_YX} - k_x {RHO_XX}$")]
Z_ADJ_YLABEL = "z-score of cross-correlation\nadjusted for persistence"
# [2026-12-15, user] the three separate plots (z_rho, z_rho_Delta, persistence-adjusted cross-correlation) show the drift systems only
# (the two-state groups of Z_RHO_GROUPS are left out); the three panels make one row of 494 pt (3 pt gaps), each panel width incl. its text.
SEPARATE_GROUPS = Z_RHO_GROUPS[2:]                                  # X, Y drift | X->Y drift
ROW_W, PANEL_GAP = 494.0, 3.0
SEPARATE_W = (ROW_W - 2 * PANEL_GAP) / 3                            # 162.7 pt per panel


# twin z-score plots of the two-state and drift groups: (column of the heterogeneity_vs_regulation table, column of the drift table, y label, pdf); labels as heterogeneity_vs_regulation
# TWIN_PLOTS = [("z_rho", "z_rho_tb", "z-score of gene\nco-expression $z_\\rho$", "z_rho_drift.pdf"),
#               ("z_rho_Delta", "z_rho_Delta_tb", "z-score of twin-difference\ncorrelation $z_{\\hat{\\rho}_\\Delta}$", "z_rho_Delta_drift.pdf")]   # [2026-12-15 replaced: user's y labels]
TWIN_PLOTS = [("z_rho", "z_rho_tb", "co-expression\nz-score $z_\\rho$", "z_rho_drift.pdf"),
              ("z_rho_Delta", "z_rho_Delta_tb", "twin-difference correlation\nz-score $z_{\\hat{\\rho}_\\Delta}$", "z_rho_Delta_drift.pdf")]   # [2026-12-15, user] symbol added back


def separate_plot(groups, path, ylabel, styles, w=250.0):
    """One unfilled-box plot (w x 125 pt): per group (tick label, colour, list of value arrays) one box per array (line style from ``styles``)."""
    # w, h = 250.0, 125.0                                            # 250 x 125 pt (user 2026-12-09)   [2026-12-15 replaced: width is an argument]
    h = 125.0
    fig = plt.figure(figsize=(w / 72, h / 72))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([40.0 / w, 28.0 / h, (w - 40.0 - 4.0) / w, (h - 28.0 - 6.0) / h])
    ax.set_facecolor("none")
    for y in (THRESHOLD, -THRESHOLD):
        ax.axhline(y, color="#808080", lw=0.5, ls=(0, (6, 2)))
    for i, (_, colour, arrays) in enumerate(groups):
        width = 0.8 / max(len(arrays), 2)
        for j, values in enumerate(arrays):
            box = ax.boxplot(values, positions=[i + 1 + (j - (len(arrays) - 1) / 2) * width], widths=width * 0.8, patch_artist=True,
                             showfliers=True, manage_ticks=False,
                             flierprops=dict(marker="o", markersize=1.5, markerfacecolor="none", markeredgecolor=colour, markeredgewidth=0.5))
            box["boxes"][0].set(facecolor="none", edgecolor=colour, linewidth=0.5, linestyle=styles[j])
            for line in box["whiskers"] + box["caps"] + box["medians"]:
                line.set(color=colour, linewidth=0.5, linestyle=styles[j])
    ax.set_xticks(range(1, len(groups) + 1), [g[0] for g in groups])
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(0.4, len(groups) + 0.6)
    ax.set_ylabel(ylabel, labelpad=1.5)
    finish(fig, path)


def main():
    """Save the plot data and draw the trajectory panels (one per network and gene) and the z-score panels."""
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PLOT_DATA_DIR, exist_ok=True)
    traj = pd.concat([pd.read_csv(os.path.join(ANALYSIS_DIR, f"trajectory_{n}.csv")) for n in NETWORKS], ignore_index=True)
    traj["lower"], traj["upper"] = traj["mean"] - traj["sd"], traj["mean"] + traj["sd"]
    traj.to_csv(os.path.join(PLOT_DATA_DIR, "trajectory_plot_data.csv"), index=False)
    z = pd.concat([pd.read_csv(os.path.join(ANALYSIS_DIR, f"z_scores_{n}.csv")) for n in NETWORKS], ignore_index=True)
    z_long = z.melt(id_vars=["network", "system"], value_vars=[c for c, _ in Z_COLUMNS], var_name="statistic", value_name="z")
    z_long.to_csv(os.path.join(PLOT_DATA_DIR, "z_scores_plot_data.csv"), index=False)

    # separate z_rho and z_L plots: z_rho of the heterogeneity_vs_regulation two-state scenarios (N = 3000) and the drift systems; z_L of the drift systems
    fig2 = pd.read_csv(FIG2_TABLE)
    fig2 = fig2[fig2.N == FIG2_N]
    def twin_values(scenario, fig2_column, drift_column):
        """Per-system values of one twin statistic: heterogeneity_vs_regulation table for the two-state scenarios, drift analysis table for the drift systems."""
        if scenario in set(fig2.scenario):
            return fig2[fig2.scenario == scenario][fig2_column].dropna().to_numpy()
        return z_long[(z_long.statistic == drift_column) & (z_long.network == scenario)].z.dropna().to_numpy()
    for fig2_column, drift_column, ylabel, pdf in TWIN_PLOTS:
        groups = [(label, colour, [twin_values(scenario, fig2_column, drift_column)]) for label, colour, scenario in SEPARATE_GROUPS]   # [2026-12-15] was Z_RHO_GROUPS
        separate_plot(groups, os.path.join(OUT_DIR, pdf), ylabel, ["-"], w=SEPARATE_W)
        pd.DataFrame([dict(scenario=sc, system=i, **{fig2_column: v}) for (_, _, sc), (_, _, (vals,)) in zip(SEPARATE_GROUPS, groups) for i, v in enumerate(vals)]
                     ).to_csv(os.path.join(PLOT_DATA_DIR, pdf.replace(".pdf", "_plot_data.csv")), index=False)
    two = pd.concat([pd.read_csv(os.path.join(ANALYSIS_DIR, f"z_scores_two_states_{n}.csv")) for n in ("A_B", "A_to_B")], ignore_index=True)
    two_long = two.melt(id_vars=["network", "system"], value_vars=[c for c, _, _ in Z_ADJ_SERIES], var_name="statistic", value_name="z")
    adj_long = pd.concat([z_long[z_long.statistic.isin([c for c, _, _ in Z_ADJ_SERIES])], two_long], ignore_index=True)
    groups = [(label, colour, [adj_long[(adj_long.statistic == c) & (adj_long.network == (scenario if scenario.startswith("drift") else "two_states_" + scenario.split(" ")[0]))].z.dropna().to_numpy()
                               for c, _, _ in Z_ADJ_SERIES]) for label, colour, scenario in SEPARATE_GROUPS]   # [2026-12-15] was Z_RHO_GROUPS
    # adj_long.to_csv(os.path.join(PLOT_DATA_DIR, "z_adjusted_cross_drift_plot_data.csv"), index=False)   # [2026-12-15 replaced: drift rows only, as plotted]
    adj_long[adj_long.network.str.startswith("drift")].to_csv(os.path.join(PLOT_DATA_DIR, "z_adjusted_cross_drift_plot_data.csv"), index=False)
    separate_plot(groups, os.path.join(OUT_DIR, "z_adjusted_cross_drift.pdf"), Z_ADJ_YLABEL, [st for _, st, _ in Z_ADJ_SERIES], w=SEPARATE_W)
    fs.save_legend_row([plt.Line2D([], [], color="black", lw=0.5, ls=st, label=lab) for _, st, lab in Z_ADJ_SERIES],
                       os.path.join(OUT_DIR, "legend_z_adjusted_cross_drift.pdf"), ROW_W / 72,   # [2026-12-15] was 2 * PANEL_W / 72
                       16.0 / 72, len(Z_ADJ_SERIES))

    # trajectories: one panel per network and gene
    for network in NETWORKS:
        for gene, short in GENES.items():
            fig = plt.figure(figsize=(PANEL_W / 72, PANEL_H / 72))
            fig.patch.set_alpha(0)
            ax = fig.add_axes([LEFT / PANEL_W, BOTTOM / PANEL_H, (PANEL_W - LEFT - RIGHT) / PANEL_W, (PANEL_H - BOTTOM - TOP) / PANEL_H])
            ax.set_facecolor("none")
            d = traj[(traj.network == network) & (traj.gene == gene)]
            for state, st in STATES.items():                   # SD bands first, then the means on top
                s = d[d.state == state].sort_values("time_step")
                ax.fill_between(s.time_step, s.lower, s.upper, color=st["colour"], alpha=st["fill_alpha"], linewidth=0, zorder=st["z"])
            for state, st in STATES.items():
                s = d[d.state == state].sort_values("time_step")
                ax.plot(s.time_step, s["mean"], color=st["colour"], lw=1.0, label=st["label"], zorder=4 + st["z"])
            ax.axvline(T1, color="black", lw=0.5, ls=(0, (3, 2)), label=rf"time $t_1 = {T1}$h", zorder=6)
            ax.axvline(T2, color="black", lw=0.5, ls=(0, (5, 2, 1, 2)), label=rf"time $t_2 = {T2}$h", zorder=6)
            ax.set_title(f"{NETWORK_TITLES[network]}    " + rf"$\mathrm{{mRNA}}_{short}$", pad=3)
            ax.set_xlabel("time [h]", labelpad=1.5)
            ax.set_ylabel("number of mRNA", labelpad=1.5)
            ax.set_xlim(-2, 50)
            ax.legend(loc="upper right", frameon=False, handlelength=1.8, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.3)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            finish(fig, os.path.join(OUT_DIR, f"trajectory_mRNA_{short}_{network}.pdf"))

    # z-scores: groups of two boxes (X, Y | X -> Y) per statistic
    fig = plt.figure(figsize=(Z_W / 72, PANEL_H / 72))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([LEFT / Z_W, BOTTOM / PANEL_H, (Z_W - LEFT - RIGHT) / Z_W, (PANEL_H - BOTTOM - TOP) / PANEL_H])
    ax.set_facecolor("none")
    for i, (column, _) in enumerate(Z_COLUMNS):
        for j, network in enumerate(NETWORKS):
            values = z_long[(z_long.statistic == column) & (z_long.network == network)].z.dropna().to_numpy()
            box = ax.boxplot(values, positions=[i + (j - 0.5) * BOX_GAP], widths=BOX_W, patch_artist=True, showfliers=True,
                             medianprops=dict(color="white", lw=0.5), whiskerprops=dict(color="black", lw=0.5),
                             capprops=dict(color="black", lw=0.5), boxprops=dict(color="black", lw=0.5),
                             flierprops=dict(marker="o", ms=1.5, mfc="none", mec="#52514e", mew=0.5))
            box["boxes"][0].set_facecolor(NETWORK_COLOURS[network])
    for y in (THRESHOLD, -THRESHOLD):
        ax.axhline(y, color="#52514e", lw=0.5, ls=(0, (5, 3)), zorder=1)
    ax.axhline(0, color="#898781", lw=0.5, ls=":", zorder=1)
    ax.set_xticks(range(len(Z_COLUMNS)))
    ax.set_xticklabels([label for _, label in Z_COLUMNS])
    ax.set_xlim(-0.6, len(Z_COLUMNS) - 0.4)
    ax.set_ylabel("z-score", labelpad=1.5)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [Patch(fc=NETWORK_COLOURS[n], ec="black", lw=0.5, label=NETWORK_TITLES[n] + ", drift") for n in NETWORKS]
    handles.append(plt.Line2D([], [], color="#52514e", lw=0.5, ls=(0, (5, 3)), label=rf"$\pm${THRESHOLD} (p = 0.05)"))
    ax.legend(handles=handles, loc="upper right", frameon=False, handlelength=1.4, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.3)
    finish(fig, os.path.join(OUT_DIR, "z_scores_drift.pdf"))


if __name__ == "__main__":
    main()
