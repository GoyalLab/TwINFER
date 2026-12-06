"""Drift simulation (k_on ramp) extended figure: state trajectories (mean +- SD) and the z-scores of the drift systems.

Figure   : extended_figures / drift_simulation (new 2026-12-01).
Produces : final_plots/extended_figures/drift_simulation/
             trajectory_mRNA_y_<network>.pdf, trajectory_mRNA_x_<network>.pdf  mean +- SD of Y (X) mRNA per state over 0-48 h, system 0
                 (state alpha = the low k_on branch, state beta = the high branch; dashed line t1 = 1 h, dash-dot t2 = 20 h), as the
                 earlier drift figure (archived plot.ipynb, plot_state_dynamics)
             z_scores_drift.pdf  box plots over the 100 systems per network: z_rho and z_rho_Delta (twin pairs at t2 = 20 h),
                 z_dag X(t1) -> Y(t2) and Y(t1) -> X(t2), and the hPSC direction score z_L (both directions; shuffle z of 10,000
                 re-pairings); dashed lines at +-1.96 (p = 0.05 two-sided)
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
NETWORK_COLOURS = {"drift_A_B": "#bc2462", "drift_A_to_B": "#754c29"}                    # Figure 2 colours of the two networks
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
    for artist in fig.findobj():                              # no clips/masks (Illustrator)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)   # fixed page size
    plt.close(fig)
    print(path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PLOT_DATA_DIR, exist_ok=True)
    traj = pd.concat([pd.read_csv(os.path.join(ANALYSIS_DIR, f"trajectory_{n}.csv")) for n in NETWORKS], ignore_index=True)
    traj["lower"], traj["upper"] = traj["mean"] - traj["sd"], traj["mean"] + traj["sd"]
    traj.to_csv(os.path.join(PLOT_DATA_DIR, "trajectory_plot_data.csv"), index=False)
    z = pd.concat([pd.read_csv(os.path.join(ANALYSIS_DIR, f"z_scores_{n}.csv")) for n in NETWORKS], ignore_index=True)
    z_long = z.melt(id_vars=["network", "system"], value_vars=[c for c, _ in Z_COLUMNS], var_name="statistic", value_name="z")
    z_long.to_csv(os.path.join(PLOT_DATA_DIR, "z_scores_plot_data.csv"), index=False)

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
