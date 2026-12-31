"""Box plots of z_rho, z_rho_s and z_rho_Delta for the heterogeneity_vs_regulation scenarios (X,Y and X -> Y; one state and two states).

Makes  : z_rho_3000_twins.pdf (all four scenarios), z_rho_s_3000_twins.pdf (all but X,Y in one state),
         z_rho_Delta_3000_twins.pdf (the two-state scenarios); one box per scenario, 100 replicates.
Input  : analysis_data/twin_coexpression_decomposition_z_scores.csv, rows with N = --n-twins (3000 twin pairs at t2)
Output : final_plots/heterogeneity_vs_regulation/, and the plotted values in plot_data/3000_twins/z_scores_plot_data.csv
Run    : python3 plot_z_scores_twins.py [--data CSV] [--out-dir DIR] [--plot-data-dir DIR] [--n-twins 3000]
"""
# %% Imports
import sys
import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")                                   # draw to files only, no display needed
from paper_analysis.plot_helpers import figure_style as fs
from paper_analysis.plot_helpers.figure_style import content_box, pdf_width
fs.illustrator_style({"axes.labelsize": 18, "xtick.labelsize": 12, "ytick.labelsize": 12})

# %% Settings
THRESHOLD = 1.96                                  # dashed lines at +-THRESHOLD
SCENARIOS = ["X_Y (single state)", "X_to_Y (single state)", "X_to_Y (two states)", "X_Y (two states)"]
COLOURS = ["#bc2462", "#754c29", "#006838", "#ee8d39"]
PLOTS = [("z_rho", "z_rho_{n}_twins.pdf"),          # (column, file name); {n} = --n-twins
         ("z_rho_s", "z_rho_s_{n}_twins.pdf"),
         ("z_rho_Delta", "z_rho_Delta_{n}_twins.pdf")]
KEEP = {"z_rho": [0, 1, 2, 3], "z_rho_s": [1, 2, 3], "z_rho_Delta": [2, 3]}      # scenarios drawn per statistic (indices into SCENARIOS)

figure_data = os.path.join((os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first")), "final_figure_data", "heterogeneity_vs_regulation")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(figure_data, "analysis_data", "twin_coexpression_decomposition_z_scores.csv"))
ap.add_argument("--out-dir", default=os.path.join((os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first")), "final_plots", "heterogeneity_vs_regulation"))
ap.add_argument("--n-twins", type=int, default=3000, help="twin pairs per replicate (3000 = 12,000 clones in total)")
ap.add_argument("--plot-data-dir", default=None, help="default: final_figure_data/heterogeneity_vs_regulation/plot_data/<N>_twins")
args = ap.parse_args()
N_TWINS = args.n_twins
PLOTS = [(column, pdf_name.format(n=N_TWINS)) for column, pdf_name in PLOTS]
args.plot_data_dir = args.plot_data_dir or os.path.join(figure_data, "plot_data", f"{N_TWINS}_twins")
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

data = pd.read_csv(args.data)
data = data[data.N == N_TWINS]
assert len(data), f"no rows with N == {N_TWINS} in {args.data}"
data[data.scenario.isin(SCENARIOS)].melt(id_vars=["scenario", "replicate", "N"], value_vars=[c for c, _ in PLOTS], var_name="statistic", value_name="value") \
    .to_csv(os.path.join(args.plot_data_dir, "z_scores_plot_data.csv"), index=False)  # the plotted values

SHARED_YLIM = ("z_rho", "z_rho_s")                  # statistics drawn with the same y-axis limits

from matplotlib.transforms import ScaledTranslation, blended_transform_factory
from matplotlib.lines import Line2D
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2, "lines.linewidth": 0.5, "patch.linewidth": 0.5})
LINE_PT, WIDTH_PT, AXES_H_PT = 0.5, 110, 90
WIDTHS_PT = {"z_rho": 150, "z_rho_s": 110, "z_rho_Delta": 80}  # PDF width per plot incl. text; others WIDTH_PT
GROUP_OFFSET_PT = 14.5  # second label line: points below the x axis
X_MARGIN = 0.38  # x axis from the first box - X_MARGIN to the last box + X_MARGIN
PAPER_LABELS = ["X, Y", r"X$\!\rightarrow\!$Y", r"X$\!\rightarrow\!$Y", "X, Y"]
PAPER_GROUPS = ["1 state", "1 state", "2 states", "2 states"]   # second label line, one per run of equal neighbours
PAPER_YLABELS = {"z_rho": "z-score of expression\ncorrelation $z_{\\hat{\\rho}}$", "z_rho_s": "z-score of twin-shared\ncorrelation $z_{\\hat{\\rho}_s}$",
                 "z_rho_Delta": "z-score of twin-difference\ncorrelation $z_{\\hat{\\rho}_\\Delta}$"}


figures = []
for column, pdf_name in PLOTS:
    keep = KEEP[column]
    scenarios, labels, colours = [SCENARIOS[i] for i in keep], [PAPER_LABELS[i] for i in keep], [COLOURS[i] for i in keep]
    fig, ax = plt.subplots()
    ax.set_facecolor("none")
    fig.patch.set_alpha(0)
    for y in (THRESHOLD, -THRESHOLD):
        ax.axhline(y, linestyle="--", color="black", linewidth=LINE_PT, alpha=0.7, dashes=(6, 2))
    values = [data.loc[data.scenario == s, column].dropna().values for s in scenarios]
    box = ax.boxplot(values, positions=range(1, len(scenarios) + 1), patch_artist=True, showfliers=True, widths=0.4,
                     flierprops={"marker": "o", "markersize": 1.5, "markerfacecolor": "none", "markeredgewidth": LINE_PT})   # whiskers 1.5 IQR, points beyond = outliers
    for i, colour in enumerate(colours):
        box["fliers"][i].set_markeredgecolor(colour)
        box["fliers"][i].set_visible(len(box["fliers"][i].get_xdata()) > 0)   # an empty flier line sits at the origin and would widen the crop box
        box["boxes"][i].set_facecolor("none"); box["boxes"][i].set_edgecolor(colour); box["boxes"][i].set_linewidth(LINE_PT)
        box["medians"][i].set_color(colour); box["medians"][i].set_linewidth(LINE_PT)
        for line in box["whiskers"][2 * i:2 * i + 2] + box["caps"][2 * i:2 * i + 2]:
            line.set_color(colour); line.set_linewidth(LINE_PT)
    ax.set_xticks(range(1, len(scenarios) + 1), labels)
    groups = [PAPER_GROUPS[i] for i in keep]
    under = blended_transform_factory(ax.transData, ax.transAxes)
    start = 0
    for j in range(1, len(groups) + 1):                                         # one group label per run of equal neighbours
        if j == len(groups) or groups[j] != groups[start]:
            x0, x1 = start + 1, j                                               # box positions of the run
            ax.annotate(groups[start], xy=((x0 + x1) / 2, 0), xycoords=under, xytext=(0, -GROUP_OFFSET_PT), textcoords="offset points",
                        ha="center", va="top", fontsize=8, annotation_clip=False)
            line_y = ScaledTranslation(0, -(GROUP_OFFSET_PT - 1) / 72, fig.dpi_scale_trans)
            ax.add_line(Line2D([x0 - 0.3, x1 + 0.3], [0, 0], transform=under + line_y, color="black", linewidth=LINE_PT, clip_on=False))
            start = j
    ax.set_xlim(1 - X_MARGIN, len(scenarios) + X_MARGIN)
    ax.set_ylabel(PAPER_YLABELS[column])
    ax.tick_params(axis="both", which="both", top=False, right=False)
    ax.spines[["top", "right"]].set_visible(False)
    figures.append((column, fig, ax, pdf_name))

shared = [ax.get_ylim() for column, fig, ax, pdf_name in figures if column in SHARED_YLIM]
for column, fig, ax, pdf_name in figures:
    if column in SHARED_YLIM:
        ax.set_ylim(min(lo for lo, hi in shared), max(hi for lo, hi in shared))
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 6]
    if small:
        raise SystemExit(f"{pdf_name}: text smaller than 6 pt: {small}")
    fw, fh = 6.0, 5.0
    fig.set_size_inches(fw, fh)
    WIDTH_PT = WIDTHS_PT.get(column, 110)  # per-plot width
    w = WIDTH_PT - 40.0
    for _ in range(30):                                                         # axes width corrected until the PDF is WIDTH_PT wide
        ax.set_position([1.2 / fw, 1.5 / fh, w / 72 / fw, AXES_H_PT / 72 / fh])
        width = pdf_width(fig)
        if abs(width - WIDTH_PT) < 0.1:
            break
        w += WIDTH_PT - width
    fig.savefig(os.path.join(args.out_dir, pdf_name), format="pdf", bbox_inches=content_box(fig), pad_inches=0, facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    r = fig.canvas.get_renderer(); ext = [t.get_window_extent(r) for t in ax.get_xticklabels()]  # check: gaps between tick labels (pt)
    gaps = [round((b.x0 - a.x1) * 72 / fig.dpi, 1) for a, b in zip(ext, ext[1:])]
    print(f"{pdf_name}: {width:.2f} pt wide, axes {w:.1f} x {AXES_H_PT} pt")
    print(f"   gaps between x labels (pt): {gaps}")
