"""Paper-style box plots: how capture variation and CP10k normalisation change the Figure 2 z-scores (heterogeneity_vs_regulation).

Produces : z_rho_capture.pdf, z_rho_s_capture.pdf, z_rho_delta_capture.pdf (one PDF per statistic, WIDTH_PT wide including all text).
Boxes    : per scenario (A,B / A->B, 1 state / 2 states, the Figure 2 colours) three conditions, 100 systems each, N = 3,000 twin pairs:
             no thinning                     unfilled box (as in Figure 2)
             cell factor + p 0.5, raw counts dashed box: per-cell capture factor (log-normal, mean 1, CV 0.3, independent between sisters)
                                             then Binomial(count, 0.5) capture; scored on the raw counts
             + CP10k (1,000 UMIs)            hatched box: the same counts, log1p(count / library x 1e4); library = network counts + the
                                             rest of the transcriptome, Poisson(1,000 x s_cell x p) UMIs per cell
Inputs   : <data-dir>/fig2_none.csv, fig2_both_p0.5_cv0.3.csv, fig2_both_p0.5_cv0.3_lib1000.csv
           (score_capture_thinning.py and score_capture_libsize.py; columns scenario, rep, N, z_rho, z_rho_s, z_rho_Delta). No analysis here.
Plot data: <plot-data-dir>/fig2_capture_plot_data.csv (scenario, condition, rep, statistic, value): the plotted values.
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF), 8 pt labels, 6 pt legend, 0.5 pt lines,
           dashed lines at +-1.96, outliers drawn (1.5 IQR whiskers), z_rho and z_rho_s on the same y limits, as the final Figure 2 panels
           (heterogeneity_vs_regulation/plot_code/plot_z_scores_6000_twins.py).
Usage    : python plot_fig2_capture_paper.py [--data-dir DIR] [--out-dir DIR] [--plot-data-dir DIR]
Requires : numpy, pandas, matplotlib (twinfer-code environment). Runtime a few seconds.
"""
import argparse
import io
import os
import pathlib
import re

import matplotlib
matplotlib.use("Agg")                                                   # draw to files only
import matplotlib.pyplot as plt                                         # noqa: E402
import pandas as pd                                                     # noqa: E402
from matplotlib import hatch as mhatch                                  # noqa: E402
from matplotlib import font_manager as fm                               # noqa: E402
from matplotlib.lines import Line2D                                     # noqa: E402
from matplotlib.patches import Patch                                    # noqa: E402
from matplotlib.transforms import Bbox, ScaledTranslation, blended_transform_factory   # noqa: E402

# FONT_DIR = pathlib.Path(__file__).resolve().parents[2] / "package" / "twinfer" / "plotting" / "assets" / "fonts"   # [2026-12-06 replaced: moved one level deeper, the repository root is parents[4]]
FONT_DIR = pathlib.Path(__file__).resolve().parents[4] / "package" / "twinfer" / "plotting" / "assets" / "fonts"   # Arial shipped with the package
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(str(FONT_DIR / font_file))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.sans-serif": ["Arial"], "font.family": "sans-serif",
                     "mathtext.fontset": "cm", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2,
                     "lines.linewidth": 0.5, "patch.linewidth": 0.5, "hatch.linewidth": 0.5})

mhatch.SmallFilledCircles.size = 0.06                                   # [2026-11-29] (user) smaller dots in the "...." hatch (matplotlib default 0.1)
# [2026-12-06 moved one level deeper] PROJECT = os.environ.get("TWINFER_PROJECT_ROOT", str(pathlib.Path(__file__).resolve().parents[4]))
PROJECT = os.environ.get("TWINFER_PROJECT_ROOT", str(pathlib.Path(__file__).resolve().parents[6]))
LINE_PT, WIDTH_PT, AXES_H_PT = 0.5, 178, 90                             # 3 PDFs + 2 gaps of 3 pt = a 540 pt row
THRESHOLD, N_TWINS = 1.96, 3000
GROUP_OFFSET_PT = 14.5                                                  # second x-label line ("1 state" / "2 states"): pt below the axis
# scenarios in the order and colours of the final Figure 2
SCENARIOS = ["A_B (single state)", "A_to_B (single state)", "A_to_B (two states)", "A_B (two states)"]
LABELS = ["A, B", r"A$\!\rightarrow\!$B", r"A$\!\rightarrow\!$B", "A, B"]
GROUPS = ["1 state", "1 state", "2 states", "2 states"]
COLOURS = ["#bc2462", "#754c29", "#006838", "#ee8d39"]
# conditions: (file suffix, legend text, box style)
CONDITIONS = [("none", "no thinning", "open"),
              # ("both_p0.5_cv0.3", "cell factor + p 0.5, raw", "filled"),
              # ("both_p0.5_cv0.3", "cell factor + p 0.5, raw", "dotted"),   # [2026-11-29] dotted hatch (user)
              ("both_p0.5_cv0.3", "cell factor + p 0.5, raw", "dashed"),   # [2026-11-29] dashed outline (user: dots unreadable in short boxes)
              ("both_p0.5_cv0.3_lib1000", "+ CP10k (1,000 UMIs)", "hatched")]
DASH = (0, (2, 1))                                                      # [2026-11-29] dash pattern of the raw-count boxes (2 pt on, 1 pt off)
OFFSETS, BOX_W = [-0.27, 0.0, 0.27], 0.22                               # box positions around each scenario centre
STATS = [("z_rho", "z-score of expression\ncorrelation $z_\\rho$", "z_rho_capture.pdf"),
         ("z_rho_s", "z-score of twin-shared\ncorrelation $z_{\\rho_s}$", "z_rho_s_capture.pdf"),
         ("z_rho_Delta", "z-score of twin-difference\ncorrelation $z_{\\hat{\\rho}_\\Delta}$", "z_rho_delta_capture.pdf")]
SHARED_YLIM = ("z_rho", "z_rho_s")
LEGEND_IN = "z_rho"                                                     # the legend is drawn in this PDF only

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=os.path.join(PROJECT, "analysis_data", "capture_thinning_20261129"))
ap.add_argument("--out-dir", default=os.path.join(PROJECT, "final_plots", "capture_thinning"))
ap.add_argument("--plot-data-dir", default=os.path.join(PROJECT, "final_figure_data", "capture_thinning", "plot_data"))
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.plot_data_dir, exist_ok=True)

# ---- data: the three condition tables, N = 3,000, the four Figure 2 scenarios; saved as the plot data
frames = []
for suffix, _, _ in CONDITIONS:
    t = pd.read_csv(os.path.join(args.data_dir, f"fig2_{suffix}.csv"))
    t = t[(t.N == N_TWINS) & t.scenario.isin(SCENARIOS)]
    frames.append(t.assign(condition=suffix)[["scenario", "condition", "rep", "z_rho", "z_rho_s", "z_rho_Delta"]])
data = pd.concat(frames, ignore_index=True)
assert data.groupby(["scenario", "condition"]).size().eq(100).all(), "expected 100 systems per scenario and condition"
data.melt(id_vars=["scenario", "condition", "rep"], var_name="statistic", value_name="value") \
    .to_csv(os.path.join(args.plot_data_dir, "fig2_capture_plot_data.csv"), index=False)


def style_box(box, i, colour, kind):
    """Box i: open = unfilled in the scenario colour; filled = solid colour, white median; hatched = white with colour hatching."""
    patch = box["boxes"][i]
    patch.set_edgecolor(colour)
    patch.set_linewidth(LINE_PT)
    if kind == "open":
        patch.set_facecolor("none")
    # elif kind == "filled":                                          # [2026-11-29 replaced (user): dotted hatch instead of a solid fill]
    #     patch.set_facecolor(colour)
    elif kind == "dashed":                                              # [2026-11-29] (user) dashed outline instead of the dotted hatch
        patch.set_facecolor("none")
    elif kind == "dotted":
        patch.set_facecolor("white")                                    # opaque fill so the hatch shows in the PDF
        # patch.set_hatch("....")                                       # [2026-11-29 replaced (user): dots too sparse in short boxes]
        patch.set_hatch("........")                                     # denser dots: visible in boxes a few pt tall
    else:
        patch.set_facecolor("white")                                    # opaque fill so the hatch shows in the PDF
        patch.set_hatch("//////")
    # box["medians"][i].set_color("white" if kind == "filled" else colour)
    box["medians"][i].set_color(colour)
    box["medians"][i].set_linewidth(LINE_PT)
    for line in box["whiskers"][2 * i:2 * i + 2] + box["caps"][2 * i:2 * i + 2]:
        line.set_color(colour)
        line.set_linewidth(LINE_PT)
    if kind == "dashed":                                                # box edge, median, whiskers and caps dashed
        patch.set_linestyle(DASH)
        for line in [box["medians"][i]] + box["whiskers"][2 * i:2 * i + 2] + box["caps"][2 * i:2 * i + 2]:
            line.set_linestyle(DASH)
    box["fliers"][i].set_markeredgecolor(colour)
    box["fliers"][i].set_visible(len(box["fliers"][i].get_xdata()) > 0)   # an empty flier line would widen the crop box


def content_box(fig):
    """Crop box (inches): tight box joined with the axis labels, 1.5 pt above and below."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [label for ax in fig.axes for label in (ax.xaxis.label, ax.yaxis.label)]
    box = Bbox.union([fig.get_tightbbox(renderer)] + [lab.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted()) for lab in labels])
    return Bbox.from_extents(box.x0, box.y0 - 1.5 / 72, box.x1, box.y1 + 1.5 / 72)


def pdf_width(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf", bbox_inches=content_box(fig), pad_inches=0, transparent=True)
    return float(re.search(rb"MediaBox \[ *0 0 ([\d.]+)", buffer.getvalue()).group(1))


figures = []
for column, ylabel, pdf_name in STATS:
    fig, ax = plt.subplots()
    ax.set_facecolor("none")
    fig.patch.set_alpha(0)
    for y in (THRESHOLD, -THRESHOLD):
        ax.axhline(y, linestyle="--", color="black", linewidth=LINE_PT, alpha=0.7, dashes=(6, 2))
    for ci, (suffix, _, kind) in enumerate(CONDITIONS):
        values = [data.loc[(data.scenario == s) & (data.condition == suffix), column].dropna().values for s in SCENARIOS]
        box = ax.boxplot(values, positions=[si + 1 + OFFSETS[ci] for si in range(len(SCENARIOS))], widths=BOX_W, patch_artist=True,
                         showfliers=True, flierprops={"marker": "o", "markersize": 1.5, "markerfacecolor": "none", "markeredgewidth": LINE_PT})
        for si, colour in enumerate(COLOURS):
            style_box(box, si, colour, kind)
    ax.set_xticks(range(1, len(SCENARIOS) + 1), LABELS)
    under = blended_transform_factory(ax.transData, ax.transAxes)
    start = 0
    for j in range(1, len(GROUPS) + 1):                                 # one group label + line per run of equal neighbours
        if j == len(GROUPS) or GROUPS[j] != GROUPS[start]:
            x0, x1 = start + 1, j
            ax.annotate(GROUPS[start], xy=((x0 + x1) / 2, 0), xycoords=under, xytext=(0, -GROUP_OFFSET_PT), textcoords="offset points",
                        ha="center", va="top", fontsize=8, annotation_clip=False)
            line_y = ScaledTranslation(0, -(GROUP_OFFSET_PT - 1) / 72, fig.dpi_scale_trans)
            ax.add_line(Line2D([x0 - 0.4, x1 + 0.4], [0, 0], transform=under + line_y, color="black", linewidth=LINE_PT, clip_on=False))
            start = j
    ax.set_xlim(0.55, len(SCENARIOS) + 0.45)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", which="both", top=False, right=False)
    ax.spines[["top", "right"]].set_visible(False)
    if column == LEGEND_IN:                                             # condition key in grey, above the axes
        handles = [Patch(facecolor="none", edgecolor="0.3", linewidth=LINE_PT),
                   # Patch(facecolor="0.3", edgecolor="0.3", linewidth=LINE_PT),
                   # Patch(facecolor="white", edgecolor="0.3", hatch="........", linewidth=LINE_PT),
                   Patch(facecolor="none", edgecolor="0.3", linestyle=DASH, linewidth=LINE_PT),
                   Patch(facecolor="white", edgecolor="0.3", hatch="//////", linewidth=LINE_PT)]
        ax.legend(handles, [c[1] for c in CONDITIONS], loc="lower left", bbox_to_anchor=(0, 1.02), ncol=1, frameon=False,
                  handlelength=1.2, handleheight=0.9, borderaxespad=0, borderpad=0, labelspacing=0.3, handletextpad=0.4)
    figures.append((column, fig, ax, pdf_name))

shared = [ax.get_ylim() for column, fig, ax, _ in figures if column in SHARED_YLIM]
for column, fig, ax, pdf_name in figures:
    if column in SHARED_YLIM:
        ax.set_ylim(min(lo for lo, _ in shared), max(hi for _, hi in shared))
    for artist in fig.findobj():                                        # no clips/masks (Illustrator)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 6]
    if small:
        raise SystemExit(f"{pdf_name}: text smaller than 6 pt: {small}")
    fw, fh = 6.0, 5.0
    fig.set_size_inches(fw, fh)
    w = WIDTH_PT - 40.0
    for _ in range(30):                                                 # axes width corrected until the PDF is WIDTH_PT wide
        ax.set_position([1.2 / fw, 1.5 / fh, w / 72 / fw, AXES_H_PT / 72 / fh])
        width = pdf_width(fig)
        if abs(width - WIDTH_PT) < 0.1:
            break
        w += WIDTH_PT - width
    fig.savefig(os.path.join(args.out_dir, pdf_name), format="pdf", bbox_inches=content_box(fig), pad_inches=0,
                facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(f"{pdf_name}: {width:.2f} pt wide, axes {w:.1f} x {AXES_H_PT} pt")
print(f"plot data: {os.path.join(args.plot_data_dir, 'fig2_capture_plot_data.csv')}")
