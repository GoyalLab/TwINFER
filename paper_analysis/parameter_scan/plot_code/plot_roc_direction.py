"""[2026-11-17] SUPERSEDED for the paper: roc_direction.pdf and roc_direction_two_states.pdf are now made by plot_roc_panels.py (final row layout).
Running this script overwrites them with the older single-panel style.

ROC plot of direction inference in the parameter scan: true direction against the opposite direction, X -> Y and X -| Y.

Figure   : parameter_scan (direction ROC).
Produces : roc_direction.pdf (one square panel): cross-time z-scores of the single-state systems (scenario 2), twin pairs split 1500 : 3000 cross : 1500 (1:2:1 as t1 : cross : t2);
           [2026-11-17 replaced, now: 3,000 twin pairs at t2 for z_rho / z_rho_s, ALL 6,000 clones for z_dag (12k-total design); systems with
           |z_rho| > 1.96 and |z_rho_s| < 1.96; roc_direction.pdf = single-state systems, roc_direction_two_states.pdf (--suffix _two_states) = two-state]
           solid = twin pairs, dashed = random-pair control (twin and cross pairs broken); green = X -> Y, orange = X -| Y.
           True positive rate: true-direction z_dag above the threshold; false positive rate: opposite-direction z_dag above it.
Input    : plot_data/direction_roc_curves.csv and plot_data/direction_roc_summary.csv, made by analysis_code/roc_of_direction_z_scores.py,
           which also defines the classes. No analysis is done here.
Size     : [2026-11-17] 100 pt wide including all text, no text below 6 pt; AUROC values in the legend under the panel.
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF), exact square panel (both axes 0-1).
           The script stops with an error if the panel is not square or if a text overlaps the diagonal or another text.
Usage    : python plot_roc_direction.py [--plot-data-dir DIR] [--out-dir DIR] [--suffix _significant_z_rho]
           --suffix reads direction_roc_*<suffix>.csv (made with roc_of_direction_z_scores.py --min-abs-z-rho) and writes roc_direction<suffix>.pdf.
Requires : matplotlib, pandas (the twinfer-code environment); the Arial fonts shipped in package/twinfer/plotting/assets/fonts.
"""
import argparse
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

matplotlib.use("Agg")                                   # draw to files only, no display needed
FONT_DIR = str(pathlib.Path(__file__).resolve().parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts") + "/"   # Arial shipped with the package
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(FONT_DIR + font_file)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": ["Arial"], "font.family": "sans-serif", "svg.fonttype": "none",
                     "mathtext.fontset": "cm", "axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10})

NAMES = {"A_to_B": r"$\mathrm{X} \rightarrow \mathrm{Y}$", "A_rep_B": r"$\mathrm{X} \dashv \mathrm{Y}$"}
COLOURS = {"A_to_B": "#006937", "A_rep_B": "#ee9127"}

project = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
ap = argparse.ArgumentParser()
ap.add_argument("--plot-data-dir", default=os.path.join(project, "final_figure_data", "parameter_scan", "plot_data"))
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "parameter_scan"))
ap.add_argument("--suffix", default="")
args = ap.parse_args()
curves = pd.read_csv(os.path.join(args.plot_data_dir, f"direction_roc_curves{args.suffix}.csv"))
summary = pd.read_csv(os.path.join(args.plot_data_dir, f"direction_roc_summary{args.suffix}.csv"))

# [2026-11-17 replaced by the 100 pt version below: 100 pt wide, AUROC in the legend under the panel]
# fig, ax = plt.subplots(figsize=(5.2, 4.8))
# fig.patch.set_alpha(0)
# ax.set_facecolor("none")
# ax.plot([0, 1], [0, 1], color="#b0b0b0", linewidth=1.5)
# texts = []
# for k, topology in enumerate(NAMES):
#     for source, style, width in (("twins", "-", 1.5), ("random_pairs", "--", 1.0)):
#         points = curves[(curves.topology == topology) & (curves.source == source)]
#         ax.plot(points.fpr, points.tpr, style, color=COLOURS[topology], linewidth=width)
#     auroc = lambda source: summary[(summary.topology == topology) & (summary.source == source)].AUROC.iloc[0]
#     texts.append(ax.text(0.50, 0.40 - 0.07 * k, f"{NAMES[topology]}  AUROC = {auroc('twins'):.3f}", color=COLOURS[topology], fontsize=11,
#                          fontweight="bold", transform=ax.transAxes))
# if (curves.source == "random_pairs").any():                                      # legend of the line styles only when the control is drawn
#     handles = [Line2D([0], [0], color="black", linestyle="-", linewidth=1.5, label="twins"), Line2D([0], [0], color="black", linestyle="--", linewidth=1.0, label="random pairs")]
#     texts.append(ax.legend(handles=handles, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.0), handlelength=2.6))
# texts.append(ax.text(0.78, 0.58, "random\nguess", color="#b0b0b0", fontsize=10, ha="left", transform=ax.transAxes))
# ax.set_xlim(0, 1)
# ax.set_ylim(0, 1)
# ax.set_box_aspect(1)                                                            # x and y both run 0-1: exact square
# ax.set_xlabel("opposite direction (false positive rate)")
# ax.set_ylabel("true direction (true positive rate)")
# ax.tick_params(axis="both", which="both", bottom=True, top=False, left=True, right=False, length=4, width=1)
# for side in ("top", "right"):
#     ax.spines[side].set_visible(False)

# fig.canvas.draw()                                                               # checks: square panel; no text on the diagonal or on another text
# renderer = fig.canvas.get_renderer()
# box = ax.get_window_extent(renderer)
# if abs(box.width - box.height) > 0.5:
#     raise SystemExit(f"the panel is not square: {box.width:.1f} x {box.height:.1f} px")
# boxes = [item.get_window_extent(renderer) for item in texts]
# for n, first in enumerate(boxes):
#     if any(first.overlaps(other) for other in boxes[n + 1:]):
#         raise SystemExit("two texts or legends overlap")
#     (x0, y0), (x1, y1) = ax.transAxes.inverted().transform([[first.x0, first.y0], [first.x1, first.y1]])
#     if max(x0, y0) <= min(x1, y1):
#         raise SystemExit(f"a text or legend overlaps the diagonal at x {x0:.2f}-{x1:.2f}, y {y0:.2f}-{y1:.2f}")
# for artist in fig.findobj():                                                    # no clips/masks (Illustrator)
#     if hasattr(artist, "set_clip_on"):
#         artist.set_clip_on(False)
# os.makedirs(args.out_dir, exist_ok=True)
# fig.savefig(os.path.join(args.out_dir, f"roc_direction{args.suffix}.pdf"), format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
# print(f"roc_direction{args.suffix}.pdf")

# ================================================================================================================================
# [2026-11-17] size rule of the user: every plot exactly 100 pt wide (all text included) and no text smaller than 6 pt.
# The panel is resized until the tight PDF is WIDTH_PT wide; legends (with the AUROC / AUPRC values) go under the panel.
# ================================================================================================================================
import matplotlib.text
from matplotlib.transforms import IdentityTransform
WIDTH_PT, MIN_FONT_PT = 100, 6
plt.rcParams.update({"font.size": 6, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "legend.title_fontsize": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2})


def save_100pt(fig, ax, path, height_ratio=1.0, below=None):
    """Resize ax (height = height_ratio x width) until the tight PDF is exactly WIDTH_PT wide, put the legend `below` 3 pt under the x axis
    (left edge at the left spine), stop if any text is smaller than MIN_FONT_PT, remove clips (Illustrator) and save."""
    fw, fh = 4.0, 8.0
    fig.set_size_inches(fw, fh)
    renderer = fig.canvas.get_renderer()
    for artist in fig.findobj():                                                        # no clips/masks (Illustrator); before measuring, they change the bbox
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    w = 1.0
    for _ in range(40):
        ax.set_position([1.0 / fw, (fh - 0.5 - w * height_ratio) / fh, w / fw, w * height_ratio / fh])
        if below is not None:
            fig.canvas.draw()
            y = ax.xaxis.get_tightbbox(renderer).y0 - 3 / 72 * fig.dpi
            below.set_bbox_to_anchor((ax.get_window_extent(renderer).x0 / fig.bbox.width, y / fig.bbox.height), transform=fig.transFigure)   # figure fractions: independent of dpi and follow the tight crop
        fig.canvas.draw()
        width = fig.get_tightbbox(renderer).width                                       # inches
        if abs(width - WIDTH_PT / 72) < 2e-4:
            break
        w += WIDTH_PT / 72 - width
    else:
        raise SystemExit(f"{path}: width did not converge ({width * 72:.2f} pt)")
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < MIN_FONT_PT]
    if small:
        raise SystemExit(f"{path}: text smaller than {MIN_FONT_PT} pt: {small}")
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0, facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(f"{os.path.basename(path)}: {width * 72:.2f} pt wide")


def clear_of_diagonal(ax, item):
    """Stop if a text box crosses the diagonal of a 0-1 x 0-1 panel."""
    ax.figure.canvas.draw()
    box = item.get_window_extent(ax.figure.canvas.get_renderer())
    (x0, y0), (x1, y1) = ax.transAxes.inverted().transform([[box.x0, box.y0], [box.x1, box.y1]])
    if max(x0, y0) <= min(x1, y1):
        raise SystemExit(f"'{item.get_text()}' overlaps the diagonal")


def unit_square(ax, xlabel, ylabel):
    """0-1 axes, ticks 0 / 0.5 / 1, open top and right."""
    ax.set_facecolor("none")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", which="both", top=False, right=False)
    ax.spines[["top", "right"]].set_visible(False)


LEGEND = dict(loc="upper left", frameon=False, handlelength=2.2, borderaxespad=0, borderpad=0, labelspacing=0.3, handletextpad=0.5, alignment="left")

# [2026-11-17 replaced the same day by the paper-figure style below (legend inside, diagonal labels, ticks every 0.2)]
# fig, ax = plt.subplots()
# fig.patch.set_alpha(0)
# ax.plot([0, 1], [0, 1], color="#b0b0b0", linewidth=0.6)
# handles = []
# for topology in NAMES:
#     for source, style, width in (("twins", "-", 0.8), ("random_pairs", "--", 0.6)):
#         points = curves[(curves.topology == topology) & (curves.source == source)]
#         ax.plot(points.fpr, points.tpr, style, color=COLOURS[topology], linewidth=width)
#     value = summary[(summary.topology == topology) & (summary.source == "twins")].AUROC.iloc[0]
#     handles.append(Line2D([0], [0], color=COLOURS[topology], linewidth=0.8, label=f"{NAMES[topology]}  {value:.3f}"))
# if (curves.source == "random_pairs").any():
#     handles += [Line2D([0], [0], color="black", linestyle="-", linewidth=0.8, label="twins"),
#                 Line2D([0], [0], color="black", linestyle="--", linewidth=0.6, label="random pairs")]
# legend = ax.legend(handles=handles, title="AUROC (twins)", **LEGEND)
# unit_square(ax, "opposite direction\n(false positive rate)", "true direction\n(true positive rate)")
# clear_of_diagonal(ax, ax.text(0.62, 0.30, "random\nguess", color="#b0b0b0", fontsize=6, transform=ax.transAxes))
# save_100pt(fig, ax, os.path.join(args.out_dir, f"roc_direction{args.suffix}.pdf"), below=legend)


def paper_axes(ax, xlabel, ylabel):
    """[2026-11-17, style of the paper figure] 0-1 axes with ticks 0.0 ... 1.0 every 0.2, open top and right, 6 pt axis labels."""
    ax.set_facecolor("none")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.set_xticks(ticks, [f"{t:.1f}" for t in ticks]); ax.set_yticks(ticks, [f"{t:.1f}" for t in ticks])
    ax.set_xlabel(xlabel, fontsize=6); ax.set_ylabel(ylabel, fontsize=6)
    ax.tick_params(axis="both", which="both", top=False, right=False)
    ax.spines[["top", "right"]].set_visible(False)


def auroc_legend(ax, entries, title):
    """AUROC legend inside the panel, lower right; entries = (colour, line style, line width, name, AUROC); text in the curve colour."""
    handles = [Line2D([0], [0], color=c, linestyle=st, linewidth=w) for c, st, w, _, _ in entries]
    legend = ax.legend(handles, [f"{name} {value:.3f}" for _, _, _, name, value in entries], title=title, loc="lower right", frameon=False,
                       handlelength=1.6, handletextpad=0.4, labelspacing=0.15, borderpad=0, borderaxespad=0.25, alignment="right")
    for text, entry in zip(legend.get_texts(), entries):
        text.set_color(entry[0])
    return legend


def diagonal_text(ax, text, above):
    """Label written along the diagonal (the panel is square, so 45 degrees), just above or below it."""
    return ax.text(0.5 if above else 0.3, 0.5 if above else 0.3, text, rotation=45, rotation_mode="anchor", color="#808080", fontsize=6,
                   ha="center", va="bottom" if above else "top", transform=ax.transAxes)

fig, ax = plt.subplots()
fig.patch.set_alpha(0)
ax.plot([0, 1], [0, 1], color="#808080", linewidth=0.5)
entries = []
for topology in NAMES:
    for source, style, width in (("twins", "-", 0.8), ("random_pairs", "--", 0.6)):
        points = curves[(curves.topology == topology) & (curves.source == source)]
        ax.plot(points.fpr, points.tpr, style, color=COLOURS[topology], linewidth=width)
    entries.append((COLOURS[topology], "-", 0.8, NAMES[topology], summary[(summary.topology == topology) & (summary.source == "twins")].AUROC.iloc[0]))
random_pairs = (curves.source == "random_pairs").any()
legend = auroc_legend(ax, entries, "AUROC, twins" if random_pairs else "AUROC")
paper_axes(ax, "opposite direction\n(false positive rate)", "true direction\n(true positive rate)")
diagonal_text(ax, "random pairs" if random_pairs else "random guess", above=random_pairs)
save_100pt(fig, ax, os.path.join(args.out_dir, f"roc_direction{args.suffix}.pdf"))
