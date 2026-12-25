"""ROC panels of the parameter scan: scenario / multiple-state detection and regulation among two-state systems.

Figure   : parameter_scan (used by heterogeneity_vs_regulation and causal_direction_inference).
Produces : one 100 pt wide PDF per panel: roc_regulation_vs_scenario_1.pdf, roc_multiple_states_vs_scenario_1.pdf,
           roc_multiple_states_vs_single_state.pdf, roc_two_states_regulation.pdf; AUROC values in the legend under each panel
           roc_panels.pdf (three square panels)
             regulation (true positive rate) against scenario 1 (false positive rate), score z_rho; X <-> Y, X -> Y, X -| Y single-state systems
             multiple states (TPR) against scenario 1 (FPR), score z_rho; the two-state systems of the four topologies
             multiple states (TPR) against single state (FPR), score z_rho_s; twin pairs (solid) and the random-pair control (dashed)
           roc_two_states_regulation.pdf (one square panel)
             two states with regulation (TPR) against two states without regulation (FPR), score z_rho_Delta; X <-> Y, X -> Y, X -| Y
           Scenario 1 = single-state A_B (no regulation, single state). Each panel gives the AUROC of its curves.
Input    : plot_data/roc_curves.csv and plot_data/roc_summary.csv, made by analysis_code/roc_of_z_scores.py, which also defines the
           classes. No analysis is done here.
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF), exact square panels (both axes 0-1). Single-state curves and
           multiple-state curves use two different colour sets; a topology keeps its colour in all panels of its state type. The script stops with an error if a panel is not square or if a
           text or legend overlaps the diagonal or another text or legend.
FINAL: one 540 pt row (roc_row.pdf) + one 100 pt PDF per panel, incl. the direction ROC; see the block at the end.
Usage    : python plot_roc_panels.py [--plot-data-dir DIR] [--out-dir DIR]
Requires : matplotlib, pandas (the twinfer-code environment); the Arial fonts shipped in package/twinfer/plotting/assets/fonts.
"""
# %% Imports
import sys
import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

matplotlib.use("Agg")                                   # draw to files only, no display needed
from paper_analysis.plot_helpers import figure_style as fs
from paper_analysis.plot_helpers.figure_style import clear_of_diagonal, content_box, pdf_width, unit_square
fs.illustrator_style({"axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10})

# %% Settings
NAMES = {"A_B": r"$\mathrm{X}\ \mathrm{Y}$", "A_to_B": r"$\mathrm{X} \rightarrow \mathrm{Y}$",
         "A_and_B": r"$\mathrm{X} \leftrightarrow \mathrm{Y}$", "A_rep_B": r"$\mathrm{X} \dashv \mathrm{Y}$"}
# colours of the earlier ROC figure (parameter_space_scan/plot.ipynb, fixed_colors): one set for curves whose positives are single-state systems and a
# different set for curves whose positives are multiple-state (two-state) systems; each topology keeps its colour in all panels of its state type.
# The line style belongs to the topology (the random-pair control is dashed, so the panel with that control draws its twin curves solid).
COLOURS_SINGLE = {"A_B": "#bc0f58", "A_to_B": "#6b4b2e", "A_and_B": "#084594", "A_rep_B": "#800026"}
COLOURS_TWO_STATES = {"A_B": "#ee9127", "A_to_B": "#006937", "A_and_B": "#4292c6", "A_rep_B": "#7a5ca8"}
LINES = {"A_B": ":", "A_to_B": "-.", "A_and_B": "-", "A_rep_B": "--"}
styles_of = lambda order, colours, solid=False: {c: (colours[c], "-" if solid else LINES[c]) for c in order}
# everything that differs between panels: curves in order, (colour, style), axis labels, where the AUROC lines start (axes coordinates)
PANELS = {
    "regulation_vs_scenario_1": dict(order=["A_and_B", "A_to_B", "A_rep_B"], styles=styles_of(["A_and_B", "A_to_B", "A_rep_B"], COLOURS_SINGLE), auroc_at=(0.50, 0.40), auroc_names=False,
                                     labels=("Scenario 1 (false positive rate)", "regulation (true positive rate)"), random_guess=True),
    "multiple_states_vs_scenario_1": dict(order=["A_and_B", "A_to_B", "A_rep_B", "A_B"],
                                          styles=styles_of(["A_and_B", "A_to_B", "A_rep_B", "A_B"], COLOURS_TWO_STATES),
                                          auroc_at=(0.04, 0.70), auroc_names=False, step=0.075,
                                          labels=("Scenario 1 (false positive rate)", "multiple states (true positive rate)")),
    "multiple_states_vs_single_state": dict(order=["A_B", "A_and_B", "A_to_B", "A_rep_B"],
                                            styles=styles_of(["A_B", "A_and_B", "A_to_B", "A_rep_B"], COLOURS_TWO_STATES, solid=True),
                                            auroc_at=(0.50, 0.40), auroc_names=True, twins_legend=True,
                                            labels=("single state (false positive rate)", "multiple states (true positive rate)")),
    "regulation_two_states": dict(order=["A_and_B", "A_to_B", "A_rep_B"], styles=styles_of(["A_and_B", "A_to_B", "A_rep_B"], COLOURS_TWO_STATES), auroc_at=(0.50, 0.40), auroc_names=False,
                                  labels=("two states, no regulation (false positive rate)", "two states, regulation (true positive rate)"), random_guess=True),
}
FIGURES = {"roc_panels.pdf": (["regulation_vs_scenario_1", "multiple_states_vs_scenario_1", "multiple_states_vs_single_state"], (14, 4.8)),
           "roc_two_states_regulation.pdf": (["regulation_two_states"], (5.2, 4.8))}

project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
ap = argparse.ArgumentParser()
ap.add_argument("--plot-data-dir", default=os.path.join(project, "final_figure_data", "parameter_scan", "plot_data"))
ap.add_argument("--out-dir", default=os.path.join(project, "final_plots", "parameter_scan"))
args = ap.parse_args()
curves = pd.read_csv(os.path.join(args.plot_data_dir, "roc_curves.csv"))
summary = pd.read_csv(os.path.join(args.plot_data_dir, "roc_summary.csv"))


#     """One square ROC panel; texts collects every text and legend that must stay clear of the diagonal and of each other."""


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
    fs.save_fixed_width(fig, ax, path, WIDTH_PT, MIN_FONT_PT, height_ratio, below)


# %% Run
LEGEND = dict(loc="upper left", frameon=False, handlelength=2.2, borderaxespad=0, borderpad=0, labelspacing=0.3, handletextpad=0.5, alignment="left")

#                 "regulation_two_states": ("two states,\nno regulation\n(false positive rate)", "two states, regulation\n(true positive rate)")}
#                  "roc_multiple_states_vs_single_state.pdf": "multiple_states_vs_single_state", "roc_two_states_regulation.pdf": "regulation_two_states"}

# ================================================================================================================================
# FINAL LAYOUT (user): one row of five panels, each 100 pt wide including its text, 10 pt between panels (540 pt in total);
# Arial everywhere (X and Y as text; only the arrow glyphs come from Computer Modern, user); axis labels and tick numbers 8 pt,
# legend 6 pt (nothing below 6 pt, checked). Panels: g regulation vs no regulation, h multiple states vs no regulation, i multiple states vs
# single state (twins + random pairs), j two states with vs without regulation, and the direction ROC (true vs opposite direction, single-state
# systems with |z_rho| > 1.96 and |z_rho_s| < 1.96; plot_data/direction_roc_*.csv of analysis_code/roc_of_direction_z_scores.py).
# [later the same day: 5 pt between panels -> 520 pt row; direction in the blue / red of the causal_direction_inference matrices; square box; values coloured]
# Outputs (final_plots/parameter_scan/): roc_row.pdf (the five panels), one 100 pt PDF per panel (roc_regulation_vs_scenario_1.pdf,
# roc_multiple_states_vs_scenario_1.pdf, roc_multiple_states_vs_single_state.pdf, roc_two_states_regulation.pdf, roc_direction.pdf) and
# roc_direction_two_states.pdf (two-state systems). Widths are measured on the written PDF.
# ================================================================================================================================
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6, "legend.title_fontsize": 6,
                     "mathtext.fontset": "cm"})                                 # the arrow glyphs from Computer Modern (user); X and Y are Arial text
ROW_NAMES = {"A_B": "X  Y", "A_to_B": r"X$\rightarrow$Y", "A_and_B": r"X$\leftrightarrow$Y", "A_rep_B": r"X$\dashv$Y"}   # mathtext adds the space around the arrows
ROW_PT, GAP_PT = 540, 3
PANEL_PT = (ROW_PT - 4 * GAP_PT) / 5                                           # 105.6 pt per panel (also the single-panel PDFs)
LINE_PT = 0.5                                                                   # every line 0.5 pt (user): curves, diagonal, legend, axes, ticks
ROW_LABELS = {"regulation_vs_scenario_1": ("no regulation\n(false positive rate)", "regulation\n(true positive rate)"),
              "multiple_states_vs_scenario_1": ("no regulation\n(false positive rate)", "multiple states\n(true positive rate)"),
              "multiple_states_vs_single_state": ("single state\n(false positive rate)", "multiple states\n(true positive rate)"),
              "regulation_two_states": ("two states, no regulation\n(false positive rate)", "two states, regulation\n(true positive rate)"),  # x label on 2 lines (user)
              "direction": ("opposite direction\n(false positive rate)", "true direction\n(true positive rate)")}
ROW_FILES = {"regulation_vs_scenario_1": "roc_regulation_vs_scenario_1.pdf", "multiple_states_vs_scenario_1": "roc_multiple_states_vs_scenario_1.pdf",
             "multiple_states_vs_single_state": "roc_multiple_states_vs_single_state.pdf", "regulation_two_states": "roc_two_states_regulation.pdf",
             "direction": "roc_direction.pdf"}
direction = {suffix: (pd.read_csv(os.path.join(args.plot_data_dir, f"direction_roc_curves{suffix}.csv")),
                      pd.read_csv(os.path.join(args.plot_data_dir, f"direction_roc_summary{suffix}.csv"))) for suffix in ("", "_two_states")}


def auroc_legend(ax, entries, title):
    """AUROC legend inside the panel, lower right, as in the paper figure: line, name (black), AUROC value in the curve colour; the title
    right-aligned over the values. Two legends with the same rows: the values (+ title) at the lower right corner, the lines + names just left
    of them. entries = (colour, line style, name, AUROC)."""
    from matplotlib.transforms import ScaledTranslation
    rows = dict(frameon=False, labelspacing=0, handleheight=1.5, borderpad=0, borderaxespad=0.3)   # fixed row height: names (with arrows) and values line up
    fig = ax.figure
    values = ax.legend([Line2D([], [], linestyle="none")] * len(entries), [f"{value:.3f}" for _, _, _, value in entries], title=title, loc="lower right",
                       handlelength=0, handletextpad=0, alignment="right", **rows)
    for text, entry in zip(values.get_texts(), entries):
        text.set_color(entry[0])
    values.get_title().set_multialignment("center")                                   # two-line title (twin / AUROC) centred (user)
    ax.add_artist(values)
    fig.canvas.draw()
    shift = values.get_texts()[0].get_window_extent(fig.canvas.get_renderer()).width / fig.dpi + 1.5 / 72   # inches: width of a value + 1.5 pt
    handles = [Line2D([0], [0], color=c, linestyle=st, linewidth=LINE_PT) for c, st, _, _ in entries]
    ax.legend(handles, [name for _, _, name, _ in entries], loc="lower right", bbox_to_anchor=(1, 0),
              bbox_transform=ax.transAxes + ScaledTranslation(-shift, 0, fig.dpi_scale_trans), handlelength=0.7, handletextpad=0.3, **rows)  # line 7.2 -> 4.2 pt (user)


# legend title of the panels with random pairs: "AUROC, twins" -> "twin" / "AUROC" on two lines (user)
def draw_panel(ax, panel, suffix=""):
    """One square ROC panel of the row (panel = a key of PANELS or "direction")."""
    ax.plot([0, 1], [0, 1], color="#808080", linewidth=LINE_PT)
    if panel == "direction":
        d_curves, d_summary = direction[suffix]
        entries = []
        for topology in ("A_to_B", "A_rep_B"):
            colour, style = {"A_to_B": "#754c29", "A_rep_B": "#ee8d39"}[topology], "-"     # figure 2 (causal_direction_inference) brown A->B, orange A-|B
            for source, st, width in (("twins", style, LINE_PT), ("random_pairs", "--", LINE_PT)):
                points = d_curves[(d_curves.topology == topology) & (d_curves.source == source)]
                ax.plot(points.fpr, points.tpr, st, color=colour, linewidth=width)
            entries.append((colour, style, ROW_NAMES[topology], d_summary[(d_summary.topology == topology) & (d_summary.source == "twins")].AUROC.iloc[0]))
        auroc_legend(ax, entries, "twin\nAUROC")
        diagonal = ("random pairs", True)
    else:
        cfg = PANELS[panel]
        for curve in cfg["order"]:
            colour, style = cfg["styles"][curve]
            for source in ("twins", "random_pairs"):
                points = curves[(curves.panel == panel) & (curves.curve == curve) & (curves.source == source)]
                if not points.empty:
                    ax.plot(points.fpr, points.tpr, style if source == "twins" else "--", color=colour, linewidth=LINE_PT)
        auroc = {c: summary[(summary.panel == panel) & (summary.curve == c) & (summary.source == "twins")].AUROC.iloc[0] for c in cfg["order"]}
        auroc_legend(ax, [(*cfg["styles"][c], ROW_NAMES[c], auroc[c]) for c in cfg["order"]], "twin\nAUROC" if cfg.get("twins_legend") else "AUROC")
        diagonal = {"regulation_vs_scenario_1": ("random guess", True), "multiple_states_vs_single_state": ("random pairs", True)}.get(panel)   # as in the paper figure
    if diagonal:                                                                # along the diagonal (square panel: 45 degrees), just above it, clear of the legend
        text, _ = diagonal
        centre = 0.55 if text == "random guess" else 0.76
        ax.text(centre, centre, text, rotation=45, rotation_mode="anchor", color="#808080", fontsize=6, ha="center", va="bottom", transform=ax.transAxes)
    ax.set_facecolor("none")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0.0", "0.5", "1.0"]); ax.set_yticks([0, 0.5, 1], ["0.0", "0.5", "1.0"])
    ax.set_xlabel(ROW_LABELS[panel][0]); ax.set_ylabel(ROW_LABELS[panel][1])
    ax.tick_params(axis="both", which="both", top=False, right=False)


def save_row(fig, axes, path):
    """Square axes placed so that every panel (axes + its text) is panel_pt wide with GAP_PT between panels; panel_pt is corrected until the
    written PDF is len(axes) x PANEL_PT + gaps wide. Stops if a text is smaller than 6 pt; no clips (Illustrator)."""
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    target = len(axes) * PANEL_PT + (len(axes) - 1) * GAP_PT
    fw, fh = target / 72 + 2, 4.0
    fig.set_size_inches(fw, fh)
    renderer = fig.canvas.get_renderer()
    panel_pt, sides = PANEL_PT, [1.0] * len(axes)
    for _ in range(8):                                                          # outer: PDF width
        for _ in range(12):                                                     # inner: each panel panel_pt wide (screen measurement)
            lefts = []
            for k, ax in enumerate(axes):
                ax.set_position([0, 1.2 / fh, sides[k] / fw, sides[k] / fh])
            fig.canvas.draw()
            margins = []
            for k, ax in enumerate(axes):
                tight, box = ax.get_tightbbox(renderer), ax.get_window_extent(renderer)
                margins.append(((box.x0 - tight.x0) / fig.dpi * 72, (tight.x1 - box.x1) / fig.dpi * 72))
            # all axes the same size; the gaps between the panels (text included) exactly GAP_PT; panel_pt = mean panel width
            side = (len(axes) * panel_pt - sum(l + r for l, r in margins)) / len(axes)
            x = 0.5 * 72
            for k, (left, right) in enumerate(margins):
                sides[k] = side / 72
                lefts.append((x + left) / 72)
                x += left + side + right + GAP_PT
            for k, ax in enumerate(axes):
                ax.set_position([lefts[k] / fw, 1.2 / fh, sides[k] / fw, sides[k] / fh])
        width = pdf_width(fig)
        if abs(width - target) < 0.1:
            break
        panel_pt += (target - width) / len(axes)
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 6]
    if small:
        raise SystemExit(f"{path}: text smaller than 6 pt: {small}")
    fig.savefig(path, format="pdf", bbox_inches=content_box(fig), pad_inches=0, facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    widths = [round(l + side + r, 1) for l, r in margins]
    print(f"{os.path.basename(path)}: {width:.2f} pt wide, panels {widths} pt (axes {side:.1f} pt)")


def save_packed_row(fig, axes, path, row_pt=ROW_PT, gap_pt=GAP_PT):
    """Row without wasted space (user): neighbouring panels are packed as close as their text allows. Every piece of a panel
    (the axes box, tick numbers, axis labels) stays at least gap_pt right of every piece of the panel on its left that is at the same height,
    so the x label that sticks out low on the right no longer pushes the next panel away. All axes the same size; the size is corrected
    until the written PDF is row_pt wide. Stops if a text is smaller than 6 pt; no clips (Illustrator)."""
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fw, fh = 4.0 * len(axes), 4.0
    fig.set_size_inches(fw, fh)
    renderer = fig.canvas.get_renderer()
    pt = 72 / fig.dpi
    target, side = row_pt, 60.0
    for _ in range(8):                                                          # outer: PDF width
        for _ in range(12):                                                     # inner: screen measurement
            for k, ax in enumerate(axes):                                       # measure each panel apart (no overlap)
                ax.set_position([(1.0 + 4.0 * k) / fw, 1.2 / fh, side / 72 / fw, side / 72 / fh])
            fig.canvas.draw()
            pieces = []                                                         # (x0, x1, y0, y1) in pt, x relative to the left edge of the axes
            for ax in axes:
                box = ax.get_window_extent(renderer)
                texts = ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label, ax.yaxis.label]
                items = [box] + [t.get_window_extent(renderer) for t in texts if t.get_visible() and t.get_text().strip()]
                pieces.append([((b.x0 - box.x0) * pt, (b.x1 - box.x0) * pt, b.y0 * pt, b.y1 * pt) for b in items])
            offsets = [0.0]
            for left, right in zip(pieces, pieces[1:]):
                need = max(a[1] - b[0] for a in left for b in right if a[2] < b[3] and b[2] < a[3])
                offsets.append(offsets[-1] + need + gap_pt)
            start = min(p[0] for p in pieces[0])
            total = offsets[-1] + max(p[1] for p in pieces[-1]) - start
            side += (target - total) / len(axes)
        for k, ax in enumerate(axes):
            ax.set_position([(36 + offsets[k] - start) / 72 / fw, 1.2 / fh, side / 72 / fw, side / 72 / fh])
        width = pdf_width(fig)
        if abs(width - row_pt) < 0.1:
            break
        target += row_pt - width
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 6]
    if small:
        raise SystemExit(f"{path}: text smaller than 6 pt: {small}")
    fig.savefig(path, format="pdf", bbox_inches=content_box(fig), pad_inches=0, facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(f"{os.path.basename(path)}: {width:.2f} pt wide, axes {side:.1f} pt, closest gap {gap_pt} pt")

row = list(ROW_FILES)
fig, axes = plt.subplots(1, len(row))
fig.patch.set_alpha(0)
for ax, panel in zip(axes, row):
    draw_panel(ax, panel)
save_packed_row(fig, list(axes), os.path.join(args.out_dir, "roc_row.pdf"))
for panel, file_name in list(ROW_FILES.items()) + [("direction", "roc_direction_two_states.pdf")]:
    fig, ax = plt.subplots()
    fig.patch.set_alpha(0)
    draw_panel(ax, panel, "_two_states" if file_name.endswith("_two_states.pdf") else "")
    save_row(fig, [ax], os.path.join(args.out_dir, file_name))
