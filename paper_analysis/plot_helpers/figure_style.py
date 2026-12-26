"""Shared style and page helpers of the paper figures (Illustrator-editable PDFs).

The figure scripts of ``paper_analysis`` draw with matplotlib and save PDFs that open in Adobe Illustrator without surprises: text stays
text (TrueType, fonttype 42), nothing is clipped or masked, the background is transparent, and every panel has an exact size in points
(1 pt = 1/72 inch). The helpers below are the pieces that these scripts share.

Typical use at the top of a figure script::

    import matplotlib
    matplotlib.use("Agg")                                   # draw to files only
    from paper_analysis.plot_helpers import figure_style as fs

    fs.illustrator_style({"font.size": 8, "axes.labelsize": 8})   # text font, fonttype 42, cm math + your sizes

and at the end, for one panel of an exact width::

    fs.save_fixed_width(fig, ax, "panel.pdf", width_pt=100, min_font_pt=6)

Contents
--------
Style        : :func:`register_arial`, :func:`text_font`, :func:`illustrator_style`
Page size    : :func:`content_box`, :func:`pdf_width`, :func:`save_checked`, :func:`save_fixed_width`, :func:`save_box_plot`
Legends      : :func:`save_legend_row`
Panels       : :func:`unit_square`, :func:`clear_of_diagonal`, :func:`style_box_axes`, :func:`paper_box`, :func:`direction_legend`

Text font: Arial if it is available, otherwise Liberation Sans, otherwise DejaVu Sans (the matplotlib default).
"""
# %% Imports
import io
import os
import re
from pathlib import Path

import matplotlib
import matplotlib.text
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

# %% Settings
FONT_DIR = Path(__file__).resolve().parents[2] / "package" / "twinfer" / "plotting" / "assets" / "fonts"   # Arial files, if present
ARIAL_FILES = ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf")
SANS_SERIF = ("Arial", "Liberation Sans", "DejaVu Sans")   # the first installed one is used: Liberation Sans is an open font with the letter widths of Arial, DejaVu Sans is the matplotlib default
CORE_RC = {                                                              # what makes a PDF editable in Illustrator, with cm math; the text font is added by illustrator_style
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "font.family": "sans-serif", "mathtext.fontset": "cm",
}


# %% Functions
# ----------------------------------------------------------------------------------------------------------------------------- style
def register_arial(files=ARIAL_FILES):
    """Make the Arial files in :data:`FONT_DIR` known to matplotlib; files that are not there are skipped.

    Parameters
    ----------
    files : iterable of str
        File names in ``package/twinfer/plotting/assets/fonts``. The default is regular, bold and italic. Register only the styles a figure uses:
        a style that is registered changes how text in that style is drawn.
    """
    for name in files:
        if (FONT_DIR / name).exists():
            font_manager.fontManager.addfont(str(FONT_DIR / name))


def text_font():
    """Name of the first font of :data:`SANS_SERIF` that matplotlib knows: Arial, or a similar font if Arial is not there."""
    known = {font.name for font in font_manager.fontManager.ttflist}
    return next((name for name in SANS_SERIF if name in known), "DejaVu Sans")


def illustrator_style(rc=None, fonts=ARIAL_FILES):
    """Set the matplotlib settings of an Illustrator-editable figure, with Arial or a similar font as text font (:func:`text_font`).

    Parameters
    ----------
    rc : dict, optional
        Extra ``rcParams`` of the figure (font sizes, line widths, ...). They are applied after :data:`CORE_RC`, so they can override it.
    fonts : iterable of str
        Passed to :func:`register_arial`.
    """
    import matplotlib.pyplot as plt
    register_arial(fonts)
    plt.rcParams.update({**CORE_RC, "font.sans-serif": [text_font()], **(rc or {})})


# ------------------------------------------------------------------------------------------------------------------------- page size
def content_box(fig, pad_pt=1.5):
    """Crop box (in inches) of a figure: the tight box joined with the boxes of the axis labels, plus a margin above and below.

    matplotlib's tight box alone can miss the top of a long rotated y label and the descenders of the x label, so the label boxes are
    added. The width is not padded.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    pad_pt : float
        Margin added above and below, in points.

    Returns
    -------
    matplotlib.transforms.Bbox
        For ``fig.savefig(..., bbox_inches=content_box(fig), pad_inches=0)``.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [label for ax in fig.axes for label in (ax.xaxis.label, ax.yaxis.label)]
    box = Bbox.union([fig.get_tightbbox(renderer)] + [label.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted()) for label in labels])
    return Bbox.from_extents(box.x0, box.y0 - pad_pt / 72, box.x1, box.y1 + pad_pt / 72)


def pdf_width(fig):
    """Width in points of the PDF that ``fig`` would be saved as (cropped with :func:`content_box`).

    The figure is written to memory and the ``MediaBox`` of the PDF is read, so the number is exactly what the file will have.
    """
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf", bbox_inches=content_box(fig), pad_inches=0, transparent=True)
    return float(re.search(rb"MediaBox \[ *0 0 ([\d.]+)", buffer.getvalue()).group(1))


def save_checked(fig, path, min_font_pt=6):
    """Save ``fig`` as a PDF cropped to its content, after checking that no text is smaller than ``min_font_pt``.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    path : str
        Output PDF. The figure is closed afterwards.
    min_font_pt : float
        Smallest allowed font size in points (journal requirement).

    Raises
    ------
    SystemExit
        If a visible text is smaller than ``min_font_pt`` (the message lists the texts).
    """
    import matplotlib.pyplot as plt
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < min_font_pt]
    if small:
        raise SystemExit(f"{path}: text smaller than {min_font_pt} pt: {small}")
    fig.savefig(path, format="pdf", bbox_inches=content_box(fig), pad_inches=0, facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


def _no_clips(fig):
    """Switch clipping off for every artist (clip paths become masks in Illustrator)."""
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)


def save_fixed_width(fig, ax, path, width_pt, min_font_pt, height_ratio=1.0, below=None, below_ref="xaxis"):
    """Resize one panel until the PDF written for it is exactly ``width_pt`` wide, then save it.

    The axes are resized in a loop (width ``w``, height ``height_ratio * w``) because the width of the tight PDF also depends on the tick and
    axis labels. Clipping is switched off first (Illustrator), and the figure is rejected if any text is smaller than ``min_font_pt``.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
        The panel to size.
    path : str
        Output PDF. The figure is closed afterwards.
    width_pt : float
        Wanted width of the PDF in points.
    min_font_pt : float
        Smallest allowed font size in points.
    height_ratio : float
        Height of the axes divided by their width (1.0 = square).
    below : matplotlib.legend.Legend, optional
        A legend to place 3 pt under the panel, its left edge at the left spine.
    below_ref : {"xaxis", "axes"}
        What the legend sits under: the x axis with its labels, or the whole axes with everything drawn in it except the legend.

    Raises
    ------
    SystemExit
        If the width does not converge in 40 steps, or a text is smaller than ``min_font_pt``.
    """
    import matplotlib.pyplot as plt
    fw, fh = 4.0, 8.0
    fig.set_size_inches(fw, fh)
    renderer = fig.canvas.get_renderer()
    _no_clips(fig)                                                      # before measuring: clips change the bbox
    w = 1.0
    for _ in range(40):
        ax.set_position([1.0 / fw, (fh - 0.5 - w * height_ratio) / fh, w / fw, w * height_ratio / fh])
        if below is not None:
            fig.canvas.draw()
            if below_ref == "axes":
                below.set_visible(False)
                y = ax.get_tightbbox(renderer).y0 - 3 / 72 * fig.dpi
                below.set_visible(True)
            else:
                y = ax.xaxis.get_tightbbox(renderer).y0 - 3 / 72 * fig.dpi
            below.set_bbox_to_anchor((ax.get_window_extent(renderer).x0 / fig.bbox.width, y / fig.bbox.height), transform=fig.transFigure)   # figure fractions: independent of dpi
        fig.canvas.draw()
        width = fig.get_tightbbox(renderer).width                       # inches
        if abs(width - width_pt / 72) < 2e-4:
            break
        w += width_pt / 72 - width
    else:
        raise SystemExit(f"{path}: width did not converge ({width * 72:.2f} pt)")
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < min_font_pt]
    if small:
        raise SystemExit(f"{path}: text smaller than {min_font_pt} pt: {small}")
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0, facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(f"{os.path.basename(path)}: {width * 72:.2f} pt wide")


def save_box_plot(fig, ax, path, total_w, axes_h):
    """Save a box-plot panel whose axes are ``axes_h`` pt high and whose PDF is exactly ``total_w`` pt wide.

    The axes width is corrected until :func:`pdf_width` equals ``total_w`` (within 0.1 pt, at most 30 steps), then the figure is written
    with :func:`save_checked` (6 pt minimum font) and the final sizes are printed.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    path : str
        Output PDF.
    total_w : float
        Wanted PDF width in points.
    axes_h : float
        Height of the axes in points.
    """
    _no_clips(fig)
    fw, fh = 6.0, 5.0
    fig.set_size_inches(fw, fh)
    w = total_w - 40.0
    for _ in range(30):
        ax.set_position([1.2 / fw, 1.5 / fh, w / 72 / fw, axes_h / 72 / fh])
        width = pdf_width(fig)
        if abs(width - total_w) < 0.1:
            break
        w += total_w - width
    save_checked(fig, path)
    print(f"{os.path.basename(path)}: {width:.2f} pt wide, axes {w:.1f} x {axes_h} pt")


# ----------------------------------------------------------------------------------------------------------------------------- panels
def unit_square(ax, xlabel, ylabel):
    """Style a 0-1 x 0-1 panel: ticks at 0 / 0.5 / 1, open top and right, transparent background."""
    ax.set_facecolor("none")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", which="both", top=False, right=False)
    ax.spines[["top", "right"]].set_visible(False)


def clear_of_diagonal(ax, item):
    """Stop if a text or legend crosses the diagonal of a 0-1 x 0-1 panel (the chance line of a ROC / precision-recall plot).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    item : matplotlib.artist.Artist
        Text or legend (anything with ``get_window_extent``).

    Raises
    ------
    SystemExit
        If the item overlaps the diagonal.
    """
    ax.figure.canvas.draw()
    box = item.get_window_extent(ax.figure.canvas.get_renderer())
    (x0, y0), (x1, y1) = ax.transAxes.inverted().transform([[box.x0, box.y0], [box.x1, box.y1]])
    if max(x0, y0) <= min(x1, y1):
        raise SystemExit(f"'{item.get_text()}' overlaps the diagonal")


def style_box_axes(ax, ylabel, labels):
    """Axes of a row of box plots: transparent, one tick label per box, open top and right.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    ylabel : str
    labels : sequence of str
        Tick labels of the boxes, at x = 1, 2, ...
    """
    ax.set_facecolor("none")
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", which="both", top=False, right=False)
    ax.spines[["top", "right"]].set_visible(False)


def paper_box(box, i, colour, dashed=False, *, line_pt=0.5, dash=":", style_fliers=True):
    """Draw box ``i`` of a ``boxplot`` result unfilled, in one colour, with thin lines.

    Parameters
    ----------
    box : dict
        Return value of ``ax.boxplot(..., patch_artist=True)``.
    i : int
        Index of the box (each box has two whiskers and two caps).
    colour : str
        Colour of the box, whiskers, caps, median and outliers.
    dashed : bool
        Draw the box outline with ``dash`` (used for the second direction of a pair).
    line_pt : float
        Line width in points.
    dash : str
        Line style used when ``dashed`` is true.
    style_fliers : bool
        Colour the outliers like the box and hide an empty outlier line (it sits at the origin and would widen the crop box).
    """
    if style_fliers:
        box["fliers"][i].set_markeredgecolor(colour)
        box["fliers"][i].set_visible(len(box["fliers"][i].get_xdata()) > 0)
    box["boxes"][i].set_facecolor("none"); box["boxes"][i].set_edgecolor(colour); box["boxes"][i].set_linewidth(line_pt)
    if dashed:
        box["boxes"][i].set_linestyle(dash)
    box["medians"][i].set_color(colour); box["medians"][i].set_linewidth(line_pt)
    for line in box["whiskers"][2 * i:2 * i + 2] + box["caps"][2 * i:2 * i + 2]:
        line.set_color(colour); line.set_linewidth(line_pt)


def direction_legend(ax, names, *, line_pt=0.5, second=":", handlelength=2.0, handletextpad=0.4, columnspacing=1.2):
    """One-row legend above the axes: a solid line for the first direction, a dashed one for the second.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    names : sequence of str
        The two labels, e.g. ``("X -> Y", "Y -> X")``.
    line_pt : float
        Line width of the legend lines in points.
    second : str
        Line style of the second direction (``":"`` dotted, ``"--"`` dashed).
    handlelength, handletextpad, columnspacing : float
        Legend layout, in font-size units.
    """
    handles = [Line2D([0], [0], color="black", linestyle=st, linewidth=line_pt) for st in ("-", second)]
    ax.legend(handles, names, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2, borderpad=0,
              handlelength=handlelength, handletextpad=handletextpad, columnspacing=columnspacing)


def save_legend_row(handles, path, width_in, height_in, ncol):
    """Save a legend as its own small PDF: one row (``ncol`` columns) on a transparent page.

    Used for plots that are kept free of a legend so that every panel has the same size; the key is a separate file.

    Parameters
    ----------
    handles : list
        Legend handles (for example ``matplotlib.lines.Line2D`` or patches with labels).
    path : str
        Output PDF; the path is printed.
    width_in, height_in : float
        Page size in inches.
    ncol : int
        Number of columns.
    """
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(width_in, height_in))
    fig.patch.set_alpha(0)
    fig.legend(handles=handles, loc="center", ncol=ncol, frameon=False, columnspacing=1.5, handlelength=2.4, handletextpad=0.4,
               borderaxespad=0.0, borderpad=0.1)
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(path)
