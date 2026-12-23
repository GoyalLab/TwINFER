"""All ground-truth networks of the real-network benchmark in ONE PDF, with gene names, packed onto as few pages as can be done while keeping every gene label clearly readable.

Panel size grows with the number of genes (~13 pt per gene, at least 150 pt) so labels never collide; panels are packed row by row (shelves) on pages of fixed width. Networks: mCAD, VSC, B cell activation, HSC, GSD, EMT with miRNAs
(open nodes = miRNAs; the 17-gene EMT network is its gene part, so it gets no panel of its own), Pluripotent. Same layout function, colours and spacing as plot_ground_truth_real.py (blue arrowhead = activation, red bar = repression, loop = autoregulation).
Illustrator-editable: Arial, fonttype 42, no clips, transparent.

Inputs  : <simulation_folder>/<network>/{GroundTruthNetwork.csv, gene_order.txt}, <edge_sources>/EMT_with_miRNA_edges.tsv
Outputs : <output>/ground_truth_combined/real_ground_truth_combined_all_networks.pdf (portrait pages, 1100 pt wide)
          <output>/ground_truth_combined/real_ground_truth_combined_all_networks_A4.pdf (A4 pages, all sizes x --a4_scale, gene labels --a4_label_pt)
Usage   : source env.sh; python plot_ground_truth_real_combined.py [--page_width 1100] [--label_pt 9] [--png_check DIR]
"""
# %% Imports
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.spines import Spine
from matplotlib.text import Text
from matplotlib.transforms import Bbox

from twinfer.plotting.network_plots import low_crossing_circle, plot_grn
import plot_ground_truth_real as real           # fonts, colours, SPACING, NAME, grouped_circle, ROOT, FIGURE

# %% Settings
# ORDER = ["mCAD", "VSC", "B_cell_activation", "HSC", "EMT", "GSD", "EMT_with_miRNA", "Pluripotent"]
# the 17-gene EMT panel is left out (2026-12-15): it is the gene part of the EMT model with miRNAs, which is shown whole; one EMT network, one panel
ORDER = ["mCAD", "VSC", "B_cell_activation", "HSC", "GSD", "EMT_with_miRNA", "Pluripotent"]
# gene names as printed, per network, spelled as in the source of that network (display only, data unchanged):
#   B_cell_activation: <edge_sources>/B_cell_genes.txt = Singh, Medina & Pongubala, PNAS 2005, Fig. 3
#   HSC, VSC (mCAD unchanged): input_data/real_world_networks/network_labels.txt
#   EMT, EMT_with_miRNA, GSD, Pluripotent: no source name list on file, so the names of the input files are kept
DISPLAY = {"B_cell_activation": {"PU_1": "PU.1", "IL_7R": "IL-7R", "GATA_1": "GATA-1", "PAX5": "Pax-5", "Notch_1": "Notch-1", "C_EBPa": "C/EBPa"},
           "HSC": {"Pu1": "PU.1", "Scl": "SCL", "Cebpa": "CEBPa", "Fog1": "Fog"},
           "VSC": {"Nkx61": "Nkx6.1", "Nkx62": "Nkx6.2", "Nkx22": "Nkx2.2"}}


# %% Functions
_LAYOUTS = {}


def load(args):
    """Read the ground truth of every network of ORDER (EMT with its miRNAs from the edge file) as names, signed matrix and node styles."""
    sim, panels = Path(args.simulation_folder), {}
    for net in ORDER:
        if net == "EMT_with_miRNA":
            table = pd.read_csv(Path(args.edge_sources) / "EMT_with_miRNA_edges.tsv", sep="\t")
            names = sorted(set(table.Source) | set(table.Target), key=lambda g: (g.startswith("miR"), g))
            index = {g: k for k, g in enumerate(names)}
            matrix = np.zeros((len(names), len(names)))
            for a, b, t in zip(table.Source, table.Target, table.Type):
                matrix[index[a], index[b]] = 1.0 if t == 1 else -1.0
            styles = {index[g]: dict(facecolor="white", edgecolor="#1a1a1a", linewidth=1.2) for g in names if g.startswith("miR")}
        else:
            names = pd.read_csv(sim / net / "gene_order.txt", sep="\t").name.tolist()
            gt = pd.read_csv(sim / net / "GroundTruthNetwork.csv")
            matrix = np.zeros((len(names), len(names)))
            for a, b, t in zip(gt.Gene1, gt.Gene2, gt.Type):
                matrix[int(a[5:]) - 1, int(b[5:]) - 1] = 1.0 if t == "+" else -1.0
            styles = None
        panels[net] = ([DISPLAY.get(net, {}).get(g, g) for g in names], matrix, styles)      # names as printed (DISPLAY)
    return panels


def draw_into(ax, names, matrix, styles, side, args):
    """Draw one network into ``ax`` with the settings of the command line (circle layout with few crossings, arrow and label sizes)."""
    n = len(names)
    edges = [(i, j) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0]
    key = (matrix.tobytes(), tuple(sorted(styles)) if styles else None)
    if key not in _LAYOUTS:                                   # the circle layout is computed once per network and reused for the A4 version
        _LAYOUTS[key] = real.grouped_circle(n, edges, list(styles)) if styles else low_crossing_circle(n, edges, n_restarts=6 if n > 20 else 12, n_steps=2000 if n > 20 else 2500)
    layout = _LAYOUTS[key]
    real_plot = dict(real.SPACING, terminal_depth_step=args.terminal_depth_step, terminal_spread=args.terminal_spread, terminal_angle_tolerance=args.terminal_angle_tolerance,
                     reciprocal_separation=args.reciprocal_separation, reciprocal_curve=args.reciprocal_curve, node_radius=args.node_pt / side, loop_outward=True)
    plot_grn(matrix, node_labels=names, ax=ax, show_colorbar=False, fixed_pos=layout, font_size=args.label_pt, label_font_size=args.label_pt, label_distance=1.3, label_anchored=True,
             label_fontweight="normal", label_halo=False, edge_halo=False, node_styles=styles, edge_colors=real.sign_colours(matrix), figsize=(args.head_figsize,) * 2, edge_linewidth=args.edge_pt, **real_plot)


def shelves(sizes, width, gap):
    """First-fit row packing in the given order; returns [(row of (name, x, y_in_row)), row_height]."""
    rows, cur, x = [], [], 0
    for name, side in sizes:
        if cur and x + side > width:
            rows.append(cur); cur, x = [], 0
        cur.append((name, x, side)); x += side + gap
    rows.append(cur)
    return rows


def main():
    """Command line entry point of the script: all ground-truth networks of the real-network benchmark in ONE PDF, with gene names, packed onto as few pages as can be done while keeping every gene label clearly readable."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--simulation_folder", default=str(real.FIGURE / "simulation_data" / "real_networks_rule_model_ssa_or_12k"))
    ap.add_argument("--edge_sources", default=str(real.FIGURE / "input_folder" / "edge_sources"))
    ap.add_argument("--output", default=str(real.ROOT / "final_plots" / "benchmarks" / "real_network"))
    ap.add_argument("--page_width", type=float, default=1100, help="page width in pt (pages are always portrait: height >= page_min_aspect * width)")
    ap.add_argument("--page_min_aspect", type=float, default=1.3, help="every page is at least this many times taller than wide, so all pages are portrait")
    ap.add_argument("--page_max_height", type=float, default=1900, help="start a new page when the rows would be taller than this")
    ap.add_argument("--pt_per_gene", type=float, default=24)
    ap.add_argument("--pt_per_sqrt_edge", type=float, default=75, help="dense networks get a larger panel: side >= this * sqrt(number of edges)")
    ap.add_argument("--min_side", type=float, default=230)
    ap.add_argument("--gap_pt", type=float, default=24)
    ap.add_argument("--label_pt", type=float, default=13)
    ap.add_argument("--node_pt", type=float, default=4.5, help="node radius in points")
    # ap.add_argument("--head_figsize", type=float, default=16.0, help="figure size (in) that sets line width and arrowhead size of plot_grn")  # 2026-12-15: arrowheads too small
    ap.add_argument("--head_figsize", type=float, default=22.0, help="figure size (in) that sets arrowhead / repression-bar size of plot_grn (head = node radius x figsize / 8); 22 = 1.4x the old 16")
    ap.add_argument("--edge_pt", type=float, default=0.9, help="edge line width (pt); arrowheads / bars follow --head_figsize")
    ap.add_argument("--terminal_depth_step", type=float, default=0.9, help="stagger of heads / bars that meet at one node (plot_grn); larger = less overlap")
    ap.add_argument("--terminal_spread", type=float, default=1.3, help="angular spacing of crowded terminals at a node (plot_grn)")
    ap.add_argument("--terminal_angle_tolerance", type=float, default=2.6, help="directions closer than this are spread apart (plot_grn)")
    ap.add_argument("--reciprocal_separation", type=float, default=0.8, help="separation of the two edges of a mutual pair (plot_grn)")
    ap.add_argument("--reciprocal_curve", type=float, default=0.3, help="curvature of one edge of a mutual pair (plot_grn)")
    ap.add_argument("--title_pt", type=float, default=14, help="network title font size (pt)")
    ap.add_argument("--a4_scale", type=float, default=0.45, help="A4 version: every size of the portrait version times this (0.45 = two well-filled A4 pages)")
    ap.add_argument("--a4_node_pt", type=float, default=2.6, help="A4 version: node radius (pt), a little larger than node_pt x a4_scale (2.0 pt) so nodes read well")
    ap.add_argument("--a4_label_pt", type=float, default=6, help="A4 version: gene-label font size (pt), kept at the 6 pt paper minimum instead of label_pt x a4_scale; titles = this + 1")
    ap.add_argument("--png_check", default=None)
    args = ap.parse_args()
    panels = load(args)
    out = Path(args.output) / "ground_truth_combined"
    out.mkdir(parents=True, exist_ok=True)
    render(panels, args, out / "real_ground_truth_combined_all_networks.pdf", "real_page")
    # A4 version: every size (panels, gaps, fonts, nodes, lines, arrowheads) times --a4_scale, pages exactly 595 x 842 pt
    k = args.a4_scale
    a4 = argparse.Namespace(**vars(args))
    for name in ("pt_per_gene", "pt_per_sqrt_edge", "min_side", "gap_pt", "label_pt", "node_pt", "head_figsize", "edge_pt"):
        setattr(a4, name, getattr(args, name) * k)
    a4.page_width, a4.page_max_height, a4.compact = 595.0, 842.0, True        # A4 at most; each page trimmed to its content
    a4.label_pt, a4.title_pt = args.a4_label_pt, args.a4_label_pt + 1
    a4.node_pt = args.a4_node_pt
    render(panels, a4, out / "real_ground_truth_combined_all_networks_A4.pdf", "real_A4_page")


def render(panels, args, path, png_prefix):
    """Pack the panels row by row onto pages of width ``args.page_width`` (new page once taller than ``args.page_max_height``) and write them to ``path``.
    Page height = content height, at least ``args.page_min_aspect`` x width (portrait). With ``args.compact`` (A4 version) every page is trimmed to its
    content: same width for all pages (widest row), rows packed with ``args.gap_pt`` between them and between panels, each row centred."""
    sizes = [(net, max(args.min_side, args.pt_per_gene * len(panels[net][0]), args.pt_per_sqrt_edge * float((panels[net][1] != 0).sum()) ** 0.5)) for net in ORDER]
    title_h, pad = args.title_pt + 4, 6
    # pack into rows, then rows into pages
    rows = shelves(sizes, args.page_width - 2 * pad, args.gap_pt)
    pages, cur, h = [], [], 2 * pad
    for row in rows:
        rh = max(s for _, _, s in row) + title_h + args.gap_pt
        if cur and h + rh - args.gap_pt > args.page_max_height:
            pages.append(cur); cur, h = [], 2 * pad
        cur.append(row); h += rh
    pages.append(cur)
    if getattr(args, "compact", False):
        compact_pages(pages, panels, args, path, png_prefix)
        return
    with PdfPages(path) as pdf:
        compact = getattr(args, "compact", False)
        row_width = lambda r: sum(side for _, _, side in r) + args.gap_pt * (len(r) - 1)
        for k, page_rows in enumerate(pages):
            W = 2 * pad + max(row_width(r) for pr in pages for r in pr) if compact else args.page_width
            content = sum(max(s for _, _, s in r) + title_h for r in page_rows)
            H = pad * 2 + content + args.gap_pt * (len(page_rows) - 1)
            if H > args.page_max_height and len(page_rows) == 1:
                raise ValueError(f"{page_rows[0][0][0]} is taller than one page ({H:.0f} pt); lower --a4_scale")
            H = H + args.gap_pt if compact else max(H, args.page_min_aspect * W)     # compact: every row (also the last) has gap_pt below it
            # clean table look: black rules at top and bottom, thin grey rules between rows, title (bold name, grey gene count) centred above each panel.
            # compact: rows packed, panels of a row centred with gap_pt between them; otherwise the extra page height is shared by the rows and the panels
            # of a row are spread evenly across the width
            extra = args.gap_pt if compact else (H - 2 * pad - content) / len(page_rows)
            fig = plt.figure(figsize=(W / 72, H / 72))
            rule = lambda y, lw, colour: fig.add_artist(Line2D([pad / W, (W - pad) / W], [y / H, y / H], lw=lw, color=colour, solid_capstyle="butt"))
            y = H - pad
            rule(y, 0.6, "#1a1a1a")
            for i, row in enumerate(page_rows):
                rh = max(s for _, _, s in row)
                block = rh + title_h + extra
                if compact:
                    gap = args.gap_pt
                    x = (W - row_width(row)) / 2
                else:
                    gap = ((W - 2 * pad) - sum(side for _, _, side in row)) / (len(row) + 1)   # equal space around the panels of the row
                    x = pad + gap
                for net, _, side in row:
                    names, matrix, styles = panels[net]
                    group_top = y - (block - title_h - side) / 2                    # title + panel centred together in the row
                    top = group_top - title_h
                    ax = fig.add_axes([x / W, (top - side) / H, side / W, side / H])
                    draw_into(ax, names, matrix, styles, side, args)
                    # title centred over the panel: bold name, then the gene count in grey (widths measured to centre the pair)
                    t1 = fig.text(0, (top + 2) / H, real.NAME.get(net, net).split(" (")[0], ha="left", va="bottom", fontsize=args.title_pt, fontweight="bold")
                    t2 = fig.text(0, (top + 2) / H, f"   {len(names)} genes", ha="left", va="bottom", fontsize=args.title_pt - 1, color="#6e6e6e")
                    renderer = fig.canvas.get_renderer()
                    w1, w2 = (t.get_window_extent(renderer).width * 72 / fig.dpi for t in (t1, t2))
                    x_title = x + side / 2 - (w1 + w2) / 2
                    t1.set_x(x_title / W); t2.set_x((x_title + w1) / W)
                    x += side + gap
                y -= block
                rule(y, 0.6 if i == len(page_rows) - 1 else 0.3, "#1a1a1a" if i == len(page_rows) - 1 else "#bdbdbd")
            strip_for_illustrator(fig)
            pdf.savefig(fig, facecolor="none", edgecolor="none", transparent=True)
            if args.png_check:
                fig.savefig(Path(args.png_check) / f"{png_prefix}{k + 1}.png", dpi=110 if W > 600 else 200, facecolor="white")
            plt.close(fig)
    print(len(pages), "pages;", path)


def strip_for_illustrator(fig):
    """Remove everything that is not part of the drawing, so the PDF opens in Illustrator without stray objects: no clipping masks on any artist, no
    axes spines or axis lines, no axes or figure background rectangles."""
    fig.patch.set_visible(False)
    for ax in fig.axes:
        ax.patch.set_visible(False)
        ax.set_axis_off()
        for spine in ax.spines.values():
            spine.set_visible(False)
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
            artist.set_clip_path(None)


def drawn_extent(ax, renderer):
    """Bounding box (display units) of what is really drawn in ``ax``: nodes, edges, labels; leaves out the invisible axes background, the hidden spines
    and empty texts (ax.get_tightbbox counts those, so it returns the whole square panel)."""
    boxes = []
    for child in ax.get_children():
        if child is ax.patch or isinstance(child, Spine) or not child.get_visible() or (isinstance(child, Text) and not child.get_text().strip()):
            continue
        try:
            extent = child.get_window_extent(renderer)
        except Exception:
            continue
        if extent.width > 0 or extent.height > 0:
            boxes.append(extent)
    return Bbox.union(boxes)


def compact_pages(pages, panels, args, path, png_prefix):
    """Write ``pages`` (rows of panels from render) as compact, clean pages to ``path``: every network is drawn first and its real extent (nodes, edges,
    gene labels) measured, then networks are placed by that extent: ``args.gap_pt`` between networks of a row, each network's top just under its title,
    titles of a row on one line (bold name, grey gene count, centred over the network), rows centred, thin grey rules between rows, black rules at top
    and bottom. All pages get the width of the widest row; each page's height is its content (at most ``args.page_max_height``)."""
    pad, gap, title_h, title_gap = 6.0, args.gap_pt, args.title_pt + 3, 3.0
    built = []
    for page_rows in pages:
        fig = plt.figure(figsize=(10, 10))                                   # provisional size; every position is set in pt below
        renderer = fig.canvas.get_renderer()
        rows = []
        for row in page_rows:
            items = []
            for net, _, side in row:
                names, matrix, styles = panels[net]
                ax = fig.add_axes([0.05, 0.05, side / 720, side / 720])
                draw_into(ax, names, matrix, styles, side, args)
                for artist in ax.findobj():
                    if hasattr(artist, "set_clip_on"):
                        artist.set_clip_on(False)
                box, to_pt = ax.get_window_extent(renderer), 72 / fig.dpi
                drawn = drawn_extent(ax, renderer)
                items.append(dict(net=net, n=len(names), ax=ax, side=side, l=(drawn.x0 - box.x0) * to_pt, r=(drawn.x1 - box.x0) * to_pt,
                                  b=(drawn.y0 - box.y0) * to_pt, t=(drawn.y1 - box.y0) * to_pt))
            rows.append(items)
        built.append((fig, rows))
    width = lambda it: it["r"] - it["l"]
    row_w = lambda items: sum(width(it) for it in items) + gap * (len(items) - 1)
    row_h = lambda items: title_h + title_gap + max(it["t"] - it["b"] for it in items)
    W = 2 * pad + max(row_w(items) for _, rows in built for items in rows)
    with PdfPages(path) as pdf:
        for k, (fig, rows) in enumerate(built):
            H = 2 * pad + sum(row_h(items) for items in rows) + gap * len(rows)       # gap / 2 above and below every row
            if H > args.page_max_height:
                raise ValueError(f"page {k + 1} is {H:.0f} pt tall, more than --page_max_height; lower --a4_scale")
            fig.set_size_inches(W / 72, H / 72)
            renderer = fig.canvas.get_renderer()
            rule = lambda y, lw, colour: fig.add_artist(Line2D([pad / W, (W - pad) / W], [y / H, y / H], lw=lw, color=colour, solid_capstyle="butt"))
            y = H - pad
            rule(y, 0.6, "#1a1a1a")
            for i, items in enumerate(rows):
                y -= gap / 2
                title_bottom = y - title_h
                x = (W - row_w(items)) / 2
                for it in items:
                    side = it["side"]
                    it["ax"].set_position([(x - it["l"]) / W, (title_bottom - title_gap - it["t"]) / H, side / W, side / H])
                    t1 = fig.text(0, title_bottom / H, real.NAME.get(it["net"], it["net"]).split(" (")[0], ha="left", va="bottom", fontsize=args.title_pt, fontweight="bold")
                    t2 = fig.text(0, title_bottom / H, f"   {it['n']} genes", ha="left", va="bottom", fontsize=args.title_pt - 1, color="#6e6e6e")
                    w1, w2 = (t.get_window_extent(renderer).width * 72 / fig.dpi for t in (t1, t2))
                    x_title = x + width(it) / 2 - (w1 + w2) / 2                 # centred over the drawn network
                    t1.set_x(x_title / W); t2.set_x((x_title + w1) / W)
                    x += width(it) + gap
                y -= row_h(items) + gap / 2
                last = i == len(rows) - 1
                rule(y, 0.6 if last else 0.3, "#1a1a1a" if last else "#bdbdbd")
            strip_for_illustrator(fig)
            pdf.savefig(fig, facecolor="none", edgecolor="none", transparent=True)
            if args.png_check:
                fig.savefig(Path(args.png_check) / f"{png_prefix}{k + 1}.png", dpi=200, facecolor="white")
            plt.close(fig)
    print(len(pages), "pages;", path, f"({W:.0f} pt wide)")


# %% Main
if __name__ == "__main__":
    main()
