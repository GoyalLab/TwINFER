"""All ground-truth networks of the real-network benchmark in ONE PDF, with gene names, packed onto as few pages as can be done while keeping every gene label clearly readable.

Panel size grows with the number of genes (~13 pt per gene, at least 150 pt) so labels never collide; panels are packed row by row (shelves) on pages of fixed width. Networks: mCAD, VSC, B cell activation, HSC, EMT, GSD, EMT with miRNAs
(open nodes = miRNAs), Pluripotent. Same layout function, colours and spacing as plot_ground_truth_real.py (blue arrowhead = activation, red bar = repression, loop = autoregulation).
Illustrator-editable: Arial, fonttype 42, no clips, transparent.

Inputs  : <simulation_folder>/<network>/{GroundTruthNetwork.csv, gene_order.txt}, <edge_sources>/EMT_with_miRNA_edges.tsv
Outputs : <output>/ground_truth_combined/real_ground_truth_combined_all_networks.pdf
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

from twinfer.plotting.network_plots import low_crossing_circle, plot_grn
import plot_ground_truth_real as real           # fonts, colours, SPACING, NAME, grouped_circle, ROOT, FIGURE

# %% Settings
ORDER = ["mCAD", "VSC", "B_cell_activation", "HSC", "EMT", "GSD", "EMT_with_miRNA", "Pluripotent"]


# %% Functions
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
        panels[net] = (names, matrix, styles)
    return panels


def draw_into(ax, names, matrix, styles, side, args):
    """Draw one network into ``ax`` with the settings of the command line (circle layout with few crossings, arrow and label sizes)."""
    n = len(names)
    edges = [(i, j) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0]
    layout = real.grouped_circle(n, edges, list(styles)) if styles else low_crossing_circle(n, edges, n_restarts=6 if n > 20 else 12, n_steps=2000 if n > 20 else 2500)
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
    ap.add_argument("--page_width", type=float, default=1700)
    ap.add_argument("--page_max_height", type=float, default=2000, help="start a new page when the rows would be taller than this")
    ap.add_argument("--pt_per_gene", type=float, default=24)
    ap.add_argument("--pt_per_sqrt_edge", type=float, default=75, help="dense networks get a larger panel: side >= this * sqrt(number of edges)")
    ap.add_argument("--min_side", type=float, default=230)
    ap.add_argument("--gap_pt", type=float, default=24)
    ap.add_argument("--label_pt", type=float, default=13)
    ap.add_argument("--node_pt", type=float, default=4.5, help="node radius in points")
    ap.add_argument("--head_figsize", type=float, default=16.0, help="figure size (in) that sets line width and arrowhead size of plot_grn")
    ap.add_argument("--edge_pt", type=float, default=0.9, help="edge line width (pt); arrowheads / bars follow --head_figsize")
    ap.add_argument("--terminal_depth_step", type=float, default=0.9, help="stagger of heads / bars that meet at one node (plot_grn); larger = less overlap")
    ap.add_argument("--terminal_spread", type=float, default=1.3, help="angular spacing of crowded terminals at a node (plot_grn)")
    ap.add_argument("--terminal_angle_tolerance", type=float, default=2.6, help="directions closer than this are spread apart (plot_grn)")
    ap.add_argument("--reciprocal_separation", type=float, default=0.8, help="separation of the two edges of a mutual pair (plot_grn)")
    ap.add_argument("--reciprocal_curve", type=float, default=0.3, help="curvature of one edge of a mutual pair (plot_grn)")
    ap.add_argument("--png_check", default=None)
    args = ap.parse_args()
    panels = load(args)
    sizes = [(net, max(args.min_side, args.pt_per_gene * len(panels[net][0]), args.pt_per_sqrt_edge * float((panels[net][1] != 0).sum()) ** 0.5)) for net in ORDER]
    title_h, pad = 18, 6
    # pack into rows, then rows into pages
    rows = shelves(sizes, args.page_width - 2 * pad, args.gap_pt)
    pages, cur, h = [], [], 0
    for row in rows:
        rh = max(s for _, _, s in row) + title_h + args.gap_pt
        if cur and h + rh > args.page_max_height:
            pages.append(cur); cur, h = [], 0
        cur.append(row); h += rh
    pages.append(cur)
    out = Path(args.output) / "ground_truth_combined"
    out.mkdir(parents=True, exist_ok=True)
    with PdfPages(out / "real_ground_truth_combined_all_networks.pdf") as pdf:
        for k, page_rows in enumerate(pages):
            W = args.page_width
            H = pad * 2 + sum(max(s for _, _, s in r) + title_h for r in page_rows) + args.gap_pt * (len(page_rows) - 1)
            fig = plt.figure(figsize=(W / 72, H / 72))
            y = H - pad
            for row in page_rows:
                rh = max(s for _, _, s in row)
                for net, x, side in row:
                    names, matrix, styles = panels[net]
                    ax = fig.add_axes([(pad + x) / W, (y - title_h - side) / H, side / W, side / H])
                    draw_into(ax, names, matrix, styles, side, args)
                    fig.text((pad + x + side / 2) / W, (y - title_h + 4) / H, real.NAME.get(net, net).split(" (")[0] + f"  ({len(names)} genes)", ha="center", va="bottom", fontsize=14)
                y -= rh + title_h + args.gap_pt
            for artist in fig.findobj():
                if hasattr(artist, "set_clip_on"):
                    artist.set_clip_on(False)
            pdf.savefig(fig, facecolor="none", edgecolor="none", transparent=True)
            if args.png_check:
                fig.savefig(Path(args.png_check) / f"real_page{k + 1}.png", dpi=110, facecolor="white")
            plt.close(fig)
    print(len(pages), "pages;", out / "real_ground_truth_combined_all_networks.pdf")


# %% Main
if __name__ == "__main__":
    main()
