"""Every ground-truth network of the real-network benchmark as its own square PDF (default 60 pt x 60 pt, line width 0.25 pt), without gene names (small versions of plot_ground_truth_real.py, same circular gene order and layout).

One file per network (mCAD, VSC, HSC, GSD, B_cell_activation, EMT, Pluripotent, and EMT_with_miRNA with the miRNAs as open nodes in their own block): <output>/ground_truth_<size>pt/real_ground_truth_<size>pt_<network>.pdf
Blue arrowhead = activation (#2c52a0), red bar = repression (#d03031), a loop on a gene = autoregulation. Illustrator-editable: Arial, fonttype 42, no clips, transparent, page = exactly <size> x <size> pt.
Node size is set from the number of genes; line widths in points are fixed (--edge_linewidth, --node_edge_width). Layout code is imported from plot_ground_truth_real.py.

Inputs  : <simulation_folder>/<network>/{GroundTruthNetwork.csv, gene_order.txt}, <edge_sources>/EMT_with_miRNA_edges.tsv
Outputs : the PDFs above
Usage   : source env.sh; python plot_ground_truth_50pt.py [--size_pt 60] [--only NETWORK ...] [--png_check DIR]
Requires: numpy, pandas, matplotlib
"""
# %% Imports
import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from twinfer.plotting.network_plots import low_crossing_circle, plot_grn

# %% Settings
spec = importlib.util.spec_from_file_location("gt_real", Path(__file__).parent / "plot_ground_truth_real.py")
gt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gt)                                            # also sets the Arial / fonttype 42 rcParams
ROOT, FIGURE = gt.ROOT, gt.FIGURE


# %% Functions
def draw_small(matrix, node_styles, out_file, size_pt, edge_linewidth, node_edge_width, head_figsize, png=None, spacing=None):
    """Draw the ground-truth network as a small panel of ``size_pt`` points (circle layout, open miRNA nodes) and save it to ``out_file``."""
    n = len(matrix)
    edges = [(i, j) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0]
    if node_styles:
        layout = gt.grouped_circle(n, edges, list(node_styles))
        node_styles = {k: dict(v, linewidth=0.8) for k, v in node_styles.items()}           # open miRNA nodes: ring width in points scaled to the small page
    else:
        layout = low_crossing_circle(n, edges, n_restarts=6 if n > 20 else 12, n_steps=2000 if n > 20 else 2500)
    fig = plt.figure(figsize=(size_pt / 72, size_pt / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    radius = min(0.045, 0.4 * 2 * np.pi * 0.36 / n)
    plot_grn(matrix, node_labels=[""] * n, ax=ax, show_colorbar=False, fixed_pos=layout, node_radius=radius, figsize=(head_figsize, head_figsize), edge_linewidth=edge_linewidth,
             node_edge_width=node_edge_width, label_halo=False, edge_halo=False, loop_outward=True, node_styles=node_styles, edge_colors=gt.sign_colours(matrix), **spacing)
    for artist in fig.findobj():                                                          # no clips / masks (Illustrator-editable PDF)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    if png:
        fig.savefig(png, dpi=600, facecolor="white")
    plt.close(fig)


def main():
    """Command line entry point of the script: every ground-truth network of the real-network benchmark as its own square PDF (default 60 pt x 60 pt, line width 0.25 pt), without gene names (small versions of plot_ground_truth_real.py, same circular gene order and layout)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"))
    parser.add_argument("--edge_sources", default=str(FIGURE / "input_folder" / "edge_sources"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "real_network"))
    parser.add_argument("--size_pt", type=float, default=60)
    parser.add_argument("--edge_linewidth", type=float, default=0.25)
    parser.add_argument("--node_edge_width", type=float, default=0.3)
    parser.add_argument("--head_figsize", type=float, default=11.0, help="figure size (in) that sets the arrowhead / bar size of plot_grn (heads follow the figure scale)")
    parser.add_argument("--terminal_depth_step", type=float, default=0.35, help="stagger of heads / bars that meet at one node (plot_grn)")
    parser.add_argument("--terminal_spread", type=float, default=0.8, help="angular spacing of crowded terminals at a node (plot_grn)")
    parser.add_argument("--terminal_angle_tolerance", type=float, default=1.8, help="directions closer than this are spread apart (plot_grn)")
    parser.add_argument("--reciprocal_separation", type=float, default=0.6, help="separation of the two edges of a mutual pair (plot_grn)")
    parser.add_argument("--reciprocal_curve", type=float, default=0.3, help="curvature of one edge of a mutual pair (plot_grn)")
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--png_check", default=None)
    args = parser.parse_args()
    spacing = dict(terminal_depth_step=args.terminal_depth_step, terminal_spread=args.terminal_spread, terminal_angle_tolerance=args.terminal_angle_tolerance,
                   reciprocal_separation=args.reciprocal_separation, reciprocal_curve=args.reciprocal_curve)
    out_dir = Path(args.output) / f"ground_truth_{int(args.size_pt)}pt"
    jobs = []
    for net in gt.NETWORKS:
        names = pd.read_csv(Path(args.simulation_folder) / net / "gene_order.txt", sep="\t").name.tolist()
        truth = pd.read_csv(Path(args.simulation_folder) / net / "GroundTruthNetwork.csv")
        matrix = np.zeros((len(names), len(names)))
        for a, b, t in zip(truth.Gene1, truth.Gene2, truth.Type):
            matrix[int(a[5:]) - 1, int(b[5:]) - 1] = 1.0 if t == "+" else -1.0
        jobs.append((net, matrix, None))
        if net == "EMT":
            table = pd.read_csv(Path(args.edge_sources) / "EMT_with_miRNA_edges.tsv", sep="\t")
            all_names = sorted(set(table.Source) | set(table.Target), key=lambda g: (g.startswith("miR"), g))
            index = {g: k for k, g in enumerate(all_names)}
            full = np.zeros((len(all_names), len(all_names)))
            for a, b, t in zip(table.Source, table.Target, table.Type):
                full[index[a], index[b]] = 1.0 if t == 1 else -1.0
            jobs.append(("EMT_with_miRNA", full, {index[g]: dict(facecolor="white", edgecolor="#1a1a1a", linewidth=2.2) for g in all_names if g.startswith("miR")}))
    for net, matrix, styles in jobs:
        if args.only and net not in args.only:
            continue
        png = Path(args.png_check) / f"{net}.png" if args.png_check else None
        draw_small(matrix, styles, out_dir / f"real_ground_truth_{int(args.size_pt)}pt_{net}.pdf", args.size_pt, args.edge_linewidth, args.node_edge_width, args.head_figsize, png, spacing)
        print(net, len(matrix), "nodes", flush=True)


# %% Main
if __name__ == "__main__":
    main()
