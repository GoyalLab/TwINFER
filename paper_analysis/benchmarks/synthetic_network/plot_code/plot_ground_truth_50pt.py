"""Every ground-truth network of the synthetic benchmark as its own square PDF (default 60 pt x 60 pt, line width 0.25 pt), without gene names (small versions of plot_ground_truth_synthetic.py, same circular gene order).

One file per network (6 six_gene_random_networks types x 3, 48 cycle_chain_autoreg_networks, 4 cycle_networks): <output>/ground_truth_<size>pt/<set>/synthetic_ground_truth_<size>pt_<network>.pdf
Blue arrowhead = activation (#2c52a0), red bar = repression (#d03031), a loop on a gene = autoregulation. Illustrator-editable: Arial, fonttype 42, no clips, transparent, page = exactly <size> x <size> pt.
Node size is set from the number of genes (the nodes of a 10-gene circle are smaller than those of a 6-gene one); line widths in points are fixed (--edge_linewidth, --node_edge_width).

Inputs  : <input_folder>/{six_gene_random_networks, cycle_chain_autoreg_networks, cycle_networks}/<network>.txt   (signed connectivity matrices, rows = regulators)
Outputs : the PDFs above
Usage   : source env.sh; python plot_ground_truth_50pt.py [--size_pt 60] [--only NETWORK ...] [--png_check DIR]
Requires: numpy, pandas, matplotlib
"""
# %% Imports
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

import twinfer
from twinfer.plotting.network_plots import low_crossing_circle, plot_grn
from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"]})
SETS = ("six_gene_random_networks", "cycle_chain_autoreg_networks", "cycle_networks")

ACTIVATION_COLOUR, REPRESSION_COLOUR = "#2c52a0", "#d03031"


# %% Functions
def sign_colours(matrix):
    """Colour of every edge of a signed matrix (self-loops included): ACTIVATION_COLOUR for a positive entry, REPRESSION_COLOUR for a negative one."""
    return {(i, j): ACTIVATION_COLOUR if matrix[i, j] > 0 else REPRESSION_COLOUR for i in range(len(matrix)) for j in range(len(matrix)) if matrix[i, j] != 0}



def draw_small(matrix, out_file, size_pt, edge_linewidth, node_edge_width, head_figsize, png=None, spacing=None):
    """Draw one ground-truth network as a small panel of ``size_pt`` points (low-crossing circle layout) and save it to ``out_file``."""
    n = len(matrix)
    edges = [(i, j) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0]
    layout = low_crossing_circle(n, edges)                                   # same order as the large sheets (same function, same seed)
    fig = plt.figure(figsize=(size_pt / 72, size_pt / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    radius = min(0.045, 0.4 * 2 * np.pi * 0.36 / n)
    plot_grn(matrix, node_labels=[""] * n, ax=ax, show_colorbar=False, fixed_pos=layout, node_radius=radius, figsize=(head_figsize, head_figsize), edge_linewidth=edge_linewidth,
             node_edge_width=node_edge_width, label_halo=False, edge_halo=False, edge_colors=sign_colours(matrix), **(spacing or dict(terminal_depth_step=0.0)))
    for artist in fig.findobj():                                             # no clips / masks (Illustrator-editable PDF)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    if png:
        fig.savefig(png, dpi=600, facecolor="white")
    plt.close(fig)


def main():
    """Command line entry point of the script: every ground-truth network of the synthetic benchmark as its own square PDF (default 60 pt x 60 pt, line width 0.25 pt), without gene names (small versions of plot_ground_truth_synthetic.py, same circular gene order)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_folder", default=str(FIGURE / "input_folder"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "synthetic_network"))
    parser.add_argument("--size_pt", type=float, default=60)
    parser.add_argument("--edge_linewidth", type=float, default=0.25)
    parser.add_argument("--node_edge_width", type=float, default=0.3)
    parser.add_argument("--head_figsize", type=float, default=11.0, help="figure size (in) that sets the arrowhead / bar size of plot_grn (heads follow the figure scale)")
    parser.add_argument("--terminal_depth_step", type=float, default=0.35, help="stagger of heads / bars that meet at one node (plot_grn)")
    parser.add_argument("--terminal_spread", type=float, default=0.8, help="angular spacing of crowded terminals at a node (plot_grn)")
    parser.add_argument("--terminal_angle_tolerance", type=float, default=1.8, help="directions closer than this are spread apart (plot_grn)")
    parser.add_argument("--reciprocal_separation", type=float, default=0.6, help="separation of the two edges of a mutual pair (plot_grn)")
    parser.add_argument("--reciprocal_curve", type=float, default=0.3, help="curvature of one edge of a mutual pair (plot_grn)")
    parser.add_argument("--only", nargs="+", default=None, help="only these networks")
    parser.add_argument("--png_check", default=None, help="folder: also save a 600 dpi png of each (for looking only)")
    args = parser.parse_args()
    spacing = dict(terminal_depth_step=args.terminal_depth_step, terminal_spread=args.terminal_spread, terminal_angle_tolerance=args.terminal_angle_tolerance,
                   reciprocal_separation=args.reciprocal_separation, reciprocal_curve=args.reciprocal_curve)
    count = 0
    for s in SETS:
        for f in sorted((Path(args.input_folder) / s).glob("*.txt")):
            if args.only and f.stem not in args.only:
                continue
            matrix = pd.read_csv(f, header=None).to_numpy()
            png = Path(args.png_check) / f"{f.stem}.png" if args.png_check else None
            draw_small(matrix, Path(args.output) / f"ground_truth_{int(args.size_pt)}pt" / s / f"synthetic_ground_truth_{int(args.size_pt)}pt_{f.stem}.pdf", args.size_pt, args.edge_linewidth, args.node_edge_width, args.head_figsize, png, spacing)
            count += 1
    print(count, "files")


# %% Main
if __name__ == "__main__":
    main()
