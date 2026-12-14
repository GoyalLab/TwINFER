"""All ground-truth networks of the synthetic benchmark in ONE multi-page PDF, laid out like the sheets of plot_ground_truth_synthetic.py (columns = network types, rows = replicates 1-3) but every network panel is exactly 50 pt x 50 pt (no gene names).

Pages: six_gene_random_networks, cycle_chain n6_e6, n6_e12, n10_e10, n10_e20, cycle_networks. Same circular gene order, colours and styling as plot_ground_truth_50pt.py (blue arrowhead = activation, red bar = repression, loop = autoregulation).
Illustrator-editable: Arial, fonttype 42, no clips, transparent.

Inputs  : <input_folder>/{six_gene_random_networks, cycle_chain_autoreg_networks, cycle_networks}/<network>.txt
Outputs : <output>/ground_truth_50pt_sheets/synthetic_ground_truth_50pt_all_networks.pdf
Usage   : source env.sh; python plot_ground_truth_50pt_sheets.py [--size_pt 50] [--png_check DIR]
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
import plot_ground_truth_50pt as small            # fonts, colours, sign_colours, ROOT / FIGURE
from plot_ground_truth_synthetic import SWEEP, BLOCKS, mixed_types

# %% Settings
FONT = 6


# %% Functions
def draw_into(ax, matrix, args):
    """Draw one network into ``ax`` as an unlabelled small panel with the shared spacing."""
    n = len(matrix)
    edges = [(i, j) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0]
    radius = min(0.045, 0.4 * 2 * np.pi * 0.36 / n)
    spacing = dict(terminal_depth_step=0.35, terminal_spread=0.8, terminal_angle_tolerance=1.8, reciprocal_separation=0.6, reciprocal_curve=0.3)
    plot_grn(matrix, node_labels=[""] * n, ax=ax, show_colorbar=False, fixed_pos=low_crossing_circle(n, edges), node_radius=radius, figsize=(args.head_figsize,) * 2,
             edge_linewidth=args.edge_linewidth, node_edge_width=args.node_edge_width, label_halo=False, edge_halo=False, edge_colors=small.sign_colours(matrix), **spacing)


def page(pdf, rows, cols, load, col_names, row_names, args, png=None):
    """One page of small ground-truth panels: rows x columns of networks (``load`` gives the matrix of a cell, ``col_names`` and ``row_names`` label them), written to ``pdf``."""
    s, gap, left, top, right, bottom = args.size_pt, args.gap_pt, 34, 36, 16, 4
    W, H = left + len(cols) * s + (len(cols) - 1) * gap + right, top + len(rows) * s + (len(rows) - 1) * gap + bottom
    fig = plt.figure(figsize=(W / 72, H / 72))
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            x0, y0 = left + j * (s + gap), H - top - i * (s + gap) - s
            ax = fig.add_axes([x0 / W, y0 / H, s / W, s / H])
            draw_into(ax, load(r, c), args)
            if i == 0:
                fig.text((x0 + s / 2) / W, (H - top + 3) / H, col_names[j], ha="center", va="bottom", fontsize=FONT)
        if row_names:
            fig.text((left - 4) / W, (H - top - i * (s + gap) - s / 2) / H, row_names[i], ha="right", va="center", fontsize=FONT)
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    pdf.savefig(fig, facecolor="none", edgecolor="none", transparent=True)
    if png:
        fig.savefig(png, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    """Command line entry point of the script: all ground-truth networks of the synthetic benchmark in ONE multi-page PDF, laid out like the sheets of plot_ground_truth_synthetic.py (columns = network types, rows = replicates 1-3) but every network panel is exactly 50 pt x 50"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_folder", default=str(small.FIGURE / "input_folder"))
    ap.add_argument("--output", default=str(small.ROOT / "final_plots" / "benchmarks" / "synthetic_network"))
    ap.add_argument("--size_pt", type=float, default=50)
    ap.add_argument("--gap_pt", type=float, default=8)
    ap.add_argument("--edge_linewidth", type=float, default=0.25)
    ap.add_argument("--node_edge_width", type=float, default=0.3)
    ap.add_argument("--head_figsize", type=float, default=11.0)
    ap.add_argument("--png_check", default=None)
    args = ap.parse_args()
    inp = Path(args.input_folder)
    read = lambda sub, stem: pd.read_csv(inp / sub / f"{stem}.txt", header=None).to_numpy()
    out = Path(args.output) / "ground_truth_50pt_sheets"
    out.mkdir(parents=True, exist_ok=True)
    reps, rep_names = [0, 1, 2], ["network 1", "network 2", "network 3"]
    png = lambda name: (Path(args.png_check) / f"{name}.png") if args.png_check else None
    with PdfPages(out / "synthetic_ground_truth_50pt_all_networks.pdf") as pdf:
        page(pdf, reps, list(SWEEP), lambda r, c: read("six_gene_random_networks", f"{c}_rep{r}"), [v.replace("\n", "\n") for v in SWEEP.values()], rep_names, args, png("six_gene"))
        types = mixed_types(inp / "cycle_chain_autoreg_networks")
        for prefix, block in BLOCKS:
            keys = sorted((k for k in types if types[k].startswith(prefix + "_")), key=lambda k: (k[2], k[3]))
            names = [f"{block}\n{k[2]}-gene cycle\n" + ("Autoregulation" if k[3] else "No autoregulation") for k in keys]
            page(pdf, reps, keys, lambda r, c: read("cycle_chain_autoreg_networks", f"{types[c]}_rep{r}"), names, rep_names, args, png(prefix))
        page(pdf, [0], [3, 4, 5, 6], lambda r, c: read("cycle_networks", f"cycle_g{c}"), [f"{g}-gene cycle" for g in (3, 4, 5, 6)], None, args, png("cycles"))
    print(out / "synthetic_ground_truth_50pt_all_networks.pdf")


# %% Main
if __name__ == "__main__":
    main()
