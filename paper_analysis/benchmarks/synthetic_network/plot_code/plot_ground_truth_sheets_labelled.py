"""All ground-truth networks of the synthetic benchmark in ONE multi-page PDF with large, clearly readable gene names (g1, g2, ...): one page per sheet, 12-15 networks per page
(columns = network types, rows = replicates 1-3; the pure cycles on one row). Same circular gene order, colours and layout as plot_ground_truth_synthetic.py, but compact panels (default 130 pt) and 9 pt gene labels.

Inputs  : <input_folder>/{six_gene_random_networks, cycle_chain_autoreg_networks, cycle_networks}/<network>.txt
Outputs : <output>/ground_truth_sheets_labelled/synthetic_ground_truth_labelled_all_networks.pdf
Usage   : source env.sh; python plot_ground_truth_sheets_labelled.py [--size_pt 130] [--label_pt 9] [--png_check DIR]
"""
# %% Imports
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from twinfer.plotting.network_plots import low_crossing_circle, plot_grn
import plot_ground_truth_synthetic as big           # fonts, SPACING, SWEEP, BLOCKS, mixed_types, sign_colours, ROOT, FIGURE


# %% Functions
def draw_into(ax, matrix, args):
    """Draw one network into ``ax`` with node labels g1, g2, ... and the shared spacing."""
    n = len(matrix)
    edges = [(i, j) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0]
    plot_grn(matrix, node_labels=[f"$g_{{{k + 1}}}$" for k in range(n)], ax=ax, show_colorbar=False, fixed_pos=low_crossing_circle(n, edges), font_size=args.label_pt, label_font_size=args.label_pt,
             label_distance=1.3, label_anchored=True, label_fontweight="normal", label_halo=False, edge_halo=False, edge_colors=big.sign_colours(matrix),
             figsize=(args.head_figsize,) * 2, **big.SPACING)


def page(pdf, rows, cols, load, col_names, row_names, args, png=None):
    """One page of small ground-truth panels: rows x columns of networks (``load`` gives the matrix of a cell, ``col_names`` and ``row_names`` label them), written to ``pdf``."""
    s, gap, left, top, right, bottom = args.size_pt, args.gap_pt, 50, 52, 16, 6
    W, H = left + len(cols) * s + (len(cols) - 1) * gap + right, top + len(rows) * s + (len(rows) - 1) * gap + bottom
    fig = plt.figure(figsize=(W / 72, H / 72))
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            x0, y0 = left + j * (s + gap), H - top - i * (s + gap) - s
            ax = fig.add_axes([x0 / W, y0 / H, s / W, s / H])
            draw_into(ax, load(r, c), args)
            if i == 0:
                fig.text((x0 + s / 2) / W, (H - top + 4) / H, col_names[j], ha="center", va="bottom", fontsize=9)
        if row_names:
            fig.text((left - 6) / W, (H - top - i * (s + gap) - s / 2) / H, row_names[i], ha="right", va="center", fontsize=9)
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    pdf.savefig(fig, facecolor="none", edgecolor="none", transparent=True)
    if png:
        fig.savefig(png, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    """Command line entry point of the script: all ground-truth networks of the synthetic benchmark in ONE multi-page PDF with large, clearly readable gene names (g1, g2, ...): one page per sheet, 12-15 networks per page (columns = network types, rows = replicates 1-3; the pur"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_folder", default=str(big.FIGURE / "input_folder"))
    ap.add_argument("--output", default=str(big.ROOT / "final_plots" / "benchmarks" / "synthetic_network"))
    ap.add_argument("--size_pt", type=float, default=130)
    ap.add_argument("--gap_pt", type=float, default=10)
    ap.add_argument("--label_pt", type=float, default=9)
    ap.add_argument("--head_figsize", type=float, default=6.0, help="figure size (in) that sets arrowhead / node size of plot_grn; smaller = bigger heads and nodes")
    ap.add_argument("--png_check", default=None)
    args = ap.parse_args()
    inp = Path(args.input_folder)
    read = lambda sub, stem: pd.read_csv(inp / sub / f"{stem}.txt", header=None).to_numpy()
    out = Path(args.output) / "ground_truth_sheets_labelled"
    out.mkdir(parents=True, exist_ok=True)
    reps, rep_names = [0, 1, 2], ["network 1", "network 2", "network 3"]
    png = lambda name: (Path(args.png_check) / f"lab_{name}.png") if args.png_check else None
    with PdfPages(out / "synthetic_ground_truth_labelled_all_networks.pdf") as pdf:
        page(pdf, reps, list(big.SWEEP), lambda r, c: read("six_gene_random_networks", f"{c}_rep{r}"), list(big.SWEEP.values()), rep_names, args, png("six_gene"))
        types = big.mixed_types(inp / "cycle_chain_autoreg_networks")
        for prefix, block in big.BLOCKS:
            keys = sorted((k for k in types if types[k].startswith(prefix + "_")), key=lambda k: (k[2], k[3]))
            names = [f"{block}\n{k[2]}-gene cycle\n" + ("Autoregulation" if k[3] else "No autoregulation") for k in keys]
            page(pdf, reps, keys, lambda r, c: read("cycle_chain_autoreg_networks", f"{types[c]}_rep{r}"), names, rep_names, args, png(prefix))
        page(pdf, [0], [3, 4, 5, 6], lambda r, c: read("cycle_networks", f"cycle_g{c}"), [f"{g}-gene cycle" for g in (3, 4, 5, 6)], None, args, png("cycles"))
    print(out / "synthetic_ground_truth_labelled_all_networks.pdf")


# %% Main
if __name__ == "__main__":
    main()
