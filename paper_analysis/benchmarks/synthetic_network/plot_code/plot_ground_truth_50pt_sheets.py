"""All ground-truth networks of the synthetic benchmark in ONE multi-page PDF (one block per portrait page) and on ONE A4 page (rows = network types, columns = replicates 1-3) but every network panel is exactly 50 pt x 50 pt (no gene names).

Pages: six_gene_random_networks, cycle_chain n6_e6, n6_e12, n10_e10, n10_e20, cycle_networks. Same circular gene order, colours and styling as plot_ground_truth_50pt.py (blue arrowhead = activation, red bar = repression, loop = autoregulation).
Illustrator-editable: Arial, fonttype 42, no clips, transparent.

Inputs  : <input_folder>/{six_gene_random_networks, cycle_chain_autoreg_networks, cycle_networks}/<network>.txt
Outputs : <output>/ground_truth_50pt_sheets/synthetic_ground_truth_50pt_all_networks.pdf (one block per page)
          <output>/ground_truth_50pt_sheets/synthetic_ground_truth_50pt_all_networks_A4.pdf (all blocks on one A4 page, as two tables)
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
from matplotlib.lines import Line2D

from twinfer.plotting.network_plots import low_crossing_circle, plot_grn
import plot_ground_truth_50pt as small            # fonts, colours, sign_colours, ROOT / FIGURE
from plot_ground_truth_synthetic import SWEEP, BLOCKS, mixed_types

# %% Settings
FONT = 6


# %% Functions
_LAYOUTS = {}


def draw_into(ax, matrix, args):
    """Draw one network into ``ax`` as an unlabelled small panel with the shared spacing (the circle layout is computed once per network and reused)."""
    n = len(matrix)
    edges = [(i, j) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0]
    key = matrix.tobytes()
    if key not in _LAYOUTS:
        _LAYOUTS[key] = low_crossing_circle(n, edges)
    radius = min(0.045, 0.4 * 2 * np.pi * 0.36 / n)
    spacing = dict(terminal_depth_step=0.35, terminal_spread=0.8, terminal_angle_tolerance=1.8, reciprocal_separation=0.6, reciprocal_curve=0.3)
    plot_grn(matrix, node_labels=[""] * n, ax=ax, show_colorbar=False, fixed_pos=_LAYOUTS[key], node_radius=radius, figsize=(args.head_figsize,) * 2,
             edge_linewidth=args.edge_linewidth, node_edge_width=args.node_edge_width, label_halo=False, edge_halo=False, edge_colors=small.sign_colours(matrix), **spacing)


def block_size(block, args):
    """Width, height, left and top margins (pt) of one block: rows = network types (``block['types']``, labelled on the left), columns = replicates (``block['reps']``, labelled on top)."""
    s, gap = args.size_pt, args.gap_pt
    top, right, bottom = (14 if block["rep_names"] else 4), 4, 4
    left = 6 + 0.55 * FONT * max(len(line) for name in block["type_names"] for line in name.split("\n"))   # room for the longest row-label line
    n_r, n_c = len(block["types"]), len(block["reps"])
    return left + n_c * s + (n_c - 1) * gap + right, top + n_r * s + (n_r - 1) * gap + bottom, left, top


def draw_block(fig, FW, FH, x, y_top, block, args):
    """Draw one block into ``fig`` (FW x FH pt) with its top-left corner at (x, y_top) pt from the bottom-left of the figure."""
    s, gap = args.size_pt, args.gap_pt
    _, _, left, top = block_size(block, args)
    for i, c in enumerate(block["types"]):
        y0 = y_top - top - i * (s + gap) - s
        for j, r in enumerate(block["reps"]):
            x0 = x + left + j * (s + gap)
            ax = fig.add_axes([x0 / FW, y0 / FH, s / FW, s / FH])
            draw_into(ax, block["load"](r, c), args)
            if i == 0 and block["rep_names"]:
                fig.text((x0 + s / 2) / FW, (y_top - top + 3) / FH, block["rep_names"][j], ha="center", va="bottom", fontsize=FONT)
        fig.text((x + left - 4) / FW, (y0 + s / 2) / FH, block["type_names"][i], ha="right", va="center", fontsize=FONT)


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


def save(fig, pdf, png=None, dpi=300):
    """No clipping masks, spines or backgrounds (strip_for_illustrator), transparent; write ``fig`` to ``pdf`` (and a white PNG check if asked) and close it."""
    strip_for_illustrator(fig)
    pdf.savefig(fig, facecolor="none", edgecolor="none", transparent=True)
    if png:
        fig.savefig(png, dpi=dpi, facecolor="white")
    plt.close(fig)


def page(pdf, block, args, png=None):
    """One portrait page holding exactly one block (page size = block size), written to ``pdf``."""
    W, H, _, _ = block_size(block, args)
    fig = plt.figure(figsize=(W / 72, H / 72))
    draw_block(fig, W, H, 0, H, block, args)
    save(fig, pdf, png)


def a4_tables(pdf, blocks, args, png=None):
    """All blocks on ONE A4 portrait page (595 x 842 pt) as two clean tables side by side (``args.a4_columns`` gives the block indices of each table).
    Table = header row (network 1-3), then per block a group heading row and one row per network type (label | panels); book-style rules: black top / header /
    group rules, thin grey rules between rows. Panels stay ``args.size_pt``; ``args.table_gap_pt`` between panels, ``args.row_pad_pt`` above and below them."""
    FW, FH = 595.0, 842.0
    s, cg, rp, hh = args.size_pt, args.table_gap_pt, args.row_pad_pt, 12.0          # panel, column gap, row padding, height of header / group rows
    row_h, n_cols = s + 2 * rp, 3
    label_w = lambda tbl: 8 + 0.5 * FONT * max(len(line) for b in tbl for name in b["table_names"] for line in name.split("\n"))
    tables = [[blocks[k] for k in col] for col in args.a4_columns]
    widths = [label_w(t) + n_cols * s + (n_cols - 1) * cg for t in tables]
    heights = [hh + sum(hh + len(b["types"]) * row_h for b in t) for t in tables]
    total_w = sum(widths) + args.block_gap_pt * (len(tables) - 1)
    if total_w > FW or max(heights) > FH:
        raise ValueError(f"tables do not fit on A4: {total_w:.0f} x {max(heights):.0f} pt")
    fig = plt.figure(figsize=(FW / 72, FH / 72))
    rule = lambda x0, x1, y, lw, colour="#1a1a1a": fig.add_artist(Line2D([x0 / FW, x1 / FW], [y / FH, y / FH], lw=lw, color=colour, solid_capstyle="butt"))
    x = (FW - total_w) / 2
    y_top = FH - (FH - max(heights)) / 2
    for tbl, w in zip(tables, widths):
        lw_ = label_w(tbl)
        col_x = [x + lw_ + j * (s + cg) for j in range(n_cols)]
        y = y_top
        rule(x, x + w, y, 0.6)                                                          # top rule
        for j in range(n_cols):
            fig.text((col_x[j] + s / 2) / FW, (y - hh / 2) / FH, f"network {j + 1}", ha="center", va="center", fontsize=FONT)
        y -= hh
        rule(x, x + w, y, 0.4)                                                          # header rule
        for b in tbl:
            fig.text(x / FW, (y - hh / 2) / FH, b["group"], ha="left", va="center", fontsize=FONT, fontweight="bold")
            y -= hh
            for i, c in enumerate(b["types"]):
                if i:
                    rule(x, x + w, y, 0.25, "#bdbdbd")                                  # thin rule between rows
                fig.text((x + lw_ - 6) / FW, (y - row_h / 2) / FH, b["table_names"][i], ha="right", va="center", fontsize=FONT)
                for j, r in enumerate(b["reps"]):
                    ax = fig.add_axes([col_x[j] / FW, (y - rp - s) / FH, s / FW, s / FH])
                    draw_into(ax, b["load"](r, c), args)
                y -= row_h
            rule(x, x + w, y, 0.4 if b is not tbl[-1] else 0.6)                         # group rule / bottom rule
        x += w + args.block_gap_pt
    save(fig, pdf, png, dpi=200)


def main():
    """Command line entry point of the script: all ground-truth networks of the synthetic benchmark in ONE multi-page PDF (one block per portrait page) and ONE A4 page (all blocks), rows = network types, columns = replicates 1-3, every network panel exactly 50 pt x 50 pt."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_folder", default=str(small.FIGURE / "input_folder"))
    ap.add_argument("--output", default=str(small.ROOT / "final_plots" / "benchmarks" / "synthetic_network"))
    ap.add_argument("--size_pt", type=float, default=50)
    ap.add_argument("--gap_pt", type=float, default=8)
    ap.add_argument("--block_gap_pt", type=float, default=24, help="space between the two tables on the A4 page")
    ap.add_argument("--table_gap_pt", type=float, default=3, help="space between panels of a table row (A4 page)")
    ap.add_argument("--row_pad_pt", type=float, default=2, help="space above and below the panels of a table row (A4 page)")
    ap.add_argument("--edge_linewidth", type=float, default=0.25)
    ap.add_argument("--node_edge_width", type=float, default=0.3)
    # ap.add_argument("--head_figsize", type=float, default=11.0)  # 2026-12-15: arrowheads too small
    ap.add_argument("--head_figsize", type=float, default=15.5, help="sets arrowhead / repression-bar size of plot_grn (head = node radius x figsize / 8); 15.5 = 1.4x the old 11")
    ap.add_argument("--png_check", default=None)
    args = ap.parse_args()
    # A4 tables: left = six-gene random networks, 6 genes 6 edges, 6 genes 12 edges; right = 10 genes 10 edges, 10 genes 20 edges, single cycles
    args.a4_columns = [[0, 1, 2], [3, 4, 5]]
    inp = Path(args.input_folder)
    read = lambda sub, stem: pd.read_csv(inp / sub / f"{stem}.txt", header=None).to_numpy()
    out = Path(args.output) / "ground_truth_50pt_sheets"
    out.mkdir(parents=True, exist_ok=True)
    reps, rep_names = [0, 1, 2], ["network 1", "network 2", "network 3"]
    png = lambda name: (Path(args.png_check) / f"{name}.png") if args.png_check else None
    # blocks in page order: (name, block)
    blocks = [("six_gene", dict(group="Random networks, 6 genes", reps=reps, rep_names=rep_names, types=list(SWEEP), type_names=list(SWEEP.values()),
                                table_names=[v.replace("6 genes, ", "") for v in SWEEP.values()],
                                load=lambda r, c: read("six_gene_random_networks", f"{c}_rep{r}")))]
    types = mixed_types(inp / "cycle_chain_autoreg_networks")
    for prefix, label in BLOCKS:
        keys = sorted((k for k in types if types[k].startswith(prefix + "_")), key=lambda k: (k[2], k[3]))
        names = [f"{label}\n{k[2]}-gene cycle\n" + ("Autoregulation" if k[3] else "No autoregulation") for k in keys]
        blocks.append((prefix, dict(group=label, reps=reps, rep_names=rep_names, types=keys, type_names=names, table_names=[n.split("\n", 1)[1] for n in names],
                                    load=lambda r, c: read("cycle_chain_autoreg_networks", f"{types[c]}_rep{r}"))))
    blocks.append(("cycles", dict(group="Single cycles", reps=[0], rep_names=None, types=[3, 4, 5, 6], type_names=[f"{g}-gene cycle" for g in (3, 4, 5, 6)],
                                  table_names=[f"{g}-gene cycle" for g in (3, 4, 5, 6)],
                                  load=lambda r, c: read("cycle_networks", f"cycle_g{c}"))))
    with PdfPages(out / "synthetic_ground_truth_50pt_all_networks.pdf") as pdf:
        for name, block in blocks:
            page(pdf, block, args, png(name))
    with PdfPages(out / "synthetic_ground_truth_50pt_all_networks_A4.pdf") as pdf:
        a4_tables(pdf, [b for _, b in blocks], args, png("A4"))
    print(out / "synthetic_ground_truth_50pt_all_networks.pdf")
    print(out / "synthetic_ground_truth_50pt_all_networks_A4.pdf")


# %% Main
if __name__ == "__main__":
    main()
