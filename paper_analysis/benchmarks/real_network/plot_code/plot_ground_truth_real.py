"""All ground-truth networks of the real-network benchmark as one single-page PDF per network, drawn with the package's plot_grn (twinfer.plotting.network_plots).

TEMPORARY: the rule-model simulations may still change; the networks themselves come from <simulation_folder>/<network>/GroundTruthNetwork.csv and are remade from it.

Pages: mCAD, VSC, HSC, GSD, B cell activation, EMT, Pluripotent. Blue arrowhead = activation (#2c52a0), red bar = repression (#d03031), a loop on a gene = autoregulation. Genes are labelled with their names; the circular
order of the genes is chosen to give few crossing edges (twinfer.plotting.network_plots.low_crossing_circle, fixed seed). The name of the network is written above the network (no title).

Inputs  : <simulation_folder>/<network>/{GroundTruthNetwork.csv (Gene1, Gene2, Type +/-), gene_order.txt (gene_<i> and its name)}
Outputs : <plot_data>/ground_truth_real_networks.csv (every edge: network, source, target, sign), <output>/ground_truth/real_ground_truth_<network>.pdf (one file per network, plus EMT_with_miRNA)
Usage   : source env.sh; python plot_ground_truth_real.py [--simulation_folder DIR] [--plot_data DIR] [--output DIR]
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
from matplotlib.backends.backend_pdf import PdfPages

import twinfer
from twinfer.plotting.network_plots import low_crossing_circle, plot_grn

# %% Settings
ACTIVATION_COLOUR, REPRESSION_COLOUR = "#2c52a0", "#d03031"


# %% Functions
def sign_colours(matrix):
    """Colour of every edge of a signed matrix (self-loops included): ACTIVATION_COLOUR for a positive entry, REPRESSION_COLOUR for a negative one."""
    return {(i, j): ACTIVATION_COLOUR if matrix[i, j] > 0 else REPRESSION_COLOUR for i in range(len(matrix)) for j in range(len(matrix)) if matrix[i, j] != 0}


# %% Run
SPACING = dict(terminal_depth_step=0.35, terminal_spread=0.8, terminal_angle_tolerance=1.8, reciprocal_separation=0.6, reciprocal_curve=0.3)

from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "real_network"
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "cm"})

NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
NAME = {"B_cell_activation": "B cell activation", "EMT_with_miRNA": "EMT with miRNAs (open nodes = miRNAs: simulated, not in the scores or the ground truth)"}


class OnePagePerFile:
    """Stands in for PdfPages: every savefig writes its own single-page PDF <folder>/<prefix>_ground_truth_<name>.pdf (one sheet per file, to place in Illustrator); name = the next of `names`, or .name if set."""
    def __init__(self, folder, prefix, names=None):
        """Collect the output folder, file prefix and the panel names."""
        self.folder, self.prefix, self.names, self.name = Path(folder), prefix, iter(names or []), None

    def __enter__(self):
        """Return the object itself (context manager)."""
        return self

    def __exit__(self, *exc):
        """Do nothing on exit; exceptions are not suppressed."""
        return False

    def savefig(self, fig, **kwargs):
        """Save ``fig`` as ``<prefix>_ground_truth_<name>.pdf`` with the current or the next panel name."""
        name = self.name or next(self.names)
        fig.savefig(self.folder / f"{self.prefix}_ground_truth_{name}.pdf", format="pdf", **kwargs)


def grouped_circle(n, edges, first_group, radius=0.36, n_restarts=8, n_steps=3000, seed=0):
    """Circle layout with the nodes of first_group (the miRNAs) in one block and all the others in the other block; the order inside each block is chosen to give few crossing edges (random swaps, fixed seed)."""
    rng = np.random.default_rng(seed)
    others = [k for k in range(n) if k not in set(first_group)]

    def cost(order):
        """Layout cost of a node order on the circle: crossing chords plus 0.02 x total chord length."""
        pos = {k: p for p, k in enumerate(order)}
        chords = [(min(pos[a], pos[b]), max(pos[a], pos[b])) for a, b in edges]
        crossings = sum(1 for x in range(len(chords)) for y in range(x + 1, len(chords)) if chords[x][0] < chords[y][0] < chords[x][1] < chords[y][1] or chords[y][0] < chords[x][0] < chords[y][1] < chords[x][1])
        return crossings + 0.02 * sum(min(abs(pos[a] - pos[b]), n - abs(pos[a] - pos[b])) for a, b in edges)
    best = None
    for _ in range(n_restarts):
        first, rest = list(rng.permutation(first_group)), list(rng.permutation(others))
        current = cost(first + rest)
        for _ in range(n_steps):
            first2, rest2 = first[:], rest[:]
            block = rest2 if rng.random() < 0.65 else first2
            i, j = rng.choice(len(block), 2, replace=False)
            block[i], block[j] = block[j], block[i]
            new = cost(first2 + rest2)
            if new <= current:
                first, rest, current = first2, rest2, new
        if best is None or current < best[0]:
            best = (current, first + rest)
    angles = np.linspace(np.pi / 2 + 0.35, np.pi / 2 + 0.35 - 2.0 * np.pi, n, endpoint=False)
    return {int(k): np.array([0.5 + radius * np.cos(a), 0.5 + radius * np.sin(a)]) for k, a in zip(best[1], angles)}


def main():
    """Command line entry point of the script: all ground-truth networks of the real-network benchmark as one single-page PDF per network, drawn with the package's plot_grn (twinfer.plotting.network_plots)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--edge_sources", default=str(FIGURE / "input_folder" / "edge_sources"))
    parser.add_argument("--png_check", default=None, help="optional folder: also save one low-resolution png per network (for looking only)")
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "real_network"))
    args = parser.parse_args()
    out_dir = Path(args.output) / "ground_truth"
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.plot_data).mkdir(parents=True, exist_ok=True)
    edge_rows = []
    with OnePagePerFile(out_dir, "real") as pdf:
        pages = []
        for net in NETWORKS:
            names = pd.read_csv(Path(args.simulation_folder) / net / "gene_order.txt", sep="\t").name.tolist()
            gt = pd.read_csv(Path(args.simulation_folder) / net / "GroundTruthNetwork.csv")
            n = len(names)
            matrix = np.zeros((n, n))
            for a, b, t in zip(gt.Gene1, gt.Gene2, gt.Type):
                matrix[int(a[5:]) - 1, int(b[5:]) - 1] = 1.0 if t == "+" else -1.0
                edge_rows.append(dict(network=net, source=names[int(a[5:]) - 1], target=names[int(b[5:]) - 1], sign=1 if t == "+" else -1))
            pages.append((net, names, matrix, None))
            if net == "EMT":                                          # the full EMT model with its miRNAs (the miRNAs are simulated but are not in the scores or the ground truth), right after the simulated EMT page
                table = pd.read_csv(Path(args.edge_sources) / "EMT_with_miRNA_edges.tsv", sep="\t")
                all_names = sorted(set(table.Source) | set(table.Target), key=lambda g: (g.startswith("miR"), g))
                index = {g: k for k, g in enumerate(all_names)}
                full = np.zeros((len(all_names), len(all_names)))
                for a, b, t in zip(table.Source, table.Target, table.Type):
                    full[index[a], index[b]] = 1.0 if t == 1 else -1.0
                    edge_rows.append(dict(network="EMT_with_miRNA", source=a, target=b, sign=1 if t == 1 else -1))
                mirna = {index[g]: dict(facecolor="white", edgecolor="#1a1a1a", linewidth=2.2) for g in all_names if g.startswith("miR")}
                pages.append(("EMT_with_miRNA", all_names, full, mirna))
        for net, names, matrix, node_styles in pages:
            n = len(names)
            edges = [(i, j) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0]
            if node_styles:                                           # EMT with miRNAs: miRNAs in one block, genes in the other, on a larger page
                layout = grouped_circle(n, edges, list(node_styles))
                size = 26
            else:
                layout = low_crossing_circle(n, edges, n_restarts=6 if n > 20 else 12, n_steps=2000 if n > 20 else 2500)
                size = 9 + 0.35 * n
            fig, ax = plt.subplots(figsize=(size, size))
            # every network: same node size on the page (radius 0.012 at the 21.6 in page of the 36-gene network), staggered heads, loops straight outward with the label beside them
            extra = dict(SPACING, node_radius=0.012 * 21.6 / size, loop_outward=True)
            plot_grn(matrix, node_labels=names, ax=ax, show_colorbar=False, fixed_pos=layout, font_size=11, label_font_size=13 if n < 20 else 11, label_distance=1.25, label_anchored=True,
                     label_fontweight="normal", label_halo=False, edge_halo=False, node_styles=node_styles, edge_colors=sign_colours(matrix), **extra)
            ax.text(0.5, 1.02, NAME.get(net, net), transform=ax.transAxes, ha="center", va="bottom", fontsize=18)
            for artist in fig.findobj():                               # no clips / masks (Illustrator-editable PDF)
                if hasattr(artist, "set_clip_on"):
                    artist.set_clip_on(False)
            if args.png_check:
                fig.savefig(Path(args.png_check) / f"{net}.png", dpi=60, bbox_inches="tight")
            pdf.name = net
            pdf.savefig(fig, bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
            plt.close(fig)
            print(net, n, "genes", int((matrix != 0).sum()), "edges incl. self-loops", flush=True)
    pd.DataFrame(edge_rows).to_csv(Path(args.plot_data) / "ground_truth_real_networks.csv", index=False)


# %% Main
if __name__ == "__main__":
    main()
