"""All ground-truth networks of the synthetic benchmark as one single-page PDF per sheet, drawn with the package's plot_grn (twinfer.plotting.network_plots).

Sheets, one PDF each (columns = network types, rows = the three random networks of a type, network 1-3 = replicate 0-2 of the topology):
  1      six_gene_random_networks: 5 types (5, 9 and 13 edges all positive; 9 edges all negative; 9 edges balanced)
  2-5    cycle_chain_autoreg_networks: one page per size group (6 genes 6 edges, 6 genes 12 edges, 10 genes 10 edges, 10 genes 20 edges), 4 types each: cycle length x no autoregulation / autoregulation
  6      cycle_networks: the pure cycles of 3, 4, 5 and 6 genes
Blue arrowhead = activation, dark-red bar = repression, a loop on a gene = autoregulation. Genes are labelled g1, g2, ...; the circular order of the genes of each network is chosen to give few crossing edges
(twinfer.plotting.network_plots.low_crossing_circle, fixed seed). No title.

Inputs  : <input_folder>/{six_gene_random_networks, cycle_chain_autoreg_networks, cycle_networks}/<network>.txt   (signed connectivity matrices, rows = regulators, columns = targets)
Outputs : <plot_data>/ground_truth_synthetic_networks.csv (every edge: set, network, source, target, sign), <output>/ground_truth/synthetic_ground_truth_<sheet>.pdf (6 files: six_gene_random_networks, cycle_chain_n6_e6 ... n10_e20, cycle_networks)
Usage   : source env.sh; python plot_ground_truth_synthetic.py [--input_folder DIR] [--plot_data DIR] [--output DIR]
Requires: numpy, pandas, matplotlib
"""
# %% Imports
import argparse
import re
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
SPACING = dict(terminal_depth_step=0.35, terminal_spread=0.8, terminal_angle_tolerance=1.8, reciprocal_separation=0.6, reciprocal_curve=0.3)

from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "cm"})

SWEEP = {"grn_n6_e5_pos100_density": "6 genes, 5 edges\nAll positive", "grn_n6_e9_pos100_center": "6 genes, 9 edges\nAll positive",
         "grn_n6_e13_pos100_density": "6 genes, 13 edges\nAll positive", "grn_n6_e9_pos0_sign_ratio": "6 genes, 9 edges\nAll negative",
         "grn_n6_e9_pos50_sign_ratio": "6 genes, 9 edges\n50% positive"}
BLOCKS = [("grn_n6_e6", "6 genes, 6 edges"), ("grn_n6_e12", "6 genes, 12 edges"), ("grn_n10_e10", "10 genes, 10 edges"), ("grn_n10_e20", "10 genes, 20 edges")]


# %% Functions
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


def mixed_types(folder):
    """{(n, e, c, a): type stem} of the cycle-chain networks in a folder."""
    out = {}
    for f in folder.glob("grn_n*_rep0.txt"):
        m = re.match(r"grn_n(\d+)_e(\d+)_c(\d+)_a(\d+)_pos50_rep0", f.stem)
        out[tuple(map(int, m.groups()))] = re.sub(r"_rep0$", "", f.stem)
    return out


# %% Run
ACTIVATION_COLOUR, REPRESSION_COLOUR = "#2c52a0", "#d03031"


def sign_colours(matrix):
    """Colour of every edge of a signed matrix (self-loops included): ACTIVATION_COLOUR for a positive entry, REPRESSION_COLOUR for a negative one."""
    return {(i, j): ACTIVATION_COLOUR if matrix[i, j] > 0 else REPRESSION_COLOUR for i in range(len(matrix)) for j in range(len(matrix)) if matrix[i, j] != 0}



def draw(ax, matrix, names):
    """Draw one network into ``ax`` in the low-crossing circle layout with its node names."""
    n = len(matrix)
    edges = [(i, j) for i in range(n) for j in range(n) if i != j and matrix[i, j] != 0]
    layout = low_crossing_circle(n, edges)
    plot_grn(matrix, node_labels=names, ax=ax, show_colorbar=False, fixed_pos=layout, font_size=10, label_font_size=12, label_distance=1.25, label_anchored=True,
             label_fontweight="normal", label_halo=False, edge_halo=False, edge_colors=sign_colours(matrix), **SPACING)


def page(pdf, rows, columns, load, col_names, row_names, panel=3.6):
    """rows x columns grid of networks; load(row, column) -> matrix or None."""
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(panel * len(columns), panel * len(rows) + 0.6), squeeze=False)
    for i, r in enumerate(rows):
        for j, c in enumerate(columns):
            ax = axes[i, j]
            matrix = load(r, c)
            if matrix is None:
                ax.axis("off")
                continue
            draw(ax, matrix, [f"$g_{{{k + 1}}}$" for k in range(len(matrix))])
            if i == 0:
                ax.text(0.5, 1.03, col_names[j], transform=ax.transAxes, ha="center", va="bottom", fontsize=14)
        if row_names:
            axes[i, 0].text(-0.04, 0.5, row_names[i], transform=axes[i, 0].transAxes, ha="right", va="center", rotation=90, fontsize=14)
    fig.tight_layout()
    for artist in fig.findobj():                                       # no clips / masks (Illustrator-editable PDF)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    pdf.savefig(fig, bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


def main():
    """Command line entry point of the script: all ground-truth networks of the synthetic benchmark as one single-page PDF per sheet, drawn with the package's plot_grn (twinfer.plotting.network_plots)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_folder", default=str(FIGURE / "input_folder"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "synthetic_network"))
    args = parser.parse_args()
    inp = Path(args.input_folder)
    read = lambda name, stem: pd.read_csv(inp / name / f"{stem}.txt", header=None).to_numpy()
    out_dir = Path(args.output) / "ground_truth"
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.plot_data).mkdir(parents=True, exist_ok=True)
    edge_rows = []
    def record(name, stem, matrix):
        """Record every edge (set, network, source, target, sign) of a matrix for the plot data."""
        edge_rows.extend(dict(set=name, network=stem, source=f"g{i + 1}", target=f"g{j + 1}", sign=int(np.sign(matrix[i, j]))) for i in range(len(matrix)) for j in range(len(matrix)) if matrix[i, j] != 0)
    networks = ["network 1", "network 2", "network 3"]
    sheet_names = ["six_gene_random_networks"] + [f"cycle_chain_{prefix[4:]}" for prefix, _ in BLOCKS] + ["cycle_networks"]
    with OnePagePerFile(out_dir, "synthetic", sheet_names) as pdf:
        # page 1: six_gene_random_networks
        def load_sweep(r, c):
            """Matrix of the six-gene random network of replicate ``r`` and column ``c`` (also recorded for the plot data)."""
            stem = f"{c}_rep{r}"
            m = read("six_gene_random_networks", stem); record("six_gene_random_networks", stem, m); return m
        page(pdf, [0, 1, 2], list(SWEEP), load_sweep, list(SWEEP.values()), networks)
        # pages 2-5: cycle_chain_autoreg_networks
        types = mixed_types(inp / "cycle_chain_autoreg_networks")
        for prefix, block in BLOCKS:
            keys = sorted((k for k in types if types[k].startswith(prefix + "_")), key=lambda k: (k[2], k[3]))
            def load_mixed(r, c, types=types):
                """Matrix of the mixed network of column ``c`` and replicate ``r`` (also recorded for the plot data)."""
                stem = f"{types[c]}_rep{r}"
                m = read("cycle_chain_autoreg_networks", stem); record("cycle_chain_autoreg_networks", stem, m); return m
            names = [f"{block}\nCycle {k[2]}\n" + ("Autoregulation" if k[3] else "No autoregulation") for k in keys]
            page(pdf, [0, 1, 2], keys, load_mixed, names, networks)
        # page 6: pure cycles
        def load_cycle(r, c):
            """Matrix of the cycle network with ``c`` genes (also recorded for the plot data)."""
            m = read("cycle_networks", f"cycle_g{c}"); record("cycle_networks", f"cycle_g{c}", m); return m
        page(pdf, [0], [3, 4, 5, 6], load_cycle, [f"{g}-gene cycle" for g in (3, 4, 5, 6)], None)
    pd.DataFrame(edge_rows).to_csv(Path(args.plot_data) / "ground_truth_synthetic_networks.csv", index=False)
    print("files: 6;", len({(r['set'], r['network']) for r in edge_rows}), "networks drawn")


# %% Main
if __name__ == "__main__":
    main()
