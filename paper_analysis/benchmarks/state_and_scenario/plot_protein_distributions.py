"""Protein distribution of every gene of a network, with the class used for the multi-state call (bimodal / shoulder / unimodal).

One PDF per network (replicate 0): a histogram of the raw protein of every gene at 20 h in the 12,000 cells of the 6,000-clone design (the cells of classify_states_and_scenarios.py).
Colour = class of the gene in that replicate (red bimodal, orange shoulder, grey unimodal); the panel title is the gene name and, for bimodal genes, the dip statistic, for the others D (2-component separation).
Illustrator-editable: Arial, fonttype 42, no clips, transparent, 6 panels per row, each panel 90 pt wide.

PDF: <output>/<kind>_network/protein_distributions/<kind>_protein_distribution_<network>.pdf
Inputs  : simulation data of the network (as classify_states_and_scenarios.py), <plot_data>/<kind>_gene_states.csv (the calls)
Usage   : source env.sh; python plot_protein_distributions.py --kind real [--networks EMT mCAD ...] | --kind synthetic --networks grn_n6_e12_c3_a0_pos50_rep1 ... [--rep 0]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

sys.path.insert(0, str(Path(__file__).parent))
import twinfer
from classify_states_and_scenarios import BENCH, CODE, jobs_real, jobs_synthetic
from states_common import read_protein
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"]})
COLOUR = {"bimodal": "#d62728", "shoulder": "#ff7f0e", "unimodal": "#8c8c8c"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["synthetic", "real"], required=True)
    parser.add_argument("--networks", nargs="+", default=None)
    parser.add_argument("--rep", type=int, default=0)
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks"))
    parser.add_argument("--preview_folder", default=None)
    args = parser.parse_args()
    states = pd.read_csv(BENCH / f"{args.kind}_network" / "plot_data" / f"{args.kind}_gene_states.csv")
    runs = (jobs_synthetic if args.kind == "synthetic" else jobs_real)(args)
    folder = Path(args.output) / f"{args.kind}_network" / "protein_distributions"
    folder.mkdir(parents=True, exist_ok=True)
    for s, net, rep, path, n, _ in runs:
        if rep != args.rep or (args.networks and net not in args.networks):
            continue
        d = read_protein(path, n)
        if args.kind == "real":
            names = pd.read_csv(Path(path).parent / "gene_order.txt", sep="\t").name.tolist()
        else:
            names = [f"g{i + 1}" for i in range(n)]
        st = states[(states.network == net) & (states.rep == rep)].set_index("gene")
        ncol = 6
        nrow = int(np.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 90 / 72, nrow * 80 / 72), squeeze=False)
        for a in axes.ravel():
            a.axis("off")
        for i in range(n):
            g = f"gene_{i + 1}"
            a = axes[i // ncol, i % ncol]
            a.axis("on")
            x = d[f"{g}_protein"].to_numpy(float)
            row = st.loc[g]
            a.hist(x, 40, color=COLOUR[row.state], linewidth=0)
            stat = f"dip {row.dip_raw:.3f}" if row.state == "bimodal" and np.isfinite(row.dip_raw) else (f"D {row.D_raw:.1f}" if np.isfinite(row.D_raw) else "")
            a.set_title(f"{names[i]}  {row.state}\n{stat}", fontsize=5.5, linespacing=1.0, pad=2)
            a.tick_params(labelsize=4.5, length=1.5, pad=1)
            a.set_yticks([])
            a.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
            a.xaxis.get_offset_text().set_fontsize(4.5)
            for sp in ("top", "right", "left"):
                a.spines[sp].set_visible(False)
        fig.subplots_adjust(left=0.02, right=0.99, top=0.9, bottom=0.08, hspace=0.9, wspace=0.12)
        for artist in fig.findobj():
            if hasattr(artist, "set_clip_on"):
                artist.set_clip_on(False)
        fig.savefig(folder / f"{args.kind}_protein_distribution_{net}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
        if args.preview_folder:
            fig.savefig(Path(args.preview_folder) / f"{net}.png", dpi=110, facecolor="white")
        plt.close(fig)
        print("done", net, n, "genes", flush=True)


if __name__ == "__main__":
    main()
