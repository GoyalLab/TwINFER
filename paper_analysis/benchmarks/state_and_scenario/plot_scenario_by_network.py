"""Per network (real) or per set (synthetic): the TwINFER scenario of the gene pairs and the distribution-based multi-state calls, as bar plots.

Top panel     stacked bars, percent of the gene pairs (all replicates pooled) assigned to inferred scenario 1 nothing / 2 regulation / 3 regulation + heterogeneity / 4 heterogeneity
              (twinfer classify_inference_scenario of z_rho, z_rho_s, z_rho_Delta at 20 h, 6,000 clones)
Bottom panel  percent of the gene pairs called multi-state: dark = both genes bimodal (gene level), light = pair-level 2-component mixture (D_pair >= 2.4)
              (states_common.py, classify_pair_states.py)
PDF: <output>/state_scenario/<kind>_scenario_by_network.pdf (230 pt wide, Arial, fonttype 42, no clips, transparent); plot data: <plot_data>/<kind>_scenario_by_network.csv
Inputs  : <plot_data>/<kind>_pair_states.csv, <kind>_pair_multistate.csv
Usage   : source env.sh; python plot_scenario_by_network.py --kind synthetic|real [--preview PNG]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

import twinfer
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
BENCH = ROOT / "final_figure_data" / "benchmarks"
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"]})
# [2026-11-10 replaced: grey / blue / green / red; four distinct colours requested]
# COLOUR = {1: "#bdbdbd", 2: "#1f77b4", 3: "#2ca02c", 4: "#d62728"}
COLOUR = {1: "#E5B93C", 2: "#7B4EA3", 3: "#1AA5A0", 4: "#D6457E"}       # gold, purple, teal, pink
INFERRED = {1: "1 nothing", 2: "2 regulation", 3: "3 regulation + heterogeneity", 4: "4 heterogeneity"}
ORDER_REAL = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
LABEL = {"B_cell_activation": "B cell", "cycle_chain_autoreg_networks": "cycle + chain", "cycle_networks": "pure cycles", "six_gene_random_networks": "six-gene random"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["synthetic", "real"], required=True)
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks"))
    parser.add_argument("--preview", default=None)
    args = parser.parse_args()
    base = BENCH / f"{args.kind}_network"
    g = pd.read_csv(base / "plot_data" / f"{args.kind}_pair_states.csv")
    m = pd.read_csv(base / "plot_data" / f"{args.kind}_pair_multistate.csv")[["network", "rep", "gene_1", "gene_2", "multi_state_pair"]]
    x = g.merge(m, on=["network", "rep", "gene_1", "gene_2"]).dropna(subset=["scenario"])
    key = "network" if args.kind == "real" else "set"
    order = ORDER_REAL if args.kind == "real" else ["six_gene_random_networks", "cycle_networks", "cycle_chain_autoreg_networks"]
    rows = []
    for grp in order:
        d = x[x[key] == grp]
        rows.append(dict(group=grp, pairs=len(d), **{f"scenario_{i}_pct": (d.scenario == i).mean() * 100 for i in (1, 2, 3, 4)}, multi_gene_level_pct=d.multi_state.mean() * 100, multi_pair_level_pct=d.multi_state_pair.mean() * 100))
    table = pd.DataFrame(rows)
    table.to_csv(base / "plot_data" / f"{args.kind}_scenario_by_network.csv", index=False)
    n = len(table)
    fig, (a, b) = plt.subplots(2, 1, figsize=(230 / 72, 215 / 72), gridspec_kw=dict(height_ratios=[1.5, 1]), sharex=True)
    pos = np.arange(n)
    bottom = np.zeros(n)
    for i in (1, 2, 3, 4):
        v = table[f"scenario_{i}_pct"].to_numpy()
        a.bar(pos, v, 0.7, bottom=bottom, color=COLOUR[i], label=INFERRED[i], linewidth=0)
        bottom += v
    a.set_ylim(0, 100); a.set_ylabel("pairs, % per scenario", fontsize=6.5)
    a.legend(fontsize=5.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=1, columnspacing=0.8, title="inferred by TwINFER", title_fontsize=6, alignment="left")
    w = 0.35
    b.bar(pos - w / 2, table.multi_gene_level_pct, w, color="#333333", label="both genes bimodal", linewidth=0)
    b.bar(pos + w / 2, table.multi_pair_level_pct, w, color="#aaaaaa", label="pair-level mixture", linewidth=0)
    b.set_ylim(0, 100); b.set_ylabel("pairs called\nmulti-state, %", fontsize=6.5)
    b.legend(fontsize=5.5, frameon=False, loc="upper left", handlelength=1)
    b.set_xticks(pos)
    b.set_xticklabels([LABEL.get(t, t) + f"\nn = {p:,}" for t, p in zip(table.group, table.pairs)], fontsize=5.2, rotation=0 if args.kind == "synthetic" else 60, ha="center" if args.kind == "synthetic" else "right", rotation_mode="anchor")
    for ax in (a, b):
        ax.tick_params(axis="y", labelsize=6, length=2); ax.tick_params(axis="x", length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.84, bottom=0.2 if args.kind == "synthetic" else 0.24, hspace=0.12)
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    folder = Path(args.output) / f"{args.kind}_network" / "state_scenario"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{args.kind}_scenario_by_network.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    if args.preview:
        fig.savefig(args.preview, dpi=300, facecolor="white")
    plt.close(fig)
    print(table.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
