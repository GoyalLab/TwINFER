"""Inferred TwINFER scenario of every gene pair, grouped by the true scenario of the pair (4-way bar plot), for the synthetic or the real networks.

True scenario of a pair (an edge = the pair is connected in the ground truth in either direction, self-loops ignored; multi-state = both genes bimodal, states_common.py):
  1  no edge, not multi-state       2  edge, not multi-state
  3  edge, multi-state              4  no edge, multi-state   (state structure only, no regulation)
Inferred scenario: twinfer classify_inference_scenario of z_rho, z_rho_s, z_rho_Delta at 20 h (1 nothing, 2 regulation, 3 regulation + heterogeneity, 4 heterogeneity).
Pairs of all networks and replicates are pooled (one pair in one replicate = one count). Bars = percent of the pairs of that true scenario; n above each group.

PDF: <output>/state_scenario/<kind>_scenario_by_truth.pdf (230 pt x 150 pt, Arial, fonttype 42, no clips, transparent)
Inputs  : <plot_data>/<kind>_pair_states.csv (classify_states_and_scenarios.py --combine); ground truth: synthetic input_folder/<set>/<network>.txt (rows = regulators),
          real final_figure_data/benchmarks/real_network/simulation_data/real_networks_rule_model_ssa_or_12k/<network>/GroundTruthNetwork.csv
Outputs : <plot_data>/<kind>_scenario_by_truth.csv (counts), the PDF
Usage   : source env.sh; python plot_scenario_by_truth.py --kind synthetic|real [--preview PNG]
Requires: numpy, pandas, matplotlib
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
TRUE_LABEL = {1: "1\nno edge\nsingle state", 2: "2\nedge\nsingle state", 3: "3\nedge\nmulti-state", 4: "4\nno edge\nmulti-state"}
INFERRED = {1: "nothing", 2: "regulation", 3: "regulation + heterogeneity", 4: "heterogeneity"}
# [2026-11-10 replaced: grey / blue / green / red; four distinct colours requested]
# COLOUR = {1: "#bdbdbd", 2: "#1f77b4", 3: "#2ca02c", 4: "#d62728"}
COLOUR = {1: "#E5B93C", 2: "#7B4EA3", 3: "#1AA5A0", 4: "#D6457E"}       # gold, purple, teal, pink


def true_edges(kind, p):
    """set of (set, network, frozenset({gene_1, gene_2})) of the connected pairs."""
    edges = set()
    if kind == "synthetic":
        for (s, net), _ in p.groupby(["set", "network"]):
            m = pd.read_csv(BENCH / "synthetic_network" / "input_folder" / s / f"{net}.txt", header=None).to_numpy()
            for i in range(len(m)):
                for j in range(len(m)):
                    if i != j and m[i, j] != 0:
                        edges.add((s, net, frozenset((f"gene_{i + 1}", f"gene_{j + 1}"))))
    else:
        for net in p.network.unique():
            # t = pd.read_csv(ROOT / "simulation_data" / "real_networks_rule_model_12k" / net / "GroundTruthNetwork.csv")   # [2026-11-17 replaced: final simulation folder, no links]
            t = pd.read_csv(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k" / net / "GroundTruthNetwork.csv")
            for a, b in zip(t.Gene1, t.Gene2):
                if a != b:
                    edges.add((None, net, frozenset((a, b))))
    return edges


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["synthetic", "real"], required=True)
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks"))
    parser.add_argument("--time", type=int, default=20)
    parser.add_argument("--n_clones", type=int, default=6000)
    parser.add_argument("--multi", choices=["gene", "pair"], default="gene", help="multi-state definition: both genes bimodal (default) or the pair-level mixture call of classify_pair_states.py (6000 clones; --time sets the time point)")
    parser.add_argument("--preview", default=None)
    args = parser.parse_args()
    base = BENCH / f"{args.kind}_network"
    tag = ("" if args.time == 20 else f"_t{args.time}") + ("" if args.n_clones == 6000 else f"_n{args.n_clones}")
    p = pd.read_csv(base / "plot_data" / f"{args.kind}_pair_states{tag}.csv").dropna(subset=["scenario"])
    if args.multi == "pair":
        pm = pd.read_csv(base / "plot_data" / f"{args.kind}_pair_multistate{'' if args.time == 20 else '_t' + str(args.time)}.csv")[["network", "rep", "gene_1", "gene_2", "multi_state_pair"]]
        p = p.drop(columns="multi_state").merge(pm, on=["network", "rep", "gene_1", "gene_2"], how="inner").rename(columns={"multi_state_pair": "multi_state"})
        tag += "_pairms"
    edges = true_edges(args.kind, p)
    key = [(None if args.kind == "real" else s, n, frozenset((a, b))) for s, n, a, b in zip(p.set, p.network, p.gene_1, p.gene_2)]
    p["edge"] = [k in edges for k in key]
    p["true_scenario"] = np.where(p.multi_state, np.where(p.edge, 3, 4), np.where(p.edge, 2, 1))
    counts = pd.crosstab(p.true_scenario, p.scenario.astype(int)).reindex(index=[1, 2, 3, 4], columns=[1, 2, 3, 4], fill_value=0)
    counts.index.name, counts.columns.name = "true_scenario", "inferred_scenario"
    pct = counts.div(counts.sum(1).replace(0, np.nan), axis=0) * 100
    out = counts.reset_index().melt(id_vars="true_scenario", value_name="pairs")
    out["percent_of_true_scenario"] = [pct.loc[t, i] for t, i in zip(out.true_scenario, out.inferred_scenario)]
    out.to_csv(base / "plot_data" / f"{args.kind}_scenario_by_truth{tag}.csv", index=False)
    print(counts.to_string())
    fig, ax = plt.subplots(figsize=(230 / 72, 150 / 72))
    w = 0.2
    for k, inf in enumerate([1, 2, 3, 4]):
        ax.bar(np.arange(4) + (k - 1.5) * w, pct[inf].fillna(0).to_numpy(), w, color=COLOUR[inf], label=f"{inf} {INFERRED[inf]}", linewidth=0)
    ax.set_xticks(range(4))
    ax.set_xticklabels([TRUE_LABEL[t] + f"\nn = {counts.loc[t].sum():,}" for t in [1, 2, 3, 4]], fontsize=5.5, linespacing=1.0)
    ax.set_xlabel("true scenario of the pair", fontsize=6.5)
    ax.set_ylabel("pairs, % of true scenario", fontsize=6.5)
    ax.tick_params(axis="y", labelsize=6, length=2)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    leg = ax.legend(title="inferred by TwINFER", fontsize=5.5, title_fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.22), ncol=2, handlelength=1, columnspacing=0.8)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.80, bottom=0.30)
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    folder = Path(args.output) / args.kind / "state_scenario" if False else Path(args.output) / f"{args.kind}_network" / "state_scenario"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{args.kind}_scenario_by_truth{tag}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    if args.preview:
        fig.savefig(args.preview, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
