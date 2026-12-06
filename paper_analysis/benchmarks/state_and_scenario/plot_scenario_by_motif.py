"""Inferred TwINFER scenario of every gene pair, grouped by the true scenario AND network motif of the pair (bar plot), for the real or the synthetic networks (new script; plot_scenario_by_truth.py is not changed).

Groups (single state = not both genes bimodal-or-shoulder; multi-state = both genes bimodal or shoulder, states_common.py):
  1 no edge, no fan-out                      2 other edge, single state (not in a feed-forward loop or mutual repression)
  3 edge in a feed-forward loop              3 edge in a mutual repression (both edges repressing)         3 edge, multi-state
  4 no edge, fan-out (the two genes share a regulator)                                                        4 no edge, multi-state
Inferred scenario: twinfer classify_inference_scenario of z_rho, z_rho_s, z_rho_Delta at 20 h (1 nothing, 2 regulation, 3 regulation + heterogeneity, 4 heterogeneity).
Every distinct gene pair of a network counts ONCE (not once per replicate). Its inferred scenario is the one held by a simple majority (more than half) of its replicates; a pair without such a
majority is flagged "no majority" (grey bar) and not assigned to a scenario. Its multi-state call is the majority of its replicates too. A pair with 5 or fewer valid replicates is left out.
Bars = percent of the pairs of the group; n under each group = number of distinct pairs.

Inputs  : <plot_data>/<kind>_pair_groups[_<label>].csv  (classify_pair_motifs.py; columns set, network, rep, gene_1, gene_2, scenario, group)
Outputs : <plot_data>/<kind>_scenario_by_motif[_<label>][_<set>].csv (number of pairs and percent), <plot_data>/<kind>_pair_groups_collapsed[_<label>][_<set>].csv (one row per distinct pair), <output>/<kind>_network/state_scenario/<kind>_scenario_by_motif[_<label>][_<set>].pdf (Arial, fonttype 42, no clips, transparent)
Usage   : source env.sh; python plot_scenario_by_motif.py --kind real --label n12000        |        python plot_scenario_by_motif.py --kind synthetic [--set six_gene_random_networks] [--preview PNG]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from classify_pair_motifs import group_of
from plot_scenario_by_truth import BENCH, COLOUR, INFERRED, plt
import plot_scenario_by_truth as base_plot

GROUPS = [("1 no edge, no fan-out", "1\nno edge\nno fan-out"), ("2 other edge (single state)", "2\nother edge\nsingle state"),
          ("3 edge in a feed-forward loop", "3\nfeed-forward\nloop edge"), ("3 edge in a mutual repression", "3\nmutual\nrepression edge"),
          ("3 edge, multi-state", "3\nedge\nmulti-state"), ("4 no edge, fan-out (shared regulator)", "4\nno edge\nfan-out"), ("4 no edge, multi-state", "4\nno edge\nmulti-state")]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--kind", choices=["real", "synthetic"], default="real"); a.add_argument("--set", default=None, help="synthetic: only this network set (default: all sets pooled)"); a.add_argument("--label", default=""); a.add_argument("--output", default=str(base_plot.ROOT / "final_plots" / "benchmarks")); a.add_argument("--preview", default=None)
    args = a.parse_args(); base = BENCH / f"{args.kind}_network"
    tag = (f"_{args.label}" if args.label else "") + (f"_{args.set}" if args.set else "")
    p = pd.read_csv(base / "plot_data" / f"{args.kind}_pair_groups{'_' + args.label if args.label else ''}.csv").dropna(subset=["scenario"]); p["scenario"] = p.scenario.astype(int)
    if args.set:
        p = p[p.set == args.set]
    names = [g for g, _ in GROUPS]
    if "set" not in p.columns:
        p["set"] = "real"
    key = ["set", "network", "gene_1", "gene_2"]
    shares = pd.crosstab([p[k] for k in key], p.scenario, normalize="index").reindex(columns=[1, 2, 3, 4], fill_value=0)
    info = p.groupby(key).agg(replicates=("rep", "nunique"), motif=("motif", "first"), edge=("edge", "first"), multi_state=("multi_state_incl_shoulder", "mean"))
    pairs = info.join(shares)
    pairs = pairs[pairs.replicates > 5].copy()                                  # a pair with 5 or fewer valid replicates is left out
    pairs["group"] = [group_of(m, e, ms > 0.5) for m, e, ms in zip(pairs.motif, pairs.edge, pairs.multi_state)]
    best = pairs[[1, 2, 3, 4]].max(axis=1)
    pairs["inferred"] = np.where(best > 0.5, pairs[[1, 2, 3, 4]].idxmax(axis=1), 5)       # 5 = no scenario has a simple majority of the replicates
    pairs.reset_index().to_csv(base / "plot_data" / f"{args.kind}_pair_groups_collapsed{tag}.csv", index=False)
    counts = pd.crosstab(pairs.group, pairs.inferred).reindex(index=names, columns=[1, 2, 3, 4, 5], fill_value=0)
    n_pairs = counts.sum(1)
    pct = counts.div(n_pairs.replace(0, np.nan), axis=0) * 100
    print(n_pairs.to_string()); print(pct.round(1).to_string())
    out = counts.reset_index().melt(id_vars="group", var_name="inferred_scenario", value_name="pairs")
    out["percent_of_group"] = [pct.loc[g, i] for g, i in zip(out.group, out.inferred_scenario)]
    out["pairs_in_group"] = [int(n_pairs[g]) for g in out.group]
    out.to_csv(base / "plot_data" / f"{args.kind}_scenario_by_motif{tag}.csv", index=False)
    fig, ax = plt.subplots(figsize=(430 / 72, 150 / 72)); w = 0.16
    for k, inf in enumerate([1, 2, 3, 4, 5]):
        ax.bar(np.arange(len(GROUPS)) + (k - 2) * w, pct[inf].fillna(0).to_numpy(), w, color=COLOUR.get(inf, "#9a9a9a"), label=f"{inf} {INFERRED[inf]}" if inf < 5 else "no majority", linewidth=0)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels([lab + f"\nn = {int(n_pairs[g]):,}" for g, lab in GROUPS], fontsize=5.5, linespacing=1.0)
    ax.set_xlabel("true scenario and motif of the pair", fontsize=6.5); ax.set_ylabel("pairs, % of group", fontsize=6.5)
    ax.tick_params(axis="y", labelsize=6, length=2); ax.tick_params(axis="x", length=0); ax.set_ylim(0, 100)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(title="inferred by TwINFER", fontsize=5.5, title_fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.22), ncol=5, handlelength=1, columnspacing=0.8)
    fig.subplots_adjust(left=0.10, right=0.995, top=0.80, bottom=0.34)
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    folder = Path(args.output) / f"{args.kind}_network" / "state_scenario"; folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{args.kind}_scenario_by_motif{tag}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    if args.preview:
        fig.savefig(args.preview, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
