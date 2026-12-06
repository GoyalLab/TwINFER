"""Same plot as plot_scenario_by_truth.py (inferred TwINFER scenario of every gene pair, grouped by the true scenario of the pair) for a LABELLED set of simulations (new script; plot_scenario_by_truth.py is not changed).

Reads  : <plot_data>/real_pair_states_n<N>_<label>.csv  (classify_states_and_scenarios.py --kind real --label <label> --n_clones <N> --combine)
Writes : <plot_data>/real_scenario_by_truth_n<N>_<label>[_<multi>].csv (counts) and <output>/real_network/state_scenario/real_scenario_by_truth_n<N>_<label>[_<multi>].pdf (same format as the original: 230 x 150 pt, Arial, fonttype 42, no clips, transparent)
True scenario: an edge = the pair is connected in the ground truth; multi-state per --multi: both (default; both genes bimodal), either (at least one bimodal), incl_shoulder (both genes bimodal or shoulder).
Usage  : source env.sh; python plot_scenario_by_truth_label.py --label or_b132 --n_clones 12000 [--multi both|either|incl_shoulder] [--preview PNG]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import plot_scenario_by_truth as base_plot
from plot_scenario_by_truth import BENCH, COLOUR, INFERRED, TRUE_LABEL, plt, true_edges

COLUMN = {"both": "multi_state", "either": "multi_state_either", "incl_shoulder": "multi_state_incl_shoulder"}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--label", required=True); a.add_argument("--n_clones", type=int, default=12000); a.add_argument("--multi", choices=list(COLUMN), default="both")
    a.add_argument("--output", default=str(base_plot.ROOT / "final_plots" / "benchmarks")); a.add_argument("--preview", default=None)
    args = a.parse_args()
    base = BENCH / "real_network"
    tag = f"_n{args.n_clones}_{args.label}" + ("" if args.multi == "both" else f"_{args.multi}")
    p = pd.read_csv(base / "plot_data" / f"real_pair_states_n{args.n_clones}_{args.label}.csv").dropna(subset=["scenario"])
    edges = true_edges("real", p)
    p["edge"] = [(None, n, frozenset((x, y))) in edges for n, x, y in zip(p.network, p.gene_1, p.gene_2)]
    p["true_scenario"] = np.where(p[COLUMN[args.multi]], np.where(p.edge, 3, 4), np.where(p.edge, 2, 1))
    counts = pd.crosstab(p.true_scenario, p.scenario.astype(int)).reindex(index=[1, 2, 3, 4], columns=[1, 2, 3, 4], fill_value=0)
    counts.index.name, counts.columns.name = "true_scenario", "inferred_scenario"
    pct = counts.div(counts.sum(1).replace(0, np.nan), axis=0) * 100
    out = counts.reset_index().melt(id_vars="true_scenario", value_name="pairs")
    out["percent_of_true_scenario"] = [pct.loc[t, i] for t, i in zip(out.true_scenario, out.inferred_scenario)]
    out.to_csv(base / "plot_data" / f"real_scenario_by_truth{tag}.csv", index=False)
    print(counts.to_string()); print(pct.round(1).to_string())
    fig, ax = plt.subplots(figsize=(230 / 72, 150 / 72)); w = 0.2
    for k, inf in enumerate([1, 2, 3, 4]):
        ax.bar(np.arange(4) + (k - 1.5) * w, pct[inf].fillna(0).to_numpy(), w, color=COLOUR[inf], label=f"{inf} {INFERRED[inf]}", linewidth=0)
    ax.set_xticks(range(4))
    ax.set_xticklabels([TRUE_LABEL[t] + f"\nn = {counts.loc[t].sum():,}" for t in [1, 2, 3, 4]], fontsize=5.5, linespacing=1.0)
    ax.set_xlabel("true scenario of the pair", fontsize=6.5); ax.set_ylabel("pairs, % of true scenario", fontsize=6.5)
    ax.tick_params(axis="y", labelsize=6, length=2); ax.tick_params(axis="x", length=0); ax.set_ylim(0, 100)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(title="inferred by TwINFER", fontsize=5.5, title_fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.22), ncol=2, handlelength=1, columnspacing=0.8)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.80, bottom=0.30)
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    folder = Path(args.output) / "real_network" / "state_scenario"; folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"real_scenario_by_truth{tag}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    if args.preview:
        fig.savefig(args.preview, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
