"""Network motif and true scenario group of every gene pair of the real or synthetic networks, for the correlated non-edge analysis (benchmarks/analysis_code/nonedge_correlated_pairs.py reads the pair groups of the run).

Motif of a pair, from the signed ground-truth network (self-loops ignored; a regulator -> target edge is "a regulates b"):
  pair with an edge (in either direction)
    mutual repression          both directions are edges and both are repressions
    mutual (other signs)       both directions are edges, at least one is an activation
    feed-forward loop member   a third gene regulates both genes of the pair and the pair is an edge (one direction is enough)
    other edge
  pair without an edge
    fan-out                    the two genes share a regulator
    fan-in (shared target)     they share a target (and no regulator)
    two steps apart            one gene regulates a regulator of the other
    unconnected                none of these
A pair that is both mutual and feed-forward counts as mutual; a pair that is both fan-out and fan-in counts as fan-out.

Group of a pair (the true scenario of the bar plot):
  multi-state (both genes bimodal or shoulder, states_common.py; column multi_state_incl_shoulder of classify_states_and_scenarios.py)
    3 edge, multi-state              4 no edge, multi-state
  single state
    1 no edge, no fan-out            2 other edge (single state; not feed-forward, not mutual repression)
    3 edge in a feed-forward loop    3 edge in a mutual repression        4 no edge, fan-out (shared regulator)
  Mutual edges with an activating edge ("mutual (other signs)") stay in group 2.
  With --state_flag_csv the multi-state call is the pair's state_driven flag of classify_network_states.py (the network has states, both genes vary between the states and the states carry part of the correlation)
  instead of the gene-level call; pairs without a row in that file count as single-state. --output_label names the output file so the gene-level file is not overwritten.

Inputs  : <plot_data>/<kind>_pair_states[_<label>].csv     (classify_states_and_scenarios.py --kind real|synthetic [--n_clones N] --combine)
          real: <simulation_folder>/<network>/GroundTruthNetwork.csv;  synthetic: <input_folder>/<set>/<network>.txt (matrix, row = regulator, column = target, negative entry = repression)
Outputs : <plot_data>/<kind>_pair_groups[_<label>].csv   one row per set, network, replicate and gene pair: its inferred scenario, motif, edge, multi-state call and group
Usage   : source env.sh; python classify_pair_motifs.py --kind real --label n12000        |        python classify_pair_motifs.py --kind synthetic
          python classify_pair_motifs.py --kind real --label n12000 --state_flag_csv <plot_data>/real_pair_state_involvement_n12000.csv --output_label n12000_statedriven
          (--label = the suffix of the pair-states file, empty for the 6,000-clone synthetic set)
Requires: numpy, pandas
"""
# %% Imports
import argparse
from pathlib import Path

import pandas as pd

from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
BENCH = ROOT / "final_figure_data" / "benchmarks"


# %% Functions
def pair_motifs(truth, genes):
    """{frozenset({gene_a, gene_b}): (motif, is_edge)} for every pair of `genes` (all genes of the network, also those without an edge), from a ground-truth table (Gene1, Gene2, Type +/-)."""
    truth = truth[truth.Gene1 != truth.Gene2]
    sign = {(a, b): s for a, b, s in zip(truth.Gene1, truth.Gene2, truth.Type)}
    regulators, targets = {}, {}
    for a, b in sign:
        regulators.setdefault(b, set()).add(a)
        targets.setdefault(a, set()).add(b)
    genes = sorted(genes)
    out = {}
    for i, a in enumerate(genes):
        for b in genes[i + 1:]:
            forward, backward = (a, b) in sign, (b, a) in sign
            shared_regulator = regulators.get(a, set()) & regulators.get(b, set())
            if forward or backward:
                if forward and backward:
                    motif = "mutual repression" if sign[(a, b)] == "-" and sign[(b, a)] == "-" else "mutual (other signs)"
                else:
                    motif = "feed-forward loop member" if shared_regulator else "other edge"
                out[frozenset((a, b))] = (motif, True)
            else:
                if shared_regulator:
                    motif = "fan-out"
                elif targets.get(a, set()) & targets.get(b, set()):
                    motif = "fan-in (shared target)"
                elif (regulators.get(a, set()) & targets.get(b, set())) or (targets.get(a, set()) & regulators.get(b, set())):
                    motif = "two steps apart"
                else:
                    motif = "unconnected"
                out[frozenset((a, b))] = (motif, False)
    return out


def group_of(motif, edge, multi_state):
    """Group label of a pair from its motif, whether it is an edge and whether it has several states."""
    if multi_state:
        return "3 edge, multi-state" if edge else "4 no edge, multi-state"
    if edge:
        return {"feed-forward loop member": "3 edge in a feed-forward loop", "mutual repression": "3 edge in a mutual repression"}.get(motif, "2 other edge (single state)")
    return "4 no edge, fan-out (shared regulator)" if motif == "fan-out" else "1 no edge, no fan-out"


def matrix_truth(path):
    """Ground-truth table (Gene1, Gene2, Type) of a synthetic network matrix (row = regulator, column = target)."""
    m = pd.read_csv(path, header=None).to_numpy()
    rows = [(f"gene_{i + 1}", f"gene_{j + 1}", "-" if m[i, j] < 0 else "+") for i in range(len(m)) for j in range(len(m)) if m[i, j] != 0]
    return pd.DataFrame(rows, columns=["Gene1", "Gene2", "Type"])


def main():
    """Command line entry point of the script: network motif and true scenario group of every gene pair of the real or synthetic networks, for the correlated non-edge analysis (benchmarks/analysis_code/nonedge_correlated_pairs.py reads the pair groups of the run)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["real", "synthetic"], default="real")
    parser.add_argument("--label", default="", help="suffix of <kind>_pair_states_<label>.csv, e.g. n12000")
    parser.add_argument("--simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"))
    parser.add_argument("--state_flag_csv", default=None, help="use the state_driven flag of this file (classify_network_states.py) as the multi-state call")
    parser.add_argument("--output_label", default=None, help="suffix of the output file (default: --label)")
    parser.add_argument("--plot_data", default=None, help="folder of the pair-states input and the pair-groups output (default <final_figure_data>/benchmarks/<kind>_network/plot_data)")
    args = parser.parse_args()
    plot_data = Path(args.plot_data) if args.plot_data else BENCH / f"{args.kind}_network" / "plot_data"
    suffix = f"_{args.label}" if args.label else ""
    states = pd.read_csv(plot_data / f"{args.kind}_pair_states{suffix}.csv").dropna(subset=["scenario"])
    states["scenario"] = states.scenario.astype(int)
    if args.state_flag_csv:
        flag = pd.read_csv(args.state_flag_csv)[["network", "rep", "gene_1", "gene_2", "state_driven"]]
        states = states.drop(columns="multi_state_incl_shoulder").merge(flag, on=["network", "rep", "gene_1", "gene_2"], how="left")
        states["multi_state_incl_shoulder"] = states.state_driven.fillna(False).astype(bool)          # the column the groups are built from
    if args.kind == "real":
        states["set"] = "real"
        truth = lambda s, net: pd.read_csv(Path(args.simulation_folder) / net / "GroundTruthNetwork.csv")
    else:
        truth = lambda s, net: matrix_truth(BENCH / "synthetic_network" / "input_folder" / s / f"{net}.txt")
    motifs = {key: pair_motifs(truth(*key), set(d.gene_1) | set(d.gene_2)) for key, d in states.groupby(["set", "network"])}
    info = [motifs[(s, net)][frozenset((a, b))] for s, net, a, b in zip(states.set, states.network, states.gene_1, states.gene_2)]
    states["motif"], states["edge"] = [m for m, _ in info], [e for _, e in info]
    states["group"] = [group_of(m, e, ms) for m, e, ms in zip(states.motif, states.edge, states.multi_state_incl_shoulder)]
    columns = ["set", "network", "rep", "gene_1", "gene_2", "z_rho", "z_rho_s", "z_rho_Delta", "scenario", "edge", "motif", "multi_state_incl_shoulder", "group"]
    out_suffix = f"_{args.output_label}" if args.output_label else suffix
    states[columns].to_csv(plot_data / f"{args.kind}_pair_groups{out_suffix}.csv", index=False)
    print(pd.crosstab(states.group, states.scenario).to_string())


# %% Main
if __name__ == "__main__":
    main()
