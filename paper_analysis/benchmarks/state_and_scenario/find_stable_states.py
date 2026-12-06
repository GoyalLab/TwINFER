"""Stable states of the real-network rule models: the fixed points of the deterministic (mean-field) system, found from many random starts.

Mean-field map F: given the protein of every gene, the promoter rate is k_on = promoter_rate(Hill values) (the model of simulation_code/simulate_real_networks_rule_model_ssa.py) and the steady-state protein of a gene with a constant
promoter rate k_on is production_mRNA * k_on/(k_on + k_off) / degradation_mRNA * production_protein / degradation_protein. EMT with miRNAs: 26 nodes, the mRNA degradation rate of a gene is multiplied by 1 + C mean(H of its miRNAs).
A fixed point is P = F(P). It is stable when every eigenvalue of the Jacobian of F - P has a negative real part.
Search : N_STARTS random starts (each node uniform between 0 and its highest possible level), P <- P + 0.2 (F(P) - P) for ITERATIONS steps; converged points (|F(P) - P| < 1e-3 of the highest level) are merged when
         they differ by less than 2% of the highest level in every node, and only the stable ones are kept.
Output : <plot_data>/real_network_stable_states.csv   one row per network, stable state and gene: its protein at the state (nodes = genes, EMT also the miRNAs)
         <plot_data>/real_network_stable_states_summary.csv   one row per network: number of stable states, share of the starts that reach each, the largest fold change of a node between states, the nodes that differ by more than 2x
Usage  : source env.sh; python find_stable_states.py [--starts 3000] [--iterations 3000]
Requires: numpy, pandas
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
BENCH = ROOT / "final_figure_data" / "benchmarks"
CODE = Path(__file__).resolve().parents[1]
NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mean_field(sim, net):
    """(F, top, names): the map P -> F(P) on a (starts x nodes) array, the highest level of every node and the node names."""
    top_rate = sim.RESTING_RATE + sim.ACTIVATION_AMPLITUDE
    if net == "EMT":
        m = sim.EMTmiRNA()
        top = np.r_[np.full(m.n_gene, m.L_prot * sim.on_fraction(top_rate)), np.full(len(m.mir_idx), m.L_mir * sim.on_fraction(top_rate))]

        def F(X):
            bp = sim.on_fraction(m.promoter.promoter_rate(m.hill(X)))
            out = np.empty_like(X)
            out[:, m.gene_idx] = m.L_prot * bp[:, m.gene_idx] / m.degradation_factor(X)
            out[:, m.mir_idx] = m.L_mir * bp[:, m.mir_idx]
            return out
        return F, top, m.names
    genes, code, edges = sim.load_rules(sim.RULES / f"{net}_rules.txt")
    pm = sim.PromoterModel(genes, code, edges)
    K = np.array([sim.protein_at_k_on(k) for k in pm.k_on_at_half_max()])
    return (lambda P: sim.protein_at_k_on(pm.promoter_rate(sim.hill_values(P, K)))), np.full(len(genes), sim.protein_at_k_on(top_rate)), genes


def find_states(F, top, starts, iterations, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.uniform(0, 1, size=(starts, len(top))) * top
    for _ in range(iterations):
        P = P + 0.2 * (F(P) - P)
    scale = top.max()
    converged = np.abs(F(P) - P).max(1) / scale < 1e-3
    P = P[converged]
    unique, counts = [], []
    for p in P:
        for i, q in enumerate(unique):
            if np.abs(p - q).max() / scale < 0.02:
                counts[i] += 1
                break
        else:
            unique.append(p); counts.append(1)

    def stable(p):
        J = np.zeros((len(top), len(top)))
        e = 1e-3 * top
        for j in range(len(top)):
            d = np.zeros(len(top)); d[j] = e[j]
            J[:, j] = (F((p + d)[None])[0] - F((p - d)[None])[0]) / (2 * e[j])
        return np.linalg.eigvals(J - np.eye(len(top))).real.max() < 0
    keep = [i for i, p in enumerate(unique) if stable(p)]
    return [unique[i] for i in keep], [counts[i] / starts for i in keep], float(converged.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--starts", type=int, default=3000)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--networks", nargs="+", default=NETWORKS)
    args = parser.parse_args()
    # sim = load(CODE / "real_network" / "simulation_code" / "simulate_real_networks_rule_model.py", "real_simulator")   # [2026-11-17 replaced: the tau-leap script is archived; the same model is in the SSA script]
    sim = load(CODE / "real_network" / "simulation_code" / "simulate_real_networks_rule_model_ssa.py", "real_simulator")
    plot_data = BENCH / "real_network" / "plot_data"
    rows, summary = [], []
    for net in args.networks:
        F, top, names = mean_field(sim, net)
        states, share, converged = find_states(F, top, args.starts, args.iterations)
        order = np.argsort(share)[::-1]
        states, share = [states[i] for i in order], [share[i] for i in order]
        for k, p in enumerate(states):
            rows += [dict(network=net, state=k + 1, node=names[j], protein=p[j]) for j in range(len(names))]
        ratio = (np.max(states, 0) / np.maximum(np.min(states, 0), 1e-9)) if states else np.ones(len(names))
        differ = [names[j] for j in range(len(names)) if ratio[j] > 2.0]
        summary.append(dict(network=net, n_stable_states=len(states), share_of_starts="; ".join(f"{s:.2f}" for s in share), converged_share=round(converged, 3), largest_fold_between_states=round(float(ratio.max()), 2),
                            nodes_differing_more_than_2x="; ".join(differ), fold_per_node="; ".join(f"{names[j]} {ratio[j]:.2f}" for j in np.argsort(ratio)[::-1][:6])))
        print(f"{net}: {len(states)} stable state(s), shares of the starts {[round(s, 2) for s in share]}, converged {converged:.2f}; largest fold change between states {ratio.max():.2f}; nodes differing > 2x: {differ}", flush=True)
    pd.DataFrame(rows).to_csv(plot_data / "real_network_stable_states.csv", index=False)
    pd.DataFrame(summary).to_csv(plot_data / "real_network_stable_states_summary.csv", index=False)


if __name__ == "__main__":
    main()
