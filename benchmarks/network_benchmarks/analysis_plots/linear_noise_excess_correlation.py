"""Excess correlation: how much of the protein correlation between genes is NOT explained by regulation around one stable state? Real networks (baseline, 12,000 clones), 20 h after the division.

Model     : near the stable state P* of largest basin the protein follows dP = DEG_PROTEIN (F(P) - P) dt + independent noise of every gene (promoter, mRNA and protein shot noise), F = mean-field map of find_stable_states.py.
            Linear noise: A = DEG_PROTEIN (J - I), J = dF/dP at P*; the covariance S solves A S + S A^T + diag(d) = 0, linear in the noise intensities d >= 0, which are fitted (non-negative least squares) so that the predicted protein
            variances equal the observed ones. Everything left is the covariance between genes, which then is predicted from the regulation (direct and indirect) alone.
Excess    : observed Pearson correlation of the proteins of two genes (all cells of the twins file at 20 h, mean over replicates) minus the predicted one. Reported for pairs without an edge and for pairs with |predicted| < 0.1 (where
            the linear approximation is most reliable), as the median |excess| and the share with |excess| > 0.05 (the sampling error of a correlation from ~24,000 cells x replicates is below 0.01).
Network   : per network the slowest relaxation time and the number of stable states (from the stable-state and slow-mode tables), to compare with the excess.
Inputs    : <simulation_data>/real_networks_rule_model_12k/<network>/{<network>_rep<k>_div200_twins.csv, gene_order.txt, GroundTruthNetwork.csv}; real_network_slow_modes_<network>.csv, real_network_stable_states_summary.csv
Outputs   : <plot_data>/linear_noise_excess_correlation_pairs.csv (one row per pair), <plot_data>/linear_noise_excess_correlation.csv (one row per network)
Usage     : source env.sh; python linear_noise_excess_correlation.py [--networks mCAD VSC ...] [--reps 0 1 2 3] [--hour 20]       (EMT is left out: its microRNA degradation makes the protein columns differ from the nodes)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import nnls

from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE / "paper_analysis" / "benchmarks" / "state_and_scenario"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from find_stable_states import find_states, load, mean_field
from score_gene_sister_correlation import read_columns

SIM = ROOT / "simulation_data" / "real_networks_rule_model_12k"
REAL = ROOT / "final_figure_data" / "benchmarks" / "real_network" / "plot_data"
DEG_PROTEIN = np.log(2) / 45


def predicted_covariance(J, observed_variance):
    n = len(J)
    A = DEG_PROTEIN * (J - np.eye(n))
    unit = []
    for k in range(n):
        D = np.zeros((n, n)); D[k, k] = 1.0
        unit.append(solve_continuous_lyapunov(A, -D))
    basis = np.stack([np.diag(u) for u in unit], axis=1)                    # variance of gene i per unit noise of gene k
    scale = basis.max(1, keepdims=True)
    d, _ = nnls(basis / scale, observed_variance / scale[:, 0])
    return sum(dk * u for dk, u in zip(d, unit))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--networks", nargs="+", default=["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "Pluripotent"])
    parser.add_argument("--reps", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--hour", type=int, default=20)
    args = parser.parse_args()
    # sim = load(CODE / "paper_analysis" / "benchmarks" / "real_network" / "simulation_code" / "simulate_real_networks_rule_model.py", "real_simulator")   # [2026-11-17 replaced: tau-leap script archived; same model in the SSA script]
    sim = load(CODE / "paper_analysis" / "benchmarks" / "real_network" / "simulation_code" / "simulate_real_networks_rule_model_ssa.py", "real_simulator")
    stable = pd.read_csv(REAL / "real_network_stable_states_summary.csv").set_index("network")
    pair_rows, net_rows = [], []
    for net in args.networks:
        F, top, names = mean_field(sim, net)
        order = pd.read_csv(SIM / net / "gene_order.txt", sep="\t")
        assert list(order.name) == list(names), (net, list(order.name), list(names))
        n = len(top)
        states, share, _ = find_states(F, top, 1500, 3000)
        P0 = states[int(np.argmax(share))]
        J = np.zeros((n, n))
        for j in range(n):
            d = np.zeros(n); d[j] = 1e-3 * top[j]
            J[:, j] = (F((P0 + d)[None])[0] - F((P0 - d)[None])[0]) / (2e-3 * top[j])
        corr = []
        for rep in args.reps:
            d = read_columns(SIM / net / f"{net}_rep{rep}_div200_twins.csv", n, [args.hour])
            X = np.stack([d[f"gene_{g + 1}_protein"].to_numpy(float) for g in range(n)], axis=1)
            corr.append(np.corrcoef(X.T)); var = X.var(0)
            if rep == args.reps[0]:
                variance = var
            print(net, "rep", rep, "read", flush=True)
        observed = np.mean(corr, axis=0)
        S = predicted_covariance(J, variance)
        sd = np.sqrt(np.diag(S)); predicted = S / np.outer(sd, sd)
        truth = pd.read_csv(SIM / net / "GroundTruthNetwork.csv")
        edges = {frozenset((int(a[5:]) - 1, int(b[5:]) - 1)) for a, b in zip(truth.Gene1, truth.Gene2) if a != b}
        for i in range(n):
            for j in range(i + 1, n):
                pair_rows.append(dict(network=net, gene_1=names[i], gene_2=names[j], edge=frozenset((i, j)) in edges, observed=observed[i, j], predicted=predicted[i, j], excess=observed[i, j] - predicted[i, j]))
        slow = pd.read_csv(REAL / f"real_network_slow_modes_{net}.csv")
        p = pd.DataFrame([r for r in pair_rows if r["network"] == net])
        weak = p[p.predicted.abs() < 0.1]
        no_edge = p[~p.edge]
        net_rows.append(dict(network=net, n_stable_states=int(stable.loc[net, "n_stable_states"]), slowest_tau_h=float(slow[(slow.state == 1) & (slow["mode"] == 1)].iloc[0].tau_h_45h), pairs=len(p),
                             r_observed_vs_predicted=float(np.corrcoef(p.observed, p.predicted)[0, 1]), no_edge_pairs=len(no_edge), no_edge_median_abs_excess=float(no_edge.excess.abs().median()),
                             no_edge_share_excess_above_0p05=float((no_edge.excess.abs() > 0.05).mean()), weak_predicted_pairs=len(weak), weak_median_abs_excess=float(weak.excess.abs().median()),
                             weak_share_excess_above_0p05=float((weak.excess.abs() > 0.05).mean()), median_abs_observed_no_edge=float(no_edge.observed.abs().median())))
    pd.DataFrame(pair_rows).to_csv(REAL / "linear_noise_excess_correlation_pairs.csv", index=False)
    t = pd.DataFrame(net_rows)
    t.to_csv(REAL / "linear_noise_excess_correlation.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
