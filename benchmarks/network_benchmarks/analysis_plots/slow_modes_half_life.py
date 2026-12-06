"""Relaxation times of the deterministic (mean-field) rule model near its stable state, for the protein half-life test: which slow modes does the regulatory network add to the protein turnover?

Dynamics : near a stable state P* the protein of the network relaxes as dP/dt = DEG_PROTEIN (F(P) - P) (the promoter and the mRNA are taken as fast), F = the mean-field map of find_stable_states.py. With J = dF/dP at P*, the modes are
           the eigenvectors of J - I with eigenvalues mu_i (all with negative real part at a stable state); mode i relaxes with the time constant tau_i = 1 / (DEG_PROTEIN |Re mu_i|) = (half-life / ln 2) / |Re mu_i|.
           F does not depend on the protein half-life (production per mRNA is scaled with the degradation rate in the test), so the mu_i are the same for 10 h and 45 h and the times scale with the half-life.
           mu = -1 would be a gene that is not coupled to the others (relaxation = the protein time constant); |mu| < 1 is a mode slowed down by feedback.
Output   : prints the modes (slowest first) with their time constants for each half-life and the genes that carry the slowest mode (share of its eigenvector); writes <plot_data>/real_network_slow_modes_<network>.csv
Usage    : source env.sh; python slow_modes_half_life.py [--network B_cell_activation] [--half_lives 10 45]
Requires : numpy, pandas
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE / "paper_analysis" / "benchmarks" / "state_and_scenario"))
from find_stable_states import find_states, load, mean_field


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", default="B_cell_activation")
    parser.add_argument("--half_lives", nargs="+", type=float, default=[10, 45])
    parser.add_argument("--starts", type=int, default=2000)
    args = parser.parse_args()
    # sim = load(CODE / "paper_analysis" / "benchmarks" / "real_network" / "simulation_code" / "simulate_real_networks_rule_model.py", "real_simulator")   # [2026-11-17 replaced: tau-leap script archived; same model in the SSA script]
    sim = load(CODE / "paper_analysis" / "benchmarks" / "real_network" / "simulation_code" / "simulate_real_networks_rule_model_ssa.py", "real_simulator")
    F, top, names = mean_field(sim, args.network)
    states, share, _ = find_states(F, top, args.starts, 3000)
    print(f"{args.network}: {len(states)} stable state(s)")
    rows = []
    for k, p in enumerate(states):
        J = np.zeros((len(top), len(top)))
        e = 1e-3 * top
        for j in range(len(top)):
            d = np.zeros(len(top)); d[j] = e[j]
            J[:, j] = (F((p + d)[None])[0] - F((p - d)[None])[0]) / (2 * e[j])
        mu, vec = np.linalg.eig(J - np.eye(len(top)))
        order = np.argsort(-mu.real)                                          # slowest (closest to 0) first
        for rank, i in enumerate(order):
            load_share = np.abs(vec[:, i]) / np.abs(vec[:, i]).sum()
            row = dict(network=args.network, state=k + 1, mode=rank + 1, mu_real=float(mu[i].real), mu_imag=float(mu[i].imag), top_genes="; ".join(f"{names[j]} {load_share[j]:.2f}" for j in np.argsort(load_share)[::-1][:4]))
            for hl in args.half_lives:
                row[f"tau_h_{hl:g}h"] = (hl / np.log(2)) / abs(mu[i].real)
            rows.append(row)
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
    print(table.round(3).head(6).to_string(index=False))
    print("\nprotein time constants (half-life / ln 2): " + ", ".join(f"{hl:g} h -> {hl / np.log(2):.1f} h" for hl in args.half_lives))
    table.to_csv(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "plot_data" / f"real_network_slow_modes_{args.network}.csv", index=False)


if __name__ == "__main__":
    main()
