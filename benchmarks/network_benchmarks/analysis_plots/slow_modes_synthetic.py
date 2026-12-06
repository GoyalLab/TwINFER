"""Stable states and relaxation times of the synthetic benchmark networks (the same mean-field analysis as slow_modes_half_life.py for the real networks).

Model    : the package's additive regulation as used by simulate_network_configurations_6k_clones.py (twinfer.simulation.gillespie_simulations): k_on_eff of a gene = max(0, k_on + sum over regulators of sign k_add H / n_same_sign),
           H = x^n / (K^n + x^n), parameter row 0 of input_folder/parameters.csv (k_on 0.66, k_off 8.6, mRNA half-life 4 h, protein half-life 45 h, mRNA production 2, protein production 560), k_add 6 (activation) and 0.8 (repression),
           n = 2, K of every edge = protein of the regulator when every Hill term is 0.5 (the package's steady-state K). All functions are the package's own, so the map cannot differ from the simulations.
Map      : F(P) = steady-state protein of every gene for the protein vector P: production_mRNA / degradation_mRNA * production_protein / degradation_protein * k_on_eff / (k_on_eff + k_off).
Analysis : fixed points P = F(P) from random starts, stable when all eigenvalues of J - I (J = dF/dP) have a negative real part (as in find_stable_states.py); for the stable state reached from most starts, the relaxation time of mode i is
           (protein half-life / ln 2) / |Re mu_i| = 64.9 h / |Re mu_i|. mu = -1 is the protein turnover itself; |mu| < 1 is a mode slowed down by feedback.
Sets     : six_gene_random_networks (15), cycle_chain_autoreg_networks (48), cycle_networks (cycle_g3 ... cycle_g6).
Output   : <plot_data>/synthetic_network_slow_modes.csv (one row per network) and the summary by network type printed
Usage    : source env.sh; python slow_modes_synthetic.py [--starts 1500]
Requires : numpy, pandas, twinfer
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from twinfer.simulation.gillespie_simulations import (_compile_k_on_eff, _evaluate_k_on_eff, _k_on_eff_expression, add_interaction_terms, assign_parameters_to_genes,
                                                      generate_reaction_network_from_matrix, read_input_matrix, resolve_all_k_add)
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE / "paper_analysis" / "benchmarks" / "state_and_scenario"))
from find_stable_states import find_states

INPUT = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network" / "input_folder"
BENCH = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
PROTEIN_HALF_LIFE = 45.0


def build_map(path):
    """(F, top, gene_list, matrix) of one connectivity matrix, from the package's own parameter pipeline."""
    n, M = read_input_matrix(str(path))
    _, genes = generate_reaction_network_from_matrix(M, "additive")
    params = assign_parameters_to_genes(str(INPUT / "parameters.csv"), genes, [0] * n)
    n_matrix = np.zeros((n, n))
    for j in range(n):
        for i in np.where(M[:, j] != 0)[0]:
            n_matrix[i, j] = params.get(f"{{n_{genes[i]}_to_{genes[j]}}}", 2.0)
    params = resolve_all_k_add(params, M, genes, k_add_list=None, k_add_matrix=None, use_csv_k_add=True, verbose=False, combinatorial_interaction_type="additive")
    _, full = add_interaction_terms(params, M, genes, n_matrix=n_matrix, scale_K=None, use_given_K=False, K_to_use=None, combinatorial_interaction_type="additive")
    compiled = [_compile_k_on_eff(_k_on_eff_expression(M, genes, j, "additive"), full) for j in range(n)]
    scale = np.array([full[f"{{k_prod_mRNA_{g}}}"] / full[f"{{k_deg_mRNA_{g}}}"] * full[f"{{k_prod_protein_{g}}}"] / full[f"{{k_deg_protein_{g}}}"] for g in genes])
    k_off = np.array([full[f"{{k_off_{g}}}"] for g in genes])

    def F(P):
        P = np.atleast_2d(P)
        proteins = {f"{g}_protein": P[:, i] for i, g in enumerate(genes)}
        out = np.empty_like(P, dtype=float)
        for j in range(n):
            k = np.maximum(_evaluate_k_on_eff(compiled[j], proteins), 0.0)
            out[:, j] = scale[j] * k / (k + k_off[j])
        return out
    return F, scale.copy(), genes, M


def analyse(path, starts):
    F, top, genes, M = build_map(path)
    states, share, converged = find_states(F, top, starts, 3000)
    order = np.argsort(share)[::-1]
    states, share = [states[i] for i in order], [share[i] for i in order]
    ratio = np.max(states, 0) / np.maximum(np.min(states, 0), 1e-9) if len(states) > 1 else np.ones(len(genes))
    p = states[0]
    J = np.zeros((len(genes), len(genes)))
    for j in range(len(genes)):
        d = np.zeros(len(genes)); d[j] = 1e-3 * top[j]
        J[:, j] = (F((p + d)[None])[0] - F((p - d)[None])[0]) / (2e-3 * top[j])
    mu, vec = np.linalg.eig(J - np.eye(len(genes)))
    i = int(np.argmax(mu.real))                                                  # slowest mode (closest to 0)
    loading = np.abs(vec[:, i]) / np.abs(vec[:, i]).sum()
    return dict(n_genes=len(genes), n_edges=int((M != 0).sum()), n_stable_states=len(states), share_largest_state=share[0], largest_fold_between_states=float(ratio.max()), converged_share=converged,
                slowest_mu=float(mu[i].real), slowest_mu_imag=float(mu[i].imag), slowest_tau_h=(PROTEIN_HALF_LIFE / np.log(2)) / abs(mu[i].real),
                n_modes_slower_than_protein=int((np.abs(mu.real) < 0.9).sum()), top_genes="; ".join(f"{genes[k]} {loading[k]:.2f}" for k in np.argsort(loading)[::-1][:3]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--starts", type=int, default=1500)
    args = parser.parse_args()
    items = []
    for s in ("six_gene_random_networks", "cycle_chain_autoreg_networks"):
        items += [(s, Path(f)) for f in sorted(glob.glob(str(INPUT / s / "grn_*.txt")))]
    items += [("cycle_networks", Path(f)) for f in sorted(glob.glob(str(INPUT / "cycle_networks" / "cycle_g*.txt")))]
    rows = []
    for s, path in items:
        name = path.stem
        try:
            r = analyse(path, args.starts)
        except Exception as e:                                                  # report and go on
            print(name, "failed:", repr(e)[:160], flush=True)
            continue
        group = name.rsplit("_rep", 1)[0] if "_rep" in name else name
        rows.append(dict(set=s, network=name, group=group, **r))
        print(f"{s} {name}: {r['n_stable_states']} stable state(s), slowest mode mu {r['slowest_mu']:.3f} -> tau {r['slowest_tau_h']:.0f} h", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(BENCH / "plot_data" / "synthetic_network_slow_modes.csv", index=False) if (BENCH / "plot_data").exists() else t.to_csv(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "plot_data" / "synthetic_network_slow_modes.csv", index=False)
    g = t.groupby(["set", "group"]).agg(networks=("network", "size"), genes=("n_genes", "first"), median_tau_h=("slowest_tau_h", "median"), min_tau_h=("slowest_tau_h", "min"), max_tau_h=("slowest_tau_h", "max"),
                                        networks_with_several_states=("n_stable_states", lambda x: int((x > 1).sum())), median_modes_slower_than_protein=("n_modes_slower_than_protein", "median")).round(1)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 100)
    print(g.to_string())
    print("\nprotein time constant:", round(PROTEIN_HALF_LIFE / np.log(2), 1), "h")


if __name__ == "__main__":
    main()
