"""Production simulation of the seven real networks with the 'or' promoter (new baseline), same design and file format as simulate_real_networks_rule_model.py / simulate_emt_mirna_rule_model.py.

Promoter  : k_on = (b + D a)(1 - r) + phi r,  b = 2.64 (resting rate, unregulated gene), phi = 0.66 (full repression), D = 5.28 (full activation: b + D = 7.92 = 3 b, 12 times phi);
            a = activation, r = repression of the gene, both from its rule ('or' variant: a = rule with every repressor at activity 0, r = 1 - rule with every activator at activity 1).
            K of a gene = its protein when every regulator has activity 0.5 (no calibration). Full definition: analysis_plots/rule_model_promoter_variants.py (the model class used here), checked there against the saved runs.
Design    : 12000 cells, tau-leap dt 0.025 h with the exact two-state promoter step, burn-in 600 h (B cell 1500 h), divisions into identical sisters at 200 h and 600 h (B cell also 1500 h), 48 h twin window.
            Start: zeros (genes in the network's _ics.txt start ON); EMT (17 genes + 9 miRNAs, class EMTmiRNA) starts at K with the promoters ON with probability k_half/(k_half + k_off).
Output    : simulation_data/real_networks_rule_model_or_12k/<net>/<net>_rep<k>_{before_division,div<t>_twins,metadata}.csv/.json, gene_order.txt, GroundTruthNetwork.csv (edges of the rules, self-edges included) - the same files as the earlier production folder.
Task      : --config_index = network index * 10 + replicate (network order = NETWORKS of simulate_real_networks_rule_model.py: mCAD VSC HSC GSD B_cell_activation EMT Pluripotent), 70 tasks.
Usage     : source env.sh; python simulate_rule_model_or_baseline.py --config_index 0 [--n_cells 12000] [--burn_hours H] [--divisions 200,600] [--output_root DIR]
Resumable : a replicate with a metadata file is skipped.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from benchmarks.network_benchmarks.analysis_plots import rule_model_promoter_variants as pm
from benchmarks.network_benchmarks.simulate import simulate_emt_mirna_rule_model as emt_files
from benchmarks.network_benchmarks.simulate import simulate_real_networks_rule_model as base

N_REPLICATES = 10
BURN_HOURS = {"B_cell_activation": 1500}                       # every other network: 600
DIVISIONS = {"B_cell_activation": "200,600,1500"}              # every other network: 200,600


def write_network_files(folder, gene_names, edges):
    pd.DataFrame({"gene": [f"gene_{g + 1}" for g in range(len(gene_names))], "name": gene_names}).to_csv(os.path.join(folder, "gene_order.txt"), sep="\t", index=False)
    pd.DataFrame([(f"gene_{a + 1}", f"gene_{b + 1}", s) for a, b, s in edges], columns=["Gene1", "Gene2", "Type"]).to_csv(os.path.join(folder, "GroundTruthNetwork.csv"), index=False)


def run_standard_network(model, net, rep, n_cells, burn_hours, divisions, folder):
    """mCAD, VSC, HSC, GSD, B cell, Pluripotent: the loop of simulate_real_networks_rule_model.main with the 'or' promoter."""
    genes, code, edges = model.gene_names, model.compiled_rules, model.signed_edges
    n_genes = len(genes)
    write_network_files(folder, genes, edges)
    K, k_half = model.half_max_protein()
    # one_hour() of the production simulator calls base.k_on(P, code, K): replaced by the promoter rate of this model
    base.k_on = lambda P, code_, K_, gamma=None, unregulated=None: model.promoter_rate(((P / K_) ** base.HILL) / (1 + (P / K_) ** base.HILL))
    rng = np.random.default_rng(rep)
    A, M, P, on = base.start_state(net, genes, n_cells)
    cell_id = np.arange(n_cells)
    before = os.path.join(folder, f"{net}_rep{rep}_before_division.csv")
    with open(before + ".tmp", "w") as handle:
        handle.write(",".join(["cell_id", "time_step"] + base.gene_columns(n_genes)) + "\n")
        base.write_rows(handle, [cell_id, np.zeros(n_cells)], base.gene_values(A, M, P))
        for t in range(1, burn_hours + 1):
            A, M, P = base.one_hour(A, M, P, code, K, rng, None)
            base.write_rows(handle, [cell_id, np.full(n_cells, t)], base.gene_values(A, M, P))
            if t in divisions:
                base.simulate_twins(A, M, P, code, K, np.random.default_rng(1000 * (rep + 1) + t), os.path.join(folder, f"{net}_rep{rep}_div{t}_twins.csv"), None)
                print(f"{net} rep{rep}: twins of the {t} h division saved", flush=True)
    os.replace(before + ".tmp", before)
    return dict(start_on=on, K_per_gene={genes[j]: float(K[j]) for j in range(n_genes)}, k_on_at_half_max={genes[j]: float(k_half[j]) for j in range(n_genes)},
                unregulated_genes=[genes[j] for j in range(n_genes) if model.is_unregulated[j]], rules=str(base.NETWORKS[net]))


def run_emt(model, net, rep, n_cells, burn_hours, divisions, folder):
    """EMT with miRNAs: the loop of simulate_emt_mirna_rule_model.main with the 'or' promoter on all 26 nodes."""
    m, g = model.emt_model, model.n_genes
    write_network_files(folder, emt_files.GENE_ORDER, [e for e in m.edges if e[0] < g and e[1] < g])
    K, k_half = model.half_max_protein()
    m.K = K.copy(); m.k_on = lambda X: model.promoter_rate(m.hill_values(X))
    rng = np.random.default_rng(rep)
    X = np.tile(np.round(m.K), (n_cells, 1))
    A = (rng.random((n_cells, model.n_nodes)) < pm.promoter_on_fraction(k_half)).astype(float)
    M = rng.poisson(X[:, :g] * base.DEG_PROTEIN / base.PROD_PROTEIN).astype(float)
    cell_id = np.arange(n_cells)
    before = os.path.join(folder, f"{net}_rep{rep}_before_division.csv")
    with open(before + ".tmp", "w") as handle:
        handle.write(",".join(["cell_id", "time_step"] + emt_files.columns(m)) + "\n")
        base.write_rows(handle, [cell_id, np.zeros(n_cells)], emt_files.genes_part(m, A, M, X))
        for t in range(1, burn_hours + 1):
            A, M, X = m.one_hour(A, M, X, rng)
            base.write_rows(handle, [cell_id, np.full(n_cells, t)], emt_files.genes_part(m, A, M, X))
            if t in divisions:
                emt_files.simulate_twins(m, A, M, X, np.random.default_rng(1000 * (rep + 1) + t), os.path.join(folder, f"{net}_rep{rep}_div{t}_twins.csv"))
                print(f"{net} rep{rep}: twins of the {t} h division saved", flush=True)
    os.replace(before + ".tmp", before)
    return dict(model="26 nodes: 17 genes + 9 miRNAs (miRNAs recorded as mirna_* columns)", C=m.C, mirna_prod_mult=emt_files.PROD_MULT, mirna_half_life_h=emt_files.HALF_LIFE,
                K_per_node={m.names[j]: float(K[j]) for j in range(model.n_nodes)}, k_on_at_half_max={m.names[j]: float(k_half[j]) for j in range(model.n_nodes)},
                start="all nodes at K, promoters ON with probability k_half/(k_half + k_off)", rules=str(base.NETWORKS[net]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config_index", type=int, required=True)
    parser.add_argument("--n_cells", type=int, default=12000, help="test only")
    parser.add_argument("--burn_hours", type=int, default=None, help="test only (default 600, B cell 1500)")
    parser.add_argument("--divisions", default=None, help="test only (default 200,600; B cell 200,600,1500)")
    parser.add_argument("--output_root", default=str(base.ROOT / "simulation_data/real_networks_rule_model_or_12k"))
    args = parser.parse_args()

    names = list(base.NETWORKS)
    net, rep = names[args.config_index // N_REPLICATES], args.config_index % N_REPLICATES
    burn_hours = args.burn_hours if args.burn_hours is not None else BURN_HOURS.get(net, 600)
    divisions = [int(d) for d in (args.divisions if args.divisions is not None else DIVISIONS.get(net, "200,600")).split(",")]
    folder = os.path.join(args.output_root, net)
    meta_path = os.path.join(folder, f"{net}_rep{rep}_metadata.json")
    if os.path.exists(meta_path):
        print(f"{net} rep{rep}: exists, skipped", flush=True)
        return
    os.makedirs(folder, exist_ok=True)
    model = pm.PromoterModel(net, "or")
    print(f"{net} rep{rep}: 'or' promoter, b {pm.BASAL_K_ON}, phi {pm.REPRESSION_FLOOR}, D {pm.ACTIVATION_AMPLITUDE:g}, {args.n_cells} cells, burn-in {burn_hours} h, divisions {divisions}", flush=True)
    extra = (run_emt if net == "EMT" else run_standard_network)(model, net, rep, args.n_cells, burn_hours, divisions, folder)
    with open(meta_path + ".tmp", "w") as handle:
        json.dump(dict(network=net, replicate=rep, seed=rep, promoter="or: k_on = (b + D a)(1 - r) + phi r; a = rule with repressors at 0, r = 1 - rule with activators at 1",
                       basal_k_on=pm.BASAL_K_ON, repression_floor=pm.REPRESSION_FLOOR, activation_amplitude=pm.ACTIVATION_AMPLITUDE, k_off=base.K_OFF, hill=base.HILL,
                       K_rule="protein when every regulator has activity 0.5 (package convention), no calibration", dt=base.DT, n_cells=args.n_cells, burn_hours=burn_hours,
                       divisions=divisions, twin_hours=base.TWIN_HOURS, **extra), handle, indent=1)
    os.replace(meta_path + ".tmp", meta_path)
    print(f"{net} rep{rep}: done", flush=True)


if __name__ == "__main__":
    main()
