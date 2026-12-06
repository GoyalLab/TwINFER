"""Production run of the EMT network with miRNAs (26 nodes: 17 genes with promoter/mRNA/protein + 9 miRNAs with promoter/RNA only) in the rule model, same design and file format as simulate_real_networks_rule_model.py.

Model   : emt_mirna_model.EMTmiRNA (Hill 4, C 2, miRNA RNA production 5x an mRNA, miRNA half-life 12 h; two stable mean-field states, epithelial and mesenchymal; tau-leap dt 0.025 h with exact promoter step).
Output  : simulation_data/real_networks_rule_model_12k/EMT/EMT_rep<k>_{before_division,div200_twins,div600_twins}.csv for the 17 genes (A, I, mRNA, protein columns, gene order = gene_order.txt); the 9 miRNAs are recorded too as mirna_<name>_{A,I,RNA}
          (never used for inference: inference reads gene_<i>_mRNA by name), GroundTruthNetwork.csv = the TF -> gene edges among the 17 genes (60 edges).
Design  : 12000 cells, start at the all-half-max state, 600 h, divisions at 200 h and 600 h into identical sisters (all 26 nodes copied), 48 h twin window.
Usage   : source env.sh; python simulate_emt_mirna_rule_model.py --replicate 0 [--n_cells 12000] [--burn_hours 600] [--divisions 200,600] [--output_root DIR]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from benchmarks.network_benchmarks.simulate import simulate_real_networks_rule_model as base
from benchmarks.network_benchmarks.simulate.emt_mirna_model import EMTmiRNA, GENE_ORDER, MIRNA_ORDER as EMT_MIRNA_ORDER

PROD_MULT, HALF_LIFE, HILL_N = 5.0, 12.0, 4.0


MIRNA_ORDER = EMT_MIRNA_ORDER


def columns(model):
    """17 genes in the standard format, then the miRNAs as mirna_<name>_{A,I,RNA}; inference reads gene_<i>_mRNA by name, so the miRNA columns never reach it."""
    return base.gene_columns(model.n_gene) + [f"mirna_{m}_{s}" for m in MIRNA_ORDER for s in ("A", "I", "RNA")]


def genes_part(model, A, M, X):
    g = model.n_gene
    mir = np.empty((A.shape[0], 3 * len(MIRNA_ORDER)), dtype=np.int64)
    mir[:, 0::3], mir[:, 1::3], mir[:, 2::3] = A[:, g:], 1 - A[:, g:], X[:, g:]
    return np.concatenate([base.gene_values(A[:, :g], M, X[:, :g]), mir], axis=1)


def simulate_twins(model, A, M, X, rng, path):
    n = A.shape[0]
    A, M, X = np.repeat(A, 2, 0), np.repeat(M, 2, 0), np.repeat(X, 2, 0)
    cell_id, clone_id, replicate = np.arange(2 * n), np.repeat(np.arange(n), 2), np.tile([1, 2], n)
    with open(path + ".tmp", "w") as handle:
        handle.write(",".join(["cell_id", "time_step", "clone_id", "replicate"] + columns(model)) + "\n")
        for t in range(base.TWIN_HOURS + 1):
            if t:
                A, M, X = model.one_hour(A, M, X, rng)
            base.write_rows(handle, [cell_id, np.full(2 * n, t), clone_id, replicate], genes_part(model, A, M, X))
    os.replace(path + ".tmp", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replicate", type=int, required=True)
    parser.add_argument("--n_cells", type=int, default=12000, help="test only")
    parser.add_argument("--burn_hours", type=int, default=600, help="test only")
    parser.add_argument("--divisions", default="200,600", help="test only")
    parser.add_argument("--output_root", default=str(base.ROOT / "simulation_data/real_networks_rule_model_12k"))
    args = parser.parse_args()
    rep, net = args.replicate, "EMT"
    folder = os.path.join(args.output_root, net)
    meta_path = os.path.join(folder, f"{net}_rep{rep}_metadata.json")
    if os.path.exists(meta_path):
        print(f"{net} rep{rep}: exists, skipped", flush=True)
        return
    os.makedirs(folder, exist_ok=True)
    model = EMTmiRNA(C=2.0, half_life=HALF_LIFE, hill=HILL_N, prod_mult=PROD_MULT)
    g = model.n_gene
    pd.DataFrame({"gene": [f"gene_{i + 1}" for i in range(g)], "name": GENE_ORDER}).to_csv(os.path.join(folder, "gene_order.txt"), sep="\t", index=False)
    pd.DataFrame([(f"gene_{a + 1}", f"gene_{b + 1}", s) for a, b, s in model.edges if a < g and b < g], columns=["Gene1", "Gene2", "Type"]).to_csv(os.path.join(folder, "GroundTruthNetwork.csv"), index=False)
    divisions = [int(d) for d in args.divisions.split(",")]
    rng = np.random.default_rng(rep)
    A, M, X = model.start_state(args.n_cells, rng, "symmetric")
    X = np.round(X)
    cell_id = np.arange(args.n_cells)
    before = os.path.join(folder, f"{net}_rep{rep}_before_division.csv")
    with open(before + ".tmp", "w") as handle:
        handle.write(",".join(["cell_id", "time_step"] + columns(model)) + "\n")
        base.write_rows(handle, [cell_id, np.zeros(args.n_cells)], genes_part(model, A, M, X))
        for t in range(1, args.burn_hours + 1):
            A, M, X = model.one_hour(A, M, X, rng)
            base.write_rows(handle, [cell_id, np.full(args.n_cells, t)], genes_part(model, A, M, X))
            if t in divisions:
                simulate_twins(model, A, M, X, np.random.default_rng(1000 * (rep + 1) + t), os.path.join(folder, f"{net}_rep{rep}_div{t}_twins.csv"))
                print(f"{net} rep{rep}: twins of the {t} h division saved", flush=True)
    os.replace(before + ".tmp", before)
    with open(meta_path + ".tmp", "w") as handle:
        json.dump(dict(network=net, replicate=rep, seed=rep, model="26 nodes: 17 genes + 9 miRNAs (miRNAs recorded as mirna_* columns)", hill=HILL_N, C=model.C, mirna_prod_mult=PROD_MULT, mirna_half_life_h=HALF_LIFE,
                       K_per_node={model.names[j]: float(model.K[j]) for j in range(model.n_all)}, start="all nodes at their half-max state", dt=base.DT, n_cells=args.n_cells,
                       burn_hours=args.burn_hours, divisions=divisions, twin_hours=base.TWIN_HOURS), handle, indent=1)
    os.replace(meta_path + ".tmp", meta_path)
    print(f"{net} rep{rep}: done", flush=True)


if __name__ == "__main__":
    main()
