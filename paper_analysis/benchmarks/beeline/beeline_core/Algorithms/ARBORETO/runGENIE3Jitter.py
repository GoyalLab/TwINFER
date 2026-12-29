"""GENIE3 on counts with a very small random number added.

Many cells have the same low count. GENIE3's fully grown trees handle these ties badly and its scores fall to chance level. Adding a number between
1e-5 and 1e-3 breaks the ties. The counts are integers, so the order of different counts does not change.

The jittered counts are given to arboreto's genie3: 1,000 trees, the square root of the number of regulators tried at each split.

Example
    python runGENIE3Jitter.py ExpressionData.csv edges.tsv --low 1e-5 --high 1e-3 --trees 1000 --seed 0 --jitter_seed 3
"""
# %% Imports
import argparse

import numpy as np
import pandas as pd
from arboreto.algo import genie3
from arboreto.core import RF_KWARGS
from distributed import Client, LocalCluster

# %% Main
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("expression", help="genes x cells, with gene names in the first column")
    parser.add_argument("output", help="ranked edges: Gene1 (regulator), Gene2 (target), EdgeWeight (importance)")
    parser.add_argument("--low", type=float, default=1e-5)
    parser.add_argument("--high", type=float, default=1e-3)
    parser.add_argument("--trees", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0, help="seed of the forests")
    parser.add_argument("--jitter_seed", type=int, default=0)
    args = parser.parse_args()
    if args.trees != RF_KWARGS["n_estimators"]:
        parser.error(f"arboreto's genie3 always uses {RF_KWARGS['n_estimators']} trees")

    expression = pd.read_csv(args.expression, index_col=0)
    genes, counts = list(expression.index), expression.to_numpy(float).T
    counts = counts + np.random.default_rng(args.jitter_seed).uniform(args.low, args.high, counts.shape)
    with LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None) as cluster, Client(cluster) as client:    # one core per dataset
        found = genie3(counts, client_or_address=client, gene_names=genes, seed=args.seed)
    found = found.set_index(["TF", "target"]).importance
    pairs = pd.MultiIndex.from_tuples([(a, b) for b in genes for a in genes if a != b], names=["Gene1", "Gene2"])
    edges = found.reindex(pairs, fill_value=0.0).rename("EdgeWeight").reset_index()                 # arboreto leaves out edges with importance 0
    edges = edges.sort_values("EdgeWeight", ascending=False, kind="stable")
    edges.to_csv(args.output, sep="\t", index=False)
