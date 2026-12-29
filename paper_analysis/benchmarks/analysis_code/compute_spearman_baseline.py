"""Co-expression baseline: Spearman correlation of every gene pair, over the same cells as the other methods.

The result has the format of the other methods: rankedEdges.csv with Gene1, Gene2 and EdgeWeight = signed correlation, both
directions of every pair, sorted by |correlation|. Its sign is also used for the methods without signed weights (signed_scoring.py).

Input     synthetic: <synthetic_inputs>/<scheme>/<set>/<network>/simrep<k>/ExpressionData.csv
          real     : <real_network>/simulation_data/beeline_input/real_networks_rule_model_ssa_or_12k/<design>/<network>/simrep<k>/ExpressionData.csv
Output    synthetic: <synthetic_analysis_data>/beeline_output/<scheme>/<set>/<network>/simrep<k>/SPEARMAN/rankedEdges.csv
          real     : <real_network>/analysis_data/beeline_output/<design>/<network>/simrep<k>/SPEARMAN/rankedEdges.csv
Example   source env.sh; python compute_spearman_baseline.py --set real
          python compute_spearman_baseline.py --set real --check 5    recompute 5 datasets and compare them with the stored files
The synthetic networks are run with ../synthetic_network/analysis_code/run_analysis.py spearman.
"""
# %% Imports
import argparse
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks"
SYNTHETIC_BEELINE_INPUTS = FIGURE / "synthetic_network" / "simulation_data" / "beeline_input"    # <scheme>/<set>/<network>/simrep<k>/
REAL_BEELINE_INPUTS = FIGURE / "real_network" / "simulation_data" / "beeline_input" / "real_networks_rule_model_ssa_or_12k"    # <design>/<network>/simrep<k>/
REAL_NETWORKS = ("mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent")


# %% Functions
def runs_synthetic(inputs=SYNTHETIC_BEELINE_INPUTS, base=FIGURE / "synthetic_network" / "analysis_data"):
    """Yield (expression file, output folder) of every synthetic dataset under inputs."""
    for expr in sorted(Path(inputs).glob("*/*/*/simrep*/ExpressionData.csv")):
        base = Path(base)
        scheme, name, network, simrep = expr.parts[-5], expr.parts[-4], expr.parts[-3], expr.parts[-2]
        yield expr, base / "beeline_output" / scheme / name / network / simrep


def runs_real(inputs=REAL_BEELINE_INPUTS, base=FIGURE / "real_network" / "analysis_data"):
    """Yield (expression file, output folder) of every real-network dataset."""
    for design in ("same_time", "two_time_points"):
        for network in REAL_NETWORKS:
            for k in range(10):
                yield inputs / design / network / f"simrep{k}" / "ExpressionData.csv", base / "beeline_output" / design / network / f"simrep{k}"


def spearman(expr):
    """Spearman correlation matrix of the genes (ranks over the cells, average ties); returns it with the expression table."""
    data = pd.read_csv(expr, header=0, index_col=0)
    ranks = data.rank(axis=1, method="average").to_numpy(float)                      # rank the cells of every gene
    rho = np.corrcoef(ranks)
    return pd.DataFrame(rho, index=data.index, columns=data.index), data


def ranked_edges(corr):
    """Edge table (Gene1, Gene2, EdgeWeight) of a correlation matrix without self pairs, sorted by decreasing |weight|."""
    s = corr.stack().reset_index()
    s.columns = ["Gene1", "Gene2", "EdgeWeight"]
    s = s[s.Gene1 != s.Gene2]
    return s.iloc[s.EdgeWeight.abs().fillna(0.0).to_numpy().argsort(kind="stable")[::-1]]


def check(name, runs, n):
    """Recompute the first n datasets and print the largest difference to the stored files."""
    worst, done = 0.0, 0
    for expr, out in islice(runs, n):
        new = ranked_edges(spearman(expr)[0]).set_index(["Gene1", "Gene2"]).EdgeWeight
        stored = pd.read_csv(out / "SPEARMAN" / "rankedEdges.csv", sep="\t").set_index(["Gene1", "Gene2"]).EdgeWeight
        assert len(new) == len(stored) and set(new.index) == set(stored.index), (expr, len(new), len(stored))
        worst = max(worst, float((new - stored.loc[new.index]).abs().max()))
        done += 1
    print(f"{name}: {done} datasets recomputed, largest difference to the stored files {worst:.2e}")


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="both", choices=["synthetic", "real", "both"])
    parser.add_argument("--check", type=int, default=0, help="only recompute this many datasets per set and compare them with the stored files")
    parser.add_argument("--synthetic_inputs", default=str(SYNTHETIC_BEELINE_INPUTS), help="<scheme>/<set>/<network>/simrep<k>/ExpressionData.csv")
    parser.add_argument("--synthetic_analysis_data", default=str(FIGURE / "synthetic_network" / "analysis_data"), help="written to <this>/beeline_output/...")
    args = parser.parse_args()
    all_missing = 0
    for name, runs in (("synthetic", runs_synthetic(args.synthetic_inputs, args.synthetic_analysis_data)), ("real", runs_real())):
        if args.set not in (name, "both"):
            continue
        if args.check:
            check(name, runs, args.check)
            continue
        done = missing = 0
        for expr, out in runs:
            if not expr.exists():
                missing += 1
                print("missing input:", expr)
                continue
            (out / "SPEARMAN").mkdir(parents=True, exist_ok=True)
            ranked_edges(spearman(expr)[0]).to_csv(out / "SPEARMAN" / "rankedEdges.csv", sep="\t", index=False)
            done += 1
        print(f"{name}: written {done} datasets, {missing} missing inputs")
        all_missing += missing
    if all_missing:
        sys.exit(1)


# %% Main
if __name__ == "__main__":
    main()
