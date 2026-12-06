"""SPEARMAN baseline: pairwise Spearman correlation of the expression of two genes over the cells of a BEELINE input; replaces the PEARSON baseline of BEELINE (BLRun/pearsonRunner.py).

Same input as every other method (the ExpressionData.csv of the BEELINE run, rows = genes, columns = cells) and same output format as BEELINE:
<beeline_output>/<scheme>/.../simrep<k>/SPEARMAN/rankedEdges.csv   (tab separated Gene1, Gene2, EdgeWeight = signed Spearman rho, both directions of every pair, ranked by |rho|, no self pairs)
Spearman ranks the cells of each gene (ties: average rank), so no max-normalisation is needed (the PEARSON runner divides each gene by its maximum first; Spearman is invariant to that).
The signed rho is also what the signed scoring uses as the sign of the methods that give no sign (GENIE3, GRNBoost2, PIDC, SCODE): see signed_scoring.beeline_items.

Mapping of inputs -> outputs (ExpressionData.csv -> rankedEdges.csv)
  synthetic  <simulation_data>/beeline_input/<scheme>/<set>/<network>/simrep<k>/ExpressionData.csv  ->  <analysis_data>/beeline_output/<scheme>/<set>/<network>/simrep<k>/SPEARMAN/   (schemes t20_all, t1_t20)
             [2026-12-01: was <analysis_data>/beeline_input + code/Beeline/inputs/{network_sweep,mixed_network_sweep}_t20_all_e7_rerun; all copied to <simulation_data>/beeline_input]
  real       (tau-leap 'or' inputs; the final real benchmark is the SSA one: compute_spearman_baseline_ssa.py)
             code/Beeline/inputs/rule_model_or_same_t20[_div600 for EMT]/<net>/simrep<k>_n12000_all_t20/ExpressionData.csv        -> beeline_output/same_time/<net>/simrep<k>/SPEARMAN/
             code/Beeline/inputs/rule_model_or_cross_t1_20[_div600 for EMT]/<net>/simrep<k>_n12000_twin_paired/ExpressionData.csv -> beeline_output/cross_12000/<net>/simrep<k>/SPEARMAN/
--validate: recompute PEARSON the way pearsonRunner.py does (max-normalised) and compare with the PEARSON rankedEdges.csv of the same run (proves the input of each run is the one BEELINE used).
Usage   : source env.sh; python compute_spearman_baseline.py [--set synthetic|real|both] [--validate N]
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks"
BEELINE_INPUTS = Path(os.environ.get("TWINFER_BEELINE_PATH", ROOT / "code" / "Beeline")) / "inputs"
# [2026-12-01] the BEELINE inputs moved next to the simulations (copied from code/Beeline/inputs; code/ holds no data):
SYNTHETIC_BEELINE_INPUTS = FIGURE / "synthetic_network" / "simulation_data" / "beeline_input"        # <scheme>/<set>/<network>/simrep<k>/ (all sets, both schemes)
REAL_SSA_BEELINE_INPUTS = FIGURE / "real_network" / "simulation_data" / "beeline_input" / "real_networks_rule_model_ssa_or_12k"   # <same_time|cross_12000>/<net>/simrep<k>/ (EMT included)


# def runs_synthetic():   # [2026-12-02 replaced: input and analysis folders as arguments (12k-clone set: --synthetic_inputs, --synthetic_analysis_data)]
def runs_synthetic(inputs=SYNTHETIC_BEELINE_INPUTS, base=FIGURE / "synthetic_network" / "analysis_data"):
    # base = FIGURE / "synthetic_network" / "analysis_data"   # [2026-12-02 replaced: argument]
    # for expr in sorted((base / "beeline_input").glob("*/*/*/simrep*/ExpressionData.csv")):      # [2026-12-01 replaced: inputs moved to simulation_data/beeline_input]
    # for expr in sorted(SYNTHETIC_BEELINE_INPUTS.glob("*/*/*/simrep*/ExpressionData.csv")):   # [2026-12-02 replaced: argument]
    for expr in sorted(Path(inputs).glob("*/*/*/simrep*/ExpressionData.csv")):
        base = Path(base)
        scheme, name, network, simrep = expr.parts[-5], expr.parts[-4], expr.parts[-3], expr.parts[-2]
        yield expr, base / "beeline_output" / scheme / name / network / simrep
    # [2026-12-01 replaced: the t20_all inputs of the e7 rerun (six-gene, cycle-chain-autoreg) were copied into SYNTHETIC_BEELINE_INPUTS/t20_all/<set>/<network>/simrep<k>/
    #  (simrep<k>_all_t20 -> simrep<k>), so the glob above covers them]
    # # t20_all of the six-gene and cycle-chain-autoreg sets: the BEELINE inputs of the e7 rerun live in code/Beeline/inputs (the pure cycles are in beeline_input above)
    # for name, folder in (("six_gene_random_networks", "network_sweep_t20_all_e7_rerun"), ("cycle_chain_autoreg_networks", "mixed_network_sweep_t20_all_e7_rerun")):
    #     for expr in sorted((BEELINE_INPUTS / folder).glob("*/simrep*_all_t20/ExpressionData.csv")):
    #         network, simrep = expr.parts[-3], expr.parts[-2].split("_")[0]
    #         yield expr, base / "beeline_output" / "t20_all" / name / network / simrep


def runs_real():
    base = FIGURE / "real_network" / "analysis_data" / "beeline_output"
    for design, folder, suffix in (("same_time", "rule_model_or_same_t20", "n12000_all_t20"), ("cross_12000", "rule_model_or_cross_t1_20", "n12000_twin_paired")):
        for net in ("mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"):
            root = BEELINE_INPUTS / (folder + "_div600" if net == "EMT" else folder) / net
            for k in range(10):
                yield root / f"simrep{k}_{suffix}" / "ExpressionData.csv", base / design / net / f"simrep{k}"


def spearman(expr):
    data = pd.read_csv(expr, header=0, index_col=0)
    ranks = data.rank(axis=1, method="average").to_numpy(float)                      # rank the cells of every gene
    rho = np.corrcoef(ranks)
    return pd.DataFrame(rho, index=data.index, columns=data.index), data


def ranked_edges(corr):
    s = corr.stack().reset_index()
    s.columns = ["Gene1", "Gene2", "EdgeWeight"]
    s = s[s.Gene1 != s.Gene2]
    return s.iloc[s.EdgeWeight.abs().fillna(0.0).to_numpy().argsort(kind="stable")[::-1]]


def pearson_like_beeline(data):
    norm = data.div(data.max(axis=1).replace(0, 1), axis=0)
    return pd.DataFrame(np.corrcoef(norm.to_numpy(float)), index=data.index, columns=data.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="both", choices=["synthetic", "real", "both"])
    parser.add_argument("--validate", type=int, default=0, help="only check N runs per set: recompute PEARSON and compare with the existing PEARSON rankedEdges.csv; writes nothing")
    parser.add_argument("--synthetic_inputs", default=str(SYNTHETIC_BEELINE_INPUTS), help="[2026-12-02] <scheme>/<set>/<network>/simrep<k>/ExpressionData.csv of the synthetic set")
    parser.add_argument("--synthetic_analysis_data", default=str(FIGURE / "synthetic_network" / "analysis_data"), help="[2026-12-02] written to <this>/beeline_output/...")
    args = parser.parse_args()
    # for name, runs in (("synthetic", runs_synthetic), ("real", runs_real)):   # [2026-12-02 replaced: synthetic folders as arguments]
    for name, runs in (("synthetic", lambda: runs_synthetic(args.synthetic_inputs, args.synthetic_analysis_data)), ("real", runs_real)):
        if args.set not in (name, "both"):
            continue
        done = missing = 0
        worst = 0.0
        for expr, out in runs():
            if not expr.exists():
                missing += 1
                print("missing input:", expr)
                continue
            if args.validate:
                if done >= args.validate or not (out / "PEARSON" / "rankedEdges.csv").exists():
                    continue
                _, data = spearman(expr)
                mine = pearson_like_beeline(data).stack()
                old = pd.read_csv(out / "PEARSON" / "rankedEdges.csv", sep="\t").set_index(["Gene1", "Gene2"]).EdgeWeight
                joined = pd.concat([mine.rename("mine"), old], axis=1).dropna()
                worst = max(worst, float((joined.mine - joined.EdgeWeight).abs().max()))
                assert len(joined) == len(old), (expr, len(joined), len(old))
                done += 1
                continue
            corr, _ = spearman(expr)
            (out / "SPEARMAN").mkdir(parents=True, exist_ok=True)
            ranked_edges(corr).to_csv(out / "SPEARMAN" / "rankedEdges.csv", sep="\t", index=False)
            done += 1
        print(f"{name}: {'validated' if args.validate else 'written'} {done} runs, {missing} missing inputs" + (f", max |PEARSON recomputed - PEARSON on disk| = {worst:.2e}" if args.validate else ""))


if __name__ == "__main__":
    main()
