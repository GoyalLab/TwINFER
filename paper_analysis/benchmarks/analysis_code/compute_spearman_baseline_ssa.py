"""SPEARMAN baseline on the BEELINE inputs of a real-network set (default: ssa_or = the exact-SSA baseline simulations), with the functions of compute_spearman_baseline.py (unchanged).

Same as compute_spearman_baseline.py --set real, for another input tag, and written next to the BEELINE results of that tag (BEELINE output layout):
  [2026-12-01] tag ssa_or: final_figure_data/benchmarks/real_network/simulation_data/beeline_input/real_networks_rule_model_ssa_or_12k/<same_time|cross_12000>/<net>/simrep<k>/ExpressionData.csv
  other tags: code/Beeline/inputs/rule_model_<tag>_same_t20[_div600 for EMT]/<net>/simrep<k>_n12000_all_t20/ExpressionData.csv
      -> analysis_data/paper_analysis/real_networks/beeline_<tag>_same_t20[_div600]/<net>/simrep<k>_n12000_all_t20/SPEARMAN/rankedEdges.csv
  code/Beeline/inputs/rule_model_<tag>_cross_t1_20[_div600]/<net>/simrep<k>_n12000_twin_paired/ExpressionData.csv
      -> analysis_data/paper_analysis/real_networks/beeline_<tag>_cross_t1_20[_div600]/<net>/simrep<k>_n12000_twin_paired/SPEARMAN/rankedEdges.csv
EdgeWeight = signed Spearman rho, both directions of every pair, ranked by |rho|, no self pairs (tab separated Gene1, Gene2, EdgeWeight).
--check N : recompute SPEARMAN for the first N runs of the ssa_or inputs (REAL_SSA_BEELINE_INPUTS; before 2026-12-01: tau-leap 'or') and compare with the final SPEARMAN files in final_figure_data/.../beeline_output (writes nothing).
Usage   : source env.sh; python compute_spearman_baseline_ssa.py [--tag ssa_or] [--networks ...] [--check N]
Launcher: run_compute_spearman_baseline_ssa.sh
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# from compute_spearman_baseline import BEELINE_INPUTS, FIGURE, ROOT, ranked_edges, spearman      # noqa: E402
from compute_spearman_baseline import BEELINE_INPUTS, FIGURE, REAL_SSA_BEELINE_INPUTS, ROOT, ranked_edges, spearman      # noqa: E402   [2026-12-01]

NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
DESIGNS = (("same_t20", "n12000_all_t20", "same_time"), ("cross_t1_20", "n12000_twin_paired", "cross_12000"))


def runs(tag, networks):
    for design, suffix, final_design in DESIGNS:
        for net in networks:
            div = "_div600" if net == "EMT" else ""
            for k in range(10):
                # [2026-12-01] the ssa_or inputs moved to REAL_SSA_BEELINE_INPUTS/<same_time|cross_12000>/<net>/simrep<k>/; other tags stay where they were
                expr = (REAL_SSA_BEELINE_INPUTS / final_design / net / f"simrep{k}" / "ExpressionData.csv" if tag == "ssa_or"
                        else BEELINE_INPUTS / f"rule_model_{tag}_{design}{div}" / net / f"simrep{k}_{suffix}" / "ExpressionData.csv")
                # yield (BEELINE_INPUTS / f"rule_model_{tag}_{design}{div}" / net / f"simrep{k}_{suffix}" / "ExpressionData.csv",
                yield (expr,
                       ROOT / "analysis_data/paper_analysis/real_networks" / f"beeline_{tag}_{design}{div}" / net / f"simrep{k}_{suffix}")


def check(n):
    """The baseline inputs recomputed here must give the final SPEARMAN files (proves the input mapping and the functions)."""
    worst, done = 0.0, 0
    for design, suffix, final_design in DESIGNS:
        for net in NETWORKS:
            div = "_div600" if net == "EMT" else ""
            for k in range(10):
                if done >= n:
                    break
                # expr = BEELINE_INPUTS / f"rule_model_or_{design}{div}" / net / f"simrep{k}_{suffix}" / "ExpressionData.csv"
                # [2026-12-01 replaced: the final real-network files are from the SSA simulations (run_real_network_finals.sh copies beeline_ssa_or_*), so
                #  the tau-leap 'or' inputs above can no longer match them; check the SSA inputs at their new location]
                expr = REAL_SSA_BEELINE_INPUTS / final_design / net / f"simrep{k}" / "ExpressionData.csv"
                final = FIGURE / "real_network/analysis_data/beeline_output" / final_design / net / f"simrep{k}" / "SPEARMAN" / "rankedEdges.csv"
                mine = ranked_edges(spearman(expr)[0]).set_index(["Gene1", "Gene2"]).EdgeWeight
                old = pd.read_csv(final, sep="\t").set_index(["Gene1", "Gene2"]).EdgeWeight
                assert len(mine) == len(old) and set(mine.index) == set(old.index), (expr, len(mine), len(old))
                worst = max(worst, float((mine - old.loc[mine.index]).abs().max()))
                done += 1
    print(f"check: {done} baseline runs recomputed, max |SPEARMAN recomputed - final file| = {worst:.2e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="ssa_or")
    parser.add_argument("--networks", nargs="+", default=NETWORKS, choices=NETWORKS)
    parser.add_argument("--check", type=int, default=0)
    args = parser.parse_args()
    if args.check:
        check(args.check)
        return
    done = missing = 0
    for expr, out in runs(args.tag, args.networks):
        if not expr.exists():
            missing += 1
            print("missing input:", expr)
            continue
        (out / "SPEARMAN").mkdir(parents=True, exist_ok=True)
        ranked_edges(spearman(expr)[0]).to_csv(out / "SPEARMAN" / "rankedEdges.csv", sep="\t", index=False)
        done += 1
    print(f"{args.tag}: written {done} runs, {missing} missing inputs")
    if missing:
        sys.exit(1)       # every input must exist when this runs after the input stage


if __name__ == "__main__":
    main()
