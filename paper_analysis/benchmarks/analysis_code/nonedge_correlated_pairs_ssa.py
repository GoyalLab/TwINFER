"""nonedge_correlated_pairs.py (unchanged) for the real networks on the exact-SSA baseline simulations.

compute_spearman_baseline.runs_real has the tau-leap BEELINE inputs (code/Beeline/inputs/rule_model_or_*) written into it; here the real runs read the
BEELINE inputs of another tag (default ssa_or; since 2026-12-01 read from final_figure_data/benchmarks/real_network/simulation_data/beeline_input/real_networks_rule_model_ssa_or_12k/<design>/<net>/simrep<k>/), the same cells BEELINE, SPEARMAN and TwINFER were scored on:
  code/Beeline/inputs/rule_model_<tag>_same_t20[_div600 for EMT]/<net>/simrep<k>_n12000_all_t20/ExpressionData.csv     -> beeline_output/same_time/<net>/simrep<k>
  code/Beeline/inputs/rule_model_<tag>_cross_t1_20[_div600]/<net>/simrep<k>_n12000_twin_paired/ExpressionData.csv     -> beeline_output/cross_12000/<net>/simrep<k>
(beeline_output = final_figure_data/benchmarks/real_network/analysis_data/beeline_output, as in runs_real). Everything else, outputs included, is nonedge_correlated_pairs.py.
Usage   : source env.sh; python nonedge_correlated_pairs_ssa.py [--tag ssa_or] --set real [--alpha 0.01] [--one_per_clone]
"""
import sys

# from paper_analysis.benchmarks import nonedge_correlated_pairs as base      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.analysis_code import nonedge_correlated_pairs as base
# from paper_analysis.benchmarks.compute_spearman_baseline import BEELINE_INPUTS, FIGURE
# from paper_analysis.benchmarks.compute_spearman_baseline import BEELINE_INPUTS, FIGURE, REAL_SSA_BEELINE_INPUTS   # [2026-12-01]      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import BEELINE_INPUTS, FIGURE, REAL_SSA_BEELINE_INPUTS   # [2026-12-01]

NETWORKS = ("mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent")


def runs_real_tag(tag):
    def runs():
        out = FIGURE / "real_network" / "analysis_data" / "beeline_output"
        for design, folder, suffix in (("same_time", f"rule_model_{tag}_same_t20", "n12000_all_t20"), ("cross_12000", f"rule_model_{tag}_cross_t1_20", "n12000_twin_paired")):
            for net in NETWORKS:
                root = BEELINE_INPUTS / (folder + "_div600" if net == "EMT" else folder) / net
                for k in range(10):
                    expr = root / f"simrep{k}_{suffix}" / "ExpressionData.csv"
                    if tag == "ssa_or":           # [2026-12-01] the ssa_or inputs moved next to the simulations
                        expr = REAL_SSA_BEELINE_INPUTS / design / net / f"simrep{k}" / "ExpressionData.csv"
                    if not expr.exists():
                        raise FileNotFoundError(expr)
                    yield expr, out / design / net / f"simrep{k}"
    return runs


if __name__ == "__main__":
    tag = "ssa_or"
    if "--tag" in sys.argv:
        i = sys.argv.index("--tag")
        tag = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    base.runs_real = runs_real_tag(tag)
    base.main()
