"""One fit of TwINFER or co-expression, as a program of its own so that its time and memory can be measured.

TwINFER         the package with its default settings on two time points: all z-scores, the inference scenarios and the direction
SPEARMAN        Spearman correlation of every gene pair (co-expression), with the functions of the benchmark

Input     <folder>/ExpressionData.csv (genes x cells) and, for TwINFER, <folder>/cells.csv (cell, clone_id, time_step)
Output    a table of the gene pairs
Example   python3 fit_twinfer_or_coexpression.py TwINFER <folder> scores.csv
"""
# %% Imports
import sys

import pandas as pd


# %% Functions
def fit_twinfer(folder, out):
    """Score every gene pair with TwINFER."""
    from twinfer.inference.coexpression_decomposition_z_scores import infer_with_twinfer
    expression = pd.read_csv(f"{folder}/ExpressionData.csv", index_col=0)
    genes = list(expression.index)
    cells = pd.read_csv(f"{folder}/cells.csv", index_col=0)
    table = expression.T.join(cells).reset_index(drop=True)
    infer_with_twinfer(table, genes, time_points=sorted(cells.time_step.unique())).to_csv(out, index=False)


def fit_coexpression(folder, out):
    """Correlate every gene pair."""
    from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import ranked_edges, spearman
    rho, _ = spearman(f"{folder}/ExpressionData.csv")
    ranked_edges(rho).to_csv(out, sep="\t", index=False)


# %% Main
if __name__ == "__main__":
    {"TwINFER": fit_twinfer, "SPEARMAN": fit_coexpression}[sys.argv[1]](*sys.argv[2:])
