"""Co-expression (Spearman correlation) on the 48-hour data, as the reference for the methods that need many time points.

Input     <data>/input_data/{real_48h,synthetic_48h}/<network>/replicate<k>/ExpressionData.csv    500 cells at each of 48 hours
Output    <data>/analysis_data/coexpression_48h/outputs/<design>/<network>/replicate<k>/SPEARMAN/rankedEdges.csv
Example   source env.sh; python coexpression_48h.py
"""
# %% Imports
import os
from concurrent.futures import ProcessPoolExecutor

from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import ranked_edges, spearman
from twinfer.utils.paths import get_data_root

# %% Settings
DATA = get_data_root().parent / "final_figure_data/supplementary_analysis/additional_benchmark_methods"
INPUT, OUTPUT = DATA / "input_data", DATA / "analysis_data/coexpression_48h/outputs"


# %% Functions
def one_dataset(file):
    """Write the ranked pairs of one expression table."""
    folder = OUTPUT / file.parent.relative_to(INPUT) / "SPEARMAN"
    if not (folder / "rankedEdges.csv").exists():
        folder.mkdir(parents=True, exist_ok=True)
        rho, _ = spearman(file)
        ranked_edges(rho).to_csv(folder / "rankedEdges.csv", sep="\t", index=False)


# %% Main
if __name__ == "__main__":
    files = sorted(INPUT.glob("*_48h/**/ExpressionData.csv"))
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
        list(pool.map(one_dataset, files))
    print(len(files), "data sets")
