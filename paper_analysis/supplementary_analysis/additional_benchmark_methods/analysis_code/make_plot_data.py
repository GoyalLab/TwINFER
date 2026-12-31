"""Scores of the additional benchmark methods, for the supplementary figures.

Two data sets, both with 24,000 cells per simulation
    two_time_points    the data of the main benchmark, measured at 1 h and 20 h
    48_hours           500 cells at each of 48 hours, for the methods that order cells in time
Scores, per network and averaged over its 10 simulations (directed gene pairs)
    auprc_x_base_rate    area under the precision-recall curve / base rate; 1 = random ranking
    topk_f1              F1 of the k best pairs, k = number of true edges; random pairs give the base rate
TwINFER uses two time points only, so its score on the main benchmark data is the reference in both figures. Co-expression is computed on the
same cells as the other methods.

GRNVBEM (two time points) gives no usable result for some data sets. It has its own table, in which co-expression is averaged over the same simulations.

Input
    <data>/analysis_data/<folder>/outputs/<design>/<network>/replicate<k>/<METHOD>/rankedEdges.csv    the ranked edges of every method
    <benchmarks>/.../replicates_directed.csv                                                       TwINFER, co-expression and GENIE3 on two time points
Output
    <data>/plot_data/additional_methods_<data set>.csv and grnvbem_two_time_points.csv
Example
    source env.sh
    python3 make_plot_data.py
"""
# %% Imports
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from paper_analysis.benchmarks.real_network.analysis_code.compute_metrics import score_directed
from twinfer.utils.paths import get_data_root

# %% Settings
BENCHMARKS = get_data_root().parent / "final_figure_data" / "benchmarks"
DATA = BENCHMARKS.parent / "supplementary_analysis" / "additional_benchmark_methods"
REPLICATES = range(10)
# For each data set: the design name of each network set with the folder of its true networks, and the methods with the folder of their results.
DATA_SETS = {
    "two_time_points": (
        {"Synthetic": ("synthetic_t1_t20", BENCHMARKS / "synthetic_network/simulation_data/beeline_input/t1_t20"),
         "Real": ("real_two_time_points", BENCHMARKS / "real_network/simulation_data/beeline_input/real_networks/two_time_points")},
        {"LEAP": "leap_scribe", "SCRIBE": "leap_scribe", "GRISLI": "matlab_methods", "GRNVBEM": "matlab_methods"}),
    "48_hours": (
        {"Synthetic": ("synthetic_48h", DATA / "input_data/synthetic_48h"), "Real": ("real_48h", DATA / "input_data/real_48h")},
        {"SPEARMAN": "coexpression_48h", "LEAP": "leap_scribe_48h", "SCRIBE": "leap_scribe_48h", "SCODE": "scode_48h", "GRISLI": "matlab_methods",
         "SINGE": "matlab_methods", "SINCERITIES": "sincerities_48h"}),
}
# Scores that compute_metrics.py has already calculated on two time points.
STORED = {"Synthetic": BENCHMARKS / "synthetic_network/plot_data/replicates_directed.csv", "Real": BENCHMARKS / "real_network/plot_data/replicates_directed.csv"}
NAME = {"SPEARMAN": "co-expression"}


# %% Functions
def score_network(job):
    """Scores of every method in every simulation of one network. Results that do not exist are left out."""
    network_set, design, network_file, folder_of_networks, methods = job
    network = network_file.parent.relative_to(folder_of_networks)
    edges = pd.read_csv(network_file)
    true_edges = {pair for pair in zip(edges.Gene1, edges.Gene2) if pair[0] != pair[1]}
    rows = []
    for replicate in REPLICATES:
        for method, folder in methods.items():
            file = DATA / "analysis_data" / folder / "outputs" / design / network / f"replicate{replicate}" / method / "rankedEdges.csv"
            if file.exists():
                ranked = pd.read_csv(file, sep="\t")
                genes = sorted(set(ranked.Gene1) | set(ranked.Gene2))
                score = score_directed(ranked.assign(score=ranked.EdgeWeight.abs()), genes, true_edges, True)
                rows.append(dict(network_set=network_set, network=network.name, replicate=replicate, method=NAME.get(method, method),
                                 auprc_x_base_rate=score["auprc_x"], topk_f1=score["topk_f1"], base_rate=score["base_rate"]))
    return rows


def stored_scores(methods):
    """Scores of the main benchmark for some of its methods."""
    tables = []
    for network_set, file in STORED.items():
        table = pd.read_csv(file).rename(columns={"auprc_x": "auprc_x_base_rate"})
        table = table[table.method.isin(methods)].assign(network_set=network_set, method=lambda t: t.method.replace(NAME))
        tables.append(table[["network_set", "network", "replicate", "method", "auprc_x_base_rate", "topk_f1", "base_rate"]])
    return pd.concat(tables)


def grnvbem_table(runs):
    """GRNVBEM and co-expression per network, over the simulations in which GRNVBEM worked. Co-expression over all of them if it never did."""
    scores = ["auprc_x_base_rate", "topk_f1"]
    wide = runs[runs.method.isin(["GRNVBEM", "co-expression"])].pivot(index=["network_set", "network", "replicate"], columns="method", values=scores)
    rows = []
    for (network_set, network), table in wide.groupby(level=[0, 1]):
        worked = table[table[("topk_f1", "GRNVBEM")].notna()]
        used = worked if len(worked) else table
        row = dict(network_set=network_set, network=network, replicates=len(table), replicates_ran=len(worked))
        for score in scores:
            row[f"coexpression_{score}"], row[f"grnvbem_{score}"] = used[(score, "co-expression")].mean(), worked[(score, "GRNVBEM")].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    """Score both data sets and write the tables."""
    out = DATA / "plot_data"
    out.mkdir(parents=True, exist_ok=True)
    for data_set, (designs, methods) in DATA_SETS.items():
        jobs = [(network_set, design, file, folder, methods) for network_set, (design, folder) in designs.items() for file in sorted(folder.rglob("GroundTruthNetwork.csv"))]
        with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
            runs = pd.DataFrame([row for rows in pool.map(score_network, jobs) for row in rows])
        runs = pd.concat([runs, stored_scores(["TwINFER", "SPEARMAN", "GENIE3"] if data_set == "two_time_points" else ["TwINFER"])])
        if "GRNVBEM" in methods:
            grnvbem_table(runs).to_csv(out / f"grnvbem_{data_set}.csv", index=False)
        runs = runs[runs.method != "GRNVBEM"]
        # Every other method must have a result for every simulation.
        assert (runs.groupby(["network_set", "network", "method"]).size() == len(REPLICATES)).all()
        table = runs.groupby(["network_set", "network", "method"], as_index=False)[["auprc_x_base_rate", "topk_f1", "base_rate"]].mean()
        table.to_csv(out / f"additional_methods_{data_set}.csv", index=False)
        print(data_set, table.groupby(["network_set", "method"])[["auprc_x_base_rate", "topk_f1", "base_rate"]].mean().round(3).to_string(), sep="\n")


# %% Main
if __name__ == "__main__":
    main()
