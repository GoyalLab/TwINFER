"""Real-network benchmark on the exact-SSA baseline simulations (final_figure_data/benchmarks/real_network/simulation_data/real_networks_rule_model_ssa_or_12k): the two steps whose scripts have fixed final-figure paths, run on another folder.

  1  compute_metrics_undirected_two_time.py (real part) -> <analysis>/plot_data/replicates_undirected_two_time.csv, replicates_signed_undirected_two_time.csv
  2  plot_radar_metric_means.py (real set, variants one_and_two_time and two_time) -> <analysis>/plot_data/real_radar_metric_means*.csv, <plots>/radar/mean_metrics/real_radar_metric_means*.pdf
Both scripts' functions are imported unchanged (score_run, means, draw_grouped, legend); only the folders differ. The method colours are the colours of the final figure (gradient order from the final
synthetic + real tables, as plot_radar_metric_means.main computes it), so the SSA radar can be compared with the tau-leap one line by line.

<analysis> must hold analysis_data/{twinfer_scores,beeline_output}/{same_time,cross_12000}/... (run_twinfer.py, BEELINE) and plot_data/replicates*.csv (compute_metrics.py, compute_metrics_signed.py).
Usage   : source env.sh; python ssa_or_two_time_and_mean_radar.py --analysis DIR --plots DIR [--simulation_folder DIR]
Driver  : run_ssa_or_figures.sh (all steps)
"""
# %% Imports
import argparse
import importlib.util
import re
from pathlib import Path

import pandas as pd

from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
BENCH = Path(__file__).resolve().parents[2]                     # paper_analysis/benchmarks


# %% Functions
def load(name, path):
    """Load the Python file ``path`` as a module called ``name`` and return it."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# %% Run
two = load("undirected_two_time", BENCH / "analysis_code" / "compute_metrics_undirected_two_time.py")
mm = load("radar_metric_means", BENCH / "plot_code" / "plot_radar_metric_means.py")


def two_time_real(analysis, sim):
    """= compute_metrics_undirected_two_time.real() with the folders as arguments."""
    rows_u, rows_s = [], []
    for net in two.REAL_NETWORKS:
        n_genes = len(pd.read_csv(sim / net / "gene_order.txt", sep="\t"))
        genes = [f"gene_{i + 1}" for i in range(n_genes)]
        gt = pd.read_csv(sim / net / "GroundTruthNetwork.csv")
        gt = gt[gt.Gene1 != gt.Gene2]
        true_pairs = {frozenset((a, b)) for a, b in zip(gt.Gene1, gt.Gene2)}
        true_positions = {(frozenset((a, b)), 1 if t == "+" else -1) for a, b, t in zip(gt.Gene1, gt.Gene2, gt.Type)}
        for f in sorted((analysis / "analysis_data" / "twinfer_scores" / "cross_12000" / net).glob("*.csv")):
            rep = int(re.search(r"_rep(\d+)$", f.stem).group(1))
            two.score_run(pd.read_csv(f), analysis / "analysis_data" / "beeline_output" / "cross_12000" / net / f"simrep{rep}", genes, true_pairs, true_positions,
                          dict(design=two.DESIGN, network=net, rep=rep), rows_u, rows_s)
    out = analysis / "plot_data"
    pd.DataFrame(rows_u).to_csv(out / "replicates_undirected_two_time.csv", index=False)
    pd.DataFrame(rows_s).to_csv(out / "replicates_signed_undirected_two_time.csv", index=False)
    print("undirected two-time rows:", len(rows_u), len(rows_s))


def mean_radars(analysis, plots):
    """Mean-radar tables and plots for the one- and two-time-point method sets, with the colours of the final figure."""
    for variant, sets, suffix in (("one_and_two_time", mm.SETS, ""), ("two_time", mm.SETS_TWO_TIME, "_two_time")):
        pooled = 0                                                  # colours of the final figure (final tables of both sets)
        for name in sets:
            t, _ = mm.means(ROOT / "final_figure_data" / "benchmarks" / name / "plot_data", sets[name][1], sets[name][2])
            pooled = pooled + pd.concat([t["auprc"], t["topk_f1"]], axis=1).mean(axis=1)
        mm.set_colors(list(pooled.drop(["TwINFER", "Random"]).sort_values().index))
        prefix, net_col, sources = sets["real_network"]
        plot_data = analysis / "plot_data"
        folder = plots / "radar" / "mean_metrics"
        folder.mkdir(parents=True, exist_ok=True)
        tables, counts = mm.means(plot_data, net_col, sources)
        pd.Series(counts, name="n_network_types").to_csv(plot_data / f"{prefix}_radar_metric_means{suffix}_n_networks.csv")
        for metric, table in tables.items():
            t = table.copy()
            t.columns = [c.replace("\n", " ") for c in t.columns]
            t.to_csv(plot_data / f"{prefix}_radar_metric_means{suffix}_{metric}.csv")
        wide = mm.draw_grouped(tables, folder / f"{prefix}_radar_metric_means{suffix}.pdf")
        wide.columns = [f"{g} - {mm.SUB[i % 4]}".replace("\n", " ") for i, g in enumerate([mm.GROUPS[0][1]] * 4 + [mm.GROUPS[1][1]] * 4)]
        wide.to_csv(plot_data / f"{prefix}_radar_metric_means{suffix}.csv")
        mm.legend(folder / f"{prefix}_radar_metric_means{suffix}_legend.pdf")
        print(variant, "colour order (weakest -> strongest):", mm.GRADE, "networks per axis:", counts)


def main():
    """Command line entry point of the script: real-network benchmark on the exact-SSA baseline simulations (final_figure_data/benchmarks/real_network/simulation_data/real_networks_rule_model_ssa_or_12k): the two steps whose scripts have fixed final-figure paths, run on anothe"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--plots", required=True)
    parser.add_argument("--simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"))
    args = parser.parse_args()
    two_time_real(Path(args.analysis), Path(args.simulation_folder))
    mean_radars(Path(args.analysis), Path(args.plots))


# %% Main
if __name__ == "__main__":
    main()
