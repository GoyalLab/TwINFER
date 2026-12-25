"""Twin and cross-time z-scores of the fan-in motif (1 -> 3, 2 -> 3; Z -> Y, X -> Y), scored exactly as the identifying_motifs motifs
(extended figure: comparison_fan_in).

Figure   : extended_figures / comparison_fan_in (plot_code/plot_comparison_fan_in.py), next to the identifying_motifs motifs (fan-out,
           feed-forward loop, regulated mutual) and the causal_direction_inference two-gene networks X -> Y and X <-> Y.
Data     : final_figure_data/extended_figures/comparison_fan_in/simulation_data/fan_in_12k/fan_in.tar.gz: 100 simulated 12,000-clone systems (job 4251142,
           identifying_motifs/simulation_code/simulate_12k_systems.py with extended_figures/comparison_fan_in/simulation_code/fan_in_settings.json; same model as the regulated mutual motif).
           Genes as in identifying_motifs: gene_1 = Z, gene_2 = X, gene_3 = Y.
Scoring  : the final identifying_motifs analysis, imported unchanged (identifying_motifs/analysis_code/twin_cross_correlation_z_scores_motifs_12k.py:
           load_merged_systems and analyse_merged = infer_with_twinfer with t1 = 1 h, t2 = 20 h, split 1 : 1 : 2, seed 101010 + system,
           variance "exact", with the package direction test). Only its archive folder (MERGED_DIR) is
           pointed at the fan-in archive; the column source is set to "simulated_12k" (one simulation per system, not two merged replicates).
Check    : analyse_merged's own assertion (the recomputed rho_s and rho_dag equal the package's for every pair).
Inputs   : analysis_code/score_fan_in_settings.json (systems, processes).
Output   : final_figure_data/extended_figures/comparison_fan_in/analysis_data/twin_cross_correlation_z_scores_fan_in_12k.csv
           (the columns of the identifying_motifs table twin_cross_correlation_z_scores_motifs_12k.csv; motif = fan_in, rep = system)
Requires : numpy, pandas, twinfer (pip install -e package/; REMINDER: pip install twinfer once released).
Runtime  : reading the archive (~5-10 min) + scoring 100 systems (~5 min with 3 processes).
Usage    : python score_fan_in.py
"""
import json
import multiprocessing as mp
import os
import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = os.environ.get("TWINFER_PROJECT_ROOT", str(HERE.parents[5]))
sys.path.insert(0, str(HERE.parents[2] / "identifying_motifs" / "analysis_code"))
import twin_cross_correlation_z_scores_motifs_12k as fig4                 # noqa: E402  identifying_motifs (final code)

# FAN_IN_DIR = os.path.join(PROJECT, "final_figure_data", "identifying_motifs", "simulation_data", "fan_in_12k")   # [2026-12-07 moved to comparison_fan_in]
FAN_IN_DIR = os.path.join(PROJECT, "final_figure_data", "extended_figures", "comparison_fan_in", "simulation_data", "fan_in_12k")
OUT = os.path.join(PROJECT, "final_figure_data", "extended_figures", "comparison_fan_in", "analysis_data",
                   "twin_cross_correlation_z_scores_fan_in_12k.csv")
MOTIF, TIME_POINTS, SPLIT = "fan_in", [1, 20], [1, 1, 2]                   # the final identifying_motifs run
fig4.MERGED_DIR = FAN_IN_DIR                                               # the archive <MERGED_DIR>/fan_in.tar.gz (absolute path)
fig4.SOURCE = "merged"                                                     # analyse_merged reads the stored system from fig4.SYSTEMS


def score(p):
    """Score fan-in system ``p`` with the identifying_motifs analysis and label its source."""
    result = fig4.analyse_merged((PROJECT, MOTIF, p, TIME_POINTS, SPLIT))
    result["source"], result["source_reps"] = "simulated_12k", f"fan_in system {p}"
    return result


if __name__ == "__main__":
    settings = json.loads((HERE / "score_fan_in_settings.json").read_text())
    systems = list(range(settings["systems"][0], settings["systems"][1] + 1))
    motif, tables = fig4.load_merged_systems((PROJECT, MOTIF, set(systems), TIME_POINTS))
    fig4.SYSTEMS[motif] = tables                                          # inherited by the forked workers
    print(f"read {len(tables)} fan-in systems from {FAN_IN_DIR}", flush=True)
    with mp.Pool(settings["processes"]) as pool:
        table = pd.concat(pool.map(score, systems, chunksize=1), ignore_index=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.groupby(["gene_x", "gene_y"])[["z_dag_xy", "z_dag_yx", "z_rho_s_tb", "z_rho_Delta_tb"]].median().round(2).to_string())
    print(f"wrote {OUT}: {len(table)} rows")
