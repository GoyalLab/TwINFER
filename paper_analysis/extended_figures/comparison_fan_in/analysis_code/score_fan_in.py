"""Twin and twin cross-correlation z-scores of the fan-in motif (1 -> 3, 2 -> 3; Z -> Y, X -> Y), scored exactly as the identifying_motifs motifs
(extended figure: comparison_fan_in).

Figure   : extended_figures / comparison_fan_in (plot_code/plot_comparison_fan_in.py), next to the identifying_motifs motifs (fan-out,
           feed-forward loop, regulated mutual) and the causal_direction_inference two-gene networks X -> Y and X <-> Y.
Data     : final_figure_data/extended_figures/comparison_fan_in/simulation_data/fan_in/fan_in.tar.gz: 100 simulated 12,000-clone replicates (made by
           identifying_motifs/simulation_code/simulate_replicates.py with extended_figures/comparison_fan_in/simulation_code/fan_in_settings.json; same model as the regulated mutual motif).
           Genes as in identifying_motifs: gene_1 = Z, gene_2 = X, gene_3 = Y.
Scoring  : the final identifying_motifs analysis, imported unchanged (identifying_motifs/analysis_code/score_motifs.py:
           load_replicates and analyse = infer_with_twinfer with t1 = 1 h, t2 = 20 h, split 1 : 1 : 2, seed 101010 + replicate,
           variance "exact").
Inputs   : analysis_code/score_fan_in_settings.json (replicates, processes).
Output   : final_figure_data/extended_figures/comparison_fan_in/analysis_data/twin_cross_correlation_z_scores_fan_in.csv
           (the columns of the identifying_motifs table twin_cross_correlation_z_scores_motifs.csv; motif = fan_in, replicate = replicate)
Requires : numpy, pandas, twinfer (pip install -e package/; REMINDER: pip install twinfer once released).
Runtime  : reading the archive (~5-10 min) + scoring 100 replicates (~5 min with 3 processes).
Usage    : python3 score_fan_in.py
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
import score_motifs as motif_scores     # identifying_motifs

FAN_IN_DIR = os.path.join(PROJECT, "final_figure_data", "extended_figures", "comparison_fan_in", "simulation_data", "fan_in")
OUT = os.path.join(PROJECT, "final_figure_data", "extended_figures", "comparison_fan_in", "analysis_data",
                   "twin_cross_correlation_z_scores_fan_in.csv")
MOTIF, TIME_POINTS, SPLIT = "fan_in", [1, 20], [1, 1, 2]                   # the final identifying_motifs run


def score(p):
    """Score fan-in replicate ``p`` with the identifying_motifs analysis."""
    return motif_scores.analyse((MOTIF, p, TIME_POINTS, SPLIT))


if __name__ == "__main__":
    settings = json.loads((HERE / "score_fan_in_settings.json").read_text())
    replicates = list(range(settings["replicates"][0], settings["replicates"][1] + 1))
    motif, tables = motif_scores.load_replicates((FAN_IN_DIR, MOTIF, set(replicates), TIME_POINTS))
    motif_scores.REPLICATES[motif] = tables                                          # inherited by the forked workers
    print(f"read {len(tables)} fan-in replicates from {FAN_IN_DIR}", flush=True)
    with mp.Pool(settings["processes"]) as pool:
        table = pd.concat(pool.map(score, replicates, chunksize=1), ignore_index=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.groupby(["gene_x", "gene_y"])[["z_rho_dag_xy", "z_rho_dag_yx", "z_rho_s_t2", "z_rho_Delta_t2"]].median().round(2).to_string())
    print(f"wrote {OUT}: {len(table)} rows")
