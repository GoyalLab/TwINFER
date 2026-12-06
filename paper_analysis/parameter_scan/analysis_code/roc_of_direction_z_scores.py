"""ROC curves of the cross-time z-scores for direction inference in the parameter scan (X -> Y and X -| Y).

Figure   : parameter_scan (direction ROC: true direction against the opposite direction; twin pairs and random pairs).
Used for : plot_code/plot_roc_direction.py (roc_direction.pdf).
Input    : analysis_data/twin_cross_correlation_z_scores.csv                (twin pairs)
           analysis_data/twin_cross_correlation_z_scores_random_pairs.csv   (control with the twin structure broken)
           both made by twin_cross_correlation_z_scores.py (twin pairs split 1500 : 3000 cross : 1500, i.e. 1:2:1 as t_a : cross : t_b; t_a = 1 h, t_b = 20 h).
           Columns used: topology, z_dag_xy, z_dag_yx. Topologies: A_to_B (X -> Y) and A_rep_B (X -| Y), single-state systems
           (scenario 2: regulation in a single state), gene_1 = X regulates gene_2 = Y.
Classes  : for each topology, every system contributes two scores, ranked by |z|:
             positive  |z_dag_xy|  cross-time correlation in the true direction  X(t_a) with Y(t_b)
             negative  |z_dag_yx|  cross-time correlation in the opposite direction  Y(t_a) with X(t_b)
           A system without a z-score (gene without variance) is left out of both classes.
Selection: with --min-abs-z-rho T only the systems whose z_rho has |z_rho| > T are used (for example 1.96 = regulation detected). z_rho is
           column z_rho_tb of the twin-pair file: the same analysis and split as z_dag (all cells measured at t_b: 1500 twin pairs + 3000
           cross-group singletons = 4500 clones). The same systems are used for the random-pair control. The output file names then end in
           _significant_z_rho.
Scenario : with --inference-scenario 2 only the systems assigned to inference scenario 2 (regulation in a single state: z_rho significant,
           z_rho_s not) are used, from column inference_scenario_tb of the twin-pair file; the same systems are used for the random-pair control.
           The output file names then end in _scenario_2. (Cannot be combined with --min-abs-z-rho.)
z_gamma  : with --z-gamma (scenario 3, twins only) each system is scored by the signed z_gamma instead of the two |z_dag|: the true direction
           (X -> Y) scores z_gamma, the opposite direction scores -z_gamma (z_gamma > 0 favours X -> Y; it is only computed for systems in inference
           scenario 3). The output file names then end in _z_gamma.
Twins only: with --twins-only the random-pair control is left out (the random-pair file is not read); the output file names then end in
           _twins_only (after the scenario / z_rho suffix).
Output   : plot_data/direction_roc_summary.csv  topology, source (twins / random_pairs), positives, negatives, AUROC
           plot_data/direction_roc_curves.csv   topology, source, fpr, tpr   (each curve thinned to at most --max-points points)
[2026-11-17] NEW DEFAULT (12k-total design, gate of the user):
Input    : analysis_data/twin_covariance_decomposition_z_scores_3000_twins_direction.csv                (twin pairs)
           analysis_data/twin_covariance_decomposition_z_scores_random_pairs_3000_twins_direction.csv   (twin AND cross pairs broken)
           both made by twin_covariance_decomposition_z_scores.py --n-twins 3000 --direction [--break-twins]: z_rho, z_rho_s from 3,000 twin pairs
           at t2 = 20 h, z_dag_xy / z_dag_yx from ALL 6,000 clones (one sister at t1 = 1 h, the other at t2; the same clones are reused).
Gate     : --gate T (default 1.96): only the systems of the twin-pair table with |z_rho| > T AND |z_rho_s| < T; the same systems (topology, system,
           file1, file2) are used for the random-pair control. --gate 0 = no gate (suffix _no_gate).
System   : --system single_state (default; outputs without suffix) or two_state (suffix _two_states).
           The old options --inference-scenario / --min-abs-z-rho / --z-gamma need the old tables (twin_cross_correlation_z_scores*.csv,
           columns file, z_rho_tb, inference_scenario_tb, z_gamma) and switch the gate and --system off.
Usage    : python roc_of_direction_z_scores.py [--twins CSV] [--random-pairs CSV] [--out-dir DIR (default plot_data)] [--max-points 2000] [--min-abs-z-rho 1.96 | --inference-scenario 2] [--twins-only] [--z-gamma]
Requires : numpy, pandas, scikit-learn.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

TOPOLOGIES = ["A_to_B", "A_rep_B"]


def thin(x, y, max_points):
    """At most max_points points of a curve, evenly spaced along it, always keeping the first and last point."""
    if len(x) <= max_points:
        return x, y
    index = np.unique(np.linspace(0, len(x) - 1, max_points).astype(int))
    return x[index], y[index]


if __name__ == "__main__":
    project = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
    figure_data = os.path.join(project, "final_figure_data", "parameter_scan")
    analysis_dir = os.path.join(figure_data, "analysis_data")
    ap = argparse.ArgumentParser()
    # ap.add_argument("--twins", default=os.path.join(analysis_dir, "twin_cross_correlation_z_scores.csv"))   # [2026-11-17 replaced: 3,000 twin pairs + all 6,000 clones for direction]
    # ap.add_argument("--random-pairs", default=os.path.join(analysis_dir, "twin_cross_correlation_z_scores_random_pairs.csv"))
    ap.add_argument("--twins", default=os.path.join(analysis_dir, "twin_covariance_decomposition_z_scores_3000_twins_direction.csv"))
    ap.add_argument("--random-pairs", default=os.path.join(analysis_dir, "twin_covariance_decomposition_z_scores_random_pairs_3000_twins_direction.csv"))
    ap.add_argument("--gate", type=float, default=1.96, help="[2026-11-17] keep systems with |z_rho| > gate and |z_rho_s| < gate (0 = no gate)")
    ap.add_argument("--system", default="single_state", choices=["single_state", "two_state"], help="[2026-11-17]")
    ap.add_argument("--out-dir", default=os.path.join(figure_data, "plot_data"))
    ap.add_argument("--max-points", type=int, default=2000)
    # [2026-11-01 commented out: z_rho of the 6,000-twin-pair parameter scan; the selection uses z_rho_tb of the same split instead]
    # ap.add_argument("--z-rho-csv", default=os.path.join(analysis_dir, "twin_covariance_decomposition_z_scores.csv"))
    ap.add_argument("--z-gamma", action="store_true", help="score by the signed z_gamma (scenario 3; needs --twins-only)")
    ap.add_argument("--twins-only", action="store_true", help="no random-pair control")
    ap.add_argument("--inference-scenario", type=int, default=None, help="only systems assigned to this inference scenario (twin-pair analysis)")
    ap.add_argument("--min-abs-z-rho", type=float, default=None, help="only systems with |z_rho| above this in the twin-pair analysis")
    args = ap.parse_args()

    if args.z_gamma and not args.twins_only:
        raise SystemExit("--z-gamma needs --twins-only (z_gamma exists only for systems in scenario 3 of the twin-pair analysis)")
    sources = {"twins": pd.read_csv(args.twins)}
    if not args.twins_only:
        sources["random_pairs"] = pd.read_csv(args.random_pairs)
    suffix = ""
    old_selection = args.inference_scenario is not None or args.min_abs_z_rho is not None or args.z_gamma
    if not old_selection:                                                                 # [2026-11-17] new tables: one system type + the gate
        key = lambda d: list(zip(d.topology, d.system, d.file1.fillna(""), d.file2.fillna("")))
        twins = sources["twins"]
        twins = twins[twins.system == args.system]
        if args.gate > 0:
            twins = twins[(twins.z_rho.abs() > args.gate) & (twins.z_rho_s.abs() < args.gate)]
        keep = set(key(twins))
        sources = {name: data[[k in keep for k in key(data)]] for name, data in sources.items()}
        suffix = ("_two_states" if args.system == "two_state" else "") + ("" if args.gate > 0 else "_no_gate")
    if args.inference_scenario is not None:                                               # keep the systems of one inference scenario (twin pairs), in both sources
        twins = sources["twins"]
        keep = set(map(tuple, twins.loc[twins.inference_scenario_tb == args.inference_scenario, ["topology", "file"]].to_numpy()))
        sources = {name: data[[(t, f) in keep for t, f in zip(data.topology, data.file)]] for name, data in sources.items()}
        suffix = f"_scenario_{args.inference_scenario}"
    if args.min_abs_z_rho is not None:                                                    # keep the systems with detected regulation (twin pairs), in both sources
        # scan = pd.read_csv(args.z_rho_csv, usecols=["topology", "system", "file1", "z_rho"])
        # scan = scan[(scan.system == "single_state") & (scan.z_rho.abs() > args.min_abs_z_rho)]
        # keep = set(zip(scan.topology, scan.file1))
        twins = sources["twins"]
        keep = set(map(tuple, twins.loc[twins.z_rho_tb.abs() > args.min_abs_z_rho, ["topology", "file"]].to_numpy()))
        sources = {name: data[[(t, f) in keep for t, f in zip(data.topology, data.file)]] for name, data in sources.items()}
        suffix = "_significant_z_rho"
    summary, curves = [], []
    for topology in TOPOLOGIES:
        for source, data in sources.items():
            d = data[(data.topology == topology) & data.z_dag_xy.notna() & data.z_dag_yx.notna()]
            y = np.r_[np.ones(len(d)), np.zeros(len(d))]                                  # true direction = positive, opposite direction = negative
            value = np.r_[d.z_dag_xy.abs().to_numpy(), d.z_dag_yx.abs().to_numpy()]
            if args.z_gamma:                                                              # signed asymmetry: X -> Y scores z_gamma, Y -> X scores -z_gamma
                d = d[d.z_gamma.notna()]
                y = np.r_[np.ones(len(d)), np.zeros(len(d))]
                value = np.r_[d.z_gamma.to_numpy(), -d.z_gamma.to_numpy()]
            fpr, tpr, _ = roc_curve(y, value)                                             # rank by |z|: a larger |z| means 'more positive'
            summary.append(dict(topology=topology, source=source, positives=len(d), negatives=len(d), AUROC=roc_auc_score(y, value)))
            fpr, tpr = thin(fpr, tpr, args.max_points)
            curves.append(pd.DataFrame(dict(topology=topology, source=source, fpr=fpr, tpr=tpr)))
    suffix += ("_z_gamma" if args.z_gamma else "") + ("_twins_only" if args.twins_only else "")
    pd.DataFrame(summary).to_csv(os.path.join(args.out_dir, f"direction_roc_summary{suffix}.csv"), index=False)
    pd.concat(curves).to_csv(os.path.join(args.out_dir, f"direction_roc_curves{suffix}.csv"), index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))
