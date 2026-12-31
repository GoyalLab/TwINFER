"""ROC curves of the twin cross-correlation z-scores over the parameter scan: true direction against opposite direction.

Makes  : for X_to_Y (X -> Y) and X_rep_Y (X -| Y), every system gives one positive, |z_rho_dag_xy| (X(t1) with Y(t2)), and one negative,
         |z_rho_dag_yx| (Y(t1) with X(t2)). Only systems with |z_rho| > gate and |z_rho_s| < gate are used, for twins and random pairs alike.
Input  : analysis_data/twin_coexpression_decomposition_z_scores_3000_twins_direction.csv (twin pairs) and
         analysis_data/twin_coexpression_decomposition_z_scores_random_pairs_3000_twins_direction.csv (random pairs)
Output : plot_data/direction_roc_summary.csv (positives, negatives, AUROC) and plot_data/direction_roc_curves.csv (fpr, tpr);
         suffix _two_states, _no_gate or _twins_only according to the options
Run    : python3 roc_of_direction_z_scores.py [--system single_state | two_state] [--gate 1.96 (0 = none)] [--twins-only] [--twins CSV]
                [--random-pairs CSV] [--out-dir DIR] [--max-points 2000]
"""
# %% Imports
import sys
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

# %% Settings
TOPOLOGIES = ["X_to_Y", "X_rep_Y"]


# %% Functions
def key(table):
    """Network, system type and simulation files of every row; identifies a system in the twin and the random-pair table."""
    return list(zip(table.topology, table.system, table.file1.fillna(""), table.file2.fillna("")))


def thin(x, y, max_points):
    """At most max_points points of a curve, evenly spaced along it, always keeping the first and last point."""
    if len(x) <= max_points:
        return x, y
    index = np.unique(np.linspace(0, len(x) - 1, max_points).astype(int))
    return x[index], y[index]


# %% Main
if __name__ == "__main__":
    project = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
    figure_data = os.path.join(project, "final_figure_data", "parameter_scan")
    analysis_dir = os.path.join(figure_data, "analysis_data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--twins", default=os.path.join(analysis_dir, "twin_coexpression_decomposition_z_scores_3000_twins_direction.csv"))
    ap.add_argument("--random-pairs", default=os.path.join(analysis_dir, "twin_coexpression_decomposition_z_scores_random_pairs_3000_twins_direction.csv"))
    ap.add_argument("--gate", type=float, default=1.96, help="keep systems with |z_rho| > gate and |z_rho_s| < gate (0 = no gate)")
    ap.add_argument("--system", default="single_state", choices=["single_state", "two_state"], help="systems to use")
    ap.add_argument("--out-dir", default=os.path.join(figure_data, "plot_data"))
    ap.add_argument("--max-points", type=int, default=2000)
    ap.add_argument("--twins-only", action="store_true", help="no random-pair control")
    args = ap.parse_args()

    sources = {"twins": pd.read_csv(args.twins)}
    if not args.twins_only:
        sources["random_pairs"] = pd.read_csv(args.random_pairs)
    twins = sources["twins"]
    twins = twins[twins.system == args.system]
    if args.gate > 0:
        twins = twins[(twins.z_rho.abs() > args.gate) & (twins.z_rho_s.abs() < args.gate)]
    keep = set(key(twins))
    sources = {name: data[[k in keep for k in key(data)]] for name, data in sources.items()}
    suffix = ("_two_states" if args.system == "two_state" else "") + ("" if args.gate > 0 else "_no_gate")
    summary, curves = [], []
    for topology in TOPOLOGIES:
        for source, data in sources.items():
            d = data[(data.topology == topology) & data.z_rho_dag_xy.notna() & data.z_rho_dag_yx.notna()]
            y = np.r_[np.ones(len(d)), np.zeros(len(d))]                                  # true direction = positive, opposite direction = negative
            value = np.r_[d.z_rho_dag_xy.abs().to_numpy(), d.z_rho_dag_yx.abs().to_numpy()]
            fpr, tpr, _ = roc_curve(y, value)                                             # rank by |z|: a larger |z| means 'more positive'
            summary.append(dict(topology=topology, source=source, positives=len(d), negatives=len(d), AUROC=roc_auc_score(y, value)))
            fpr, tpr = thin(fpr, tpr, args.max_points)
            curves.append(pd.DataFrame(dict(topology=topology, source=source, fpr=fpr, tpr=tpr)))
    suffix += "_twins_only" if args.twins_only else ""
    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame(summary).to_csv(os.path.join(args.out_dir, f"direction_roc_summary{suffix}.csv"), index=False)
    pd.concat(curves).to_csv(os.path.join(args.out_dir, f"direction_roc_curves{suffix}.csv"), index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))
