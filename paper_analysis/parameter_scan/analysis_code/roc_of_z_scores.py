"""ROC curves of z_rho, z_rho_s and z_rho_Delta over the parameter scan. Every curve ranks the systems by |z|.

Makes  : panel                            score        positives                                   negatives
         regulation_vs_scenario_1         z_rho        regulation, single state                    no regulation, single state
         multiple_states_vs_scenario_1    z_rho        two states (each network)                   no regulation, single state
         multiple_states_vs_single_state  z_rho_s      two states (each network)                   the same network, single state
         regulation_two_states            z_rho_Delta  regulation, two states                      no regulation, two states
         multiple_states_vs_single_state is also computed for the random-pair control (cells paired across clones).
Input  : analysis_data/twin_coexpression_decomposition_z_scores_3000_twins_direction.csv (twin pairs) and
         analysis_data/twin_coexpression_decomposition_z_scores_random_pairs_3000_twins.csv (random pairs)
Output : plot_data/roc_summary.csv (positives, negatives, AUROC) and plot_data/roc_curves.csv (fpr, tpr; at most --max-points points per curve)
Notes  : 70 parameter sets without a finished simulation (14 X_to_Y, 53 X_and_Y, 3 X_rep_Y) and 3 empty X_and_Y files are not included.
Run    : python3 roc_of_z_scores.py [--twins CSV] [--random-pairs CSV] [--out-dir DIR] [--max-points 2000]
"""
# %% Imports
import sys
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

# %% Settings
REGULATED = ["X_and_Y", "X_rep_Y", "X_to_Y"]
ALL_TOPOLOGIES = ["X_and_Y", "X_to_Y", "X_rep_Y", "X_Y"]


# %% Functions
def single(table):
    """Rows of the single-state systems."""
    return table.system == "single_state"


def two(table):
    """Rows of the two-state systems."""
    return table.system == "two_state"


def curve_definitions():
    """(panel, curve, score, positive mask function, negative mask function) of every ROC curve."""
    definitions = []
    for topology in REGULATED:                                                                   # regulation vs scenario 1
        definitions.append(("regulation_vs_scenario_1", topology, "z_rho", lambda d, t=topology: single(d) & (d.topology == t), lambda d: single(d) & (d.topology == "X_Y")))
    for topology in ALL_TOPOLOGIES:                                                              # multiple states vs scenario 1
        definitions.append(("multiple_states_vs_scenario_1", topology, "z_rho", lambda d, t=topology: two(d) & (d.topology == t), lambda d: single(d) & (d.topology == "X_Y")))
    for topology in ["X_Y", "X_to_Y", "X_and_Y", "X_rep_Y"]:                                     # multiple states vs single state
        definitions.append(("multiple_states_vs_single_state", topology, "z_rho_s", lambda d, t=topology: two(d) & (d.topology == t), lambda d, t=topology: single(d) & (d.topology == t)))
    for topology in REGULATED:                                                                   # regulation among two-state systems
        definitions.append(("regulation_two_states", topology, "z_rho_Delta", lambda d, t=topology: two(d) & (d.topology == t), lambda d: two(d) & (d.topology == "X_Y")))
    return definitions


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
    ap.add_argument("--random-pairs", default=os.path.join(analysis_dir, "twin_coexpression_decomposition_z_scores_random_pairs_3000_twins.csv"))
    ap.add_argument("--out-dir", default=os.path.join(figure_data, "plot_data"))
    ap.add_argument("--max-points", type=int, default=2000)
    args = ap.parse_args()

    sources = {"twins": pd.read_csv(args.twins)}                  # z-scores of the twin pairs; the random-pair control is added below if it exists
    if os.path.exists(args.random_pairs):
        sources["random_pairs"] = pd.read_csv(args.random_pairs)
    summary, curves = [], []
    for panel, curve, score, positive_of, negative_of in curve_definitions():
        for source, data in sources.items():
            if source == "random_pairs" and panel != "multiple_states_vs_single_state":
                continue                                                # only this panel has the random-pair control
            usable = data[score].notna()                                # systems without a z-score (gene without variance) are left out
            positive, negative = positive_of(data) & usable, negative_of(data) & usable
            keep = positive | negative
            y, value = positive[keep].to_numpy(), data.loc[keep, score].abs().to_numpy()
            fpr, tpr, _ = roc_curve(y, value)                           # rank by |z|: a larger |z| means 'more positive'
            summary.append(dict(panel=panel, curve=curve, source=source, positives=int(positive.sum()), negatives=int(negative.sum()), AUROC=roc_auc_score(y, value)))
            fpr, tpr = thin(fpr, tpr, args.max_points)
            curves.append(pd.DataFrame(dict(panel=panel, curve=curve, source=source, fpr=fpr, tpr=tpr)))
    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame(summary).to_csv(os.path.join(args.out_dir, "roc_summary.csv"), index=False)
    pd.concat(curves).to_csv(os.path.join(args.out_dir, "roc_curves.csv"), index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))
