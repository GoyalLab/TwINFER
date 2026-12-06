"""How often does the sign of rho_cross give the right sign of a correctly found edge? (synthetic networks)

For every run (network x simulation replicate): the k highest-scoring ordered pairs of the directed score |rho_cross| - |rho_s| (k = number of true directed edges, self-loops excluded; a pair tied
with the k-th score is kept) are the inferred edges. An inferred edge that is a true edge in the same direction is "found"; its inferred sign is the sign of rho_cross(X at 1 h, Y at 20 h) in that direction
and is compared with the sign of the connectivity matrix (activation +1, repression -1). Chance level = the share of the majority sign among the found edges.

Inputs  : <analysis_data>/twinfer_scores/directed/<set>/<network>_rep<k>.csv   (run_twinfer.py, scheme directed)     <input_folder>/<set>/<network>.txt
Outputs : <plot_data>/sign_accuracy_by_run.csv (one row per run), <plot_data>/sign_accuracy_by_type.csv (per network type: found edges, correct signs, accuracy)
Usage   : source env.sh; python compute_sign_accuracy.py
Requires: numpy, pandas
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
SETS = ("six_gene_random_networks", "cycle_chain_autoreg_networks")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_folder", default=str(FIGURE / "input_folder"))
    parser.add_argument("--analysis_data", default=str(FIGURE / "analysis_data"))
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    args = parser.parse_args()
    rows = []
    for name in SETS:
        for f in sorted((Path(args.analysis_data) / "twinfer_scores" / "directed" / name).glob("*.csv")):
            network, rep = re.match(r"(.+)_rep(\d+)$", f.stem).groups()
            m = pd.read_csv(Path(args.input_folder) / name / f"{network}.txt", header=None).to_numpy()
            n = len(m)
            truth = {(i, j): int(np.sign(m[i, j])) for i in range(n) for j in range(n) if i != j and m[i, j] != 0}
            z = pd.read_csv(f)
            a, b = z.gene_1.str[5:].astype(int) - 1, z.gene_2.str[5:].astype(int) - 1
            # score = pd.concat([pd.Series((z.rho_cross_12.abs() - z.C.abs()).to_numpy(), index=pd.MultiIndex.from_arrays([a, b])),   # [2026-11-18 renamed: C -> rho_s]
            score = pd.concat([pd.Series((z.rho_cross_12.abs() - z.rho_s.abs()).to_numpy(), index=pd.MultiIndex.from_arrays([a, b])),
                               # pd.Series((z.rho_cross_21.abs() - z.C.abs()).to_numpy(), index=pd.MultiIndex.from_arrays([b, a]))]).dropna()   # [2026-11-18 renamed: C -> rho_s]
                               pd.Series((z.rho_cross_21.abs() - z.rho_s.abs()).to_numpy(), index=pd.MultiIndex.from_arrays([b, a]))]).dropna()
            rho = pd.concat([pd.Series(z.rho_cross_12.to_numpy(), index=pd.MultiIndex.from_arrays([a, b])), pd.Series(z.rho_cross_21.to_numpy(), index=pd.MultiIndex.from_arrays([b, a]))])
            k = len(truth)
            s = score.sort_values(ascending=False)
            chosen = set(s.index[s >= s.iloc[k - 1]])
            found = [e for e in chosen if e in truth]
            right = sum(int(np.sign(rho[e])) == truth[e] for e in found)
            majority = max(sum(truth[e] > 0 for e in found), sum(truth[e] < 0 for e in found)) if found else 0
            rows.append(dict(set=name, network_type=re.sub(r"_rep\d+$", "", network), network=network, sim_rep=int(rep), k=k, n_selected=len(chosen), found=len(found), sign_correct=right, majority_sign=majority))
    runs = pd.DataFrame(rows)
    runs.to_csv(Path(args.plot_data) / "sign_accuracy_by_run.csv", index=False)
    by_type = runs.groupby(["set", "network_type"], as_index=False)[["found", "sign_correct", "majority_sign"]].sum()
    by_type["accuracy"] = by_type.sign_correct / by_type.found
    by_type["chance_majority_sign"] = by_type.majority_sign / by_type.found
    by_type.to_csv(Path(args.plot_data) / "sign_accuracy_by_type.csv", index=False)
    for name, g in runs.groupby("set"):
        print(f"{name}: {g.sign_correct.sum()} of {g.found.sum()} found edges have the right sign ({g.sign_correct.sum() / g.found.sum():.3f}); runs {len(g)}")
    print(f"all: {runs.sign_correct.sum()} of {runs.found.sum()} ({runs.sign_correct.sum() / runs.found.sum():.3f})")
    print(by_type.assign(accuracy=by_type.accuracy.round(3), chance_majority_sign=by_type.chance_majority_sign.round(2))[["set", "network_type", "found", "accuracy", "chance_majority_sign"]].to_string(index=False))


if __name__ == "__main__":
    main()
