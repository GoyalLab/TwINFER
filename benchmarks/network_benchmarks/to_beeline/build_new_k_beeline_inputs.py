"""BEELINE inputs from the rule-model simulations with per-regulator K (simulate_real_networks_rule_model.py, 12000 clones per replicate), division at 200 h, raw mRNA counts, genes x cells.
Clone numbers N = 1500, 3000, 6000, 9000, 12000: nested subsets, the first N clones of one permutation (seed 101010, as in analyze_twin_count_effect.py).
Two sampling designs, 2 N cells each:
  same_t20  : both sisters of the N clones measured 20 h after the division, PseudoTime 20
              -> code/Beeline/inputs/rule_model_new_k_same_t20/<net>/simrep<k>_n<N>_all_t20/
  cross_1_20: as build_twin_paired (t1 = 1, t2 = 20), with N clones split N/4 | N/4 | N/2 into t1-only, t2-only and across-time (sister 1 at 1 h, sister 2 at 20 h); the split is nested too
              -> code/Beeline/inputs/rule_model_new_k_cross_t1_20/<net>/simrep<k>_n<N>_twin_paired/
GroundTruthNetwork.csv (Gene1, Gene2, Type, gene_N names) per network: the signed edges of the rules without self edges (the self rule of an unregulated gene is not an edge).
Usage   : source env.sh; python build_new_k_beeline_inputs.py <net> [--division 200] [--reps 0-9] [--sizes 1500,3000,6000,9000,12000] [--suffix _div600]
"""
import argparse

import numpy as np
import pandas as pd

from benchmarks.network_benchmarks.analysis_plots.analyze_real_networks_rule_model import read_times
from benchmarks.network_benchmarks.simulate.simulate_real_networks_rule_model import NETWORKS, load_rules
from benchmarks.network_benchmarks.to_beeline.twinfer_to_boolode_format import _write_beeline_run
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
SIM = ROOT / "simulation_data/real_networks_rule_model_12k"
BEE = ROOT / "code/Beeline/inputs"
ROOTS = {"same_t20": BEE / "rule_model_new_k_same_t20", "cross_1_20": BEE / "rule_model_new_k_cross_t1_20"}
SIZES, SEED, T1, T2 = (1500, 3000, 6000, 9000, 12000), 101010, 1, 20


def build(net, rep, division, sizes):
    genes, _, edges = load_rules(NETWORKS[net]); n = len(genes); names = [f"gene_{i + 1}" for i in range(n)]
    for root in ROOTS.values():
        gt = root / net / "GroundTruthNetwork.csv"
        if not gt.exists():
            gt.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([(names[a], names[b], s) for a, b, s in edges if a != b], columns=["Gene1", "Gene2", "Type"]).to_csv(gt, index=False)
    d = read_times(SIM / net / f"{net}_rep{rep}_div{division}_twins.csv", (T1, T2), n)
    d = d.rename(columns={f"gene_{i + 1}_mRNA": names[i] for i in range(n)})[["cell_id", "time_step", "replicate", "clone_id"] + names]
    order = np.random.default_rng(SEED).permutation(d.clone_id.unique())
    for N in sizes:
        ids = order[:N]; s = d[d.clone_id.isin(ids)]
        same = s[s.time_step == T2]
        assert len(same) == 2 * N, (len(same), N)
        _write_beeline_run(same, names, [f"cell{c}_t{T2}" for c in same.cell_id], same.time_step.to_numpy(), ROOTS["same_t20"] / net / f"simrep{rep}_n{N}_all_t20")
        q = N // 4; c1, c2, ca = ids[:q], ids[q:2 * q], ids[2 * q:]
        rows = pd.concat([s[s.clone_id.isin(c1) & (s.time_step == T1)], s[s.clone_id.isin(c2) & (s.time_step == T2)],
                          s[s.clone_id.isin(ca) & (s.replicate == 1) & (s.time_step == T1)], s[s.clone_id.isin(ca) & (s.replicate == 2) & (s.time_step == T2)]], ignore_index=True)
        assert len(rows) == 2 * N, (len(rows), N)
        _write_beeline_run(rows, names, [f"cell{c}_t{t}" for c, t in zip(rows.cell_id, rows.time_step)], rows.time_step.to_numpy(), ROOTS["cross_1_20"] / net / f"simrep{rep}_n{N}_twin_paired")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("net"); ap.add_argument("--division", type=int, default=200); ap.add_argument("--reps", default="0-9")
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--suffix", default="", help="appended to the two input folder names (e.g. _div600), so another division does not overwrite the 200 h inputs"); a = ap.parse_args()
    ROOTS = {k: v.with_name(v.name + a.suffix) for k, v in ROOTS.items()}
    lo, hi = (int(x) for x in a.reps.split("-")) if "-" in a.reps else (int(a.reps), int(a.reps)); sizes = [int(x) for x in a.sizes.split(",")]
    for rep in range(lo, hi + 1):
        if not (SIM / a.net / f"{a.net}_rep{rep}_metadata.json").exists():
            print(a.net, "rep", rep, "not finished, skipped"); continue
        build(a.net, rep, a.division, sizes); print(a.net, "rep", rep, "built", flush=True)
