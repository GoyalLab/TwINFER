"""BEELINE inputs from the NEW 'or' baseline simulations (simulate_rule_model_or_baseline.py: b 2.64, floor 0.66, D 5.28; 12000 clones per replicate).
Same construction as build_new_k_beeline_inputs.py (which this script re-uses, only the simulation folder and the input folders are replaced):
  division at 200 h (EMT: --division 600 --suffix _div600), raw mRNA counts, genes x cells; clone numbers N = 1500, 3000, 6000, 9000, 12000, nested subsets of one permutation (seed 101010);
  two sampling designs with 2 N cells each:
    same_t20   : both sisters of the N clones 20 h after the division, PseudoTime 20
                 -> code/Beeline/inputs/rule_model_or_same_t20<suffix>/<net>/simrep<k>_n<N>_all_t20/
    cross_1_20 : N clones split N/4 | N/4 | N/2 into t1-only (1 h), t2-only (20 h) and across-time (sister 1 at 1 h, sister 2 at 20 h)
                 -> code/Beeline/inputs/rule_model_or_cross_t1_20<suffix>/<net>/simrep<k>_n<N>_twin_paired/
GroundTruthNetwork.csv (gene_N names) per network: the signed edges of the rules, self edges removed.
Input   : simulation_data/real_networks_rule_model_or_12k/<net>/<net>_rep<k>_div<division>_twins.csv
Usage   : source env.sh; python build_or_beeline_inputs.py <net> [--division 200] [--reps 0-9] [--sizes 1500,3000,6000,9000,12000] [--suffix _div600]
"""
import argparse
import os

from benchmarks.network_benchmarks.to_beeline import build_new_k_beeline_inputs as old
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
TAG = os.environ.get("OR_TAG", "or")                                                          # names the set: input folders rule_model_<TAG>_*, e.g. or (baseline) or or_b066
SIM = ROOT / "simulation_data" / os.environ.get("OR_SIM", "real_networks_rule_model_or_12k")       # simulation folder of the set
BEE = ROOT / "code/Beeline/inputs"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("net"); ap.add_argument("--division", type=int, default=200); ap.add_argument("--reps", default="0-9")
    ap.add_argument("--sizes", default=",".join(map(str, old.SIZES)))
    ap.add_argument("--suffix", default="", help="appended to the two input folder names (e.g. _div600 for EMT)"); a = ap.parse_args()
    old.SIM = SIM                                                                                    # the builder reads the simulations from this folder
    old.ROOTS = {"same_t20": BEE / f"rule_model_{TAG}_same_t20{a.suffix}", "cross_1_20": BEE / f"rule_model_{TAG}_cross_t1_20{a.suffix}"}      # ... and writes the inputs to these folders
    lo, hi = (int(x) for x in a.reps.split("-")) if "-" in a.reps else (int(a.reps), int(a.reps)); sizes = [int(x) for x in a.sizes.split(",")]
    for rep in range(lo, hi + 1):
        if not (SIM / a.net / f"{a.net}_rep{rep}_metadata.json").exists():
            print(a.net, "rep", rep, "not finished, skipped"); continue
        old.build(a.net, rep, a.division, sizes); print(a.net, "rep", rep, "built", flush=True)
