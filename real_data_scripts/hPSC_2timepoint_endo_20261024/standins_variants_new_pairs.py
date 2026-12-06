#!/usr/bin/env python3
"""Stand-in pairs of the variant builds (nocovary, nohgate) that TwINFER's p_dir has NOT scored yet -> INPAIRS file for matched_null_pdf_rule_per_tf.py. NOT FINAL.
[2026-12-03, user: variants "yes" -> "why not run the directed script also on the same slurm job?"]
Pairs needed: per variant, standin_pairs_stage1.csv.gz rows with pass_stage1_15h and h0 > 0 in both genes (= the rows INPAIRS keeps).
Already scored: every (x, y) in pdf_rule_per_tf_tfonly_standins_v2/pairs_chunk*.csv.gz (TF pairs + v2 stand-in pairs). p_dir depends only on (x, y): the re-pairing /
refinement RNG calls do not depend on the pair set (TF pairs reproduce the q05hpos run across chunkings), so each new (x, y) is scored once, labelled with one TF that
uses it (TF only steers the chunk split).
Output: standins_variants_pdir_20261203/new_pairs.csv.gz (TF, x, y, pass_stage1_15h) + n_chunks.txt (chunks of <= 25,000 stand-in pairs, at least 8).
Usage : python standins_variants_new_pairs.py   (< 1 min, < 3 GB)"""
import glob, math, os
import numpy as np, pandas as pd

N0 = "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation"; MN = f"{N0}/matched_null_20261122_newpkg_anycell"
OUT = f"{N0}/standins_variants_pdir_20261203"; os.makedirs(OUT, exist_ok=True)
H = pd.read_csv(f"{MN}/h_new_vs_old.csv", index_col="gene").h0_new
fs = sorted(glob.glob(f"{MN}/pdf_rule_per_tf_tfonly_standins_v2/pairs_chunk*.csv.gz")); assert len(fs) == 16
# [2026-12-03 evening, nocovary_nohgate build] DONE_EXTRA = comma-separated chunk folders (under MN) whose (x, y) also count as scored, e.g. pdf_rule_per_tf_tfonly_standins_variants
for d_ in filter(None, os.environ.get("DONE_EXTRA", "").split(",")):
    fe = sorted(glob.glob(f"{MN}/{d_}/pairs_chunk*.csv.gz")); assert len(fe) > 0, d_; fs += fe; print(f"also scored: {d_} ({len(fe)} chunks)")
done = pd.concat([pd.read_csv(f, usecols=["x", "y"]) for f in fs]).drop_duplicates(); done = set(zip(done.x, done.y)); print("already scored (x, y):", len(done))
parts = []
VARS = os.environ.get("VARS", "_nocovary,_nohgate").split(",")   # TEST: VARS="" (the v2 folder itself -> 0 new pairs expected); OUTDIR for the output
if os.environ.get("OUTDIR"): OUT = os.environ["OUTDIR"]; os.makedirs(OUT, exist_ok=True)
for v in VARS:
    S = pd.read_csv(f"{N0}/standins_v2_noh_20261203{v}/standin_pairs_stage1.csv.gz"); S = S[S.pass_stage1_15h.astype(bool)]
    S = S[(H.reindex(S.x).values > 0) & (H.reindex(S.y).values > 0)]
    new = ~pd.Series([p in done for p in zip(S.x, S.y)], index=S.index)
    print(f"{v}: {len(S)} stand-in pairs (Stage I, h > 0), {int(new.sum())} not yet scored ({S[new][['x', 'y']].drop_duplicates().shape[0]} unique)")
    parts.append(S[new][["TF", "x", "y", "pass_stage1_15h"]])
NP = pd.concat(parts).drop_duplicates(["x", "y"]).reset_index(drop=True); NP.to_csv(f"{OUT}/new_pairs.csv.gz", index=False)
nch = max(8, math.ceil(len(NP) / 25000)); open(f"{OUT}/n_chunks.txt", "w").write(str(nch)); print(f"new unique (x, y): {len(NP)} -> {nch} chunks")
assert nch <= 70, "more than 70 chunks (> 1.75 M pairs): would not fit 4 h with 10 in parallel; stop and rethink"
