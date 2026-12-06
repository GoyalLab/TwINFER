#!/usr/bin/env python3
"""Stand-in pairs with TwINFER p_dir for one stand-in build (v2, nocovary, nohgate). Helper module of the stand-in scoring scripts. NOT FINAL.
[2026-12-03, user: "yes" to generalising standins_v2_noh_score_twinfer.py / _other_methods_stage1.py to the variant stand-in builds]
Builds  : standins_v2_noh_20261203{VAR}/standin_pairs_stage1.csv.gz, VAR in "" (v2), "_nocovary", "_nohgate", "_nocovary_nohgate" (standins_v2_noh_build.py; jobs 4744626, 4754171).
Pairs   : rows with pass_stage1_15h and h0 > 0 in both genes (h0 = h_new_vs_old.csv h0_new), as standins_variants_new_pairs.py and the v2 p_dir run.
p_dir   : looked up by (x, y) in the v2 chunks (pdf_rule_per_tf_tfonly_standins_v2, TF pairs + v2 stand-ins) and the variant chunks
          (pdf_rule_per_tf_tfonly_standins_variants, the stand-in rows only: their TF rows are a re-run of the same TF pairs). p_dir depends only on (x, y)
          (standins_variants_new_pairs.py); every (x, y) found more than once must carry the same p_dir (asserted).
Checks  : pair counts per build (v2 368,247 / nocovary 476,067 / nohgate 467,015, as job 4744626's log); every pair has a p_dir row; for v2 the pairs and p_dir
          equal the v2 chunk rows exactly (so the v2 scoring is unchanged).
Use     : from standins_variant_pairs import load_tf_and_lookup, standin_pairs"""
import glob
import numpy as np, pandas as pd

N0 = "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation"; MN = f"{N0}/matched_null_20261122_newpkg_anycell"
# EXPECT = {"": 368247, "_nocovary": 476067, "_nohgate": 467015}   # [2026-12-03 evening replaced: + nocovary_nohgate (job 4754171)]
# [2026-12-03 night] + nocovary_nohgate_nohdist (job 4757636: no h in the matching distance)
EXPECT = {"": 368247, "_nocovary": 476067, "_nohgate": 467015, "_nocovary_nohgate": 586969, "_nocovary_nohgate_nohdist": 653840}
VARDIRS = ["pdf_rule_per_tf_tfonly_standins_variants", "pdf_rule_per_tf_tfonly_standins_variants2", "pdf_rule_per_tf_tfonly_standins_variants3"]   # jobs 4744626, 4754171, 4757636
NCHF = {"pdf_rule_per_tf_tfonly_standins_variants": "standins_variants_pdir_20261203", "pdf_rule_per_tf_tfonly_standins_variants2": "standins_variants2_pdir_20261203",
        "pdf_rule_per_tf_tfonly_standins_variants3": "standins_variants3_pdir_20261203"}
COLS = ["set", "x", "y", "replaces_TF", "p_dir_fw", "p_dir_rv", "h0_x", "h0_y"]


def load_tf_and_lookup():
    """(T, S2, LK): TF pairs and v2 stand-in pairs from the v2 chunks, and the (x, y) -> p_dir_fw / p_dir_rv lookup over v2 + variant chunks."""
    fs = sorted(glob.glob(f"{MN}/pdf_rule_per_tf_tfonly_standins_v2/pairs_chunk*.csv.gz")); assert len(fs) == 16, len(fs)
    # fv = sorted(glob.glob(f"{MN}/pdf_rule_per_tf_tfonly_standins_variants/pairs_chunk*.csv.gz"))
    # assert len(fv) == int(open(f"{N0}/standins_variants_pdir_20261203/n_chunks.txt").read()), len(fv)
    fv = []
    for d_ in VARDIRS:
        f_ = sorted(glob.glob(f"{MN}/{d_}/pairs_chunk*.csv.gz")); assert len(f_) == int(open(f"{N0}/{NCHF[d_]}/n_chunks.txt").read()), (d_, len(f_)); fv += f_
    A = pd.concat([pd.read_csv(f, usecols=COLS) for f in fs], ignore_index=True)
    T = A[A.set == "TF with its target"].reset_index(drop=True); S2 = A[A.set == "stand-in v2"].reset_index(drop=True); del A
    assert len(T) == 43733 and not T.duplicated(["x", "y"]).any(), len(T)
    assert len(S2) == EXPECT[""] and not S2.duplicated(["replaces_TF", "x", "y"]).any(), len(S2)
    V = pd.concat([pd.read_csv(f, usecols=COLS) for f in fv], ignore_index=True); V = V[V.set == "stand-in v2"]
    L = pd.concat([T, S2, V], ignore_index=True)[["x", "y", "p_dir_fw", "p_dir_rv"]]
    for c in ("p_dir_fw", "p_dir_rv"):   # same (x, y) -> same p_dir (NaN counted as 1)
        g = L.assign(v=L[c].fillna(1)).groupby(["x", "y"]).v; sp = float((g.max() - g.min()).max()); assert sp <= 1e-12, (c, sp)
    LK = L.drop_duplicates(["x", "y"]).reset_index(drop=True)
    return T, S2, LK


def standin_pairs(VAR, S2, LK):
    """Stand-in pairs (replaces_TF, x, y, p_dir_fw, p_dir_rv) of build VAR: Stage I, h0 > 0 in both genes."""
    H = pd.read_csv(f"{MN}/h_new_vs_old.csv", index_col="gene").h0_new
    S = pd.read_csv(f"{N0}/standins_v2_noh_20261203{VAR}/standin_pairs_stage1.csv.gz"); S = S[S.pass_stage1_15h.astype(bool)]
    S = S[(H.reindex(S.x).values > 0) & (H.reindex(S.y).values > 0)].rename(columns={"TF": "replaces_TF"})[["replaces_TF", "x", "y"]]
    assert not S.duplicated(["replaces_TF", "x", "y"]).any(), VAR
    # S = S.merge(LK, on=["x", "y"], how="left", validate="m:1", indicator=True); assert (S._merge == "both").all(), (VAR, int((S._merge != "both").sum()), "pairs without p_dir")
    # S = S.drop(columns="_merge").reset_index(drop=True); assert len(S) == EXPECT[VAR], (VAR, len(S))
    # [2026-12-03 evening replaced: the same (x, y) scored in two v2 chunks differs by up to 1.1e-14 -> a pair that is a v2 row (same TF, x, y) takes that row's p_dir
    #  (v2 then reproduces exactly); other pairs take the (x, y) lookup]
    k = ["replaces_TF", "x", "y"]; pc = ["p_dir_fw", "p_dir_rv"]
    S = S.merge(S2[k + pc], on=k, how="left", validate="1:1", indicator="in_v2"); nv = (S.in_v2 == "left_only").values
    F_ = S.loc[nv, ["x", "y"]].merge(LK, on=["x", "y"], how="left", validate="m:1", indicator=True); assert (F_._merge == "both").all(), (VAR, int((F_._merge != "both").sum()), "pairs without p_dir")
    S.loc[nv, pc] = F_[pc].values; S = S.drop(columns="in_v2").reset_index(drop=True); assert len(S) == EXPECT[VAR], (VAR, len(S))
    print(f"  {VAR or 'v2'}: {int((~nv).sum())} pairs with their v2 row, {int(nv.sum())} from the (x, y) lookup")
    if VAR == "":   # v2: identical to the v2 chunk rows
        k = ["replaces_TF", "x", "y"]; a_, b_ = S.sort_values(k).reset_index(drop=True), S2[k + ["p_dir_fw", "p_dir_rv"]].sort_values(k).reset_index(drop=True)
        assert (a_[k].values == b_[k].values).all() and all(np.array_equal(a_[c].fillna(-1).values, b_[c].fillna(-1).values) for c in ("p_dir_fw", "p_dir_rv")), "v2 pairs differ from the chunks"
    return S
