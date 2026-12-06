#!/usr/bin/env python3
"""[2026-12-03, user: "what happens if you check for all edges - chip and non-chip" -> "plot?" -> "add the direction test also"]  NOT FINAL.
The TF -> target pairs drawn in tf_network_top20_with_top2_targets_allgenes.py (test_plots/hpsc_tf_coexpression_network_20261201), in the matched-null
all_pairs format, so the PDF direction rule can be run on them (the ChIP direction run has only ChIP pairs; the new non-ChIP picks have no p_dir).
Input  : analysis_data/hpsc_cross_correlation/tf15_allgene_targets_20261203/all_pairs.csv.gz (build_tf15_allgene_targets.py; 15 TFs x every gene).
Targets: Stage I (pass_stage1_15h), non-TF (Lambert), not on exclusion list B (= the direction pipeline's target rule, without the ChIP list).
Picks  : per TF the top 2 by |s15_rho| (co-expression panel) and the top 2 with |tw15_z_rho_Delta| > 1.96 by |tw15_z_rho_Delta| (TwINFER panel); the
         union of both panels, every row kept with all its columns.
Output : analysis_data/hpsc_cross_correlation/tf15_top2_allgene_picks_20261203/all_pairs.csv.gz
Direction: FOLDER=tf15_top2_allgene_picks_20261203 TFONLY=1 QMAX=0.5 HPOS=1 NODRAWS=1 OUTTAG=_q05hpos FAST=1 python matched_null_pdf_rule_per_tf.py
         (same settings as the ChIP run; its re-pairing RNG calls do not depend on the pairs, so the ChIP picks must reproduce the ChIP run's p_dir).
Run    : python build_tf15_top2_allgene_picks.py   (twinfer-code env; ~1 min, < 2 GB)
"""
import json, os
import pandas as pd

R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; N = f"{R}/analysis_data/hpsc_cross_correlation"
OUT = f"{N}/tf15_top2_allgene_picks_20261203"; os.makedirs(OUT, exist_ok=True)
EXCL = set(json.load(open(f"{R}/final_figure_data/real_data_analysis_and_melanoma/input_folder/exclusion_list_B.json"))["_union_all"])
LAMBERT = {l.strip().upper() for l in open("/gpfs/projects/b1255/yscher/Transcriptomic Distance/resources/reference/tf_catalogues/Lambert2018_TF_names_v_1.01.txt") if l.strip()}   # read only

A = pd.read_csv(f"{N}/tf15_allgene_targets_20261203/all_pairs.csv.gz", low_memory=False)
U = A[A.pass_stage1_15h & ~A.y.str.upper().isin(LAMBERT) & ~A.y.isin(EXCL)]
co = U.assign(k=U.s15_rho.abs()).sort_values(["x", "k"], ascending=[True, False]).groupby("x").head(2)
tw = U[U.tw15_z_rho_Delta.abs() > 1.96].assign(k=lambda t: t.tw15_z_rho_Delta.abs()).sort_values(["x", "k"], ascending=[True, False]).groupby("x").head(2)
assert len(co) == len(tw) == 30
key = set(zip(co.x, co.y)) | set(zip(tw.x, tw.y))
S = A[[(x, y) in key for x, y in zip(A.x, A.y)]].reset_index(drop=True)
assert len(S) == len(key) and (S.set == "TF with its target").all()
S.to_csv(f"{OUT}/all_pairs.csv.gz", index=False)
print("picked pairs", len(S), "| ChIP", int(S.chip.sum()), "| non-ChIP", int((~S.chip).sum()), "| h0 > 0 both", int(((S.h0_x > 0) & (S.h0_y > 0)).sum()),
      "| q_h0 <= 0.5 both", int(((S.q_h0_x <= 0.5) & (S.q_h0_y <= 0.5)).sum()))
