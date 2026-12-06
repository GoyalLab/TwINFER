#!/usr/bin/env python3
"""Combine the chunk tasks of direction_pipeline_endo2.py (env CHUNK="i/n") into one run folder. NOT FINAL. [2026-11-22, user: "make this a short job by splitting"]
Reads <folder>/chunks/tested_pairs_chunkXXofNN.csv.gz (all NN must exist), concatenates them in chunk order (= the unsplit order), checks the stand-in tables of all
chunks are identical, then runs the pipeline's calls block VERBATIM (copied from direction_pipeline_endo2.py, section '# calls within set x stage level' to the end,
2026-11-22) -> <folder>/{tested_pairs.csv.gz, summary.csv, by_gene.csv, standins.csv, funnel.csv}. Per-pair statistics do not depend on the chunking: the re-pairing
RNG (seed 20261119) is used only in the draw loop, so every chunk draws the same permutations as one run (checked on a 2-TF test: identical to the unsplit run).
usage: direction_pipeline_endo2_combine_chunks.py <folder>     env DRAWS (as the chunk tasks; written to summary.csv)
"""
import glob, os, re, sys
import numpy as np, pandas as pd
from scipy.stats import norm
R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; sys.path.insert(0, f"{R}/code/TwINFER/package")
from twinfer.inference.covariance_decomposition_z_scores import benjamini_hochberg
import time
t00 = time.time(); P = lambda *a: print(f"[{time.time() - t00:.0f}s]", *a, flush=True)
OUT = sys.argv[1].rstrip("/"); CH = f"{OUT}/chunks"; FDR, ZD = .05, 1.96; DRAWS = int(os.environ.get("DRAWS", "20000"))
F = sorted(glob.glob(f"{CH}/tested_pairs_chunk*of*.csv.gz")); assert F, "no chunks"
CN = {int(re.search(r"of(\d+)\.csv", f).group(1)) for f in F}; assert len(CN) == 1, CN; CN = CN.pop()
assert [int(re.search(r"chunk(\d+)of", f).group(1)) for f in F] == list(range(CN)), f"missing chunks: {len(F)} of {CN}"
T = pd.concat([pd.read_csv(f) for f in F], ignore_index=True); P("chunks", CN, "tested pairs", len(T))
MTs = [pd.read_csv(f"{CH}/standins_chunk{i:02d}of{CN:02d}.csv") for i in range(CN)]
assert all(m.equals(MTs[0]) for m in MTs), "stand-in tables differ between chunks"; MT = MTs[0]; MT.to_csv(f"{OUT}/standins.csv", index=False)
fu = pd.read_csv(f"{CH}/funnel_chunk00of{CN:02d}.csv"); funnel = fu[~fu.step.str.startswith("chunk ")].to_dict("records")
funnel.append(dict(step=f"tested pairs (all {CN} chunks)", n=len(T), note=""))
M = 315   # clones at both times; checked against the funnel below
assert int(fu.loc[fu.step == "clones at both times (m)", "n"].iloc[0]) == M
for c in ("stage2",): T[c] = T[c].astype(bool)
for c in ("heritable_x", "heritable_y"): T[c] = T[c].astype(bool)
# ---------------- verbatim from direction_pipeline_endo2.py ----------------
# calls within set x stage level
LEVELS = {"Stage I": np.ones(len(T), bool), "Stage I + II": T.stage2.values}; calls = []
for lv, keep in LEVELS.items():                                  # (d): one BH per level over every tested pair, TF and all stand-in sets together (yscher)
    tag = "stage1" if lv == "Stage I" else "stage12"; nk = int(keep.sum()); q = benjamini_hochberg(np.nan_to_num(np.r_[T.p_dir_fw.values[keep], T.p_dir_rv.values[keep]], nan=1.))
    T.loc[keep, f"q_rep_fw_{tag}"], T.loc[keep, f"q_rep_rv_{tag}"] = q[:nk], q[nk:]
    for v_a in ("pkgfallback", "sandwich", "prod"):               # [2026-11-19] analytical variants, same joint BH
        q = benjamini_hochberg(np.nan_to_num(np.r_[T[f"p_dir_{v_a}_fw"].values[keep], T[f"p_dir_{v_a}_rv"].values[keep]], nan=1.))
        T.loc[keep, f"q_{v_a}_fw_{tag}"], T.loc[keep, f"q_{v_a}_rv_{tag}"] = q[:nk], q[nk:]
for lv, keep in LEVELS.items():
    for s_ in T.set.unique():
        m = (T.set.values == s_) & keep; n = int(m.sum())
        if n == 0: continue
        zf, zr = T.z_L_fw.values[m], T.z_L_rv.values[m]; q = benjamini_hochberg(np.nan_to_num(2 * norm.sf(np.abs(np.r_[zf, zr])), nan=1)); pf, pr = (q[:n] <= FDR) & (zf > 0), (q[n:] <= FDR) & (zr > 0)
        cL = np.select([pf & ~pr, pr & ~pf, pf & pr], ["first leads", "target leads", "both"], "none")
        qg = benjamini_hochberg(np.nan_to_num(2 * norm.sf(np.abs(T.z_gamma.values[m])), nan=1)); gm = T.gamma.values[m]
        cG = np.select([(qg <= FDR) & (gm > 0), (qg <= FDR) & (gm < 0)], ["first leads", "target leads"], "none")
        df_, dr_ = T.z_dir_fw.values[m] > ZD, T.z_dir_rv.values[m] > ZD; cD = np.select([df_ & ~dr_, dr_ & ~df_, df_ & dr_], ["first leads", "target leads", "both"], "none")
        dfc, drc = T.z_dir_fw_cov.values[m] > ZD, T.z_dir_rv_cov.values[m] > ZD; cDc = np.select([dfc & ~drc, drc & ~dfc, dfc & drc], ["first leads", "target leads", "both"], "none")
        tag = "stage1" if lv == "Stage I" else "stage12"
        rf, rr = T[f"q_rep_fw_{tag}"].values[m] <= FDR, T[f"q_rep_rv_{tag}"].values[m] <= FDR; cR = np.select([rf & ~rr, rr & ~rf, rf & rr], ["first leads", "target leads", "both"], "none")
        # for col, val in ((f"call_L_{tag}", cL), (f"call_gamma_{tag}", cG), (f"call_zdir_{tag}", cD), (f"call_zdir_cov_{tag}", cDc)): T.loc[m, col] = val   # [2026-11-19 replaced: + (d)]
        for col, val in ((f"call_L_{tag}", cL), (f"call_gamma_{tag}", cG), (f"call_zdir_{tag}", cD), (f"call_zdir_cov_{tag}", cDc), (f"call_repairing_{tag}", cR)): T.loc[m, col] = val
        cnt = lambda c, v: int((c == v).sum())
        calls.append(dict(level=lv, set=s_, pairs=n, first_genes=int(T.x[m].nunique()), clones_both_times=M,
                          L_first=cnt(cL, "first leads"), L_target=cnt(cL, "target leads"), L_both=cnt(cL, "both"),
                          gamma_first=cnt(cG, "first leads"), gamma_target=cnt(cG, "target leads"),
                          zdir_first=cnt(cD, "first leads"), zdir_target=cnt(cD, "target leads"), zdir_both=cnt(cD, "both"),
                          zdir_cov_first=cnt(cDc, "first leads"), zdir_cov_target=cnt(cDc, "target leads"), pct_gamma_positive=100 * (gm > 0).mean(),
                          # [2026-11-19] (d) yscher's re-pairing test; x -> y and y -> x counted as yscher does (a pair passing both counts in both)
                          repairing_first=int(rf.sum()), repairing_target=int(rr.sum()), repairing_both=cnt(cR, "both"), draws=DRAWS))
Sm = pd.DataFrame(calls); Sm.to_csv(f"{OUT}/summary.csv", index=False); pd.DataFrame(funnel).to_csv(f"{OUT}/funnel.csv", index=False)
T.to_csv(f"{OUT}/tested_pairs.csv.gz", index=False, compression="gzip")
cc = [c for c in T.columns if c.startswith("call_")]
G = T.groupby(["set", "x"], sort=False).agg(replaces_TF=("replaces_TF", "first"), pairs=("y", "size"), stage2_pairs=("stage2", "sum"),
                                          **{f"{c}_{w}": (c, (lambda v, w=w: int((v == w).sum()))) for c in cc for w in ("first leads", "target leads")}).reset_index()
G.to_csv(f"{OUT}/by_gene.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(Sm.round(1).to_string(index=False))
print(MT[["scheme", "TF", "standin", "TF_h0", "standin_h0", "TF_change", "standin_change"]].round(2).to_string(index=False))
print(f"z_dir with vs without covariance: max |diff| fw {np.nanmax(np.abs(T.z_dir_fw - T.z_dir_fw_cov)):.3f}, rv {np.nanmax(np.abs(T.z_dir_rv - T.z_dir_rv_cov)):.3f}"); P("done")

