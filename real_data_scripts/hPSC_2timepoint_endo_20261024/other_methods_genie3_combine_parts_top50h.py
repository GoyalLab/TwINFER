#!/usr/bin/env python3
"""Combine the 20 GENIE3 top-50 % refit parts (run_genie3_top50h_noh_stage1.sbatch) into one importance matrix. NOT FINAL. [2026-12-02, user: "run a refit for genie3 and scode"]
Copy of other_methods_genie3_combine_parts.py for this fit. Checks: all parts present, same gene list (= inputs/genes_top50h_noh_stage1.txt and = the GRNBoost2 refit), part i non-zero
only in target columns genes[i::20], each column owned by one part. Combine = sum.
Output: other_methods/fit_top50h_noh_stage1/genie3/importance_ALL_top50h_noh_stage1.npz (importance float32, genes)
Usage : python other_methods_genie3_combine_parts_top50h.py [NP]   (NP = number of parts, default 20; a smaller test split can be combined with its own NP)"""
import sys, numpy as np
R = "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation/other_methods"; D = f"{R}/fit_top50h_noh_stage1/genie3"; NP = int(sys.argv[1]) if len(sys.argv) > 1 else 20
genes = open(f"{R}/inputs/genes_top50h_noh_stage1.txt").read().split(); n = len(genes)
assert list(np.load(f"{R}/fit_top50h_noh_stage1/grnboost2/importance_ALL_top50h_noh_stage1.npz", allow_pickle=True)["genes"]) == genes, "gene list differs from the GRNBoost2 refit"
I = np.zeros((n, n), np.float32); owner = np.full(n, -1)
for i in range(NP):
    Z = np.load(f"{D}/importance_ALL_top50h_noh_stage1_part{i}of{NP}.npz", allow_pickle=True); assert list(Z["genes"]) == genes, f"part {i}: gene list differs"
    Ip = Z["importance"]; nz = np.flatnonzero(Ip.sum(0)); mine = np.arange(i, n, NP)
    assert np.isin(nz, mine).all(), f"part {i}: non-zero columns outside genes[{i}::{NP}]"
    assert (owner[mine] == -1).all(); owner[mine] = i; I += Ip
    print(f"part {i}: {len(nz)} of {len(mine)} target columns non-zero", flush=True)
assert (owner >= 0).all(), "a target column belongs to no part"
print("target columns with all-zero importance:", int((I.sum(0) == 0).sum()), "of", n)
np.savez_compressed(f"{D}/importance_ALL_top50h_noh_stage1.npz", importance=I, genes=np.array(genes)); print("wrote", f"{D}/importance_ALL_top50h_noh_stage1.npz")
