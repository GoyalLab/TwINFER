#!/usr/bin/env python3
"""Combine the 60 GENIE3 all-gene part fits into one importance matrix. NOT FINAL. [2026-11-26, user: "add it to the plot along with genie3"]
Input  : analysis_data/hpsc_cross_correlation/other_methods/genie3_allgenes_universe/genie3/importance_ALL_part<i>of60.npz (run_genie3_allgenes_universe*.sbatch,
         other_methods_arboreto.py genie3 ALL with TSPLIT=i,60: targets genes[i::60], every gene a candidate regulator; float32 8,676 x 8,676, rows = regulators,
         columns = targets).
Combine: sum of the 60 matrices. Checks: all 60 parts present, same gene list in every part (and = GRNBoost2's importance_ALL.npz), part i has non-zero columns only
         in genes[i::60] (disjoint), and every target column is filled by exactly one part.
Output : .../genie3_allgenes_universe/genie3/importance_ALL_combined.npz (importance float32, genes)
Usage  : python other_methods_genie3_combine_parts.py      Requires: numpy. Memory ~1 GB (one part at a time)."""
import numpy as np

R = "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation/other_methods"; D = f"{R}/genie3_allgenes_universe/genie3"; NP = 60
genes = list(np.load(f"{R}/grnboost2/importance_ALL.npz", allow_pickle=True)["genes"]); n = len(genes)
I = np.zeros((n, n), np.float32); owner = np.full(n, -1)
for i in range(NP):
    Z = np.load(f"{D}/importance_ALL_part{i}of{NP}.npz", allow_pickle=True); assert list(Z["genes"]) == genes, f"part {i}: gene list differs"
    Ip = Z["importance"]; nz = np.flatnonzero(Ip.sum(0)); mine = np.arange(i, n, NP)
    assert np.isin(nz, mine).all(), f"part {i}: non-zero columns outside genes[{i}::{NP}]"
    assert (owner[mine] == -1).all(); owner[mine] = i; I += Ip
    print(f"part {i}: {len(nz)} of {len(mine)} target columns non-zero", flush=True)
assert (owner >= 0).all(), "a target column belongs to no part"
print("target columns with all-zero importance:", int((I.sum(0) == 0).sum()), "of", n)
np.savez_compressed(f"{D}/importance_ALL_combined.npz", importance=I, genes=np.array(genes)); print("wrote", f"{D}/importance_ALL_combined.npz")
