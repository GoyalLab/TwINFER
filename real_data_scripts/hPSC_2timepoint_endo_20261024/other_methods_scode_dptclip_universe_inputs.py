#!/usr/bin/env python3
"""SCODE input on the ENTIRE gene universe (no Stage I / heritability gene set) with raw DPT (outliers clipped) as time. NOT FINAL.
[2026-11-25, user: 'if you are rerunning it, run it on the entire universe - not even stage I filtered'] Genes = every gene of expr_ALL.npz (8,676 = the project's gene universe, the same matrix every other
method used; the h5ad has more genes), pooled 0 h + 15 h cells (9,946), expression as in scode_ALL_dpt_any005. Time = min(DPT, 0.3) / 0.3 (47 cells with DPT > 0.3 clipped; raw spacing kept).
usage: ... [TEST n]  TEST n = first n genes only (timing test), output folder suffix _test<n>
Output: other_methods/inputs/scode_ALL_dptclip_universe[_test<n>]/{expr.tsv (genes x cells, no header), time.tsv, genes.txt}"""
import os, sys, numpy as np, pandas as pd
N = "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation/other_methods/inputs"; NT = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "TEST" else None
O = f"{N}/scode_ALL_dptclip_universe" + (f"_test{NT}" if NT else ""); os.makedirs(O, exist_ok=True)
Z = np.load(f"{N}/expr_ALL.npz", allow_pickle=True); X, G, cells = Z["X"], [str(g) for g in Z["genes"]], Z["cells"].astype(str); C = pd.read_csv(f"{N}/cells.csv"); assert (C.cell.values == cells).all() and C.dpt.notna().all()
if NT: X, G = X[:, :NT], G[:NT]
t = np.minimum(C.dpt.values, 0.3) / 0.3; assert abs(t.max() - 1) < 1e-12; pd.DataFrame({"cell": cells, "t": t}).to_csv(f"{O}/time.tsv", sep="\t", header=False, index=False); open(f"{O}/genes.txt", "w").write("\n".join(G) + "\n")
ref = pd.read_csv(f"{N}/scode_ALL_dpt_any005/expr.tsv", sep="\t", header=None, nrows=2).values; gi = {g: i for i, g in enumerate(G)}; g0 = open(f"{N}/scode_ALL_dpt_any005/genes.txt").read().split()[:2]
if all(g in gi for g in g0): assert np.allclose(X[:, [gi[g] for g in g0]].T, ref, rtol=1e-6), "expr differs from the 282-gene input"
with open(f"{O}/expr.tsv", "w") as f:
    for i in range(0, X.shape[1], 500): pd.DataFrame(X[:, i:i + 500].T).to_csv(f, sep="\t", header=False, index=False, float_format="%.8g")
print("wrote", O, "genes", X.shape[1], "cells", X.shape[0], os.path.getsize(f"{O}/expr.tsv") // 1_000_000, "MB")
