#!/usr/bin/env python3
"""SCODE input for the top-50 % heritable refit: the 2,164 genes of the GRNBoost2 refit (inputs/genes_top50h_noh_stage1.txt = TFs + targets of the 15,986 Stage I ChIP pairs with
h0 >= gene median 0.045 in both genes), pooled 0 h + 15 h cells (9,946), clipped DPT time. NOT FINAL.
[2026-12-02, user: "run a refit for genie3 and scode"] Copy of other_methods_scode_dptclip_universe_inputs.py; only the gene subset differs (expression and time identical to the universe input,
checked against its expr.tsv rows).
usage: ... [TEST n]  TEST n = first n genes of the list only (local test), output folder suffix _test<n>
Output: other_methods/inputs/scode_ALL_dptclip_top50h[_test<n>]/{expr.tsv (genes x cells, no header), time.tsv, genes.txt}"""
import os, sys, numpy as np, pandas as pd
N = "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation/other_methods/inputs"; NT = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "TEST" else None
O = f"{N}/scode_ALL_dptclip_top50h" + (f"_test{NT}" if NT else ""); os.makedirs(O, exist_ok=True)
Z = np.load(f"{N}/expr_ALL.npz", allow_pickle=True); X, G, cells = Z["X"], [str(g) for g in Z["genes"]], Z["cells"].astype(str); C = pd.read_csv(f"{N}/cells.csv"); assert (C.cell.values == cells).all() and C.dpt.notna().all()
keep = open(f"{N}/genes_top50h_noh_stage1.txt").read().split(); gi = {g: i for i, g in enumerate(G)}; assert all(g in gi for g in keep), "gene list not in expr_ALL"
if NT: keep = keep[:NT]
X = X[:, [gi[g] for g in keep]]
t = np.minimum(C.dpt.values, 0.3) / 0.3; assert abs(t.max() - 1) < 1e-12; pd.DataFrame({"cell": cells, "t": t}).to_csv(f"{O}/time.tsv", sep="\t", header=False, index=False); open(f"{O}/genes.txt", "w").write("\n".join(keep) + "\n")
U = f"{N}/scode_ALL_dptclip_universe"; ug = open(f"{U}/genes.txt").read().split(); ui = {g: i for i, g in enumerate(ug)}
ref = pd.read_csv(f"{U}/expr.tsv", sep="\t", header=None, nrows=max(ui[g] for g in keep[:3]) + 1).values
assert np.allclose(X[:, :3].T, ref[[ui[g] for g in keep[:3]]], rtol=1e-6), "expr differs from the universe input"
assert np.allclose(pd.read_csv(f"{U}/time.tsv", sep="\t", header=None)[1].values, t, rtol=0, atol=1e-12), "time differs from the universe input"   # float rounding (max 1e-16)
with open(f"{O}/expr.tsv", "w") as f:
    for i in range(0, X.shape[1], 500): pd.DataFrame(X[:, i:i + 500].T).to_csv(f, sep="\t", header=False, index=False, float_format="%.8g")
print("wrote", O, "genes", X.shape[1], "cells", X.shape[0], os.path.getsize(f"{O}/expr.tsv") // 1_000_000, "MB")
