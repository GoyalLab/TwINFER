#!/usr/bin/env python3
"""GRNBoost2 or GENIE3 (arboreto) on the genes TwINFER tested in the endo2 direction pipeline. NOT FINAL.
Inputs : direction_pipeline/other_methods/inputs/expr_<run>.npz (other_methods_prepare_inputs.py; log1p CP10k, clone-labelled cells of yscher's min-4 calls).
Every gene is both a candidate regulator and a target, so each tested pair gets an importance in both directions. arboreto defaults (GRNBoost2: SGBM,
early stopping; GENIE3: random forest, 1000 trees, max_features sqrt), seed 666.
usage: other_methods_arboreto.py <grnboost2 | genie3> <T0 | T15 | ALL>      env NWORKERS (default 16), NTARGETS (first N targets: test)
       [2026-11-19] env GENES = gene-list file (e.g. inputs/genes_hfiltered.txt): run on those genes only, output suffix _<file stem without genes>;
       also writes importance_<run>[suffix].npz (dense regulator x target matrix, float32, genes in input order; 0 = no link).
Output: direction_pipeline/other_methods/<method>/links_<run>.csv.gz (TF = regulator, target, importance)
"""
import os, sys, time
import numpy as np, pandas as pd


def main():
    from dask.distributed import Client, LocalCluster
    from arboreto.core import create_graph, SGBM_KWARGS, RF_KWARGS, EARLY_STOP_WINDOW_LENGTH
    t0 = time.time(); METHOD, RUN = sys.argv[1], sys.argv[2]; NW, NT = int(os.environ.get("NWORKERS", "16")), os.environ.get("NTARGETS")
    # B = "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hPSC_2timepoint_endo_20261024/direction_pipeline/other_methods"; OUT = f"{B}/{METHOD}"; os.makedirs(OUT, exist_ok=True)   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
    # B = "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation/other_methods"; OUT = f"{B}/{METHOD}"; os.makedirs(OUT, exist_ok=True)   # [2026-11-19 replaced: env OMBASE / OMOUT for local tests]
    B = os.environ.get("OMBASE", "/gpfs/projects/b1255/hzhang/TwINFER_KA/analysis_data/hpsc_cross_correlation/other_methods"); OUT = f"{os.environ.get('OMOUT', B)}/{METHOD}"; os.makedirs(OUT, exist_ok=True)
    z = np.load(f"{B}/inputs/expr_{RUN}.npz", allow_pickle=True); X, genes = z["X"].astype(np.float32), list(z["genes"])
    GF = os.environ.get("GENES"); SUF = ""                         # [2026-11-19] optional gene subset
    if GF:
        keep = open(GF).read().split(); gi = {g: i for i, g in enumerate(genes)}; assert all(g in gi for g in keep), "gene list not in the input"
        X = X[:, [gi[g] for g in keep]]; genes = keep; SUF = "_" + os.path.basename(GF).replace(".txt", "").replace("genes_", "")
    targets = genes[:int(NT)] if NT else genes
    TS = os.environ.get("TSPLIT")   # [2026-11-24, user: "can it be made faster?"] "i,n": fit only targets genes[i::n] (every gene stays a candidate regulator); output files get _part<i>of<n>; combine = sum of the importance matrices (disjoint columns)
    if TS: ti, tn = (int(v) for v in TS.split(",")); targets = targets[ti::tn]; SUF += f"_part{ti}of{tn}"
    kind, kw, es = ("GBM", SGBM_KWARGS, EARLY_STOP_WINDOW_LENGTH) if METHOD == "grnboost2" else ("RF", RF_KWARGS, None)
    print(METHOD, RUN, "cells", X.shape[0], "genes", len(genes), "targets", len(targets), flush=True)
    cluster = LocalCluster(n_workers=NW, threads_per_worker=1, memory_limit="0", processes=True); client = Client(cluster)
    g = create_graph(X, genes, genes, kind, kw, client, target_genes=targets, early_stop_window_length=es, seed=666)
    L = client.compute(g, sync=True).sort_values("importance", ascending=False); client.close(); cluster.close()
    # fn = f"{OUT}/links_{RUN}{'_test' if NT else ''}.csv.gz"; L.to_csv(fn, index=False, compression="gzip")   # [2026-11-19 replaced: gene subset suffix + dense matrix]
    fn = f"{OUT}/links_{RUN}{SUF}{'_test' if NT else ''}.csv.gz"; L.to_csv(fn, index=False, compression="gzip")
    gi = {g: i for i, g in enumerate(genes)}; Im = np.zeros((len(genes), len(genes)), np.float32); Im[L.TF.map(gi).values, L.target.map(gi).values] = L.importance.values
    np.savez_compressed(f"{OUT}/importance_{RUN}{SUF}{'_test' if NT else ''}.npz", importance=Im, genes=np.array(genes))
    print("links", len(L), "->", fn, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":                                           # dask worker processes re-import this module
    main()
