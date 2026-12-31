#!/usr/bin/env python3
"""GRNBoost2 or GENIE3 (arboreto) on the upper-half heritable genes or on all genes; every gene is a candidate regulator and a target.

Settings : arboreto defaults (GRNBoost2: gradient boosting with early stopping; GENIE3: random forest, 1,000 trees, max_features sqrt), seed 666.
           --jitter LOW HIGH adds a random number between LOW and HIGH to every value (seed 3), so that equal values, mostly zeros, are no longer tied. The output folder
           is then <method>_jitter.
Inputs   : analysis_data/inference/<dataset>/inputs/expr.npz; dataset = refit (refit_inputs.py, default) or all_genes (all_gene_inputs.py).
Outputs  : analysis_data/inference/<dataset>/<method>/importance[_partIofN].npz (regulator x target); --combine N sums the N parts into importance.npz.
Usage    : python3 run_arboreto.py grnboost2|genie3 [--part I N] [--combine N] [--test-targets K --out FOLDER]
Requires : arboreto, dask (the pyscenic environment); about 16 GB on 16 cores."""
# %% Imports
import argparse, os, time
from pathlib import Path
import numpy as np

# %% Settings
HERE = Path(__file__).resolve()
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", HERE.parents[6]))
JITTER_SEED = 3
INFERENCE = ROOT / "final_figure_data/hesc_data_analysis/analysis_data/inference"


# %% Functions
def main():
    """Command line: run GRNBoost2 or GENIE3 (arboreto) on a dataset, optionally one part of the targets, or combine the parts into one importance file."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("method", choices=["grnboost2", "genie3"])
    ap.add_argument("--dataset", choices=["refit", "all_genes"], default="refit")
    ap.add_argument("--part", type=int, nargs=2); ap.add_argument("--combine", type=int)
    ap.add_argument("--test-targets", type=int); ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--jitter", type=float, nargs=2, metavar=("LOW", "HIGH"))
    a = ap.parse_args()
    data = INFERENCE / a.dataset
    out = (a.out or data) / (a.method + ("_jitter" if a.jitter else "")); out.mkdir(parents=True, exist_ok=True)
    z = np.load(data / "inputs/expr.npz", allow_pickle=True)
    X, genes = z["X"].astype(np.float32), [str(g) for g in z["genes"]]
    if a.jitter: X = (X + np.random.default_rng(JITTER_SEED).uniform(*a.jitter, X.shape)).astype(np.float32)
    if a.combine:
        total = np.zeros((len(genes), len(genes)), np.float32)
        for i in range(a.combine):
            p = np.load(out / f"importance_part{i}of{a.combine}.npz", allow_pickle=True)
            assert [str(g) for g in p["genes"]] == genes
            cols = np.flatnonzero(p["importance"].sum(0))
            assert np.isin(cols, np.arange(i, len(genes), a.combine)).all()
            total += p["importance"]
        np.savez_compressed(out / "importance.npz", importance=total, genes=np.array(genes))
        print("combined", a.combine, "parts | targets without any link:", int((total.sum(0) == 0).sum())); return
    from dask.distributed import Client, LocalCluster
    from arboreto.core import create_graph, SGBM_KWARGS, RF_KWARGS, EARLY_STOP_WINDOW_LENGTH
    targets, suffix = genes, ""
    if a.part: targets, suffix = genes[a.part[0]::a.part[1]], f"_part{a.part[0]}of{a.part[1]}"
    if a.test_targets: targets, suffix = targets[:a.test_targets], suffix + "_test"
    kind, kw, stop = ("GBM", SGBM_KWARGS, EARLY_STOP_WINDOW_LENGTH) if a.method == "grnboost2" else ("RF", RF_KWARGS, None)
    t0 = time.time()
    cluster = LocalCluster(n_workers=a.workers, threads_per_worker=1, memory_limit="0", processes=True); client = Client(cluster)
    graph = create_graph(X, genes, genes, kind, kw, client, target_genes=targets, early_stop_window_length=stop, seed=666)
    links = client.compute(graph, sync=True).sort_values("importance", ascending=False); client.close(); cluster.close()
    index = {g: i for i, g in enumerate(genes)}
    m = np.zeros((len(genes), len(genes)), np.float32); m[links.TF.map(index).values, links.target.map(index).values] = links.importance.values
    np.savez_compressed(out / f"importance{suffix}.npz", importance=m, genes=np.array(genes))
    print(a.method, "genes", len(genes), "targets", len(targets), "links", len(links), f"{time.time() - t0:.0f} s")


# %% Main
if __name__ == "__main__":
    main()
