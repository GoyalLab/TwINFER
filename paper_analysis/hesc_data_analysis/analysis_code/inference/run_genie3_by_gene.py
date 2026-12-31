#!/usr/bin/env python3
"""GENIE3 (arboreto) with jitter, one target gene at a time; every gene is a candidate regulator, every finished target is saved at once.

Settings : as run_arboreto.py genie3 --jitter 1e-5 1e-3: arboreto defaults (random forest, 1,000 trees, max_features sqrt), seed 666, jitter seed 3. The trees
           of one target are grown on all cores; the result does not depend on the number of cores.
Targets  : the genes with heritability > 0 at 0 h (the comparisons with ChIP-Atlas edges use no others), or --genes. Targets that are already saved are skipped, so
           a task that ran out of time is simply submitted again.
Inputs   : analysis_data/inference/<dataset>/inputs/expr.npz, analysis_data/inference/gene_heritability.csv
Outputs  : analysis_data/inference/<dataset>/genie3_jitter/targets/<gene number>.npy (importance of every regulator for one target);
           --combine joins them into genie3_jitter/importance.npz (regulator x target; columns of genes that are not targets are 0).
Usage    : python3 run_genie3_by_gene.py --part I N | --combine | --genes A B [--trees K --out FOLDER]
Requires : arboreto (the pyscenic environment)."""
# %% Imports
import argparse, os, time
from pathlib import Path
import numpy as np, pandas as pd

# %% Settings
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", Path(__file__).resolve().parents[5]))
INFERENCE = ROOT / "final_figure_data/hesc_data_analysis/analysis_data/inference"
JITTER, JITTER_SEED, SEED = (1e-5, 1e-3), 3, 666


# %% Functions
def main():
    """Command line: fit one part of the targets (or the genes named), or combine the saved targets."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", choices=["refit", "all_genes"], default="all_genes")
    ap.add_argument("--part", type=int, nargs=2); ap.add_argument("--genes", nargs="+"); ap.add_argument("--combine", action="store_true")
    ap.add_argument("--trees", type=int, default=1000); ap.add_argument("--cpus", type=int, default=16); ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or INFERENCE / a.dataset / "genie3_jitter"; (out / "targets").mkdir(parents=True, exist_ok=True)
    assert a.trees == 1000 or a.out, "a test with fewer trees needs its own --out folder"
    z = np.load(INFERENCE / a.dataset / "inputs/expr.npz", allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    h = pd.read_csv(INFERENCE / "gene_heritability.csv", index_col="gene").h0.reindex(genes)
    assert h.notna().all()
    targets = a.genes or [g for g in genes if h[g] > 0]
    number = {g: i for i, g in enumerate(genes)}
    file = lambda g: out / "targets" / f"{number[g]:05d}.npy"
    if a.combine:
        missing = [g for g in targets if not file(g).exists()]
        assert not missing, f"{len(missing)} targets are not fitted yet, e.g. {missing[:5]}"
        m = np.zeros((len(genes), len(genes)), np.float32)
        for g in targets:
            m[:, number[g]] = np.load(file(g))
        assert np.isfinite(m).all() and (np.diag(m) == 0).all()
        np.savez_compressed(out / "importance.npz", importance=m, genes=np.array(genes))
        print("combined", len(targets), "targets of", len(genes), "genes"); return
    from arboreto.core import RF_KWARGS, infer_partial_network, to_tf_matrix
    if a.part: targets = targets[a.part[0]::a.part[1]]
    X = z["X"].astype(np.float32)
    X = (X + np.random.default_rng(JITTER_SEED).uniform(*JITTER, X.shape)).astype(np.float32)
    regulators, names = to_tf_matrix(X, genes, set(genes))
    settings = {**RF_KWARGS, "n_estimators": a.trees, "n_jobs": a.cpus}
    for n, g in enumerate(targets, 1):
        if file(g).exists(): print(g, "already saved", flush=True); continue
        t = time.time()
        links = infer_partial_network("RF", settings, regulators, names, g, X[:, number[g]], seed=SEED)
        assert links is not None and len(links), f"no fit for {g}"
        w = np.zeros(len(genes), np.float32); w[links.TF.map(number).values] = links.importance.values
        part = file(g).with_suffix(f".{os.getpid()}.tmp")
        with open(part, "wb") as f: np.save(f, w)
        os.replace(part, file(g))                                             # a file with its final name is always complete
        print(f"{n}/{len(targets)} {g} {(time.time() - t) / 60:.1f} min", flush=True)


# %% Main
if __name__ == "__main__":
    main()
