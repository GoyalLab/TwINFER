#!/usr/bin/env python3
"""SCODE as its authors ran it (Matsumoto et al. 2017, section 3.1): 100 fits on training cells, mean A of the 50 fits with the smallest error on held-out cells.

split    : 1,000 random cells are held out. SCODE.R divides the time by its maximum, so both parts must contain a cell with time 1 (checked).
fit      : independent fits of the authors' SCODE.R (benchmarks/beeline/beeline_core/Algorithms/SCODE) on the training cells; fit r starts from
           set.seed(1000 * z + r). Finished fits are skipped, so a stopped job can be submitted again.
average  : error of every fit on the held-out cells, then the mean of A = W B pinv(W) over the best fits.
           A[i, j] = effect of gene j on gene i, gene order of inputs/scode/genes.txt.
Settings : settings.json, "scode".
Inputs   : analysis_data/inference/<dataset>/inputs/scode/{expr.tsv, time.tsv, genes.txt} (refit_inputs.py; all_gene_inputs.py --scode)
Outputs  : analysis_data/inference/<dataset>/scode/{split/, z<z>/run<r>/{W.txt, B.txt, RSS.txt}, fits.csv, meanA.txt}
Usage    : python3 scode_fits.py split|fit|average --dataset refit|all_genes [--task I --tasks N]      Requires Rscript with the package MASS."""
# %% Imports
import argparse, json, os, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from common import OUT

# %% Settings
S = json.loads((Path(__file__).resolve().parent / "settings.json").read_text())["scode"]
CODE = Path(__file__).resolve().parents[3] / "benchmarks/beeline/beeline_core/Algorithms/SCODE"
CORES = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))


# %% Functions
def split(inputs, out):
    """Write the training and the held-out cells as two pairs of expression and time files."""
    x = pd.read_csv(inputs / "expr.tsv", sep="\t", header=None, dtype=np.float32).values
    time = pd.read_csv(inputs / "time.tsv", sep="\t", header=None)
    assert x.shape[1] == len(time)
    order = np.random.default_rng(S["split_seed"]).permutation(len(time))
    parts = {"test": np.sort(order[:S["test_cells"]]), "train": np.sort(order[S["test_cells"]:])}
    out.mkdir(parents=True, exist_ok=True)
    for name, cells in parts.items():
        assert time[1].iloc[cells].max() == 1, f"{name} has no cell with time 1"
        pd.DataFrame(x[:, cells]).to_csv(out / f"{name}_expr.tsv", sep="\t", header=False, index=False)
        time.iloc[cells].to_csv(out / f"{name}_time.tsv", sep="\t", header=False, index=False)
    print(x.shape[0], "genes |", len(parts["train"]), "training and", len(parts["test"]), "held-out cells ->", out)


def one_fit(split_folder, final, z, run, n_genes, n_cells):
    """One fit of SCODE.R; returns None or the error message."""
    if (final / "RSS.txt").exists():
        return None
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        work = Path(tmp) / "fit"
        command = ["Rscript", "-e", f"set.seed({1000 * z + run}); source('SCODE.R')", split_folder / "train_expr.tsv", split_folder / "train_time.tsv",
                   work, n_genes, z, n_cells, S["iterations"]]
        r = subprocess.run([str(c) for c in command], cwd=CODE, capture_output=True, text=True)
        if r.returncode or not (work / "B.txt").exists():
            return f"z {z} run {run}: {r.stderr[-600:]}"
        final.mkdir(parents=True, exist_ok=True)
        for f in ("W.txt", "B.txt", "RSS.txt"):                        # A.txt is not kept (large); RSS.txt last = the fit is complete
            shutil.copy(work / f, final / f)


def fit(split_folder, out, task, tasks):
    """The fits of one task, as many at a time as the job has cores."""
    n_genes, n_cells = sum(1 for _ in open(split_folder / "train_expr.tsv")), sum(1 for _ in open(split_folder / "train_time.tsv"))
    mine = range(1, S["runs"] + 1)[task::tasks]
    print(f"task {task} of {tasks}: {len(mine)} fits, {CORES} at a time", flush=True)
    with ThreadPoolExecutor(CORES) as pool:
        failed = [m for m in pool.map(lambda r: one_fit(split_folder, out / f"run{r}", S["z"], r, n_genes, n_cells), mine) if m]
    sys.exit("\n".join(failed) if failed else 0)


def average(split_folder, out, final):
    """Rank the fits by their error on the held-out cells and write the mean A of the best ones."""
    x = pd.read_csv(split_folder / "test_expr.tsv", sep="\t", header=None).values
    t = pd.read_csv(split_folder / "test_time.tsv", sep="\t", header=None)[1].values
    rows, fits = [], {}
    for r in range(1, S["runs"] + 1):
        w, b = np.loadtxt(out / f"run{r}/W.txt"), np.diag(np.loadtxt(out / f"run{r}/B.txt"))
        fits[r] = w, b
        rows.append((r, float((out / f"run{r}/RSS.txt").read_text()), ((x - w @ np.exp(np.outer(b, t / t.max()))) ** 2).sum()))
    table = pd.DataFrame(rows, columns=["run", "train_RSS", "test_RSS"])
    best = table.nsmallest(S["best_runs"], "test_RSS").run
    table.assign(z=S["z"], used=table.run.isin(best)).to_csv(final / "fits.csv", index=False)
    wb, v = [fits[r][0] * fits[r][1] for r in best], [np.linalg.pinv(fits[r][0]) for r in best]
    a = np.hstack(wb) @ np.vstack(v) / len(best)
    assert a.shape == (len(x), len(x)) and np.isfinite(a).all()
    (final / "meanA_float32.npy").unlink(missing_ok=True)              # link_inputs.py makes it again from the new meanA.txt
    with open(final / "meanA.txt", "w") as f:
        for i in range(0, len(a), 500):
            pd.DataFrame(a[i:i + 500]).to_csv(f, sep="\t", header=False, index=False, float_format="%.8g")
    print("mean A of", len(best), "of", len(table), "fits ->", final / "meanA.txt")


# %% Main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["split", "fit", "average"])
    ap.add_argument("--dataset", choices=["refit", "all_genes"], default="refit")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--tasks", type=int, default=1)
    a = ap.parse_args()
    folder = OUT / a.dataset / "scode"
    runs = folder / f"z{S['z']}"
    if a.step == "split":
        split(OUT / a.dataset / "inputs/scode", folder / "split")
    elif a.step == "fit":
        fit(folder / "split", runs, a.task, a.tasks)
    else:
        average(folder / "split", runs, folder)
