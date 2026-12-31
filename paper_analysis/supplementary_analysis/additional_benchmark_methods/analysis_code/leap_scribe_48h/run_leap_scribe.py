#!/usr/bin/env python3
"""Run LEAP and SCRIBE (delay 5 cells; SCRIBE_1h: 500 cells) on the 48-hour inputs with the authors' own
packages (run_leap.R, run_scribe.R). Settings: settings.json.
Cells are ordered by measurement time, random order within a time (settings: seed). Gene1 = the earlier gene
(regulator), Gene2 = the later gene (target), in both methods.
Output : outputs/<design>/<network>/replicate<k>/{LEAP,SCRIBE,SCRIBE_1h}/rankedEdges.csv   (EdgeWeight =
         |Correlation| for LEAP, cRDI - its lowest value for SCRIBE, raw value in the column cRDI) and
         time.txt
Usage  : python3 run_leap_scribe.py <task> <n_tasks> [--only TEXT] [--limit N]
Finished fits are skipped, so a stopped task can be resubmitted. Fits at a time = cores of the job
(SLURM_CPUS_PER_TASK)."""

import argparse
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from paper_analysis.benchmarks.analysis_code.read_settings import read_json_settings

S = read_json_settings(Path(__file__).resolve().parent / "settings.json")
HERE = Path(__file__).resolve().parent
OUT = Path(S["output"])
CORES = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))


def fits():
    """(design, network, replicate folder, method), largest inputs first."""
    out = []
    for design, root in S["designs"].items():
        for truth in sorted(Path(root).rglob("GroundTruthNetwork.csv")):
            for k in S["replicates"]:
                f = truth.parent / f"replicate{k}"
                size = (f / "ExpressionData.csv").stat().st_size
                out += [
                    (size, design, str(truth.parent.relative_to(root)), f, m)
                    for m in ("LEAP", "SCRIBE", "SCRIBE_1h")
                ]
    return [x[1:] for x in sorted(out, key=lambda x: (-x[0], x[1], x[2], x[3].name, x[4]))]


def fit(job):
    """One method on one dataset; returns an error text or None."""
    design, network, folder, method = job
    out = OUT / design / network / folder.name / method
    if (out / "rankedEdges.csv").exists():
        return None
    try:
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            tmp = Path(tmp)
            x = pd.read_csv(folder / "ExpressionData.csv", index_col=0)
            pt = pd.read_csv(folder / "PseudoTime.csv", index_col=0)
            assert pt.shape[1] == 1 and set(pt.index) == set(x.columns)
            rng = np.random.default_rng(S["seed"] + int(folder.name.removeprefix("replicate")))
            pt = pt.iloc[rng.permutation(len(pt))].sort_values(pt.columns[0], kind="stable")
            x = x[pt.index]
            x.to_csv(tmp / "expr.csv")
            env = {k: v for k, v in os.environ.items() if k != "R_LIBS_USER"}
            if method == "LEAP":
                cmd = [
                    "Rscript",
                    str(HERE / "run_leap.R"),
                    S["leap"]["library"],
                    str(tmp / "expr.csv"),
                    str(S["leap"]["max_lag_prop"]),
                    str(tmp / "out.txt"),
                ]
            else:
                pt.columns = ["Pseudotime"]
                pt.to_csv(tmp / "cells.csv")
                cmd = [
                    S["scribe"]["scribe_rscript"],
                    str(HERE / "run_scribe.R"),
                    S["scribe"]["library"],
                    str(tmp / "expr.csv"),
                    str(tmp / "cells.csv"),
                    str(S["scribe"]["delay"][method]),
                    str(tmp / "out.txt"),
                    str(S["scribe"]["cores_above_15_genes"] if len(x) > 15 else 1),
                ]
            r = subprocess.run(
                ["/usr/bin/time", "-v", "-o", str(tmp / "time.txt"), *cmd],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
            )
            if r.returncode or not (tmp / "out.txt").exists():
                raise RuntimeError(r.stderr[-600:])
            e = pd.read_csv(tmp / "out.txt", sep="\t")
            # cRDI can be negative and the scoring takes |EdgeWeight|, which would reverse the order
            e.insert(2, "EdgeWeight", e.Correlation.abs() if method == "LEAP" else e.cRDI - e.cRDI.min())
            e = e.sort_values("EdgeWeight", ascending=False, kind="stable")
            g = set(x.index)
            assert (
                len(e) == len(g) * (len(g) - 1)
                and set(e.Gene1) == g
                and not e.duplicated(["Gene1", "Gene2"]).any()
                and np.isfinite(e.EdgeWeight).all()
            ), f"{len(e)} pairs, {e.EdgeWeight.isna().sum()} without a value"
            out.mkdir(parents=True, exist_ok=True)
            (out / "time.txt").write_text((tmp / "time.txt").read_text())
            e.to_csv(out / "rankedEdges.tmp", sep="\t", index=False)
            os.replace(out / "rankedEdges.tmp", out / "rankedEdges.csv")
    except Exception as err:
        return f"{method} {design} {network} {folder.name}: {err!r}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", type=int)
    ap.add_argument("n_tasks", type=int)
    ap.add_argument("--only")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    jobs = [j for j in fits() if not a.only or a.only in "/".join([j[0], j[1], j[2].name, j[3]])]
    mine = jobs[a.task :: a.n_tasks][: a.limit]
    print(f"task {a.task} of {a.n_tasks}: {len(mine)} of {len(jobs)} fits, {CORES} at a time", flush=True)
    with ThreadPoolExecutor(CORES) as pool:
        bad = [m for m in pool.map(fit, mine) if m]
    print(f"{len(mine) - len(bad)} ok, {len(bad)} failed", *bad, sep="\n", flush=True)
    sys.exit(bool(bad))
