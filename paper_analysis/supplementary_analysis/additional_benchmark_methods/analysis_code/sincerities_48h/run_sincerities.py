#!/usr/bin/env python3
"""SINCERITIES on every network and replicate of settings.json.
Output : outputs/<design>/<network>/replicate<k>/SINCERITIES/rankedEdges.csv (Gene1 = regulator, Gene2 =
         target, EdgeWeight = |weight|, Weight = signed weight)
Usage  : python3 run_sincerities.py [--only TEXT] [--output DIR]
         (Rscript on the PATH; SLURM_CPUS_PER_TASK fits at a time)
Finished fits are skipped."""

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

HERE = Path(__file__).resolve().parent
S = read_json_settings(HERE / "settings.json")


def fit(job):
    """Run SINCERITIES on one simulation and write its ranked edges; returns None, or the output folder if it
    failed."""
    folder, out = job
    try:
        x = pd.read_csv(folder / "ExpressionData.csv", index_col=0)
        t = pd.read_csv(folder / "PseudoTime.csv", index_col=0)
        assert t.shape[1] == 1 and set(t.index) == set(x.columns)
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
            x.T.assign(Time=t.iloc[:, 0]).to_csv(f"{d}/cells.csv", index=False)
            r = subprocess.run(
                [
                    "Rscript",
                    str(HERE / "run_sincerities.R"),
                    S["r_library"],
                    f"{d}/cells.csv",
                    *(str(S[k]) for k in ("distance", "method", "noDIAG", "SIGN")),
                    f"{d}/W.csv",
                ],
                cwd=S["code_dir"],
                capture_output=True,
                text=True,
            )
            if r.returncode:
                raise RuntimeError(r.stderr[-600:])
            W = pd.read_csv(f"{d}/W.csv", index_col=0)
        assert list(W.index) == list(W.columns) == list(x.index) and np.isfinite(W.values).all()
        n = len(W)
        i, j = np.where(~np.eye(n, dtype=bool))
        g = W.index.values
        e = pd.DataFrame(
            dict(Gene1=g[i], Gene2=g[j], EdgeWeight=np.abs(W.values[i, j]), Weight=W.values[i, j])
        ).sort_values("EdgeWeight", ascending=False, kind="stable")
        out.mkdir(parents=True, exist_ok=True)
        e.to_csv(out / "rankedEdges.tmp", sep="\t", index=False)
        os.replace(out / "rankedEdges.tmp", out / "rankedEdges.csv")
        print("ok", out, f"nonzero {(e.EdgeWeight > 0).sum()} of {len(e)}", flush=True)
        return None
    except Exception as err:
        print("FAILED", out, repr(err), flush=True)
        return str(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--output", default=S["output"])
    a = ap.parse_args()
    jobs = []
    for design, path in S["designs"].items():
        for truth in sorted(Path(path).rglob("GroundTruthNetwork.csv")):
            for k in S["replicates"]:
                out = (
                    Path(a.output) / design / truth.parent.relative_to(path) / f"replicate{k}" / "SINCERITIES"
                )
                if not a.only or a.only in str(out):
                    jobs.append((truth.parent / f"replicate{k}", out))
    todo = [j for j in jobs if not (j[1] / "rankedEdges.csv").exists()]
    print(len(jobs), "fits,", len(todo), "to do", flush=True)
    with ThreadPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        bad = [b for b in pool.map(fit, todo) if b]
    print(len(todo) - len(bad), "ok,", len(bad), "failed")
    sys.exit(bool(bad))
