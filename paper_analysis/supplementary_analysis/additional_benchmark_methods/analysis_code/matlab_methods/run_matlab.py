#!/usr/bin/env python3
"""Run GRISLI, GRNVBEM and SINGE on the benchmark inputs (settings.json, fit_one.m). One MATLAB session per
task does all its fits, so a task holds one licence.
Cells are ordered by measurement time, random order within a time. Gene1 = regulator, Gene2 = target.
Output : outputs/<design>/<network>/replicate<k>/<method>/rankedEdges.csv (EdgeWeight: GRISLI = number of
         pairs - rank, GRNVBEM = posterior probability, SINGE = its score; Weight = GRNVBEM's signed weight)
         and seconds.txt
Usage  : python3 run_matlab.py <task> <n_tasks> --methods M [M ...] [--only TEXT] [--limit N] [--cells N]
         [--output DIR]
Finished fits are skipped, so a stopped task can be resubmitted."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
from paper_analysis.benchmarks.analysis_code.read_settings import read_json_settings

HERE = Path(__file__).resolve().parent
S = read_json_settings(HERE / "settings.json")
# the authors' code, read by fit_one.m
os.environ["MATLAB_METHODS_CODE"] = S["code_dir"]


def fits():
    """(design, network, replicate folder, method), largest networks first."""
    out = []
    for design, d in S["designs"].items():
        for truth in sorted(Path(d["path"]).rglob("GroundTruthNetwork.csv")):
            for k in S["replicates"]:
                f = truth.parent / f"replicate{k}"
                size = (f / "ExpressionData.csv").stat().st_size
                out += [(size, design, str(truth.parent.relative_to(d["path"])), f, m) for m in d["methods"]]
    return [x[1:] for x in sorted(out, key=lambda x: (-x[0], x[1], x[2], x[3].name, x[4]))]


def prepare(folder, d, cells):
    """Write the cells of one simulation in time order (expr.csv, time.csv; cells = number per time point,
    None = all); returns the gene names."""
    x = pd.read_csv(folder / "ExpressionData.csv", index_col=0)
    pt = pd.read_csv(folder / "PseudoTime.csv", index_col=0)
    assert pt.shape[1] == 1 and set(pt.index) == set(x.columns)
    t = pt.iloc[:, 0]
    t = t.iloc[
        np.random.default_rng(S["seed"] + int(folder.name.removeprefix("replicate"))).permutation(len(t))
    ]
    if cells:
        t = t.groupby(t).head(cells)
    t = t.sort_values(kind="stable")
    x = x[t.index]
    genes = list(x.index)
    x.columns = [f"c{i}" for i in range(x.shape[1])]
    x.index.name = "GENES"
    x.to_csv(d / "expr.csv")
    np.savetxt(d / "time.csv", t.values, fmt="%g")
    return genes


def collect(d, genes, out):
    """Check the scores of a finished fit and write them as ranked edges, with its run time."""
    W = np.loadtxt(d / "W.csv", delimiter=",")
    n = len(genes)
    assert W.shape == (n, n) and np.isfinite(W).all(), "missing values"
    i, j = np.where(~np.eye(n, dtype=bool))
    e = pd.DataFrame(dict(Gene1=np.array(genes)[i], Gene2=np.array(genes)[j], EdgeWeight=W[i, j]))
    assert e.EdgeWeight.nunique() > 1, "all scores equal"
    if (d / "sign.csv").exists():
        e["Weight"] = np.loadtxt(d / "sign.csv", delimiter=",")[i, j]
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(d / "seconds.txt", out)
    e.sort_values("EdgeWeight", ascending=False, kind="stable").to_csv(
        out / "rankedEdges.tmp", sep="\t", index=False
    )
    os.replace(out / "rankedEdges.tmp", out / "rankedEdges.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", type=int)
    ap.add_argument("n_tasks", type=int)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--only")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--cells", type=int)
    ap.add_argument("--output", default=S["output"])
    a = ap.parse_args()
    OUT = Path(a.output)
    bad = []
    jobs = [
        j
        for j in fits()
        if j[3] in a.methods and (not a.only or a.only in "/".join([j[0], j[1], j[2].name, j[3]]))
    ]
    mine = jobs[a.task :: a.n_tasks][: a.limit]
    todo = [j for j in mine if not (OUT / j[0] / j[1] / j[2].name / j[3] / "rankedEdges.csv").exists()]
    print(f"task {a.task} of {a.n_tasks}: {len(mine)} of {len(jobs)} fits, {len(todo)} to do", flush=True)
    if not todo:
        sys.exit()
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        g = S["grisli"]
        m = None
        for n, (design, net, folder, method) in enumerate(todo):
            d = Path(tmp) / str(n)
            d.mkdir()
            name = f"{method} {design} {net} {folder.name}"
            log = Path(tmp) / "matlab.log"
            try:
                genes = prepare(folder, d, a.cells or S["cells_per_time"][method])
                if m is None or m.poll() is not None:
                    m = subprocess.Popen(
                        ["matlab", "-nodisplay", "-nosplash", "-singleCompThread"],
                        stdin=subprocess.PIPE,
                        stdout=open(log, "w"),
                        stderr=subprocess.STDOUT,
                        text=True,
                        cwd=tmp,
                    )
                m.stdin.write(
                    f"addpath('{HERE}'); "
                    f"try, fit_one('{HERE}','{method}','{d}',{g['L']},{g['R']},{g['alpha_min']}); "
                    f"catch e, f=fopen('{d}/error.txt','w'); "
                    f"fprintf(f,'%s',getReport(e,'extended','hyperlinks','off')); fclose(f); end; "
                    f"cd('{tmp}'); fclose(fopen('{d}/done','w'));\n"
                )
                m.stdin.flush()
                while not (d / "done").exists():
                    if m.poll() is not None:
                        raise RuntimeError("MATLAB stopped: " + log.read_text()[-1000:])
                    time.sleep(0.5)
                if (d / "error.txt").exists():
                    raise RuntimeError((d / "error.txt").read_text()[-600:])
                collect(d, genes, OUT / design / net / folder.name / method)
                print("ok", name, (d / "seconds.txt").read_text().strip(), "s", flush=True)
            except Exception as err:
                bad.append(f"{name}: {err!r}")
                print("FAILED", bad[-1], flush=True)
            shutil.rmtree(d, ignore_errors=True)
        if m and m.poll() is None:
            m.stdin.write("exit\n")
            m.stdin.flush()
            m.wait(120)
    print(f"{len(todo) - len(bad)} ok, {len(bad)} failed", *bad, sep="\n", flush=True)
    sys.exit(bool(bad))
