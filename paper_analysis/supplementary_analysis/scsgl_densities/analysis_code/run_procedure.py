"""Estimate the SCSGL edge densities with the authors' own function and run the released SCSGL with them, on
every network, replicate and design of settings.json.
Output : outputs/<design>/<network>/replicate<k>/result.json (thresholds, densities, status, error) and
         rankedEdges.csv when SCSGL ran. Finished datasets are skipped.
Usage  : python3 run_procedure.py [--limit N] [--match TEXT]
         (python of envs/beeline/scsgl; processes = SLURM_CPUS_PER_TASK)"""

import argparse
import contextlib
import io
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
import numba
import numpy as np
import pandas as pd
from paper_analysis.benchmarks.analysis_code.read_settings import read_json_settings

HERE = Path(__file__).resolve().parent
S = read_json_settings(HERE / "settings.json")
sys.dont_write_bytecode = True
sys.path.insert(0, S["scsgl"])
from pysrc.associations import correlation
from pysrc.graphlearning import learn_signed_graph

assert S["kernel"] == "correlation"
# scSGL draws its start values without a seed
_unseeded = np.random.default_rng
np.random.default_rng = lambda seed=None: _unseeded(S["seed"] if seed is None else seed)


@numba.njit
def seed_numba(s):
    """Seed numba's own random generator, which the authors' shuffle uses."""
    np.random.seed(s)


def one(job):
    """One dataset. Densities = share of gene pairs above / below the median percentile thresholds of the
    shuffled data (supplement, section 2, steps 1-7)."""
    design, net, k = job
    out = Path(S["output"]) / "outputs" / design / net / f"replicate{k}"
    X = pd.read_csv(
        Path(S["designs"][design]["input"]) / net / f"replicate{k}/ExpressionData.csv", index_col=0
    )
    x = X.to_numpy(float)
    seed_numba(S["seed"] + k)
    p = S["percentile"]
    with contextlib.redirect_stdout(io.StringIO()):
        low, high = correlation.permutations(x, S["shuffles"], [p], [100 - p])[0]
    c = correlation.calc(x)[np.triu_indices(len(x), 1)]
    pos, neg = float((c > high).mean()), float((c < low).mean())
    r = dict(
        design=design,
        network=net,
        replicate=k,
        genes=len(x),
        cells=x.shape[1],
        low=float(low),
        high=float(high),
        positive_density=pos,
        negative_density=neg,
        status="ran",
        error="",
    )
    out.mkdir(parents=True, exist_ok=True)
    try:
        # scSGL raises its search limit until the density is above the requested one
        if max(pos, neg) >= 1:
            raise ValueError("requested density 1: the search cannot end")
        with contextlib.redirect_stdout(io.StringIO()):
            G = learn_signed_graph(
                x, pos_density=pos, neg_density=neg, assoc=S["kernel"], gene_names=np.array(X.index)
            )
        G.sort_values("EdgeWeight", ascending=False).to_csv(out / "rankedEdges.csv", sep="\t", index=False)
        r.update(
            learned_positive=float((G.EdgeWeight > 0).sum() / 2 / len(c)),
            learned_negative=float((G.EdgeWeight < 0).sum() / 2 / len(c)),
        )
    except Exception as e:
        # the released code fails at zero density: recorded, not repaired
        r.update(status="failed", error=repr(e))
    (out / "result.tmp").write_text(json.dumps(r))
    os.replace(out / "result.tmp", out / "result.json")
    return r


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--limit", type=int)
    a.add_argument("--match", default="")
    a = a.parse_args()
    jobs = [
        (d, str(t.parent.relative_to(v["input"])), k)
        for d, v in S["designs"].items()
        for t in sorted(Path(v["input"]).rglob("GroundTruthNetwork.csv"))
        for k in S["replicates"]
    ]
    jobs = [j for j in jobs if a.match in j[1]]
    total = len(jobs)
    jobs = [
        j
        for j in jobs
        if not (Path(S["output"]) / "outputs" / j[0] / j[1] / f"replicate{j[2]}/result.json").exists()
    ][: a.limit]
    # slowest first
    jobs.sort(
        key=lambda j: -(Path(S["designs"][j[0]]["input"]) / j[1] / f"replicate{j[2]}/ExpressionData.csv")
        .stat()
        .st_size
    )
    print(f"{len(jobs)} of {total} datasets to run", flush=True)
    n = {"ran": 0, "failed": 0}
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        for r in pool.imap_unordered(one, jobs):
            n[r["status"]] += 1
            if r["status"] == "failed" and min(r["positive_density"], r["negative_density"]) > 0:
                print("UNEXPECTED failure:", r, flush=True)
    print("SCSGL ran:", n["ran"], " failed (zero density):", n["failed"], flush=True)
