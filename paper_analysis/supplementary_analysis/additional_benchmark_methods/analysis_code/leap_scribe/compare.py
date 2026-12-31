#!/usr/bin/env python3
"""Score LEAP and SCRIBE next to the stored benchmark methods, with score() and score_directed() of
real_network/analysis_code/compute_metrics.py. Settings: settings.json.
SCRIBE = conditioned RDI ranked from high to low (as the authors' roc() does). SCRIBE_CLR = the paper's CLR
regularization of the unconditioned RDI:
sqrt((max(0, z_i)^2 + max(0, z_j)^2) / 2), z_i over the scores leaving regulator i, z_j over the scores
entering target j (no self pairs).
A network in which every pair is a true edge scores 1.0, as in the benchmark.
Output : outputs/comparison/replicates.csv, networks.csv (mean over replicates), summary.csv (mean over
         networks; p = Wilcoxon test of the networks against chance, 1.0)
Usage  : python3 compare.py [--partial]
         (--partial: score what is finished; otherwise a missing fit is an error)"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import wilcoxon
from paper_analysis.benchmarks.analysis_code.read_settings import read_json_settings

S = read_json_settings(Path(__file__).resolve().parent / "settings.json")
OUT = Path(S["output"])
P = Path(os.environ["TWINFER_PROJECT_ROOT"])
sys.dont_write_bytecode = True
from paper_analysis.benchmarks.real_network.analysis_code.compute_metrics import score, score_directed

B = P / "final_figure_data/benchmarks"
STORED = {
    "real_two_time_points": B / "real_network/analysis_data/beeline_output/two_time_points",
    "real_same_time": B / "real_network/analysis_data/beeline_output/same_time",
    "synthetic_t1_t20": B / "synthetic_network/analysis_data/beeline_output/t1_t20",
    "synthetic_t20_all": B / "synthetic_network/analysis_data/beeline_output/t20_all",
}
NEW, OLD = ["LEAP", "SCRIBE"], ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]


def clr(e):
    """CLR regularization of the column RDI (Qiu et al. 2020, STAR Methods)."""
    z = lambda key: (
        e.groupby(key)
        .RDI.transform(lambda v: (v - v.mean()) / v.std() if v.std() > 0 else 0.0)
        .clip(lower=0)
    )
    return e.assign(EdgeWeight=np.sqrt((z("Gene1") ** 2 + z("Gene2") ** 2) / 2))


def network(job):
    """All replicates and methods of one network in one design."""
    design, truth = job
    net = str(truth.parent.relative_to(S["designs"][design]))
    t = pd.read_csv(truth)
    rows, missing = [], []
    genes = [l.split(",", 1)[0] for l in open(truth.parent / "replicate0/ExpressionData.csv")][1:]
    E = {p for p in zip(t.Gene1, t.Gene2) if p[0] != p[1]}
    U = {frozenset(p) for p in E}
    n = len(genes)
    for k in S["replicates"]:
        for m in NEW + ["SCRIBE_CLR"] + OLD:
            f = (
                (STORED[design] if m in OLD else OUT / design)
                / net
                / f"replicate{k}"
                / m.replace("_CLR", "")
                / "rankedEdges.csv"
            )
            if not f.exists():
                missing.append(str(f))
                continue
            e = pd.read_csv(f, sep="\t")
            if m == "SCRIBE_CLR":
                e = clr(e)
            rows.append(
                dict(
                    design=design,
                    network=net,
                    replicate=k,
                    method=m,
                    directed=(
                        score_directed(e.assign(score=e.EdgeWeight.abs().fillna(0)), genes, E, True)["auprc_x"]
                        if len(E) < n * (n - 1)
                        else 1.0
                    ),
                    undirected=score(e, genes, U)["auprc_x"] if len(U) < n * (n - 1) / 2 else 1.0,
                )
            )
    return rows, missing


if __name__ == "__main__":
    jobs = [(d, t) for d, r in S["designs"].items() for t in sorted(Path(r).rglob("GroundTruthNetwork.csv"))]
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        done = list(pool.map(network, jobs))
    missing = [m for _, x in done for m in x]
    print("missing files:", len(missing), *missing[:3], sep="\n")
    if missing and "--partial" not in sys.argv:
        sys.exit(1)
    C = OUT / "comparison"
    C.mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame([r for x, _ in done for r in x])
    R.to_csv(C / "replicates.csv", index=False)
    N = R.groupby(["design", "method", "network"])[["directed", "undirected"]].mean()
    N.to_csv(C / "networks.csv")
    p = lambda x: wilcoxon(x - 1).pvalue if (x != 1).any() else np.nan
    M = N.groupby(["design", "method"]).agg(
        networks=("directed", "size"),
        directed=("directed", "mean"),
        directed_p=("directed", p),
        undirected=("undirected", "mean"),
        undirected_p=("undirected", p),
    )
    M.to_csv(C / "summary.csv")
    print(M.round(3).to_string())
