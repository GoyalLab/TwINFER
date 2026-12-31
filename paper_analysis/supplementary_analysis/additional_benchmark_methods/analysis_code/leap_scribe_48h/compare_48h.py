#!/usr/bin/env python3
"""LEAP, SCRIBE and SCODE with 48 hours next to 20 h only and 1 h + 20 h (same networks, 24,000 cells each):
AUPRC x base rate, directed and undirected. Scores as in ../leap_scribe/compare.py.
SCODE = the authors' fixed code with BEELINE's default parameters (z 10, 1000 iterations, 6 repeats; one
seed). _CLR = CLR regularization of the unconditioned RDI.
Output : outputs/comparison/replicates.csv, networks.csv, summary.csv (mean over networks; p_chance = Wilcoxon
         against 1.0; p_vs_20h, p_vs_two_times = paired Wilcoxon over networks)
Usage  : python compare_48h.py [--partial]"""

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

T2 = (
    P
    / "final_figure_data/supplementary_analysis/additional_benchmark_methods/analysis_data/leap_scribe/outputs"
)
SC48 = (
    P
    / "final_figure_data/supplementary_analysis/additional_benchmark_methods/analysis_data/scode_48h/outputs"
)
B = P / "final_figure_data/benchmarks"
REAL = B / "real_network/analysis_data/beeline_output"
SYN = B / "synthetic_network/analysis_data/beeline_output"
SC = {
    "real_same_time": REAL / "same_time",
    "real_two_time_points": REAL / "two_time_points",
    "synthetic_t20_all": SYN / "t20_all",
    "synthetic_t1_t20": SYN / "t1_t20",
}
TIMES = {
    g: {
        "48 hours": (OUT / f"{g}_48h", SC48 / f"{g}_48h"),
        "20 h only": (T2 / a, SC[a]),
        "1 h and 20 h": (T2 / b, SC[b]),
    }
    for g, a, b in (
        ("real", "real_same_time", "real_two_time_points"),
        ("synthetic", "synthetic_t20_all", "synthetic_t1_t20"),
    )
}


def clr(e):
    """CLR regularization of the column RDI (Qiu et al. 2020, STAR Methods)."""
    z = lambda key: (
        e.groupby(key)
        .RDI.transform(lambda v: (v - v.mean()) / v.std() if v.std() > 0 else 0.0)
        .clip(lower=0)
    )
    return e.assign(EdgeWeight=np.sqrt((z("Gene1") ** 2 + z("Gene2") ** 2) / 2))


def network(job):
    """All replicates, times and methods of one network."""
    group, truth = job
    net = str(truth.parent.relative_to(S["designs"][f"{group}_48h"]))
    t = pd.read_csv(truth)
    rows, missing = [], []
    genes = [l.split(",", 1)[0] for l in open(truth.parent / "replicate0/ExpressionData.csv")][1:]
    E = {p for p in zip(t.Gene1, t.Gene2) if p[0] != p[1]}
    U = {frozenset(p) for p in E}
    n = len(genes)
    for time, (new, scode) in TIMES[group].items():
        for k in S["replicates"]:
            files = [
                (m, new / net / f"replicate{k}" / m.replace("_CLR", "") / "rankedEdges.csv")
                for m in ["LEAP", "SCRIBE", "SCRIBE_CLR"]
                + (["SCRIBE_1h", "SCRIBE_1h_CLR"] if time == "48 hours" else [])
            ]
            files += [("SCODE", scode / net / f"replicate{k}/SCODE/rankedEdges.csv")]
            for m, f in files:
                if not f.exists():
                    missing.append(str(f))
                    continue
                e = pd.read_csv(f, sep="\t")
                assert set(e.Gene1) | set(e.Gene2) <= set(genes), f
                if m.endswith("_CLR"):
                    e = clr(e)
                rows.append(
                    dict(
                        group=group,
                        network=net,
                        time=time,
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
    jobs = [
        (g, t) for g in TIMES for t in sorted(Path(S["designs"][f"{g}_48h"]).rglob("GroundTruthNetwork.csv"))
    ]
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
    N = R.groupby(["group", "method", "time", "network"])[["directed", "undirected"]].mean()
    N.to_csv(C / "networks.csv")
    out = []
    p = lambda d: wilcoxon(d).pvalue if (d.abs() > 1e-12).any() else np.nan
    for (g, m), x in N.groupby(level=["group", "method"]):
        for metric in ("directed", "undirected"):
            w = x[metric].droplevel(["group", "method"]).unstack("time")
            base = "SCRIBE" + m[9:] if m.startswith("SCRIBE_1h") else m
            b = N.loc[(g, base), metric].unstack("time") if base != m else w
            r = dict(group=g, method=m, metric=metric, networks=len(w))
            for time in ("20 h only", "1 h and 20 h", "48 hours"):
                r[time] = w[time].mean() if time in w else np.nan
            if "48 hours" in w:
                r["p_chance"] = p(w["48 hours"] - 1)
                for name, time in (("p_vs_20h", "20 h only"), ("p_vs_two_times", "1 h and 20 h")):
                    r[name] = p((w["48 hours"] - b[time]).dropna()) if time in b else np.nan
            out.append(r)
    M = pd.DataFrame(out)
    M.to_csv(C / "summary.csv", index=False)
    print(M.round(3).to_string(index=False))
