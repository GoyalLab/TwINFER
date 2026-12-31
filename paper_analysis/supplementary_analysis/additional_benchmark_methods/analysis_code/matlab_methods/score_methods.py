#!/usr/bin/env python3
"""Scores of GRISLI, GRNVBEM, SINGE and SINCERITIES, next to co-expression (|Spearman|) on exactly the same
cells. Scored with the benchmark's own functions (compute_metrics.score_directed / score).
Input  : the outputs of run_matlab.py and of ../sincerities_48h/run_sincerities.py; benchmark inputs from
         settings.json
Output : outputs/comparison/replicates.csv, networks.csv (mean over replicates), summary.csv (mean over
         networks; fits = finished of expected; p_chance and p_vs_coexpression = Wilcoxon over networks, only
         when every fit is there)
Usage  : python3 score_methods.py [--only TEXT] [--matlab DIR] [--sincerities DIR] [--output DIR]"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from paper_analysis.benchmarks.analysis_code.read_settings import read_json_settings

HERE = Path(__file__).resolve().parent
S = read_json_settings(HERE / "settings.json")
P = Path(os.environ["TWINFER_PROJECT_ROOT"])
sys.dont_write_bytecode = True
from paper_analysis.benchmarks.real_network.analysis_code.compute_metrics import score, score_directed

METHODS = {
    "real_two_time_points": ["GRISLI", "GRNVBEM"],
    "synthetic_t1_t20": ["GRISLI", "GRNVBEM"],
    "real_48h": ["GRISLI", "SINGE", "SINCERITIES"],
    "synthetic_48h": ["GRISLI", "SINGE", "SINCERITIES"],
}


def network(roots, job):
    """Scores of every method and of co-expression in every simulation of one network. Fits that do not exist
    are left out."""
    design, truth = job
    net = str(truth.parent.relative_to(S["designs"][design]["path"]))
    t = pd.read_csv(truth)
    E = {p for p in zip(t.Gene1, t.Gene2) if p[0] != p[1]}
    U = {frozenset(p) for p in E}
    rows = []
    for k in S["replicates"]:
        x = pd.read_csv(truth.parent / f"replicate{k}/ExpressionData.csv", index_col=0)
        g = np.array(x.index)
        n = len(g)
        i, j = np.where(~np.eye(n, dtype=bool))
        rho = np.nan_to_num(np.abs(np.corrcoef(x.rank(axis=1).values)))
        tables = {"co-expression": pd.DataFrame(dict(Gene1=g[i], Gene2=g[j], EdgeWeight=rho[i, j]))}
        for m in METHODS[design]:
            f = roots[m == "SINCERITIES"] / design / net / f"replicate{k}" / m / "rankedEdges.csv"
            if f.exists():
                tables[m] = pd.read_csv(f, sep="\t")
        for m, e in tables.items():
            assert (
                set(e.Gene1) | set(e.Gene2) <= set(g)
                and np.isfinite(e.EdgeWeight).all()
                and (e.EdgeWeight >= 0).all()
            ), (design, net, k, m)
            d = (
                score_directed(e.assign(score=e.EdgeWeight), list(g), E, True)
                if len(E) < n * (n - 1)
                else dict(auprc_x=1.0, topk_precision=1.0, base_rate=1.0)
            )
            rows.append(
                dict(
                    design=design,
                    network=net,
                    replicate=k,
                    method=m,
                    directed=d["auprc_x"],
                    topk_precision_x=d["topk_precision"] / d["base_rate"],
                    undirected=score(e, list(g), U)["auprc_x"] if len(U) < n * (n - 1) / 2 else 1.0,
                )
            )
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--matlab", type=Path, default=Path(S["output"]))
    ap.add_argument(
        "--sincerities",
        type=Path,
        default=P
        / "final_figure_data/supplementary_analysis/additional_benchmark_methods/analysis_data/sincerities_48h/outputs",
    )
    ap.add_argument("--output", type=Path, default=Path(S["output"]) / "comparison")
    a = ap.parse_args()
    jobs = [
        (d, t)
        for d in METHODS
        for t in sorted(Path(S["designs"][d]["path"]).rglob("GroundTruthNetwork.csv"))
        if not a.only or a.only in f"{d}/{t.parent}"
    ]
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        R = pd.DataFrame([r for x in pool.map(partial(network, (a.matlab, a.sincerities)), jobs) for r in x])
    a.output.mkdir(parents=True, exist_ok=True)
    R.to_csv(a.output / "replicates.csv", index=False)
    V = ["directed", "topk_precision_x", "undirected"]
    N = R.groupby(["design", "method", "network"])[V].mean()
    N.to_csv(a.output / "networks.csv")
    out = []
    p = lambda d: wilcoxon(d).pvalue if (d.abs() > 1e-12).any() else np.nan
    for (d, m), x in N.groupby(level=["design", "method"]):
        x = x.droplevel(["design", "method"])
        c = N.loc[(d, "co-expression")]
        want = sum(j[0] == d for j in jobs) * len(S["replicates"])
        have = int(((R.design == d) & (R.method == m)).sum())
        full = have == want
        out.append(
            dict(
                design=d,
                method=m,
                fits=f"{have} of {want}",
                **x.mean(),
                p_chance=p(x.directed - 1) if full else np.nan,
                p_vs_coexpression=p(x.directed - c.directed) if full and m != "co-expression" else np.nan,
            )
        )
    O = pd.DataFrame(out)
    O.to_csv(a.output / "summary.csv", index=False)
    print(O.round(3).to_string(index=False))
