"""Score the runs of run_procedure.py and the stored 0.45 / 0.45 results with the benchmark's own functions
(real_network/analysis_code/compute_metrics.py).
same_time: score() on undirected pairs; two_time_points: score_directed() on ordered pairs, as in the benchmark.
Output : replicates.csv (every dataset) and network_means.csv (per network: mean over the replicates in which
         the procedure ran, the same replicates for both settings); prints a summary.
Usage  : source env.sh; python3 score.py [--partial]      (python with the twinfer package)"""

import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from paper_analysis.benchmarks.analysis_code.read_settings import read_json_settings

HERE = Path(__file__).resolve().parent
S = read_json_settings(HERE / "settings.json")
sys.dont_write_bytecode = True
from paper_analysis.benchmarks.real_network.analysis_code.compute_metrics import score, score_directed

rows, missing = [], 0
for design, v in S["designs"].items():
    for truth in sorted(Path(v["input"]).rglob("GroundTruthNetwork.csv")):
        net = str(truth.parent.relative_to(v["input"]))
        t = pd.read_csv(truth)
        E = {e for e in zip(t.Gene1, t.Gene2) if e[0] != e[1]}
        U = {frozenset(e) for e in E}
        for k in S["replicates"]:
            f = Path(S["output"]) / "outputs" / design / net / f"replicate{k}"
            if not (f / "result.json").exists():
                missing += 1
                continue
            r = json.loads((f / "result.json").read_text())
            genes = sorted(
                pd.read_csv(Path(v["input"]) / net / f"replicate{k}/ExpressionData.csv", usecols=[0]).iloc[:, 0]
            )
            n = len(genes) * (len(genes) - 1)
            scorable = len(E) < n if v["directed"] else len(U) < n / 2
            r["scorable"] = scorable
            for name, path in (
                ("default", Path(v["default"]) / net / f"replicate{k}/SCSGL/rankedEdges.csv"),
                ("procedure", f / "rankedEdges.csv"),
            ):
                if not scorable or (name == "procedure" and r["status"] != "ran"):
                    continue
                x = pd.read_csv(path, sep="\t")
                q = (
                    score_directed(x.assign(score=x.EdgeWeight.abs()), genes, E, True)
                    if v["directed"]
                    else score(x, genes, U)
                )
                r[f"auprc_x_{name}"], r[f"topk_f1_{name}"] = q["auprc_x"], q["topk_f1"]
            rows.append(r)
if missing and "--partial" not in sys.argv:
    sys.exit(f"{missing} datasets have no result yet")
d = pd.DataFrame(rows)
d["network_set"] = d.design.str.split("_").str[0]
d.to_csv(Path(S["output"]) / "replicates.csv", index=False)
print("missing:", missing)
print(
    d.groupby("design")
    .agg(
        datasets=("replicate", "size"),
        networks=("network", "nunique"),
        failed=("status", lambda s: (s == "failed").sum()),
    )
    .to_string()
)
both = d.dropna(subset=["auprc_x_default", "auprc_x_procedure"])
cols = [c for c in d if c.startswith(("auprc_x", "topk_f1"))]
m = (
    both.groupby(["design", "network"])[cols]
    .mean()
    .join(both.groupby(["design", "network"]).size().rename("replicates_ran"))
    .reset_index()
)
m = m.merge(d.groupby(["design", "network"]).size().rename("replicates").reset_index())
m.to_csv(Path(S["output"]) / "network_means.csv", index=False)
for g, x in m.groupby("design"):
    diff = x.auprc_x_procedure - x.auprc_x_default
    print(
        f"{g}: {len(x)} networks ({(x.replicates_ran == x.replicates).sum()} in all replicates) | "
        f"mean default {x.auprc_x_default.mean():.3f} procedure {x.auprc_x_procedure.mean():.3f} "
        f"difference {diff.mean():+.3f} SE {diff.std() / len(x) ** .5:.3f} | "
        f"medians {x.auprc_x_default.median():.3f} {x.auprc_x_procedure.median():.3f} | "
        f"Wilcoxon p {wilcoxon(diff).pvalue if len(x) > 5 else np.nan:.3g}"
    )
