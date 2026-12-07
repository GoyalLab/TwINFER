"""The comparison of plot_nonedge_correlated_paths.py for EVERY replicate set separately: replicate k = the k-th simulation replicate of all networks of the set (no pooling over replicates).
Per replicate set: correlated non-edges (Spearman p < 0.01 on one cell per clone, no edge in either direction) by class (fan-out, cascade = directed path of any length, all) in the top-k of each method and in TwINFER's scenario 2/3 calls
(every pair with scenario 2 or 3, no top-k); precision (true edges / pairs called) and recall (true edges / all true edges) of every method's top-k and of TwINFER's scenario 2/3 calls.
Counts PDF: fraction of the correlated non-edge pairs of the class (fan-out / indirect cascade / all) EXCLUDED by the call (1 - the fraction the call contains). PDFs show the mean over the replicate sets as a bar and every replicate set as a dot.
Inputs  : <plot_data>/nonedge_correlated_allpairs_<set>_oneclone.csv (nonedge_correlated_pairs.py --one_per_clone); classes from plot_nonedge_correlated_paths.classes
Outputs : final_plots/benchmarks/<set>_network/nonedge_correlated/<set>_nonedge_correlated_counts_by_replicate.pdf and _precision_recall_by_replicate.pdf ;
          plot data <plot_data>/<set>_nonedge_correlated_counts_by_replicate.csv and _precision_recall_by_replicate.csv (one row per replicate set)
Usage   : source env.sh; python plot_nonedge_correlated_by_replicate.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# from paper_analysis.benchmarks.compute_spearman_baseline import FIGURE, ROOT      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import FIGURE, ROOT
# from paper_analysis.benchmarks.plot_nonedge_correlated_paths import METHODS, NAME, SCRATCH, bracket, classes      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_paths import METHODS, NAME, SCRATCH, bracket, classes

SHADE = {"fan-out": "#C97B2E", "cascade": "#285C9A", "all": "#8C8C8C"}
RNG = np.random.RandomState(0)


def save(fig, out, name, stem):
    for a in fig.findobj():
        if hasattr(a, "set_clip_on"):
            a.set_clip_on(False)
    for ax in fig.axes:
        ax.set_facecolor("none")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.savefig(out / f"{name}_{stem}.pdf", format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
    fig.savefig(SCRATCH / f"{name}_{stem}_check.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    for name, folder in (("synthetic", "synthetic_network"), ("real", "real_network")):
        d = pd.read_csv(FIGURE / folder / "plot_data" / f"nonedge_correlated_allpairs_{name}_oneclone.csv")
        d["correlated"] = d.correlated.astype(bool)
        cl = classes(name, d.drop_duplicates(["set", "network", "gene_1", "gene_2"]))
        d["path_class"] = [cl[k] for k in zip(d.set, d.network, d.gene_1, d.gene_2)]
        calls = {"TwINFER regulation": lambda r: r.scenario.isin([2, 3]), "TwINFER top-k": lambda r: r.in_topk_TwINFER.astype(bool)}
        calls.update({NAME.get(m, m) + " top-k": (lambda m: lambda r: r[f"in_topk_{m}"].astype(bool))(m) for m in METHODS})
        count_rows, pr_rows = [], []
        for rep, r in d.groupby("rep"):
            E = int(r.edge.sum())
            c = r[~r.edge & r.correlated]
            for g in ["All correlated non-edges"] + list(calls):
                for cls in ("fan-out", "cascade", "all"):
                    base = c if g == "All correlated non-edges" else c[calls[g](c)]
                    count_rows.append(dict(rep=rep, group=g, cls=cls, n=len(base) if cls == "all" else int((base.path_class == cls).sum())))
            for g in ["TwINFER top-k", "TwINFER regulation"] + [NAME.get(m, m) + " top-k" for m in METHODS]:
                t = r[calls[g](r)]
                pr_rows.append(dict(rep=rep, method=g.replace(" top-k", ""), called=len(t), true_edges=int(t.edge.sum()), precision=t.edge.mean(), recall=t.edge.sum() / E, n_true_edges_total=E))
        counts, pr = pd.DataFrame(count_rows), pd.DataFrame(pr_rows)
        denom = counts[counts.group == "All correlated non-edges"].set_index(["rep", "cls"]).n
        counts["fraction"] = counts.n.to_numpy() / denom.reindex(list(zip(counts.rep, counts.cls))).to_numpy()          # fraction of the correlated non-edge pairs of the class that the call contains
        counts.to_csv(FIGURE / folder / "plot_data" / f"{name}_nonedge_correlated_counts_by_replicate.csv", index=False)
        pr.to_csv(FIGURE / folder / "plot_data" / f"{name}_nonedge_correlated_precision_recall_by_replicate.csv", index=False)
        out = ROOT / "final_plots" / "benchmarks" / folder / "nonedge_correlated"
        # PDF 1: counts, bar = mean over replicate sets, dots = replicate sets
        groups = ["TwINFER regulation", "TwINFER top-k"] + [NAME.get(m, m) + " top-k" for m in METHODS]
        groups = sorted(groups, key=lambda g: 0 if g.startswith("SPEARMAN") else 1)          # SPEARMAN (the correlation baseline) on the extreme left
        fig, ax = plt.subplots(figsize=(6.6, 2.9))
        w = 0.27
        for k, cls in enumerate(("fan-out", "cascade", "all")):
            for gi, g in enumerate(groups):
                v = 1 - counts[(counts.group == g) & (counts.cls == cls)].fraction.to_numpy()          # fraction of the correlated non-edge pairs excluded
                x = gi + (k - 1) * w
                ax.bar(x, v.mean(), width=w, color=SHADE[cls], label=("indirect cascade" if cls == "cascade" else cls) if gi == 0 else None)
                ax.scatter(x + RNG.uniform(-w / 4, w / 4, len(v)), v, s=2.5, color="black", linewidths=0, zorder=3)
        ax.set_xticks(range(len(groups)))
        # ax.set_xticklabels([g.replace(" top-k", "").replace("TwINFER regulation", "TwINFER\nregulation") for g in groups], rotation=0, ha="center", fontsize=6)      [2026-11-25 replaced]
        ax.set_xticklabels([g.replace(" top-k", "").replace("TwINFER regulation", "TwINFER\nregulation") for g in [g.replace("SPEARMAN", "co-expression") for g in groups]], rotation=0, ha="center", fontsize=6)      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot
        bracket(ax, 1.6, len(groups) - 1 + 0.4)
        ax.set_ylabel("fraction of correlated non-edge pairs excluded", fontsize=7, color="black")
        ax.set_ylim(0, 1.15)
        ax.legend(frameon=False, fontsize=6, loc="upper center", ncol=3)
        ax.tick_params(labelsize=6)
        save(fig, out, name, "nonedge_correlated_counts_by_replicate")
        # PDF 2: precision / recall
        methods = ["TwINFER", "TwINFER regulation"] + [NAME.get(m, m) for m in METHODS]
        methods = sorted(methods, key=lambda g: 0 if g.startswith("SPEARMAN") else 1 if "regulation" in g else 2)
        fig, ax = plt.subplots(figsize=(6.0, 2.6))
        w = 0.38
        for k, (col, colour, lab) in enumerate((("precision", "#4FA56B", "Precision"), ("recall", "#285C9A", "Recall"))):
            for mi, m in enumerate(methods):
                v = pr[pr.method == m][col].to_numpy()
                x = mi + (k - 0.5) * w
                ax.bar(x, v.mean(), width=w, color=colour, label=lab if mi == 0 else None)
                ax.scatter(x + RNG.uniform(-w / 4, w / 4, len(v)), v, s=2.5, color="black", linewidths=0, zorder=3)
        ax.set_xticks(range(len(methods)))
        # ax.set_xticklabels([m.replace("TwINFER regulation", "TwINFER\nregulation") for m in methods], rotation=0, ha="center", fontsize=6)      [2026-11-25 replaced]
        ax.set_xticklabels([m.replace("TwINFER regulation", "TwINFER\nregulation") for m in [m.replace("SPEARMAN", "co-expression") for m in methods]], rotation=0, ha="center", fontsize=6)      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot
        bracket(ax, 1.6, len(methods) - 1 + 0.4)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Precision / recall", fontsize=7, color="black")
        ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=2)
        ax.tick_params(labelsize=6)
        save(fig, out, name, "nonedge_correlated_precision_recall_by_replicate")
        print(name, "replicate sets:", sorted(d.rep.unique()))
        t = pr.groupby("method")[["called", "true_edges", "precision", "recall"]].agg(["mean", "min", "max"]).round(2)
        print(t.to_string())
        n = counts[counts.cls == "all"].pivot(index="group", columns="rep", values="n"); print(n.to_string())


if __name__ == "__main__":
    main()
