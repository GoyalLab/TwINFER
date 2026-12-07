"""Directed plots show the top-k calls of every method only (the TwINFER regulation call, scenario 2 or 3, is not used here).
DIRECTED version of plot_nonedge_correlated_by_replicate.py: correlated non-edge pairs among the DIRECTED top-k calls of TwINFER and of the BEELINE methods that give a direction (GENIE3, GRNBoost2, SCODE; SCODE reads the real sampling times 1 h / 20 h as pseudotime), per replicate set.
Replicate set k = the k-th simulation replicate of all networks of the set (no pooling over replicates). Two-time-point runs (synthetic twinfer_scores/directed + beeline_output/t1_t20; real twinfer_scores/cross_12000 + beeline_output/cross_12000), as the directed axes of the radar plots.
  calls          ordered pairs (X -> Y); k = number of true directed edges of the network; every ordered pair tied with the k-th score is kept (BEELINE: |EdgeWeight|, unranked = 0, zeros never selected). TwINFER score = |rho_cross| - |rho_s| (|rho_s| = |rho_s|).
  TwINFER regulation  every pair with scenario 2 or 3 (scenario of the two-time split's 20 h twin pairs, compute_two_time_pair_stats.py; no top-k) gives ONE directed call: the orientation with the larger TwINFER score; the other methods have no scenario
  correlated non-edge   ordered pair whose two genes have no edge in either direction and a Spearman correlation p < 0.01 (20 h cells of the two-time split, one cell per clone; compute_two_time_pair_stats.py); classes as plot_nonedge_correlated_paths.py (fan-out, indirect cascade = directed path of any length >= 2, all);
                        "all correlated non-edges" counts the ordered pairs (2 per unordered pair)
  precision / recall    over all ordered pairs: true directed edges among the calls / calls, and / all true directed edges (the reversed orientation of a true edge is a false call)
Counts PDF: fraction of the correlated non-edge ordered pairs of the class EXCLUDED by the call (1 - the fraction the call contains). PDFs show the mean over the replicate sets as a bar and every replicate set as a dot.
Inputs  : <analysis_data>/two_time_pair_stats/ (compute_two_time_pair_stats.py); edge / motif from <plot_data>/nonedge_correlated_allpairs_<set>_oneclone.csv; twinfer scores and BEELINE outputs as above; ground truth as in compute_metrics.py
Outputs : final_plots/benchmarks/<set>_network/nonedge_correlated/<set>_nonedge_correlated_directed_counts_by_replicate.pdf and _directed_precision_recall_by_replicate.pdf ;
          plot data <plot_data>/<set>_nonedge_correlated_directed_counts_by_replicate.csv and _directed_precision_recall_by_replicate.csv
Usage   : source env.sh; python plot_nonedge_correlated_directed.py
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# from paper_analysis.benchmarks.compute_spearman_baseline import FIGURE, ROOT      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import FIGURE, ROOT
# from paper_analysis.benchmarks.plot_nonedge_correlated_by_replicate import RNG, SHADE, save      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_by_replicate import RNG, SHADE, save
# from paper_analysis.benchmarks.plot_nonedge_correlated_paths import SCRATCH, SIM, bracket, classes      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_paths import SCRATCH, SIM, bracket, classes

# DIRECTED_METHODS = ["GENIE3", "GRNBOOST2", "SCODE", "SCSGL"]      [2026-11-12 replaced: SCSGL gives the same weight to X -> Y and Y -> X (symmetric), so it has no direction]
DIRECTED_METHODS = ["GENIE3", "GRNBOOST2", "SCODE"]
NAME = {"GRNBOOST2": "GRNBoost2"}
REAL = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
SYN = ("six_gene_random_networks", "cycle_chain_autoreg_networks", "cycle_networks")


def selected(scores, pairs, k, nonneg):
    """ordered pairs in the top-k: score >= the k-th largest (ties kept); nonneg (BEELINE): unscored = 0 and zero scores never selected."""
    floor = 0.0 if nonneg else (min(scores.values()) - 1.0 if scores else -1.0)
    s = np.array([scores.get(p, floor) if np.isfinite(scores.get(p, floor)) else floor for p in pairs], float)
    kth = np.sort(s)[::-1][min(k, len(s)) - 1]
    threshold = max(s[s > 0].min() if (s > 0).any() else np.inf, kth) if nonneg else kth
    return {p for p, v in zip(pairs, s) if v >= threshold}


def runs(name):
    """yield key (set, network, rep), score file, BEELINE folder, genes, true directed edges."""
    if name == "synthetic":
        fig = FIGURE / "synthetic_network"
        for s in SYN:
            for f in sorted((fig / "analysis_data" / "twinfer_scores" / "directed" / s).glob("*.csv")):
                network, rep = re.match(r"(.+)_rep(\d+)$", f.stem).groups()
                m = pd.read_csv(fig / "input_folder" / s / f"{network}.txt", header=None).to_numpy()
                genes = [f"gene_{i + 1}" for i in range(len(m))]
                edges = {(genes[i], genes[j]) for i in range(len(m)) for j in range(len(m)) if i != j and m[i, j] != 0}
                yield (s, network, int(rep)), f, fig / "analysis_data" / "beeline_output" / "t1_t20" / s / network / f"simrep{rep}", genes, edges
    else:
        fig = FIGURE / "real_network"
        for net in REAL:
            genes = [f"gene_{i + 1}" for i in range(len(pd.read_csv(SIM / net / "gene_order.txt", sep="\t")))]
            gt = pd.read_csv(SIM / net / "GroundTruthNetwork.csv")
            edges = {(a, b) for a, b in zip(gt.Gene1, gt.Gene2) if a != b}
            for f in sorted((fig / "analysis_data" / "twinfer_scores" / "cross_12000" / net).glob("*.csv")):
                rep = int(re.search(r"_rep(\d+)$", f.stem).group(1))
                yield ("real", net, rep), f, fig / "analysis_data" / "beeline_output" / "cross_12000" / net / f"simrep{rep}", genes, edges


def two_time_pairs(name, folder):
    """one row per run and gene pair: edge / motif of the ground truth (from the allpairs table of nonedge_correlated_pairs.py) with the correlation (Spearman p < 0.01) and the scenario of the TWO-TIME split (compute_two_time_pair_stats.py)."""
    d = pd.read_csv(FIGURE / folder / "plot_data" / f"nonedge_correlated_allpairs_{name}_oneclone.csv")
    d = d[["set", "network", "rep", "gene_1", "gene_2", "edge", "motif"]]
    base = FIGURE / folder / "analysis_data" / "two_time_pair_stats"
    frames = []
    for f in sorted(base.glob("*/*.csv" if name == "synthetic" else "*/*_rep*.csv")):
        network, rep = re.match(r"(.+)_rep(\d+)$", f.stem).groups()
        t = pd.read_csv(f, usecols=["gene_1", "gene_2", "spearman_p", "scenario"])
        frames.append(t.assign(set=f.parent.name if name == "synthetic" else "real", network=network if name == "synthetic" else f.parent.name, rep=int(rep)))
    t = pd.concat(frames, ignore_index=True)
    t["correlated"] = t.spearman_p < 0.01
    return d.merge(t, on=["set", "network", "rep", "gene_1", "gene_2"], how="inner")


def main():
    for name, folder in (("synthetic", "synthetic_network"), ("real", "real_network")):
        # d = pd.read_csv(FIGURE / folder / "plot_data" / f"nonedge_correlated_allpairs_{name}_oneclone.csv")      [2026-11-12 replaced: correlation and scenario of the one-time-point 20 h run; now the two-time split]
        d = two_time_pairs(name, folder)
        d["correlated"] = d.correlated.astype(bool)
        cl = classes(name, d.drop_duplicates(["set", "network", "gene_1", "gene_2"]))
        d["path_class"] = [cl[k] for k in zip(d.set, d.network, d.gene_1, d.gene_2)]
        info = {k: v for k, v in d.groupby(["set", "network", "rep"])}
        count_rows, pr_rows = [], []
        for key, f, bdir, genes, edges in runs(name):
            if key not in info:
                continue
            r = info[key]
            z = pd.read_csv(f)
            pairs = [(a, b) for a in genes for b in genes if a != b]
            minus = {}
            # for g1, g2, a, b, c in zip(z.gene_1, z.gene_2, z.rho_cross_12, z.rho_cross_21, z.C):   # [2026-11-18 renamed: C -> rho_s]
            for g1, g2, a, b, c in zip(z.gene_1, z.gene_2, z.rho_cross_12, z.rho_cross_21, z.rho_s):
                minus[(g1, g2)], minus[(g2, g1)] = abs(a) - abs(c), abs(b) - abs(c)
            calls = {"TwINFER": selected(minus, pairs, len(edges), False)}
            for m in DIRECTED_METHODS:
                g = bdir / m / "rankedEdges.csv"
                if g.exists():
                    e = pd.read_csv(g, sep="\t")
                    e = e[e.Gene1 != e.Gene2]
                    calls[NAME.get(m, m)] = selected({(a, b): w for (a, b), w in e.assign(w=e.EdgeWeight.abs().fillna(0.0)).groupby(["Gene1", "Gene2"]).w.max().items()}, pairs, len(edges), True)
            s23 = set()
            for g1, g2 in r[r.scenario.isin([2, 3])][["gene_1", "gene_2"]].itertuples(index=False):
                if np.isfinite(minus.get((g1, g2), np.nan)) and np.isfinite(minus.get((g2, g1), np.nan)):
                    s23.add((g1, g2) if minus[(g1, g2)] >= minus[(g2, g1)] else (g2, g1))
            # calls["TwINFER regulation"] = s23      [2026-11-12 removed: the directed plots show top-k calls only]
            rep = key[2]
            ne = r[~r.edge & r.correlated]
            cls = {}
            for g1, g2, c in zip(ne.gene_1, ne.gene_2, ne.path_class):
                cls[(g1, g2)] = cls[(g2, g1)] = c
            for gname, sel in [("All correlated non-edges", set(cls))] + list(calls.items()):
                hit = [cls[p] for p in sel if p in cls]
                count_rows.append(dict(set=key[0], network=key[1], rep=rep, group=gname, **{"fan-out": hit.count("fan-out"), "indirect cascade": hit.count("indirect cascade") + hit.count("cascade"), "all": len(hit)}))
            for gname, sel in calls.items():
                pr_rows.append(dict(set=key[0], network=key[1], rep=rep, method=gname, called=len(sel), true_edges=len(sel & edges), n_true_edges=len(edges), reversed_of_true_edge=sum(1 for p in sel if p not in edges and (p[1], p[0]) in edges)))
        c = pd.DataFrame(count_rows).groupby(["rep", "group"])[["fan-out", "indirect cascade", "all"]].sum().reset_index()
        pr = pd.DataFrame(pr_rows).groupby(["rep", "method"])[["called", "true_edges", "n_true_edges", "reversed_of_true_edge"]].sum().reset_index()
        pr["precision"] = pr.true_edges / pr.called
        pr["recall"] = pr.true_edges / pr.n_true_edges
        full = c[c.group == "All correlated non-edges"].set_index("rep")
        for col in ("fan-out", "indirect cascade", "all"):
            c[f"fraction {col}"] = c[col].to_numpy() / full[col].reindex(c.rep).to_numpy()                      # fraction of the correlated non-edge ordered pairs of the class that the call contains
        c.to_csv(FIGURE / folder / "plot_data" / f"{name}_nonedge_correlated_directed_counts_by_replicate.csv", index=False)
        pr.to_csv(FIGURE / folder / "plot_data" / f"{name}_nonedge_correlated_directed_precision_recall_by_replicate.csv", index=False)
        out = ROOT / "final_plots" / "benchmarks" / folder / "nonedge_correlated"
        # groups = ["TwINFER regulation", "TwINFER"] + [NAME.get(m, m) for m in DIRECTED_METHODS]      [2026-11-12 removed: the directed plots show top-k calls only]
        groups = ["TwINFER"] + [NAME.get(m, m) for m in DIRECTED_METHODS]
        fig, ax = plt.subplots(figsize=(3.8, 2.9))
        w = 0.27
        for k, col in enumerate(("fan-out", "indirect cascade", "all")):
            for gi, g in enumerate(groups):
                v = 1 - c[c.group == g][f"fraction {col}"].to_numpy()          # fraction of the correlated non-edge ordered pairs excluded
                x = gi + (k - 1) * w
                ax.bar(x, v.mean(), width=w, color=SHADE["cascade" if col == "indirect cascade" else col], label=col if gi == 0 else None)
                ax.scatter(x + RNG.uniform(-w / 4, w / 4, len(v)), v, s=2.5, color="black", linewidths=0, zorder=3)
        ax.set_xticks(range(len(groups)))
        # ax.set_xticklabels([g.replace("TwINFER regulation", "TwINFER\nregulation") for g in groups], rotation=0, ha="center", fontsize=6)      [2026-11-25 replaced]
        ax.set_xticklabels([g.replace("TwINFER regulation", "TwINFER\nregulation") for g in [g.replace("SPEARMAN", "co-expression") for g in groups]], rotation=0, ha="center", fontsize=6)      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot
        bracket(ax, -0.4, len(groups) - 1 + 0.4)
        ax.set_ylabel("fraction of correlated non-edge directed pairs excluded", fontsize=7, color="black")
        ax.set_ylim(0, 1.15)
        ax.legend(frameon=False, fontsize=6, loc="upper center", ncol=3)
        ax.tick_params(labelsize=6)
        save(fig, out, name, "nonedge_correlated_directed_counts_by_replicate")
        methods = groups
        fig, ax = plt.subplots(figsize=(3.6, 2.6))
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
        bracket(ax, -0.4, len(methods) - 1 + 0.4)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Precision / recall", fontsize=7, color="black")
        ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=2)
        ax.tick_params(labelsize=6)
        save(fig, out, name, "nonedge_correlated_directed_precision_recall_by_replicate")
        print(name)
        print(c.groupby("group")[["fan-out", "indirect cascade", "all"]].agg(["mean", "min", "max"]).round(1).to_string())
        print(pr.groupby("method")[["called", "true_edges", "n_true_edges", "reversed_of_true_edge", "precision", "recall"]].agg(["mean", "min", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
