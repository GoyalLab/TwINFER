"""Directed calls by TYPE OF GENE PAIR: how often does each directed method infer the CORRECT outcome for each pair type?  (not about recall; the errors are the complements and stay in the csv)
Plotted (fraction of all possible pairs of the type, per replicate set): correct direction inferred = ONE-SIDED edge pairs with only the true direction called; both directions inferred = TWO-SIDED edge pairs with both directions called;
no edge inferred = NO-EDGE pairs with neither orientation called (1 - extra edge rate).
Every unordered gene pair of a network is one of (ground truth, self-loops ignored)
  no edge            neither X -> Y nor Y -> X
  one-sided edge     exactly one direction is an edge
  two-sided edge     both directions are edges (mutual)
Methods (top-k calls only): TwINFER, GENIE3, GRNBoost2, SCODE, SCSGL; calls = the directed top-k of plot_nonedge_correlated_directed.py
(two-time-point runs; k = number of true directed edges; the methods call about as many pairs as there are true edges).
Rates (per replicate set = the k-th replicate of all networks; mean as bar, every replicate set as a dot):
  reverse edge inferred   fraction of ONE-SIDED edge pairs for which only the reversed orientation is called (the true direction is not)
  both directions inferred   fraction of ONE-SIDED edge pairs for which both orientations are called (the reverse is an extra edge)
  extra edge   (there is no edge at all) fraction of NO-EDGE pairs for which either orientation is called
Two-sided edge pairs cannot be called wrongly; their number is in the csv.
Inputs  : as plot_nonedge_correlated_directed.py (twinfer scores, BEELINE outputs, ground truth; scenario of the two-time split from <analysis_data>/two_time_pair_stats/)
Outputs : final_plots/benchmarks/<set>_network/nonedge_correlated/<set>_directed_errors_by_pair_type.pdf ; plot data <plot_data>/<set>_directed_errors_by_pair_type.csv (one row per replicate set and method: pair-type counts, pairs of each error, rates)
Usage   : source env.sh; python plot_directed_errors_by_pair_type.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# from paper_analysis.benchmarks.compute_spearman_baseline import FIGURE, ROOT      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import FIGURE, ROOT
# from paper_analysis.benchmarks.plot_nonedge_correlated_by_replicate import RNG, save      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_by_replicate import RNG, save
# from paper_analysis.benchmarks.plot_nonedge_correlated_paths import bracket      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_paths import bracket
# from paper_analysis.benchmarks.plot_nonedge_correlated_directed import DIRECTED_METHODS, NAME, runs, selected, two_time_pairs      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_directed import DIRECTED_METHODS, NAME, runs, selected, two_time_pairs

COLOURS = {"reverse edge inferred": "#C97B2E", "both directions inferred": "#285C9A", "extra edge": "#8C8C8C"}
CORRECT = {"correct direction inferred": "#C97B2E", "both directions inferred": "#285C9A", "no edge inferred": "#8C8C8C"}      # the correct outcome of a one-sided edge pair / a two-sided edge pair / a no-edge pair


def main():
    for name, folder in (("synthetic", "synthetic_network"), ("real", "real_network")):
        # d = pd.read_csv(FIGURE / folder / "plot_data" / f"nonedge_correlated_allpairs_{name}_oneclone.csv")      [2026-11-12 replaced: scenario of the one-time-point run; now the two-time split]
        d = two_time_pairs(name, folder)
        info = {k: v for k, v in d.groupby(["set", "network", "rep"])}
        rows = []
        for key, f, bdir, genes, edges in runs(name):
            if key not in info:
                continue
            z = pd.read_csv(f)
            pairs = [(a, b) for a in genes for b in genes if a != b]
            minus = {}
            # for g1, g2, a, b, c in zip(z.gene_1, z.gene_2, z.rho_cross_12, z.rho_cross_21, z.C):   # [2026-11-18 renamed: C -> rho_s]
            for g1, g2, a, b, c in zip(z.gene_1, z.gene_2, z.rho_cross_12, z.rho_cross_21, z.rho_s):
                minus[(g1, g2)], minus[(g2, g1)] = abs(a) - abs(c), abs(b) - abs(c)
            calls = {"TwINFER": selected(minus, pairs, len(edges), False)}
            r = info[key]
            s23 = set()
            for g1, g2 in r[r.scenario.isin([2, 3])][["gene_1", "gene_2"]].itertuples(index=False):
                if np.isfinite(minus.get((g1, g2), np.nan)) and np.isfinite(minus.get((g2, g1), np.nan)):
                    s23.add((g1, g2) if minus[(g1, g2)] >= minus[(g2, g1)] else (g2, g1))
            # calls["TwINFER regulation"] = s23      [2026-11-12 removed: the directed plots show top-k calls only]
            for m in DIRECTED_METHODS:
                g = bdir / m / "rankedEdges.csv"
                if g.exists():
                    e = pd.read_csv(g, sep="\t")
                    e = e[e.Gene1 != e.Gene2]
                    calls[NAME.get(m, m)] = selected({(a, b): w for (a, b), w in e.assign(w=e.EdgeWeight.abs().fillna(0.0)).groupby(["Gene1", "Gene2"]).w.max().items()}, pairs, len(edges), True)
            unordered = [(a, b) for i, a in enumerate(genes) for b in genes[i + 1:]]
            kind = {p: ("two-sided" if (p in edges and (p[1], p[0]) in edges) else "one-sided" if (p in edges or (p[1], p[0]) in edges) else "no edge") for p in unordered}
            for mname, sel in calls.items():
                c = dict.fromkeys(("no edge", "one-sided", "two-sided", "reverse edge inferred", "both directions inferred", "extra edge", "correct direction inferred", "both directions inferred (two-sided)", "no edge inferred"), 0)
                for (a, b), kd in kind.items():
                    c[kd] += 1
                    fw, bw = (a, b) in sel, (b, a) in sel
                    if kd == "no edge" and not (fw or bw):
                        c["no edge inferred"] += 1
                    if kd == "two-sided" and fw and bw:
                        c["both directions inferred (two-sided)"] += 1
                    if kd == "one-sided" and (((a, b) in edges and fw and not bw) or ((b, a) in edges and bw and not fw)):
                        c["correct direction inferred"] += 1
                    if kd == "no edge" and (fw or bw):
                        c["extra edge"] += 1
                    elif kd == "one-sided" and fw and bw:
                        c["both directions inferred"] += 1
                    elif kd == "one-sided":
                        true_dir = (a, b) if (a, b) in edges else (b, a)
                        if (fw or bw) and true_dir not in sel:
                            c["reverse edge inferred"] += 1
                rows.append(dict(set=key[0], network=key[1], rep=key[2], method=mname, **c))
        t = pd.DataFrame(rows).groupby(["rep", "method"])[["no edge", "one-sided", "two-sided", "reverse edge inferred", "both directions inferred", "extra edge", "correct direction inferred", "both directions inferred (two-sided)", "no edge inferred"]].sum().reset_index()
        t["reverse_edge_inferred_rate"] = t["reverse edge inferred"] / t["one-sided"]
        t["both_directions_inferred_rate"] = t["both directions inferred"] / t["one-sided"]
        t["extra_edge_rate"] = t["extra edge"] / t["no edge"]
        t["correct_direction_inferred_rate"] = t["correct direction inferred"] / t["one-sided"]
        t["both_directions_inferred_two_sided_rate"] = t["both directions inferred (two-sided)"] / t["two-sided"]
        t["no_edge_inferred_rate"] = t["no edge inferred"] / t["no edge"]
        t.to_csv(FIGURE / folder / "plot_data" / f"{name}_directed_errors_by_pair_type.csv", index=False)
        # methods = ["TwINFER regulation", "TwINFER"] + [NAME.get(m, m) for m in DIRECTED_METHODS]      [2026-11-12 removed: the directed plots show top-k calls only]
        methods = ["TwINFER"] + [NAME.get(m, m) for m in DIRECTED_METHODS]
        fig, ax = plt.subplots(figsize=(4.6, 2.7))
        w = 0.27
        for k, (lab, col) in enumerate((("correct direction inferred", "correct_direction_inferred_rate"), ("both directions inferred", "both_directions_inferred_two_sided_rate"), ("no edge inferred", "no_edge_inferred_rate"))):
            for mi, m in enumerate(methods):
                v = t[t.method == m][col].to_numpy()
                x = mi + (k - 1) * w
                ax.bar(x, v.mean(), width=w, color=CORRECT[lab], label=lab if mi == 0 else None)
                ax.scatter(x + RNG.uniform(-w / 4, w / 4, len(v)), v, s=2.5, color="black", linewidths=0, zorder=3)
        ax.set_xticks(range(len(methods)))
        # ax.set_xticklabels([m.replace("TwINFER regulation", "TwINFER\nregulation") for m in methods], rotation=0, ha="center", fontsize=6)      [2026-11-25 replaced]
        ax.set_xticklabels([m.replace("TwINFER regulation", "TwINFER\nregulation") for m in [m.replace("SPEARMAN", "co-expression") for m in methods]], rotation=0, ha="center", fontsize=6)      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot
        bracket(ax, -0.4, len(methods) - 1 + 0.4)
        ax.set_ylabel("fraction of all possible pairs of the type", fontsize=7, color="black")
        ax.set_ylim(0, 1.15)
        ax.legend(frameon=False, fontsize=6, loc="upper center", ncol=3)
        ax.tick_params(labelsize=6)
        out = ROOT / "final_plots" / "benchmarks" / folder / "nonedge_correlated"
        save(fig, out, name, "directed_errors_by_pair_type")
        m0 = t[t.method == "TwINFER"].iloc[0]
        print(name, "pairs per replicate set: no edge", round(t[t.method == "TwINFER"]["no edge"].mean(), 1), "one-sided", round(t[t.method == "TwINFER"]["one-sided"].mean(), 1), "two-sided", round(t[t.method == "TwINFER"]["two-sided"].mean(), 1))
        print(t.groupby("method")[["correct_direction_inferred_rate", "both_directions_inferred_two_sided_rate", "no_edge_inferred_rate", "reverse_edge_inferred_rate", "both_directions_inferred_rate", "extra_edge_rate"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
