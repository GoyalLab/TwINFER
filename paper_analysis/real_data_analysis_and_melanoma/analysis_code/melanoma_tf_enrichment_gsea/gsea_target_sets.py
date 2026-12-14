#!/usr/bin/env python3
"""Gene set enrichment (GSEA) of the melanoma target rankings: Hallmark and melanoma-specific gene sets (Figure 5).

Figure   : real_data_analysis_and_melanoma (Figure 5): plot data of plot_code/plot_melanoma_gsea_heatmap.py.
Rankings : per dataset (FM01 vemurafenib-treated, FM06 untreated) three rankings of the targets, from <DS>_target_scores.csv of
           build_pair_lists.py: co-expression = best |z_rho|, unshared = best |z_rho_Delta|, shared = best |z_rho_s| over the target's listed
           pairs (common pairs, Stage I, Lambert regulators, gene filter). Universe = every ranked target (7,728 in both datasets).
GSEA     : classic preranked GSEA (weight p = 0: every hit counts the same; targets ranked by score rounded to 9 decimals, ties by name), sets with 15-500 ranked genes (melanoma-specific: up to 1000;
           the Verfaillie proliferative / invasive signatures have 643-772 genes). Null = the standard preranked gene permutation: 1000 random
           permutations of the gene labels over ALL ranked targets (one seeded generator per dataset x ranking x library), the same
           permutations for every set. NES = ES / mean of the null ES of the same sign; p = fraction of same-sign null ES at least as extreme
           (a set with no same-sign null ES would get NES and p = NaN; none does with these data). q = Benjamini-Hochberg over the sets of one
           library and one ranking.
Libraries: input_folder/h.all.v2024.1.Hs.symbols.gmt (MSigDB Hallmark v2024.1) and input_folder/melanoma_specific.v2024.1.Hs.symbols.gmt
           (17 melanoma sets: Verfaillie 2015 proliferative / invasive, SOX10 targets, MITF targets and regulation, neural crest; built by
           real_data_scripts/meta_programs/build_gsea_libraries_3ca_malignant_melanoma_specific.py); short labels of the melanoma sets from
           input_folder/melanoma_panel_short_names.tsv.
Outputs  : analysis_data/melanoma_tf_enrichment_gsea/gsea_results.csv   every set x ranking x library (ES, NES, p, q, leading edge)
           plot_data/melanoma_gsea_heatmap_<library>.csv                 sets with q <= 0.05 in >= 1 ranking: Term, label, panel, NES, q,
                                                                         row (order of an average-linkage Euclidean clustering of NES, NaN = 0)
Usage    : python gsea_target_sets.py      (login node, a few minutes)
Requires : numpy, pandas, scipy.
"""
# %% Imports
import sys
import argparse
import os
import re

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.stats import false_discovery_control

# %% Settings
ROOT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
FIGURE_DATA = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma")
INPUT = os.path.join(FIGURE_DATA, "input_folder")
ANALYSIS = os.path.join(FIGURE_DATA, "analysis_data", "melanoma_tf_enrichment_gsea")
LIBRARIES = {"hallmark": "h.all.v2024.1.Hs.symbols.gmt", "melanoma_specific": "melanoma_specific.v2024.1.Hs.symbols.gmt"}
RANKINGS = (("coexpression", "best_abs_z_rho"), ("unshared", "best_abs_z_rho_Delta"), ("shared", "best_abs_z_rho_s"))
DATASETS = ("FM01", "FM06")
MIN_SIZE, MAX_SIZE, MAX_SIZE_LIBRARY = 15, 500, {"melanoma_specific": 1000}
N_PERM, Q_MAX, SEED = 1000, 0.05, 20261129


# %% Functions
def read_gmt(path):
    """Read a GMT file into {term: sorted list of genes}."""
    sets = {}
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        if len(p) > 2:
            sets[p[0]] = sorted({g for g in p[2:] if g})
    return sets


def es_rows(pos, n):
    """Classic ES (all hits weight 1) of each row of pos (B x m hit positions in the ranked list of n genes)."""
    pos = np.sort(pos, axis=1)
    m = pos.shape[1]
    cum = np.arange(1, m + 1) / m                                      # running hit fraction right after each hit
    miss = (pos - np.arange(m)) / (n - m)                               # misses up to each hit
    hi = (cum - miss).max(1)
    lo = np.minimum((cum - 1 / m - miss).min(1), 0.0)
    return np.where(np.abs(hi) > np.abs(lo), hi, lo), pos


def label(term, short):
    """Short upper-case label: melanoma sets from the short-name table, Hallmark without the prefix."""
    return short[term] if term in short else re.sub(r"_", " ", term.replace("HALLMARK_", "")).upper()


def gsea(scores, sets, max_size, rng):
    """Classic preranked GSEA of the gene sets against ``scores`` (ties broken by gene name): enrichment score, NES, p from N_PERM gene permutations drawn with ``rng``; returns one row per set within the size limit."""
    key = pd.DataFrame({"s": -scores.round(9).to_numpy(), "g": scores.index.to_numpy()})
    order = scores.iloc[np.lexsort((key.g.to_numpy(), key.s.to_numpy()))]   # score rounded to 9 decimals (descending), then gene name
    genes = order.index.to_numpy()
    n = len(genes)
    rank_pos = pd.Series(np.arange(n), index=genes)
    perms = np.empty((N_PERM, n), np.int32)
    for j in range(N_PERM):
        perms[j] = rng.permutation(n)                                   # gene i is replaced by gene perms[j, i]
    rows = []
    for term, members in sets.items():
        idx = rank_pos.reindex(members).dropna().to_numpy(int)
        if not (MIN_SIZE <= len(idx) <= max_size):
            continue
        es, spos = es_rows(idx[None, :], n)
        es = float(es[0])
        null, _ = es_rows(perms[:, idx], n)
        same = null[null >= 0] if es >= 0 else null[null < 0]
        if len(same) == 0:
            nes, p = np.nan, np.nan
        else:
            nes = es / (same.mean() if es >= 0 else -same.mean())
            p = (np.sum(same >= es) if es >= 0 else np.sum(same <= es)) / len(same)
        sp = spos[0]
        walk = np.arange(1, len(sp) + 1) / len(sp) - (sp - np.arange(len(sp))) / (n - len(sp))
        edge = sp[: int(np.argmax(walk)) + 1] if es >= 0 else sp[int(np.argmin(walk - 1 / len(sp))):]
        rows.append(dict(term=term, size=len(idx), ES=es, NES=nes, p=p, n_same_sign_null=len(same),
                         leading_edge=";".join(genes[edge]), leading_edge_n=len(edge)))
    T = pd.DataFrame(rows)
    T["q"] = np.nan
    ok = T.p.notna()
    T.loc[ok, "q"] = false_discovery_control(T.p[ok].to_numpy(float), method="bh")
    return T, n


def main():
    """Command line: run the GSEA of every dataset, ranking and library, adjust p-values within each library and ranking, and save the heat-map data."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-dir", default=ANALYSIS)
    ap.add_argument("--plot-data-dir", default=os.path.join(FIGURE_DATA, "plot_data"))
    a = ap.parse_args()
    short = pd.read_csv(os.path.join(INPUT, "melanoma_panel_short_names.tsv"), sep="\t").set_index("term")["short_name"].to_dict()
    results = []
    for k, ds in enumerate(DATASETS):
        G = pd.read_csv(os.path.join(a.analysis_dir, f"{ds}_target_scores.csv"), index_col=0)
        for j, (ranking, col) in enumerate(RANKINGS):
            for m, (library, gmt) in enumerate(LIBRARIES.items()):
                T, n = gsea(G[col].dropna(), read_gmt(os.path.join(INPUT, gmt)), MAX_SIZE_LIBRARY.get(library, MAX_SIZE),
                            np.random.default_rng([SEED, k, j, m]))
                results.append(T.assign(dataset=ds, ranking=ranking, library=library, n_genes_ranked=n))
                print(ds, ranking, library, f"{len(T)} sets, {n:,} genes, q <= 0.05: {int((T.q <= Q_MAX).sum())}, NES not estimable: {int(T.NES.isna().sum())}", flush=True)
    R = pd.concat(results, ignore_index=True)
    R[["library", "dataset", "ranking", "term", "size", "ES", "NES", "p", "q", "n_same_sign_null", "leading_edge_n", "leading_edge",
       "n_genes_ranked"]].to_csv(os.path.join(a.analysis_dir, "gsea_results.csv"), index=False)

    panels = [f"{ds}_{r}" for ds in DATASETS for r, _ in RANKINGS]           # column order of the heatmap
    for library in LIBRARIES:
        d = R[R.library == library].assign(panel=lambda x: x.dataset + "_" + x.ranking)
        q = d.pivot(index="term", columns="panel", values="q")[panels]
        keep = q.index[(q <= Q_MAX).any(axis=1)]
        nes = d.pivot(index="term", columns="panel", values="NES")[panels].loc[keep]
        order = leaves_list(linkage(nes.fillna(0).to_numpy(), "average", metric="euclidean")) if len(nes) > 1 else np.arange(len(nes))
        row = {t: i for i, t in enumerate(nes.index[order])}
        out = d[d.term.isin(keep)].assign(row=lambda x: x.term.map(row), label=lambda x: [label(t, short) for t in x.term])
        out = out.rename(columns={"term": "Term"})[["Term", "label", "panel", "NES", "q", "row"]].sort_values(["row", "panel"])
        out.to_csv(os.path.join(a.plot_data_dir, f"melanoma_gsea_heatmap_{library}.csv"), index=False)
        print(library, f"{len(keep)} sets in the heatmap", flush=True)


# %% Main
if __name__ == "__main__":
    main()
