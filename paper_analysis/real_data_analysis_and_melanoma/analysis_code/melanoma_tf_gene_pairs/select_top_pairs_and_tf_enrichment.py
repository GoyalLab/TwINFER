#!/usr/bin/env python3
"""Top-1000 TF-target pair lists of the two melanoma datasets, their Venn diagram and the TF enrichment of each list (Figure 4).

Figure   : real_data_analysis_and_melanoma (Figure 4): plot data of plot_code/plot_melanoma_venn.py and plot_code/plot_melanoma_tf_enrichment.py.
Datasets : treated (vemurafenib) and untreated melanoma; named FM01 and FM06 in GEO, melanoma_treated_FM01 and melanoma_untreated_FM06 in the saved data folders.
Steps    : 1. Pairs = candidate pairs scored in BOTH datasets (score_tf_target_pairs.py), in the order of the treated file. A pair of
              two TFs (A-B and B-A, same correlation) is kept once.
           2. Per dataset: Stage I = Benjamini-Hochberg on the two-sided normal p of z_rho over these pairs, q <= 0.05; regulators = Lambert
              TFs except CENPA (a histone); gene filter = a non-TF target is removed if it is in exclusion_list_B.json "_union_all"
              (cell cycle, DNA replication, translation, ... GO terms) or is MALAT1 / NEAT1 / XIST / FIRRE / MT-*. -> "listed" pairs.
           3. Three lists per dataset = the 1000 listed pairs with the largest |z_rho| (co-expression), |z_rho_s| (shared), |z_rho_Delta|
              (unshared); ties (|z| equal to 9 decimals) by TF then gene name. Venn regions = which of the three lists each pair is in.
           4. TF enrichment per list: observed = pairs of the TF in the list (a pair of two TFs counts for both); expected = detection-matched: TFs and targets are cut into
              10 detection deciles (fraction of cells of clones with >= 2 cells with >= 1 count; ties broken by name), each pair gets the
              bin (TF decile, target decile), expected = sum over bins of (list pairs in the bin) x (TF's listed pairs in the bin) /
              (listed pairs in the bin); enrichment = observed / expected. p = Monte Carlo (10,000 draws of per-bin hypergeometric
              counts, one seeded generator per dataset and list); BH over TFs with >= 30 listed pairs.
           5. Plot data. Butterfly: per dataset the union of the 10 TFs with the largest unshared and the 10 with the largest shared
              enrichment (TFs with >= 5 observed pairs), unshared-leaning first (largest unshared on top), shared-leaning last (largest shared
              at the bottom). Co-expression: per dataset the 10 TFs with the largest co-expression enrichment (>= 5 observed pairs).
Inputs   : analysis_data/melanoma_tf_gene_pairs/<melanoma_treated_FM01 or melanoma_untreated_FM06>/tf_target_pair_z_scores.csv.gz (score_tf_target_pairs.py; --z-file to use another),
           input_folder/TF_names_v_1.01.txt, input_folder/TF_old_gene_names.csv, input_folder/exclusion_list_B.json, input_folder/exclusion_list_old_gene_names.csv, final_data/<FM01 or FM06>_data/qc_filtered (detection).
Outputs  : analysis_data/melanoma_tf_gene_pairs/   pair_counts.csv, top1000_pairs.csv, tf_enrichment_top1000.csv
           plot_data/   melanoma_venn_regions.csv, melanoma_tf_butterfly.csv, melanoma_tf_coexpression.csv
Usage    : python3 select_top_pairs_and_tf_enrichment.py      (login node: ~3 GB memory, a few minutes)
Requires : numpy, pandas, scipy.
"""
# %% Imports
import sys
import argparse
import json
import os

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import false_discovery_control, norm

# %% Settings
ROOT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
FIGURE_DATA = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma")
ANALYSIS = os.path.join(FIGURE_DATA, "analysis_data", "melanoma_tf_gene_pairs")
STUDY_NAME = {"treated": "FM01", "untreated": "FM06"}      # name in GEO; part of the names of the saved data folders
DATASETS = tuple(STUDY_NAME)
LISTS = (("coexpression", "z_rho"), ("shared", "z_rho_s"), ("unshared", "z_rho_Delta"))     # Venn region code = in co-expression, shared, unshared
NOT_REGULATORS = {"CENPA"}                                # a histone (H3 variant), although it is in the Lambert list
TECHNICAL = {"MALAT1", "NEAT1", "XIST", "FIRRE"}
N_TOP, N_BINS, DRAWS, MIN_K, MIN_OBSERVED, N_SHOWN = 1000, 10, 10000, 30, 5, 10
SEED = 20261123


# %% Functions
def twin_detection(dataset):
    """Fraction of cells of clones with >= 2 cells (barcoded cells only) in which each gene has >= 1 count."""
    study = STUDY_NAME[dataset]
    folder = os.path.join(FIGURE_DATA, "final_data", f"melanoma_{dataset}_{study}", "qc_filtered")
    X = sio.mmread(os.path.join(folder, f"{study.lower()}_qc_counts.mtx"))
    genes = np.array(open(os.path.join(folder, "genes.txt")).read().split())
    obs = pd.read_csv(os.path.join(folder, "obs_metadata.csv"), index_col=0)
    X = (X if X.shape[0] == len(obs) else X.T).tocsr()
    clone = obs.fatemap_clone_singletcode.astype(str)
    barcoded = ((clone.str.len() > 0) & (clone != "nan")).to_numpy()
    size = clone[barcoded].map(clone[barcoded].value_counts()).to_numpy()
    cells = np.flatnonzero(barcoded)[size >= 2]
    return pd.Series(np.asarray((X[cells] > 0).mean(0)).ravel(), index=genes)


def deciles(detection):
    """10 equal-count detection bins; ties broken by gene name (order-independent)."""
    d = detection.sort_index()
    return pd.qcut(d.rank(method="first"), N_BINS, labels=False)


def one_row_per_pair(pairs):
    """Keep one of the two rows A-B and B-A of a pair of TFs: the one whose TF is an allowed regulator, otherwise the first in alphabetical order."""
    both = np.flatnonzero(pairs.gene.isin(set(pairs.TF)).to_numpy())
    P = pairs.iloc[both]
    swapped = (P.TF > P.gene).to_numpy()
    P = P.assign(first=np.where(swapped, P.gene, P.TF), second=np.where(swapped, P.TF, P.gene), row=both, swapped=swapped, excluded=P.TF.isin(NOT_REGULATORS))
    P = P.sort_values(["excluded", "swapped"], kind="stable")
    drop = P.row[P.duplicated(["first", "second"])].to_numpy()
    return pairs.drop(pairs.index[drop]).reset_index(drop=True)


def enrichment(L, top, detection, regulators, rng):
    """Detection-matched enrichment of every TF in one top list (see header, step 4)."""
    tf_bin = deciles(detection.reindex(L.TF.unique()))
    target_bin = deciles(detection.reindex(L.gene.unique()))
    bins = L.TF.map(tf_bin).astype(int).to_numpy() * N_BINS + L.gene.map(target_bin).astype(int).to_numpy()
    M_b = pd.Series(bins).value_counts()
    second = np.flatnonzero(L.gene.isin(regulators).to_numpy())          # pairs of two TFs: the target is a TF as well
    member = pd.DataFrame({"TF": np.concatenate([L.TF.to_numpy(), L.gene.to_numpy()[second]]), "row": np.concatenate([np.arange(len(L)), second])})
    member["bin"] = bins[member.row]
    K_tb = member.groupby(["TF", "bin"]).size()
    K_t = member.groupby("TF").size()
    c_b = pd.Series(bins[top]).value_counts()
    k_t = member.TF[member.row.isin(top)].value_counts()
    rows = []
    for tf, K in K_t.items():
        kb = K_tb.loc[tf]
        sim, expected = np.zeros(DRAWS, np.int64), 0.0
        for b, k in kb.items():
            c = int(c_b.get(b, 0))
            if c == 0:
                continue
            expected += c * k / M_b[b]
            sim += rng.hypergeometric(k, M_b[b] - k, c, size=DRAWS)
        observed = int(k_t.get(tf, 0))
        rows.append(dict(TF=tf, listed_pairs=int(K), observed=observed, expected=expected,
                         enrichment=observed / expected if expected > 0 else np.nan, p=(1 + np.sum(sim >= observed)) / (1 + DRAWS)))
    T = pd.DataFrame(rows)
    T["q"] = np.nan
    testable = T.listed_pairs >= MIN_K
    T.loc[testable, "q"] = false_discovery_control(T.loc[testable, "p"].to_numpy(), method="bh")
    return T


def main():
    """Command line: build the pair lists of both datasets (Stage I, Lambert regulators, gene filter, top lists), the Venn regions, and the detection-matched TF enrichment, and save them with their plot data."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--z-file", nargs=2, metavar=("TREATED_FILE", "UNTREATED_FILE"),
                    help="z-score tables to use instead of analysis_data/.../<melanoma_treated_FM01 or melanoma_untreated_FM06>/tf_target_pair_z_scores.csv.gz (columns TF, gene, z_rho, z_rho_s, z_rho_Delta)")
    ap.add_argument("--old-names", default=os.path.join(FIGURE_DATA, "input_folder", "exclusion_list_old_gene_names.csv"),
                    help="genes of exclusion_list_B.json that the data has under an older symbol (columns gene, current_symbol, reason; from HGNC)")
    ap.add_argument("--tf-old-names", default=os.path.join(FIGURE_DATA, "input_folder", "TF_old_gene_names.csv"),
                    help="TFs that the data has under an older symbol (columns gene, current_symbol; from HGNC), as in score_tf_target_pairs.py")
    ap.add_argument("--analysis-dir", default=ANALYSIS)
    ap.add_argument("--plot-data-dir", default=os.path.join(FIGURE_DATA, "plot_data"))
    a = ap.parse_args()
    os.makedirs(a.analysis_dir, exist_ok=True)
    os.makedirs(a.plot_data_dir, exist_ok=True)
    files = dict(zip(DATASETS, a.z_file)) if a.z_file else {ds: os.path.join(ANALYSIS, f"melanoma_{ds}_{STUDY_NAME[ds]}", "tf_target_pair_z_scores.csv.gz") for ds in DATASETS}
    cols = ["TF", "gene", "z_rho", "z_rho_s", "z_rho_Delta"]
    Z = {ds: pd.read_csv(files[ds], usecols=cols) for ds in DATASETS}
    common = Z["treated"][["TF", "gene"]].merge(Z["untreated"][["TF", "gene"]], on=["TF", "gene"])       # order of the treated file
    common = one_row_per_pair(common)
    tfs = {line.strip() for line in open(os.path.join(FIGURE_DATA, "input_folder", "TF_names_v_1.01.txt")) if line.strip()} - NOT_REGULATORS
    tfs |= set(pd.read_csv(a.tf_old_names).gene)                        # TFs of the list that the data has under an older symbol
    excluded = set(json.load(open(os.path.join(FIGURE_DATA, "input_folder", "exclusion_list_B.json")))["_union_all"])
    excluded |= set(pd.read_csv(a.old_names).gene)                      # genes of the exclusion list that the data has under an older symbol

    counts, tops, regions, tables = [], [], [], []
    for k, ds in enumerate(DATASETS):
        P = common.merge(Z[ds], on=["TF", "gene"], how="left", validate="one_to_one")
        del Z[ds]
        stage1 = false_discovery_control(2 * norm.sf(np.abs(P.z_rho.to_numpy(float))), method="bh") <= 0.05
        regulator = P.TF.isin(tfs)
        g = P.gene
        filtered = ~g.isin(tfs) & (g.isin(excluded) | g.isin(TECHNICAL) | g.str.startswith("MT-"))
        L = P[stage1 & regulator & ~filtered].reset_index(drop=True)
        counts.append(dict(dataset=ds, common_pairs=len(P), stage1=int(stage1.sum()), stage1_regulators=int((stage1 & regulator).sum()),
                           removed_by_gene_filter=int((stage1 & regulator & filtered).sum()), listed=len(L), TFs=len(set(L.TF) | (set(L.gene) & tfs))))
        del P
        detection = twin_detection(ds)
        member = {}
        for j, (name, col) in enumerate(LISTS):
            top = np.lexsort((L.gene.to_numpy(), L.TF.to_numpy(), -L[col].abs().round(9).to_numpy()))[:N_TOP]
            tops.append(L.iloc[top][["TF", "gene", "z_rho", "z_rho_s", "z_rho_Delta"]].assign(dataset=ds, list=name, rank=np.arange(1, N_TOP + 1)))
            member[name] = set(top)
            T = enrichment(L, top, detection, tfs, np.random.default_rng([SEED, k, j]))
            tables.append(T.assign(dataset=ds, list=name))
        every = set().union(*member.values())
        code = pd.Series(["".join(str(int(i in member[n])) for n, _ in LISTS) for i in every]).value_counts()
        for c in ("100", "010", "001", "110", "101", "011", "111"):
            regions.append(dict(dataset=ds, region=c, in_coexpression=int(c[0]), in_shared=int(c[1]), in_unshared=int(c[2]),
                                pairs=int(code.get(c, 0)), percent_of_list=100 * int(code.get(c, 0)) / N_TOP))
        print(ds, counts[-1], {r["region"]: r["pairs"] for r in regions[-7:]}, flush=True)
    pd.DataFrame(counts).to_csv(os.path.join(a.analysis_dir, "pair_counts.csv"), index=False)
    pd.concat(tops, ignore_index=True)[["dataset", "list", "rank", "TF", "gene", "z_rho", "z_rho_s", "z_rho_Delta"]].to_csv(
        os.path.join(a.analysis_dir, "top1000_pairs.csv"), index=False)
    T = pd.concat(tables, ignore_index=True)[["dataset", "list", "TF", "listed_pairs", "observed", "expected", "enrichment", "p", "q"]]
    T.to_csv(os.path.join(a.analysis_dir, "tf_enrichment_top1000.csv"), index=False)
    pd.DataFrame(regions).to_csv(os.path.join(a.plot_data_dir, "melanoma_venn_regions.csv"), index=False)

    butterfly, coexpression = [], []
    for ds in DATASETS:
        t = T[T.dataset == ds]
        best = lambda name: t[(t.list == name) & (t.observed >= MIN_OBSERVED)].sort_values("enrichment", ascending=False, kind="stable").TF.head(N_SHOWN)
        rows = list(dict.fromkeys([*best("unshared"), *best("shared")]))
        e = {name: t[t.list == name].set_index("TF").reindex(rows) for name in ("unshared", "shared")}
        d = pd.DataFrame({"TF": rows, "unshared": e["unshared"].enrichment.fillna(0).to_numpy(), "shared": e["shared"].enrichment.fillna(0).to_numpy(),
                          "observed_unshared": e["unshared"].observed.to_numpy(), "observed_shared": e["shared"].observed.to_numpy(),
                          "q_unshared": e["unshared"].q.to_numpy(), "q_shared": e["shared"].q.to_numpy()})
        group = np.where(d.unshared > d.shared, 0, np.where(d.shared > d.unshared, 2, 1))
        key = np.where(group == 0, -d.unshared, np.where(group == 2, d.shared, 0.0))
        d = d.assign(_g=group, _k=key).sort_values(["_g", "_k"], kind="stable").drop(columns=["_g", "_k"])
        butterfly.append(d.assign(dataset=ds, row=np.arange(len(d))))
        c = t[(t.list == "coexpression") & (t.observed >= MIN_OBSERVED)].sort_values("enrichment", ascending=False, kind="stable").head(N_SHOWN)
        coexpression.append(pd.DataFrame({"dataset": ds, "row": np.arange(len(c)), "TF": c.TF.to_numpy(), "coexpression": c.enrichment.to_numpy(),
                                          "observed": c.observed.to_numpy(), "q": c.q.to_numpy()}))
    B = pd.concat(butterfly, ignore_index=True)
    B[["dataset", "row", "TF", "unshared", "shared", "observed_unshared", "observed_shared", "q_unshared", "q_shared"]].to_csv(
        os.path.join(a.plot_data_dir, "melanoma_tf_butterfly.csv"), index=False)
    pd.concat(coexpression, ignore_index=True).to_csv(os.path.join(a.plot_data_dir, "melanoma_tf_coexpression.csv"), index=False)
    print("wrote", a.analysis_dir, "and", a.plot_data_dir, flush=True)


# %% Main
if __name__ == "__main__":
    main()
