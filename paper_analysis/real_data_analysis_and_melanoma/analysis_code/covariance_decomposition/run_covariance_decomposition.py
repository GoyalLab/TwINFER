#!/usr/bin/env python3
"""Covariance decomposition (z_rho, z_rho_s, z_rho_Delta) of the candidate gene pairs of one real-data unit, with the package function.

Figure   : real_data_analysis_and_melanoma (Figure 5), covariance decomposition of real data.
Purpose  : score every candidate TF -> target pair of one unit (one sample, time point or cell type, see input_folder/units.csv) with the
           clone-size aware statistics of twinfer.inference.covariance_decomposition_z_scores (the TwinScore procedure of
           real_data_scripts/twinscore_pdf_candidates.py; clone-weighted ranks, all within-clone cell pairs weighted 1 / P_c, singletons included).
Cells    : every cell that carries a clone label (singletons included). Values: CP10k = counts / total counts of the cell x 1e4 (float32, total over
           all genes of the matrix), or the raw counts as they are for units with normalisation = raw (SpaceBar).
Genes    : a gene is used if it is detected (count > 0) in at least gene_min_detection (default 5 %) of the scored cells, a TF if detected in at
           least tf_min_detection (default 5 %). The pair of a TF with itself is dropped.
Pairs    : candidate_mode = chipatlas  the ChIP-Atlas pairs of the unit's class (download_chipatlas_targets.py), TF side = the upper-case symbols of
                                       input_folder/TF_names_v_1.01.txt
                           file         a given TF<TAB>gene list (input_folder/<candidate_file>; FM01: yscher's epidermis list)
                           all_pairs    every pair of the detected genes (SpaceBar panel)
Output   : analysis_data/covariance_decomposition/<unit>/pairs.csv.gz   one row per pair: TF, gene, rho, S, rho_s, U, rho_Delta, h_x, h_y, sigma_rho, sigma_rho_s,
                                       sigma_D, z_rho, z_rho_s, z_rho_Delta, q_rho, q_rho_Delta, inference_scenario (1 nothing, 2 regulation, 3 regulation + heterogeneity,
                                       4 heterogeneity; z_rho significant when its Benjamini-Hochberg q-value over all candidate pairs of the
                                       unit is <= 0.05, |z_rho_s| > 2.326, z_rho_Delta significant when its BH q-value over the pairs with significant
                                       z_rho is <= 0.05), target_in_exclusion_list
                                       (cell-cycle / translation / histone / technical genes of exclusion_list_B.json, TFs exempt)
           analysis_data/covariance_decomposition/<unit>/summary.json  cells, clones, twin clones, pairs, scenario counts, data description
Usage    : python run_covariance_decomposition.py --unit FM01 [--out-root DIR] [--chunk-memory-gb 4]
Memory   : the regulator / target blocks are processed in chunks whose size is chosen from the number of within-clone cell pairs so that one
           array stays below --chunk-memory-gb; large units (Watermelon, LARRY day 6, CellTag3) need a batch job (run_covariance_decomposition.sbatch).
Requires : numpy, pandas, scipy, h5py, anndata; the twinfer package (pip install -e package/; REMINDER: becomes `pip install twinfer`).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

# [2026-10-23 replaced: q_values_of_z_rho added]
# from twinfer.inference.covariance_decomposition_z_scores import classify_inference_scenario, clone_twin_stats_matrix
from twinfer.inference.covariance_decomposition_z_scores import classify_inference_scenario, clone_twin_stats_matrix, q_values_of_z_rho, q_values_of_z_rho_Delta
from download_chipatlas_targets import cache_path

import real_data_units as units

# KEYS = ["rho", "S", "C", "U", "rho_Delta", "h_x", "h_y", "sigma_rho", "sigma_C", "sigma_D", "z_rho", "z_rho_s", "z_rho_Delta"]   # [2026-11-18 renamed: C -> rho_s]
KEYS = ["rho", "S", "rho_s", "U", "rho_Delta", "h_x", "h_y", "sigma_rho", "sigma_rho_s", "sigma_D", "z_rho", "z_rho_s", "z_rho_Delta"]
log = lambda *m: print(time.strftime("%H:%M:%S"), *m, flush=True)


def candidate_pairs(row, genes, detected_tf, detected_gene, input_dir):
    """DataFrame (TF, gene) of the candidate pairs of the unit, restricted to detected genes / TFs, without self pairs."""
    if row["candidate_mode"] == "all_pairs":
        panel = sorted(g for g in genes if g in detected_gene)
        i, j = np.triu_indices(len(panel), 1)
        pairs = pd.DataFrame({"TF": np.array(panel)[i], "gene": np.array(panel)[j]})
    elif row["candidate_mode"] == "file":
        pairs = pd.read_csv(os.path.join(input_dir, row["candidate_file"]), sep="\t", header=None, names=["TF", "gene"])
        pairs = pairs[pairs["TF"].isin(detected_tf) & pairs["gene"].isin(detected_gene)]
    elif row["candidate_mode"] == "chipatlas":
        celltypes = [t for t in row["chipatlas_celltypes"].split(";") if t]
        cache = json.load(open(cache_path(row["genome"], row["chipatlas_class"], celltypes, 100.0, input_dir)))
        tf_names = {l.strip().upper() for l in open(os.path.join(input_dir, "TF_names_v_1.01.txt")) if l.strip()}
        rows = [(tf, g) for tf, entry in cache.items() if entry["status"] == "ok" and tf in tf_names and tf in detected_tf
                for g in entry["bound_genes"] if g in detected_gene]
        pairs = pd.DataFrame(rows, columns=["TF", "gene"])
    else:
        raise ValueError(row["candidate_mode"])
    return pairs[pairs["TF"] != pairs["gene"]].drop_duplicates().reset_index(drop=True)


def chunk_sizes(clone, memory_gb):
    """Regulator / target chunk sizes so that (within-clone cell pairs) x chunk x 8 bytes stays below memory_gb per array."""
    _, size = np.unique(clone, return_counts=True)
    n_pairs = float((size * (size - 1) / 2).sum())
    columns = max(1, int(memory_gb * 1e9 / (8 * n_pairs)))
    return min(100, columns), min(300, max(1, 3 * columns)), int(n_pairs)


if __name__ == "__main__":
    root = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
    figure = os.path.join(root, "final_figure_data", "real_data_analysis_and_melanoma")
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", required=True)
    ap.add_argument("--units-csv", default=os.path.join(figure, "input_folder", "units.csv"))
    ap.add_argument("--out-root", default=os.path.join(figure, "analysis_data", "covariance_decomposition"))
    ap.add_argument("--chunk-memory-gb", type=float, default=4.0)
    a = ap.parse_args()
    input_dir = os.path.dirname(a.units_csv)
    row = units.read_units(a.units_csv).loc[a.unit]
    out = os.path.join(a.out_root, a.unit)
    os.makedirs(out, exist_ok=True)

    data = units.load_unit(row)
    scored = np.flatnonzero(data.clone != "")
    counts, clone, total = data.counts[scored], data.clone[scored], data.total[scored]
    log(f"{a.unit}: {len(scored):,} clone-labelled cells of {len(data.clone):,}, {len(set(clone)):,} clones, {data.counts.shape[1]:,} genes ({data.description})")

    detection = np.asarray((counts > 0).mean(axis=0)).ravel()
    gene_index = {g: i for i, g in enumerate(data.genes)}
    detected_gene = set(data.genes[detection >= float(row["gene_min_detection"])])
    detected_tf = set(data.genes[detection >= float(row["tf_min_detection"])])
    pairs = candidate_pairs(row, list(data.genes), detected_tf, detected_gene, input_dir)
    log(f"{len(pairs):,} candidate pairs, {pairs.TF.nunique():,} TFs, {pairs.gene.nunique():,} targets")

    def values(names):
        """cells x len(names) matrix of CP10k (float32) or raw counts."""
        block = counts[:, [gene_index[g] for g in names]].toarray()
        return block if row["normalisation"] == "raw" else block * (1e4 / np.where(total == 0, 1, total))[:, None].astype(np.float32)

    regulators, targets = sorted(pairs.TF.unique()), sorted(pairs.gene.unique())
    chunk_x, chunk_y, n_pairs = chunk_sizes(clone, a.chunk_memory_gb)
    log(f"{n_pairs:,} within-clone cell pairs; chunks {chunk_x} x {chunk_y}; {len(regulators)} x {len(targets)} regulator x target block")
    stats = clone_twin_stats_matrix(values(regulators), values(targets), clone, chunk_x=chunk_x, chunk_y=chunk_y, keys=KEYS)
    ti = pairs.TF.map({g: i for i, g in enumerate(regulators)}).to_numpy()
    gj = pairs.gene.map({g: i for i, g in enumerate(targets)}).to_numpy()
    result = pairs.copy()
    for key in KEYS:
        result[key] = stats[key][ti, gj]
    # [2026-10-23 replaced: z_rho tested with BH over all candidate pairs of the unit (user's rule for real data)]
    # result["inference_scenario"] = classify_inference_scenario(result["z_rho"], result["z_rho_s"], result["z_rho_delta"])
    result["q_rho"] = q_values_of_z_rho(result["z_rho"])
    result["q_rho_Delta"] = q_values_of_z_rho_Delta(result["z_rho_Delta"], result["z_rho"])
    result["inference_scenario"] = classify_inference_scenario(result["z_rho"], result["z_rho_s"], result["z_rho_Delta"], correction="bh")
    excluded = set(json.load(open(os.path.join(input_dir, "exclusion_list_B.json")))["_union_all"])
    result["target_in_exclusion_list"] = result["gene"].isin(excluded) & ~result["gene"].isin(set(l.strip().upper() for l in open(os.path.join(input_dir, "TF_names_v_1.01.txt"))))
    result.to_csv(os.path.join(out, "pairs.csv.gz"), index=False)

    _, size = np.unique(clone, return_counts=True)
    summary = dict(unit=a.unit, description=data.description, n_cells_scored=int(len(scored)), n_clones=int(len(size)), n_clones_ge2=int((size >= 2).sum()),
                   n_within_clone_cell_pairs=n_pairs, n_pairs=int(len(result)), n_tfs=int(len(regulators)), n_targets=int(len(targets)),
                   scenario_counts={str(k): int(v) for k, v in result["inference_scenario"].value_counts().items()},
                   normalisation=row["normalisation"], tf_min_detection=float(row["tf_min_detection"]), gene_min_detection=float(row["gene_min_detection"]),
                   candidate_mode=row["candidate_mode"], candidate_source=row["candidate_file"] or f"ChIP-Atlas {row['genome']} class {row['chipatlas_class']}")
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    log(f"wrote {out}: {summary['scenario_counts']}")
