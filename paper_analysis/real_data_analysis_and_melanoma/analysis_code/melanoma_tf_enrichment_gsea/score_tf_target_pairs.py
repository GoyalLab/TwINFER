#!/usr/bin/env python3
"""Twin-clone covariance decomposition z-scores of every candidate TF-target pair of one melanoma dataset (Figure 5, melanoma panels).

Figure   : real_data_analysis_and_melanoma (Figure 5): input of the Venn diagram and the TF enrichment plots (build_pair_lists.py).
Datasets : FM01 = vemurafenib-treated melanoma, FM06 = untreated melanoma (FateMap, Goyal et al.); cells with a clone barcode only.
Candidates
         : every TF of the Lambert et al. list (TF_names_v_1.01.txt) detected in >= 5 % of the barcoded cells, paired with every gene
           detected in >= 5 % of the barcoded cells, except MALAT1, NEAT1 and the mitochondrial genes (MT-*) and except the TF itself.
           FM01: 775 TFs x 10,373 targets = 8,038,300 pairs; FM06: 613 TFs x 9,085 targets = 5,568,492 pairs.
Scoring  : twinfer.inference.covariance_decomposition_z_scores.clone_twin_stats_matrix on CP10k values (counts x 1e4 / total counts of
           the cell), variance="exact", include_singletons=False (cells of clones with >= 2 cells), one call per TF over all its targets.
           Within-clone shuffles (only for p_rho_Delta of pairs with n_eff < 20) use seed 7500 + index of the TF in the sorted TF list.
Outputs  : <out-dir>/<DATASET>/tf_target_pair_z_scores.csv.gz   one row per candidate pair, TFs in alphabetical order, targets in the
           order of genes.txt; columns TF, gene and the KEYS below.
           <out-dir>/<DATASET>/plan.csv                         per-TF cost estimate used to balance the parts.
Run      : 1) --plan (a few minutes), 2) --part k --n-parts n for k = 0..n-1 (SLURM array, run_score_tf_target_pairs.sbatch;
           FM01 is ~370 CPU-h, mostly within-clone shuffles of small clones, FM06 ~4 CPU-h), 3) --combine --n-parts n.
           --tfs A,B scores only those TFs (test mode) into <out-dir>/<DATASET>/test_<A_B>.csv.gz.
Usage    : python score_tf_target_pairs.py --dataset FM06 --plan
           python score_tf_target_pairs.py --dataset FM06 --part 0 --n-parts 2
           python score_tf_target_pairs.py --dataset FM06 --combine --n-parts 2
Requires : the twinfer package (pip install -e package/; REMINDER: pip install twinfer once released), numpy, pandas, scipy.
"""
import argparse
import glob
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import scipy.io as sio

REPO = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "package"))
from twinfer.inference.covariance_decomposition_z_scores import (CloneStructure, N_EFF_MIN, clone_twin_stats_matrix,  # noqa: E402
                                                                  drop_singletons, weighted_ranks)

ROOT = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
FIGURE_DATA = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma")
DATA = {"FM01": ("FM01_data/qc_filtered", "fm01_qc_counts.mtx"), "FM06": ("FM06_data/qc_filtered", "fm06_qc_counts.mtx")}
TF_FILE = os.path.join(FIGURE_DATA, "input_folder", "TF_names_v_1.01.txt")
DETECTION_MIN = 0.05                                     # fraction of barcoded cells with >= 1 count, for TFs and targets
NOT_TARGETS = {"MALAT1", "NEAT1"}                        # plus every gene starting with MT-
KEYS = ["rho", "S", "rho_s", "rho_Delta", "h_x", "h_y", "sigma_rho", "sigma_rho_s", "sigma_D", "z_rho", "z_rho_s", "z_rho_Delta",
        "n_eff", "p_rho_Delta", "B_rho_Delta"]
SEED_BASE = 7500
COST_PAIR, COST_SHUFFLE = 0.0025, 1.1                    # seconds per pair and per pair that needs shuffles (for balancing the parts)
T0 = time.time()


def log(*message):
    print(f"[{time.time() - T0:.0f}s]", *message, flush=True)


def load(dataset):
    """Counts of the barcoded cells (cells x genes, CSC), gene names, clone labels and the CP10k factor of every cell."""
    folder, matrix = DATA[dataset]
    folder = os.path.join(FIGURE_DATA, "final_data", folder)
    X = sio.mmread(os.path.join(folder, matrix))
    genes = np.array(open(os.path.join(folder, "genes.txt")).read().split())
    obs = pd.read_csv(os.path.join(folder, "obs_metadata.csv"), index_col=0, dtype={"replicate": str})
    X = (X if X.shape[0] == len(obs) else X.T).tocsr().astype(np.float32)
    clone = obs["fatemap_clone_singletcode"].astype(str).to_numpy()
    barcoded = np.flatnonzero(((pd.Series(clone).str.len() > 0) & (pd.Series(clone) != "nan")).to_numpy())
    X, clone = X[barcoded], clone[barcoded]
    total = np.asarray(X.sum(1)).ravel()
    total[total == 0] = 1
    return X.tocsc(), genes, clone, (np.float32(1e4) / total.astype(np.float32)).astype(np.float32)


def candidates(X, genes):
    """TFs (alphabetical) and targets (genes.txt order) of the candidate grid."""
    detection = np.asarray((X > 0).mean(0)).ravel()
    lambert = {line.strip() for line in open(TF_FILE) if line.strip()}
    detected = detection >= DETECTION_MIN
    tfs = sorted(g for g, d in zip(genes, detected) if d and g in lambert)
    targets = [g for g, d in zip(genes, detected) if d and g not in NOT_TARGETS and not g.startswith("MT-")]
    return tfs, targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATA))
    ap.add_argument("--out-dir", default=os.path.join(FIGURE_DATA, "analysis_data", "melanoma_tf_enrichment_gsea"))
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--part", type=int)
    mode.add_argument("--combine", action="store_true")
    mode.add_argument("--tfs", help="comma-separated TFs: test mode")
    ap.add_argument("--n-parts", type=int)
    a = ap.parse_args()
    out = os.path.join(a.out_dir, a.dataset)
    os.makedirs(out, exist_ok=True)

    X, genes, clone, factor = load(a.dataset)
    tfs, targets = candidates(X, genes)
    index = {g: i for i, g in enumerate(genes)}
    twin = drop_singletons(clone)
    log(f"{a.dataset}: {len(clone):,} barcoded cells, {int(twin.sum()):,} in clones with >= 2 cells; {len(tfs)} TFs x {len(targets):,} targets")

    def values(names):
        """CP10k values of these genes in every barcoded cell (cells x genes)."""
        return np.asarray(X[:, [index[g] for g in names]].todense(), dtype=np.float32) * factor[:, None]

    if a.combine:
        # [2026-11-29: the all-in-memory combine (below, commented) was killed at the 3 GB login limit for FM01 and FM06 ->
        #  matrix freed first, output written in alphabetical blocks of TFs (same rows, same order, same values)]
        # files = sorted(glob.glob(os.path.join(out, "parts", "part_*.csv.gz")))
        # assert len(files) == a.n_parts, f"{len(files)} of {a.n_parts} parts present"
        # table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        # order = {tf: k for k, tf in enumerate(tfs)}
        # table = table.assign(_k=table.TF.map(order)).sort_values("_k", kind="stable").drop(columns="_k").reset_index(drop=True)
        # expected = sum(len(targets) - (tf in set(targets)) for tf in tfs)
        # assert len(table) == expected and not table.duplicated(["TF", "gene"]).any(), "parts do not cover every candidate pair once"
        # table.to_csv(os.path.join(out, "tf_target_pair_z_scores.csv.gz"), index=False)
        # log(f"wrote {len(table):,} pairs")
        # return
        del X
        files = sorted(glob.glob(os.path.join(out, "parts", "part_*.csv.gz")))
        assert len(files) == a.n_parts, f"{len(files)} of {a.n_parts} parts present"
        target_set = set(targets)
        path = os.path.join(out, "tf_target_pair_z_scores.csv.gz")
        if os.path.exists(path):
            os.remove(path)                                     # this function's own output; written again below
        n_written, block = 0, 60
        for start in range(0, len(tfs), block):
            these = tfs[start:start + block]
            order = {tf: k for k, tf in enumerate(these)}
            table = pd.concat([c[c.TF.isin(order)] for f in files for c in pd.read_csv(f, chunksize=500_000)], ignore_index=True)
            table = table.assign(_k=table.TF.map(order)).sort_values("_k", kind="stable").drop(columns="_k")
            expected = sum(len(targets) - (tf in target_set) for tf in these)
            assert len(table) == expected and not table.duplicated(["TF", "gene"]).any(), f"parts do not cover the pairs of {these[0]}..{these[-1]} once"
            for tf, g in table.groupby("TF", sort=False):       # targets of each TF in genes.txt order (as scored)
                assert g.gene.tolist() == [t for t in targets if t != tf], f"target order of {tf}"
            table.to_csv(path, index=False, mode="a", header=start == 0)
            n_written += len(table)
            log(f"TFs {start + 1}-{start + len(these)}: {n_written:,} pairs written")
        log(f"wrote {n_written:,} pairs")
        return

    if a.plan:            # per TF: pairs and pairs with n_eff < N_EFF_MIN (they need shuffles) -> cost estimate
        s = CloneStructure(clone[twin])
        inv, n = s.clone_of_cell, np.bincount(s.clone_of_cell).astype(float)
        need = sorted(set(tfs) | set(targets))
        SS = np.empty((len(n), len(need)))
        for j in range(0, len(need), 200):
            V = values(need[j:j + 200])[twin].astype(np.float64)
            for k in range(V.shape[1]):
                r = weighted_ranks(V[:, k], s.w)
                m = np.bincount(inv, weights=r) / n
                SS[:, j + k] = np.bincount(inv, weights=(r - m[inv]) ** 2)
        col = {g: j for j, g in enumerate(need)}
        w3 = 4 / (n - 1) ** 3
        rows = []
        for tf in tfs:
            tg = [g for g in targets if g != tf]
            v = SS[:, [col[g] for g in tg]] * (SS[:, col[tf]] * w3)[:, None]
            with np.errstate(all="ignore"):
                n_eff = v.sum(0) ** 2 / (v ** 2).sum(0)
            rows.append(dict(TF=tf, pairs=len(tg), low_n_eff=int(np.sum(n_eff < N_EFF_MIN))))
        plan = pd.DataFrame(rows)
        plan["cost_s"] = COST_PAIR * plan.pairs + COST_SHUFFLE * plan.low_n_eff
        plan.to_csv(os.path.join(out, "plan.csv"), index=False)
        log(f"plan: {plan.pairs.sum():,} pairs, estimated {plan.cost_s.sum() / 3600:.1f} CPU-h")
        return

    if a.tfs:
        mine, tag = [tf for tf in tfs if tf in set(a.tfs.split(","))], "test_" + a.tfs.replace(",", "_")
    else:                 # greedy balance of the estimated cost over the parts
        plan = pd.read_csv(os.path.join(out, "plan.csv")).set_index("TF").reindex(tfs)
        assert plan.cost_s.notna().all(), "plan.csv does not match the TFs"
        load_, owner = np.zeros(a.n_parts), {}
        for tf in plan.cost_s.sort_values(ascending=False).index:
            k = int(np.argmin(load_))
            owner[tf] = k
            load_[k] += plan.cost_s[tf]
        mine, tag = [tf for tf in tfs if owner[tf] == a.part], f"part_{a.part:02d}"
        log(f"part {a.part}/{a.n_parts}: {len(mine)} TFs, estimated {load_[a.part] / 3600:.2f} h")
    seed = {tf: SEED_BASE + k for k, tf in enumerate(tfs)}
    parts = []
    for k, tf in enumerate(mine):
        tg = [g for g in targets if g != tf]
        res = clone_twin_stats_matrix(values([tf]).astype(np.float64), values(tg).astype(np.float64), clone, chunk_y=100, keys=KEYS,
                                      variance="exact", include_singletons=False, shuffle_seed=seed[tf])
        parts.append(pd.DataFrame({"TF": tf, "gene": tg, **{key: res[key][0] for key in KEYS}}))
        log(f"TF {k + 1}/{len(mine)} {tf}: {len(tg):,} targets")
    table = pd.concat(parts, ignore_index=True)
    if a.tfs:
        table.to_csv(os.path.join(out, f"{tag}.csv.gz"), index=False)
    else:
        os.makedirs(os.path.join(out, "parts"), exist_ok=True)
        table.to_csv(os.path.join(out, "parts", f"{tag}.csv.gz"), index=False)
    log(f"wrote {tag}: {len(table):,} pairs")


if __name__ == "__main__":
    main()
