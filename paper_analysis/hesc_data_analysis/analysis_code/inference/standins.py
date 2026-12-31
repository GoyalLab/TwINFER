#!/usr/bin/env python3
"""Stand-in genes for the TFs of the ChIP edge list, their Stage I pairs, and the shared draw table.

Stand-in : a non-TF gene s that takes TF t's place and keeps t's targets.
Pool     : universe genes that are no TF, not on exclusion list B, and not MT-, MALAT1, XACT, NEAT1, XIST, TSIX, RPL23AP7.
Per TF   : removed from the pool: t itself and t's Stage I targets; if h0(t) > 0 only genes with h0 > 0 (TwINFER needs h > 0), else only genes with h0 <= 0.
           The K = 30 nearest genes by Euclidean distance on pool-standardised log mean expression at 0 h and 15 h, detection at 0 h and 15 h,
           change of log mean (15 h - 0 h), and log1p(number of t's Stage I targets that pass Stage I with the gene). Heritability is not matched.
Pairs    : s -> each Stage I target of t that passes Stage I with s (twin cells at 15 h, |z_rho| cutoff of tf_pairs.py).
Draws    : 1,000 draws, one stand-in per TF (TFs with h0 > 0 that have a ChIP edge with h0 > 0 in both genes), each gene once per draw when possible.
Inputs   : tf_pairs.py outputs, preprocessing/, h5ad.
Outputs  : analysis_data/inference/standins/{candidates.csv, standin_pairs.csv.gz, draws.csv.gz}
Usage    : python3 standins.py [--edges FILE] [--pairs FOLDER of tf_pairs.py] [--out FOLDER]      Runtime: about 30 minutes on 4 cores, < 8 GB."""
# %% Imports
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd
from common import CFG, OUT, PRE, TWINS, Data, excluded_genes, stage1_cutoff, tf_names

# %% Settings
FEATURES = ["lmean0", "lmean15", "det0", "det15", "change"]


# %% Functions
class Stage1Matrix:
    """Stage I rho / z_rho at 15 h of every pool gene (rows) against the given column genes; kept so that several edge lists can share it."""

    def __init__(self, d, pool):
        """Start an empty Stage I matrix for the genes of ``pool`` (rho and z, no columns yet)."""
        self.d, self.pool, self.cols = d, pool, np.array([], dtype=object)
        self.rho = np.empty((len(pool), 0), np.float32); self.z = np.empty((len(pool), 0), np.float32)

    def add(self, genes):
        """Add the Stage I correlation (rho and z) of every pool gene with the new genes ``genes`` (columns already present are skipped)."""
        new = np.array(sorted(set(genes) - set(self.cols)), dtype=object)
        if not len(new): return
        rho = np.empty((len(self.pool), len(new)), np.float32); z = np.empty_like(rho); t0 = time.time()
        columns = self.d.u[new].values
        for a in range(0, len(self.pool), 25):
            s = TWINS(self.d.X["T15"][:, self.d.u[self.pool[a:a + 25]].values].astype(float), self.d.X["T15"][:, columns].astype(float),
                      self.d.clone["T15"], chunk_y=1000, keys=["rho", "z_rho"])
            rho[a:a + 25], z[a:a + 25] = s["rho"], s["z_rho"]
            if a % 1000 == 0: print(f"  Stage I matrix {a}/{len(self.pool)} x {len(new)} ({time.time() - t0:.0f} s)", flush=True)
        self.rho, self.z, self.cols = np.hstack([self.rho, rho]), np.hstack([self.z, z]), np.r_[self.cols, new]
        position = pd.Series(np.arange(len(self.cols)), index=self.cols)
        for i, g in enumerate(self.pool):
            if g in position.index: self.z[i, position[g]] = 0; self.rho[i, position[g]] = 0          # no self pair


def build(d, matrix, edges, tf_pairs, h, cutoff):
    """Stand-in candidates for every TF of the ChIP list (the K nearest non-TF genes by matched expression features) and their Stage I pairs (|z_rho| >= ``cutoff``); returns (candidates, pairs)."""
    pool = matrix.pool
    own = tf_pairs.groupby("x").y.apply(set).to_dict()
    chip = edges.groupby("x").y.apply(set).to_dict()
    tfs = sorted(chip, key=lambda t: (-len(own.get(t, ())), -len(chip[t]), t))
    targets = np.array(sorted(set().union(*[own.get(t, set()) for t in tfs])), dtype=object)
    matrix.add(np.r_[targets, np.array(tfs, dtype=object)])
    column = pd.Series(np.arange(len(matrix.cols)), index=matrix.cols)
    passes = np.abs(matrix.z) >= cutoff - 1e-9
    log_mean = {t: np.log1p(d.X[t].mean(0)) for t in ("T0", "T15")}
    F = pd.DataFrame({"lmean0": log_mean["T0"], "lmean15": log_mean["T15"], "det0": d.detection["T0"].values, "det15": d.detection["T15"].values,
                      "change": log_mean["T15"] - log_mean["T0"]}, index=d.genes)
    Fp = F.loc[pool, FEATURES]; mean, sd = Fp.mean(), Fp.std().replace(0, 1); Fz = ((Fp - mean) / sd).values
    h0_pool = h.h0.reindex(pool).values
    count_sd = np.log1p(passes[:, column[targets].values].sum(1)).std()
    K, K_MIN = CFG["standin_max_candidates"], CFG["standin_min_candidates"]
    candidates, pairs = [], []
    for t in tfs:
        y = np.array(sorted(own.get(t, set())), dtype=object); j = column[y].values if len(y) else np.array([], int)
        n_pass = passes[:, j].sum(1) if len(j) else np.zeros(len(pool), int)
        allowed = ~np.isin(pool, y) & (pool != t)
        h_t = h.h0[t]; assert np.isfinite(h_t), t
        allowed &= (h0_pool > 0) if h_t > 0 else (h0_pool <= 0)
        assert allowed.sum() >= K_MIN, (t, "too few candidates")
        k = int(min(K, allowed.sum()))
        distance = ((Fz - ((F.loc[t, FEATURES] - mean) / sd).values) ** 2).sum(1) + ((np.log1p(n_pass) - np.log1p(len(j))) / max(count_sd, 1e-9)) ** 2
        distance = np.where(allowed, distance, np.inf)
        for rank, i in enumerate(np.argsort(distance, kind="stable")[:k]):
            candidates.append(dict(TF=t, rank=rank, cand=pool[i], dist=float(distance[i]), cand_pass=int(n_pass[i]), TF_pass=len(j)))
            if len(j):
                ok = passes[i, j]
                pairs.append(pd.DataFrame(dict(TF=t, x=pool[i], y=y[ok], rho_15h=matrix.rho[i, j[ok]], z_rho_15h=matrix.z[i, j[ok]])))
    candidates, pairs = pd.DataFrame(candidates), pd.concat(pairs, ignore_index=True)
    pairs["h0_x"], pairs["h0_y"] = h.h0.reindex(pairs.x).values, h.h0.reindex(pairs.y).values
    return candidates, pairs


def draw_table(edges, h, candidates):
    """Shared draw table: for every draw one candidate per TF, each gene used once per draw when possible."""
    e = edges[(h.h0.reindex(edges.x).values > 0) & (h.h0.reindex(edges.y).values > 0)]
    tfs = sorted(e.x.unique())
    by_tf = {t: candidates[candidates.TF == t].sort_values("rank").cand.values for t in tfs}
    rng = np.random.default_rng(CFG["standin_seed"]); rows = []
    for draw in range(CFG["standin_draws"]):
        used = set()
        for t in rng.permutation(tfs):
            c = by_tf[t]; free = [k for k in rng.permutation(len(c)) if c[k] not in used]
            k = free[0] if free else rng.integers(len(c)); used.add(c[k]); rows.append((draw, t, c[k]))
    return pd.DataFrame(rows, columns=["draw", "TF", "cand"]).sort_values(["draw", "TF"]).reset_index(drop=True)


def run(d, matrix, edge_file, pair_folder, out):
    """Build the stand-ins and the draw table from the pair folder and the ChIP edge file, write the three outputs to ``out`` and return them."""
    h = pd.read_csv(pair_folder / "gene_heritability.csv", index_col="gene")
    tf_pairs = pd.read_csv(pair_folder / "tf_stage1_pairs.csv.gz")
    edges = d.edges(edge_file)
    candidates, pairs = build(d, matrix, edges, tf_pairs, h, stage1_cutoff(pair_folder))
    draws = draw_table(edges, h, candidates)
    out.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(out / "candidates.csv", index=False); pairs.to_csv(out / "standin_pairs.csv.gz", index=False); draws.to_csv(out / "draws.csv.gz", index=False)
    print("TFs", candidates.TF.nunique(), "| candidates", len(candidates), "| stand-in Stage I pairs", len(pairs), "| draw rows", len(draws), "->", out, flush=True)
    return candidates, pairs, draws


def new_matrix(d):
    """Stage I matrix over the pool of genes that are no TF, not excluded and not on the stand-in exclusion lists."""
    tfs, excluded = tf_names(), excluded_genes()
    pool = np.array([g for g in d.genes if g.upper() not in tfs and g not in excluded and g not in CFG["standin_excluded_genes"]
                     and not g.startswith(tuple(CFG["standin_excluded_prefixes"]))], dtype=object)
    print("pool", len(pool), "genes", flush=True)
    return Stage1Matrix(d, pool)


# %% Main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--edges", type=Path, default=PRE / "chip_atlas_tf_gene_edges.tsv")
    ap.add_argument("--pairs", type=Path, default=OUT)
    ap.add_argument("--out", type=Path, default=OUT / "standins")
    a = ap.parse_args()
    d = Data()
    run(d, new_matrix(d), a.edges, a.pairs, a.out)
