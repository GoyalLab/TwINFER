#!/usr/bin/env python3
"""Direction test of every pair that needs one: the TF pairs and the stand-in pairs that pass Stage I with h > 0 in both genes.

Rule     : z, z' = standardised clone means of the ranks at 0 h, at 15 h over the M cross-time clones.
           rho_dag(x -> y) = mean z(x) z'(y);   L = mean e z'(y), e = z(x) - k z(y), k = rho_s(x, y) / h(y) at 0 h (twin cells).
           p(rho_dag): two-sided, re-pairing of the 0 h and 15 h clones (20,000 shuffles; pairs with a count <= 10 get 200,000 more).
           p(L): larger of the re-pairing p (k fixed) and the normal p with var(L) = var(e) var(z') / (M - 1) + rho_dag(y -> y)^2 var(k),
           var(k) from a delete-one-clone jackknife over the 0 h clones with twins.
           p_dir: larger of p(rho_dag) and p(L); 1 if rho_dag and L have opposite signs.
           Rule of yscher, "Direction of TF-target pairs from cross-sample twins" (2026-11-19).
Chunks   : the pairs are split by regulator into direction_chunks parts; the shuffles do not depend on the pairs, so the split does not change any value.
Inputs   : tf_pairs.py and standins.py outputs, h5ad, preprocessing/.
Outputs  : analysis_data/inference/direction/chunk<NN>.csv.gz;  --combine -> direction/direction_all_pairs.csv.gz
Usage    : python direction_test.py --chunk I   (I = 0 .. direction_chunks - 1)    |    python direction_test.py --combine
           python direction_test.py --pair-file FILE --out FILE   (any list with columns x, y)
Requires : about 8 GB and 30 minutes per chunk."""
# %% Imports
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
from common import CFG, OUT, TWINS, Data, weighted_ranks

# %% Settings
DIR = OUT / "direction"


# %% Functions
def tested_pairs(inference=OUT):
    """Unique (x, y) of the TF pairs and the stand-in pairs, h0 > 0 in both genes, sorted by x then y."""
    tf = pd.read_csv(inference / "tf_stage1_pairs.csv.gz", usecols=["x", "y", "h0_x", "h0_y"])
    st = pd.read_csv(inference / "standins/standin_pairs.csv.gz", usecols=["x", "y", "h0_x", "h0_y"])
    p = pd.concat([tf, st], ignore_index=True)
    p = p[(p.h0_x > 0) & (p.h0_y > 0)].drop_duplicates(["x", "y"])
    return p[["x", "y"]].sort_values(["x", "y"]).reset_index(drop=True)


def direction_test(d, pairs):
    """Direction test of the pairs in ``pairs`` (columns x, y): rho_dag and L in both directions with re-pairing shuffle p-values and the normal p of L (see the module header for the rule); returns one row per pair."""
    t0 = time.time()
    genes = sorted(set(pairs.x) | set(pairs.y)); u = pd.Series(np.arange(len(genes)), index=genes)
    X = {t: d.X[t][:, d.u[genes].values] for t in ("T0", "T15")}
    M = len(d.cross); Z = {}
    for t in ("T0", "T15"):                                           # clone means of the cell-weighted ranks (every clone weighs 1)
        cl = d.clone[t]; w = 1 / pd.Series(cl).map(pd.Series(cl).value_counts()).values
        ci = pd.Series(np.arange(M), index=d.cross).reindex(cl).values; keep = ~np.isnan(ci); ci = ci[keep].astype(int)
        G = np.zeros((M, keep.sum())); G[ci, np.arange(keep.sum())] = 1; G /= G.sum(1, keepdims=True)
        m1, m2 = np.empty((M, len(genes))), np.empty((M, len(genes)))
        for q in range(len(genes)):
            rank = weighted_ranks(X[t][:, q].astype(float), w).astype(np.float32).astype(float)[keep]
            m1[:, q], m2[:, q] = G @ rank, G @ (rank * rank)
        Z[t] = (m1 - m1.mean(0)) / np.sqrt(m2.mean(0) - m1.mean(0) ** 2)
    Z0, Z1 = Z["T0"], Z["T15"]
    xi, yi = u[pairs.x].values, u[pairs.y].values
    xa, ya = np.unique(xi), np.unique(yi); px, py = np.searchsorted(xa, xi), np.searchsorted(ya, yi)

    def twin_stats(keep):
        """rho_s and the heritabilities of x and y at 0 h for the twin cells in ``keep`` (used by the jackknife)."""
        r = TWINS(X["T0"][keep][:, xa].astype(float), X["T0"][keep][:, ya].astype(float), d.clone["T0"][keep], keys=["rho_s", "h_x", "h_y"])
        return r["rho_s"][px, py], r["h_x"][px, py], r["h_y"][px, py]

    rho_s, h_x, h_y = twin_stats(np.ones(len(d.clone["T0"]), bool))
    k_fw, k_rv = rho_s / h_y, rho_s / h_x
    counts = pd.Series(d.clone["T0"]).value_counts(); sisters = counts.index[counts >= 2].to_numpy()
    KF, KR = np.empty((len(sisters), len(pairs))), np.empty((len(sisters), len(pairs)))
    for j, c in enumerate(sisters):
        s, hx, hy = twin_stats(d.clone["T0"] != c)
        with np.errstate(divide="ignore", invalid="ignore"): KF[j], KR[j] = s / hy, s / hx
        if j % 50 == 0: print(f"  jackknife clone {j}/{len(sisters)} ({time.time() - t0:.0f} s)", flush=True)

    def jackknife_sd(A):
        """Delete-one jackknife standard deviation of each column of ``A`` (NaN entries ignored)."""
        A = np.where(np.isfinite(A), A, np.nan); n = np.isfinite(A).sum(0)
        return np.sqrt((n - 1) / n * np.nansum((A - np.nanmean(A, 0)) ** 2, 0))

    sk_fw, sk_rv = jackknife_sd(KF), jackknife_sd(KR); del KF, KR
    f, r = (Z0[:, xi] * Z1[:, yi]).mean(0), (Z0[:, yi] * Z1[:, xi]).mean(0)
    self_x, self_y = (Z0[:, xi] * Z1[:, xi]).mean(0), (Z0[:, yi] * Z1[:, yi]).mean(0)
    Ef, Er = Z0[:, xi] - k_fw * Z0[:, yi], Z0[:, yi] - k_rv * Z0[:, xi]
    Lf, Lr = (Ef * Z1[:, yi]).mean(0), (Er * Z1[:, xi]).mean(0)
    observed = {"f": f, "r": r, "Lf": Lf, "Lr": Lr}

    def shuffle(index, n, seed, label):
        """Number of re-pairings with |null| >= |observed| for the pairs `index`."""
        rng = np.random.default_rng(seed)
        xs, ys = np.unique(xi[index]), np.unique(yi[index]); mx, my = np.searchsorted(xs, xi[index]), np.searchsorted(ys, yi[index])
        cols = np.unique(np.r_[xs, ys]); cx, cy = np.searchsorted(cols, xs), np.searchsorted(cols, ys)
        Z1c, Z0x, Z0y = Z1[:, cols], Z0[:, xs], Z0[:, ys]
        obs = {k: np.abs(v[index]) for k, v in observed.items()}
        count = {k: np.zeros(len(index), np.int64) for k in observed}
        for i in range(n):
            Zp = Z1c[rng.permutation(M)]; a, b = Zp[:, cx], Zp[:, cy]
            Af, Ar = (Z0x.T @ b) / M, (Z0y.T @ a) / M; Sy, Sx = (Z0y * b).mean(0), (Z0x * a).mean(0)
            nf, nr = Af[mx, my], Ar[my, mx]
            for key, null in (("f", nf), ("r", nr), ("Lf", nf - k_fw[index] * Sy[my]), ("Lr", nr - k_rv[index] * Sx[mx])):
                count[key] += np.abs(null) >= obs[key]
            if i % max(n // 10, 1) == 0: print(f"  {label} {i}/{n} ({time.time() - t0:.0f} s)", flush=True)
        return count

    first, extra = CFG["direction_shuffles"], CFG["direction_refine_shuffles"]
    count = shuffle(np.arange(len(pairs)), first, CFG["direction_seed"], "shuffle")
    low = np.minimum.reduce([np.where(np.isfinite(observed[k]), count[k], np.iinfo(np.int64).max) for k in count])
    refine = np.flatnonzero(low <= CFG["direction_refine_max_count"])
    n_shuffles = np.full(len(pairs), first)
    if len(refine):
        more = shuffle(refine, extra, CFG["direction_refine_seed"], "refinement")
        for key in count: count[key][refine] += more[key]
        n_shuffles[refine] += extra
    p = {key: (1 + v) / (n_shuffles + 1) for key, v in count.items()}
    var = lambda A: (A * A).mean(0) - A.mean(0) ** 2
    sL_fw = np.sqrt(var(Ef) * var(Z1[:, yi]) / (M - 1) + self_y ** 2 * sk_fw ** 2)
    sL_rv = np.sqrt(var(Er) * var(Z1[:, xi]) / (M - 1) + self_x ** 2 * sk_rv ** 2)
    out = pairs[["x", "y"]].copy()
    out["h0_x"], out["h0_y"] = h_x, h_y
    for side, rho_dag, L, sL, key, k, sk in (("fw", f, Lf, sL_fw, "f", k_fw, sk_fw), ("rv", r, Lr, sL_rv, "r", k_rv, sk_rv)):
        normal = 2 * norm.sf(np.abs(L) / sL)
        p_L = np.maximum(p["Lf" if side == "fw" else "Lr"], normal)
        out[f"rho_dag_{side}"], out[f"L_{side}"], out[f"k_{side}"], out[f"sigma_k_{side}"] = rho_dag, L, k, sk
        out[f"p_rho_dag_{side}"], out[f"p_L_{side}"], out[f"p_L_normal_{side}"] = p[key], p_L, normal
        out[f"p_dir_{side}"] = np.where(np.sign(rho_dag) == np.sign(L), np.maximum(p[key], p_L), 1.0)
    out["shuffles"] = n_shuffles
    return out


# %% Main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chunk", type=int); ap.add_argument("--combine", action="store_true")
    ap.add_argument("--pair-file", type=Path); ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    n_chunks = CFG["direction_chunks"]
    if a.combine:
        parts = [DIR / f"chunk{i:02d}.csv.gz" for i in range(n_chunks)]
        r = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)
        assert len(r) == len(tested_pairs()) and not r.duplicated(["x", "y"]).any()
        r.to_csv(DIR / "direction_all_pairs.csv.gz", index=False); print(len(r), "pairs combined")
    elif a.pair_file:
        direction_test(Data(), pd.read_csv(a.pair_file)[["x", "y"]]).to_csv(a.out, index=False)
    else:
        pairs = tested_pairs()
        part = pairs.iloc[np.array_split(np.arange(len(pairs)), n_chunks)[a.chunk]].reset_index(drop=True)
        print("chunk", a.chunk, ":", len(part), "of", len(pairs), "pairs", flush=True)
        DIR.mkdir(parents=True, exist_ok=True)
        direction_test(Data(), part).to_csv(DIR / f"chunk{a.chunk:02d}.csv.gz", index=False)
