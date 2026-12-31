#!/usr/bin/env python3
"""z_rho, z_rho_s, z_rho_Delta of EVERY TF-gene pair of one dataset (no ChIP-Atlas restriction), as the
melanoma figure's score_tf_target_pairs.py.

TFs = Lambert TFs, targets = genes, both detected (>= 1 count) in >= 5 % of the twin-clone cells; not MALAT1 /
NEAT1 / MT-* as targets, not the TF itself. Mouse symbols are matched in upper case; if several columns share a
symbol the most detected one is used.
TFs that the data has under another name than the Lambert list (gene_names_to_match.csv, --names) are added
after the others, so that the seeds of the others stay the same; not if the data also has the gene under its
list name.
CENPA (NOT_REGULATORS) is scored and counts in the BH corrections, but is not reported as a TF in the list.

Scoring: clone_twin_stats_matrix, variance="exact", twin-clone cells only (cells, clones, values:
real_data_loaders.py).
Shuffle p of rho_Delta (pairs with n_eff < 20) is computed ONLY for Stage I pairs: BH of z_rho_Delta and the
scenarios use no other pair. p_rho_Delta is NaN for low-n_eff pairs that fail Stage I.

Steps: --score (all pairs -> scores.npz) then --shuffle (--workers N) -> all_tf_gene_pairs.csv.gz + summary.json.
--max-tfs N: test.
Long shuffles (FM01): --score, then --shuffle --part k --n-parts n for k = 0..n-1 (separate jobs), then
--shuffle --combine --n-parts n.
--add-to FOLDER: reuse the scores and shuffle p-values of an earlier list (FOLDER/<dataset>), score only the TFs
that it does not have.
Every TF is one shuffle call with its own seed, so the parts give the same p-values as one run."""

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = os.environ["TWINFER_PROJECT_ROOT"]
from real_data_loaders import GENOME, LABELLED_CELLS, NOT_REGULATORS, load
import twinfer.inference.coexpression_decomposition_z_scores as cd
from twinfer.inference.analytical_z_scores import weighted_ranks

KEYS = [
    "rho",
    "rho_s",
    "rho_Delta",
    "h_x",
    "h_y",
    "sigma_rho",
    "sigma_rho_s",
    "sigma_rho_Delta",
    "z_rho",
    "z_rho_s",
    "z_rho_Delta",
    "n_eff",
]
# (within-clone cell pairs) x (columns per block): sets the block sizes, ~0.5 GB per array; no effect on results
CELL_PAIR_COLUMNS = 2e7
SEED_BASE, N_EFF_MIN = 7500, 20
t0 = time.time()


def log(*m):
    """Print a message with the time since the start."""
    print(f"[{time.time() - t0:.0f}s]", *m, flush=True)


def setup(ds, max_tfs, names):
    """Load one dataset and choose its TFs and targets. Returns the function that reads expression values, the
    clone labels, the gene symbols, the TF and target columns, and the numbers of cell pairs, labelled cells
    and clones."""
    X, _, sym, clone, factor = load(ds, twin_clones_only=True)
    det = np.asarray((X > 0).mean(0)).ravel()
    up = pd.Series(sym).str.upper().to_numpy()
    lam = {
        l.strip().upper()
        for l in open(
            f"{ROOT}/final_figure_data/real_data_analysis_and_melanoma/input_folder/TF_names_v_1.01.txt"
        )
        if l.strip()
    }
    best = {}
    for j in np.flatnonzero(det >= 0.05):
        if up[j] not in best or det[j] > det[best[up[j]]]:
            best[up[j]] = j
    species = "mouse" if GENOME.get(ds, "hg38") == "mm10" else "human"
    N = pd.read_csv(names)
    N = N[(N.species == species) & (N.use == "TF")]
    extra = [
        g for g, h in zip(N.gene, N.human_symbol) if g in best and g not in lam and (h == g or h not in best)
    ]
    tf = np.array(
        [best[g] for g in sorted(best) if g in lam][:max_tfs] + [best[g] for g in sorted(extra)][:max_tfs]
    )
    tg = np.array(
        sorted(j for g, j in best.items() if g not in ("MALAT1", "NEAT1") and not g.startswith("MT-"))
    )
    keep = cd.drop_singletons(clone)
    n = pd.Series(clone[keep]).value_counts().to_numpy()
    log(
        f"{ds}: {len(clone):,} cells, {keep.sum():,} twin-clone cells in {len(n):,} clones; "
        f"{len(tf)} TFs ({len(extra)} under another name) x {len(tg):,} targets"
    )
    f = None if factor is None else factor[keep]
    X = X[keep].tocsc()

    def values(cols):
        """Expression values of some genes in the twin-clone cells (cells x genes)."""
        V = np.asarray(X[:, cols].todense(), dtype=np.float32)
        return (V if f is None else V * f[:, None]).astype(np.float64)

    return values, clone[keep], sym, tf, tg, int((n * (n - 1) // 2).sum()), LABELLED_CELLS[ds], len(n)


def shuffle_tf(job):
    """Shuffle p-values of rho_Delta for one TF and some of its targets; job = (index of the TF, indices of
    the targets)."""
    i, js = job
    cd.N_EFF_MIN = N_EFF_MIN
    r = cd.clone_twin_stats_matrix(
        G["values"]([G["tf"][i]]),
        G["values"](G["tg"][js]),
        G["clone"],
        chunk_y=max(1, int(CELL_PAIR_COLUMNS / G["cp"])),
        keys=["p_rho_Delta", "n_shuffles_used", "n_eff"],
        variance="exact",
        seed=SEED_BASE + i,
    )
    assert (r["n_eff"] < N_EFF_MIN).all()
    return i, js, r["p_rho_Delta"][0], r["n_shuffles_used"][0]


G = {}


def earlier_shuffles(a, T, tf, tg, I, p, B, low):
    """Fill p and B with the shuffle p-values of the earlier list; check that its q-values and scenarios are
    reproduced from its own pairs."""
    n_old = json.load(open(f"{a.add_to}/{a.dataset}/summary.json"))["tfs"]
    E = pd.read_csv(
        f"{a.add_to}/{a.dataset}/all_tf_gene_pairs.csv.gz",
        usecols=lambda c: c
        in ("TF", "gene", "p_rho_Delta", "n_shuffles_used", "q_rho", "inference_scenario"),
        dtype={"TF": str, "gene": str},
        keep_default_na=False,
        na_values=[""],
    )
    old = I < n_old
    listed = np.flatnonzero(old & np.isin(T.TF.to_numpy().astype(str), E.TF.unique()))
    assert (
        len(listed) == len(E)
        and (T.TF.to_numpy()[listed] == E.TF).all()
        and (T.gene.to_numpy()[listed] == E.gene).all()
    ), "pairs of the earlier list differ"
    q = pd.Series(cd.q_values_of_z_rho(T.z_rho[old].reset_index(drop=True)), index=np.flatnonzero(old))
    assert np.allclose(
        q[listed], E.q_rho, rtol=1e-6, equal_nan=True
    ), "q_rho of the earlier list not reproduced"
    s = low[listed]
    p[listed[s]], B[listed[s]] = E.p_rho_Delta.to_numpy()[s], E.n_shuffles_used.to_numpy()[s]
    log(
        f"earlier list: {len(E):,} pairs, q_rho reproduced, "
        f"{int(np.isfinite(p[listed[s]]).sum()):,} shuffle p-values reused"
    )


def main():
    """Command line entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-tfs", type=int)
    ap.add_argument("--max-shuffles-tested", type=int)
    ap.add_argument("--part", type=int)
    ap.add_argument("--n-parts", type=int)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument(
        "--names",
        default=f"{ROOT}/final_figure_data/real_data_analysis_and_melanoma/input_folder/gene_names_to_match.csv",
    )
    ap.add_argument("--add-to")
    a = ap.parse_args()
    out = f"{a.out}/{a.dataset}"
    os.makedirs(out, exist_ok=True)
    values, clone, sym, tf, tg, cp, ncell, nclone = setup(a.dataset, a.max_tfs, a.names)
    if a.score:
        log(f"{cp:,} within-clone cell pairs")
        new, old = np.arange(len(tf)), None  # TFs to score
        if a.add_to:
            old = np.load(f"{a.add_to}/{a.dataset}/scores.npz")
            n_old = len(old["tf"])
            assert (
                (old["tf"] == tf[:n_old]).all() and (old["tg"] == tg).all()
            ), "the earlier list has other TFs or targets"
            # first and last earlier TF again, as a check
            new = np.r_[0, n_old - 1, n_old : len(tf)]
            log(f"{n_old} TFs from the earlier list, {len(tf) - n_old} new")
        R = {k: np.empty((len(new), len(tg)), np.float64) for k in KEYS}
        s = cd.CloneStructure(clone)
        # Same statistics as cd._gene_block / cd._pair_matrices, with the sums over within-clone cell pairs
        # written as sums over cells and clones:
        #   sum_pairs (xa ya + xb yb) = (n - 1) sum_cells x y ;
        #   sum_pairs (xa yb + xb ya) = (sum x)(sum y) - sum_cells x y
        #   sum_pairs (xa - xb)(ya - yb) = n sum_cells x y - (sum x)(sum y) ;
        # every pair of a clone of n cells has weight 2 / (n (n - 1))
        cid = np.unique(clone, return_inverse=True)[1]
        n = np.bincount(cid).astype(float)
        Nt = len(n)
        assert (
            Nt == s.Nt
            and np.allclose(np.sort(s.twin_sizes), np.sort(n))
            and np.allclose(s.w, 1 / n[cid])
            and np.isclose(s.wp.sum(), Nt)
        )
        ind = sp.csr_matrix((np.ones(len(cid)), (cid, np.arange(len(cid)))), shape=(Nt, len(cid)))
        wc = 2 / (n * (n - 1))
        a_n = 4 / (n**2 * (n - 1) ** 3)

        def block(cols):
            """Ranks of some genes and their sums over cells and clones."""
            R = np.stack([weighted_ranks(v, s.w) for v in values(cols).T], 1)
            # clone-weighted mean = the pair-weighted mean mu
            r = R - (R / n[cid][:, None]).sum(0) / Nt
            sm = ind @ r
            ss = ind @ r**2
            return dict(
                r=r,
                sm=sm,
                M=(ss / n[:, None]).sum(0),
                Cd=n[:, None] * ss - sm**2,
                rw=r / n[cid][:, None],
                rc=r * (wc / 2)[cid][:, None],
                rd=r * (wc * n)[cid][:, None],
            )

        def finish(b):
            """Add h and the sum of squared twin differences to a block."""
            b["h"] = np.maximum(
                0.0, ((b["sm"] ** 2 * (wc / 2)[:, None]).sum(0) - (b["r"] * b["rc"]).sum(0)) * 1.0 / b["M"]
            )
            b["dd"] = (wc[:, None] * b["Cd"]).sum(0)
            return b

        bx = finish(block(tf[new]))
        step = 500
        for b in range(0, len(tg), step):
            by = finish(block(tg[b : b + step]))
            sl = slice(b, b + step)
            nrm = np.sqrt(np.outer(bx["M"], by["M"]))
            ms = (bx["sm"] * wc[:, None]).T @ by["sm"]
            # same-cell correlation = rho (twin-clone cells only)
            Sx = bx["rw"].T @ by["r"] / nrm
            C = (ms / 2 - bx["rc"].T @ by["r"]) / nrm
            D = (bx["rd"].T @ by["r"] - ms) / np.sqrt(np.outer(bx["dd"], by["dd"]))
            hx, hy = np.broadcast_to(bx["h"][:, None], Sx.shape), np.broadcast_to(by["h"][None], Sx.shape)
            v1 = (bx["Cd"] * a_n[:, None]).T @ by["Cd"]
            v2 = (bx["Cd"] ** 2 * a_n[:, None] ** 2).T @ by["Cd"] ** 2
            with np.errstate(all="ignore"):
                sr = np.sqrt(s.A_rho + s.B_rho * hx * hy) / s.N1
                sc = np.sqrt((1 + Sx**2) * s.a0 + (hx + hy) * s.a1 + hx * hy * s.a2) / s.Nt
                sD = np.sqrt(v1 / np.outer(bx["dd"], by["dd"]))
                r = dict(
                    rho=Sx,
                    rho_s=C,
                    rho_Delta=D,
                    h_x=hx,
                    h_y=hy,
                    sigma_rho=sr,
                    sigma_rho_s=sc,
                    sigma_rho_Delta=sD,
                    z_rho=Sx / sr,
                    z_rho_s=np.sign(Sx) * C / sc,
                    z_rho_Delta=D / sD,
                    n_eff=v1**2 / v2,
                )
            for k in KEYS:
                R[k][:, sl] = r[k]
        if old is not None:
            for k in KEYS:
                o = old[k]
                assert np.allclose(
                    R[k][:2], o[[0, -1]], rtol=1e-6, atol=1e-8, equal_nan=True
                ), f"{k}: earlier scores not reproduced"
                R[k] = np.concatenate([o, R[k][2:]])
            log("earlier scores of two TFs reproduced")
        log("all targets scored")
        np.savez(f"{out}/scores.npz", tf=tf, tg=tg, **R)
        log("scores written")
    if a.shuffle:
        Z = np.load(f"{out}/scores.npz")
        assert (Z["tf"] == tf).all() and (Z["tg"] == tg).all()
        I, J = np.nonzero(tf[:, None] != tg[None, :])
        T = pd.DataFrame({"TF": sym[tf[I]], "gene": sym[tg[J]], **{k: Z[k][I, J] for k in KEYS}})
        T["q_rho"] = cd.q_values_of_z_rho(T.z_rho)
        T["stage1"] = T.q_rho <= 0.05
        low = (T.n_eff < N_EFF_MIN).to_numpy()
        p = 2 * cd.norm.sf(np.abs(T.z_rho_Delta.to_numpy()))
        p[low] = np.nan
        B = np.zeros(len(T))
        if a.add_to:
            earlier_shuffles(a, T, tf, tg, I, p, B, low)
        todo = np.flatnonzero(low & T.stage1.to_numpy() & np.isnan(p) & np.isfinite(T.n_eff.to_numpy()))
        log(
            f"{len(T):,} pairs, Stage I {int(T.stage1.sum()):,}, low n_eff {low.sum():,}, to shuffle {len(todo):,}"
        )
        if a.max_shuffles_tested:  # timing test
            todo = np.random.default_rng(0).choice(todo, min(len(todo), a.max_shuffles_tested), replace=False)
            todo.sort()
        G.update(values=values, clone=clone, tf=tf, tg=tg, cp=cp)
        where = pd.Series(todo).groupby(I[todo])
        jobs = [(i, J[r.to_numpy()]) for i, r in where]
        rows = {i: r.to_numpy() for i, r in where}
        jobs.sort(key=lambda job: -len(job[1]))  # longest first
        if a.part is not None:  # TFs of this part: balanced by number of pairs
            load_, mine = np.zeros(a.n_parts), []
            for job in jobs:
                k = int(np.argmin(load_))
                load_[k] += len(job[1])
                if k == a.part:
                    mine.append(job)
            jobs = mine
            log(f"part {a.part}/{a.n_parts}: {len(jobs)} TFs, {int(load_[a.part]):,} pairs to shuffle")
        if a.combine:
            parts = [np.load(f"{out}/shuffle_parts/part_{k}.npz") for k in range(a.n_parts)]
            idx = np.concatenate([x["rows"] for x in parts])
            assert np.array_equal(np.sort(idx), todo), "parts do not cover the pairs exactly once"
            p[idx] = np.concatenate([x["p"] for x in parts])
            B[idx] = np.concatenate([x["n_shuffles_used"] for x in parts])
            jobs = []
        with get_context("fork").Pool(a.workers) as pool:
            for n, (i, _, pi, bi) in enumerate(pool.imap_unordered(shuffle_tf, jobs), 1):
                p[rows[i]], B[rows[i]] = pi, bi
                if n % 100 == 0:
                    log(f"shuffled TFs {n}/{len(jobs)}")
        if a.part is not None:
            idx = np.concatenate([rows[job[0]] for job in jobs]) if jobs else np.zeros(0, int)
            os.makedirs(f"{out}/shuffle_parts", exist_ok=True)
            np.savez(f"{out}/shuffle_parts/part_{a.part}.npz", rows=idx, p=p[idx], n_shuffles_used=B[idx])
            log("part written")
            return
        log("shuffles finished")
        T["p_rho_Delta"], T["n_shuffles_used"] = p, B
        # n_eff (and p) is undefined if no clone varies in both genes
        assert a.max_shuffles_tested or np.isfinite(p[(T.stage1 & np.isfinite(T.n_eff)).to_numpy()]).all()
        T["q_rho_s"] = cd.q_values_of_z_rho_s(T.z_rho_s, T.z_rho)
        T["q_rho_Delta"] = cd.q_values_of_z_rho_Delta(T.z_rho_Delta, T.z_rho, p_rho_Delta=p)
        T["inference_scenario"] = cd.classify_inference_scenario(
            T.z_rho, T.z_rho_s, T.z_rho_Delta, correction="bh", p_rho_Delta=p
        )
        reported = ~T.TF.astype(str).str.upper().isin(NOT_REGULATORS)  # after the BH corrections
        T[reported].to_csv(f"{out}/all_tf_gene_pairs.csv.gz", index=False)
        json.dump(
            dict(
                dataset=a.dataset,
                tfs=len(tf),
                targets=len(tg),
                pairs=len(T),
                pairs_reported=int(reported.sum()),
                labelled_cells=ncell,
                twin_clone_cells=len(clone),
                twin_clones=nclone,
                stage1_pairs=int(T.stage1.sum()),
                low_n_eff=int(low.sum()),
                shuffled=len(todo),
            ),
            open(f"{out}/summary.json", "w"),
            indent=1,
        )
        log("done")


if __name__ == "__main__":
    main()
