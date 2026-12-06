#!/usr/bin/env python3
"""direction_L_zdir_drift.py  (2026-11-22, user: "B. A transition sim. Score z_dir and L on the drift simulations ... do this"). NOT FINAL.

Does a transition after division (clones move to a new expression level, as in endo2 0 h -> 15 h) break z_dir or L? Two-gene systems of
heterogeneity_vs_regulation: A_B (no edge) and A_to_B (gene 1 -> gene 2), each as 'single state' (stationary) and 'drift' (after division each
clone's k_on ramps to a low or a high branch over 10 h), 6,000 clones of 2 sisters, sampled hourly. Cross design as identifying_motifs /
causal_direction_inference: t_a = 1 h, t_b = 20 h, split 1:1:2 (1500 twins at t_a, 1500 at t_b, 3000 cross pairs), seed 101010 + rep.
Per system and direction x -> y:
  z_dir (package, variance='sandwich')  = (|rho_dag(x->y)| - |rho_s,tb|) / sqrt(sigma_dag^2 + sigma_rho_s,tb^2), sandwich SDs (as every figure)
  z_dir_pkg = same estimates with the package SDs: sigma_dag = 1/sqrt(m - 1), sigma_rho_s,tb = package formula
  L, z_L, p_dir as direction_L_motifs_12k.py (k = rho_s,ta / h_y,ta; exact re-pairing SD + jackknife sigma_k; p_dir = max(p(rho_dag), p(L))).
Calls for the pair: z_dir rule 'x leads' = z_dir(x->y) > 1.96 and z_dir(y->x) <= 1.96; L rule: p_dir < 0.05 per direction.
Outputs: analysis_data/direction_L_zdir_drift_20261122/{per_system.csv, calls.csv} (+ plot_direction_L_zdir_drift.py)
Env: N_SYSTEMS (default 100), JOBS (default 2), TAG
"""
import multiprocessing as mp, os, sys, time, importlib.util
import numpy as np, pandas as pd
from scipy.stats import norm
R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; sys.path.insert(0, f"{R}/code/TwINFER/package")
from twinfer.inference.covariance_decomposition_z_scores import infer_with_twinfer, _split_clones, clone_twin_stats_matrix, CloneStructure, _gene_block, average_rank
PA = f"{R}/code/TwINFER/paper_analysis"
spec = importlib.util.spec_from_file_location("fig2", f"{PA}/heterogeneity_vs_regulation/analysis_code/twin_covariance_decomposition_z_scores.py"); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
SIM = f"{R}/final_figure_data/heterogeneity_vs_regulation/simulation_data"
OUT = f"{R}/analysis_data/direction_L_zdir_drift_20261122"; os.makedirs(OUT, exist_ok=True)
GENES = ["gene_1_mRNA", "gene_2_mRNA"]; COLS = ["time_step", "clone_id", "replicate"] + GENES; TA, TB, SPLIT = 1, 20, (1, 1, 2)
SCEN = [("A_B", "single"), ("A_to_B", "single"), ("A_B", "drift"), ("A_to_B", "drift")]
N_SYSTEMS = int(os.environ.get("N_SYSTEMS", "100")); JOBS = int(os.environ.get("JOBS", "2")); TAG = os.environ.get("TAG", "")


def L_stats(table, seed):
    A = table[table.time_step == TA].set_index(["clone_id", "replicate"]); B = table[table.time_step == TB].set_index(["clone_id", "replicate"])
    both = sorted(set(A.index.get_level_values(0)) & set(B.index.get_level_values(0))); rng = np.random.RandomState(seed)
    twins_a, twins_b, cross = _split_clones(both, SPLIT, rng); sa = rng.randint(1, 3, len(cross))
    meas = list(zip(np.repeat(twins_a, 2), np.tile([1, 2], len(twins_a)))) + list(zip(cross, sa))
    cells = A.reindex(meas); vals = cells[GENES].to_numpy(float); clone = cells.index.get_level_values(0).to_numpy()
    st = clone_twin_stats_matrix(vals, vals, clone, keys=["rho_s", "h_y"]); b = _gene_block(CloneStructure(clone), vals); ra, rb = b["ra"], b["rb"]
    xa = A.reindex(list(zip(cross, sa)))[GENES].to_numpy(float); yb = B.reindex(list(zip(cross, 3 - sa)))[GENES].to_numpy(float); m = len(cross)
    std = lambda v: (lambda r: (r - r.mean()) / r.std())(average_rank(v))
    Z0 = np.column_stack([std(xa[:, g]) for g in range(2)]); Z1 = np.column_stack([std(yb[:, g]) for g in range(2)]); out = {}
    for i, j in ((0, 1), (1, 0)):
        rd = (Z0[:, i] * Z1[:, j]).mean(); syy = (Z0[:, j] * Z1[:, j]).mean(); C, hy = st["rho_s"][i, j], st["h_y"][i, j]; k = C / hy
        cxy = 0.5 * (ra[:, i] * rb[:, j] + rb[:, i] * ra[:, j]); mx, my = 0.5 * (ra[:, i] ** 2 + rb[:, i] ** 2), 0.5 * (ra[:, j] ** 2 + rb[:, j] ** 2); hyy = ra[:, j] * rb[:, j]
        kj = ((cxy.sum() - cxy) / np.sqrt((mx.sum() - mx) * (my.sum() - my))) / ((hyy.sum() - hyy) / (my.sum() - my)); n = len(kj)
        sk = np.sqrt((n - 1) / n * ((kj - kj.mean()) ** 2).sum()); e = Z0[:, i] - k * Z0[:, j]; L = (e * Z1[:, j]).mean()
        sd_d = np.sqrt(Z0[:, i].var() * Z1[:, j].var() / (m - 1)); sd_L = np.sqrt(e.var() * Z1[:, j].var() / (m - 1) + syy ** 2 * sk ** 2)
        zd, zL = rd / sd_d, L / sd_L; pv = max(2 * norm.sf(abs(zd)), 2 * norm.sf(abs(zL))) if np.sign(zd) == np.sign(zL) else 1.0
        out[(i, j)] = dict(rho_dag_L=rd, k=k, sigma_k=sk, L=L, z_L=zL, p_dir_L=pv)
    return out


def score(job):
    net, kind, rep = job; seed = 101010 + rep
    f = M.find_drift_file(SIM, net, rep) if kind == "drift" else M.find_single_state_file(SIM, net, rep)
    table = pd.read_csv(f, usecols=COLS); table = table[table.time_step.isin([TA, TB])]
    kw = dict(time_points=[TA, TB], split=SPLIT, seed=seed, correction="none", n_permutations=2)
    rs = infer_with_twinfer(table, GENES, variance="sandwich", **kw).iloc[0]; rp = infer_with_twinfer(table, GENES, variance="package", **kw).iloc[0]
    Ls = L_stats(table, seed); m = int(rs.N_cross); rows = []
    assert np.isclose(Ls[(0, 1)]["rho_dag_L"], rs.rho_dag_xy, atol=1e-10) and np.isclose(Ls[(1, 0)]["rho_dag_L"], rs.rho_dag_yx, atol=1e-10)
    for (i, j), d, rdag in (((0, 1), "xy", rs.rho_dag_xy), ((1, 0), "yx", rs.rho_dag_yx)):
        zpk = (abs(rdag) - abs(rp.rho_s_tb)) / np.sqrt(1 / (m - 1) + rp.sigma_rho_s_tb ** 2)
        rows.append(dict(network=net, kind=kind, system=rep, direction=f"{i + 1}->{j + 1}", edge=(net == "A_to_B" and (i, j) == (0, 1)), rho_dag=rdag,
                         rho_s_tb=rs.rho_s_tb, z_dir_sw=rs[f"z_dir_{d}"], z_dir_pkg=zpk, sigma_dag_sw=rs[f"sigma_dag_{d}"], sigma_rho_s_tb_sw=rs.sigma_rho_s_tb,
                         sigma_rho_s_tb_pkg=rp.sigma_rho_s_tb,
                         # [2026-11-22, user: "test z_dir but with rho_s from t1"] z_dir with the shared correlation at t_a instead of t_b
                         rho_s_ta=rs.rho_s_ta, sigma_rho_s_ta_sw=rs.sigma_rho_s_ta, sigma_rho_s_ta_pkg=rp.sigma_rho_s_ta,
                         z_dir_ta_sw=(abs(rdag) - abs(rs.rho_s_ta)) / np.sqrt(rs[f"sigma_dag_{d}"] ** 2 + rs.sigma_rho_s_ta ** 2),
                         z_dir_ta_pkg=(abs(rdag) - abs(rp.rho_s_ta)) / np.sqrt(1 / (m - 1) + rp.sigma_rho_s_ta ** 2), **Ls[(i, j)]))
    return rows


if __name__ == "__main__":
    t0 = time.time(); jobs = [(n, k, r) for n, k in SCEN for r in range(N_SYSTEMS)]
    with mp.Pool(JOBS) as pool:
        res = []
        for q, r in enumerate(pool.imap(score, jobs)):
            res += r
            if q % 50 == 0: print(f"[{time.time() - t0:.0f}s] {q + 1}/{len(jobs)}", flush=True)
    D = pd.DataFrame(res); D.to_csv(f"{OUT}/per_system{TAG}.csv", index=False)
    W = D.pivot_table(index=["network", "kind", "system"], columns="direction", values=["z_dir_sw", "z_dir_pkg", "z_dir_ta_sw", "z_dir_ta_pkg", "p_dir_L"]).reset_index(); calls = []
    for (net, kind), g in W.groupby([("network", ""), ("kind", "")], sort=False):
        r = dict(network=net, kind=kind, systems=len(g))
        for nm, f_, b_ in (("z_dir_sw", g[("z_dir_sw", "1->2")] > 1.96, g[("z_dir_sw", "2->1")] > 1.96), ("z_dir_pkg", g[("z_dir_pkg", "1->2")] > 1.96, g[("z_dir_pkg", "2->1")] > 1.96),
                           ("z_dir_ta_sw", g[("z_dir_ta_sw", "1->2")] > 1.96, g[("z_dir_ta_sw", "2->1")] > 1.96), ("z_dir_ta_pkg", g[("z_dir_ta_pkg", "1->2")] > 1.96, g[("z_dir_ta_pkg", "2->1")] > 1.96),
                           ("L", g[("p_dir_L", "1->2")] < .05, g[("p_dir_L", "2->1")] < .05)):
            r[f"{nm}: 1->2 only %"] = 100 * (f_ & ~b_).mean(); r[f"{nm}: 2->1 only %"] = 100 * (b_ & ~f_).mean(); r[f"{nm}: both %"] = 100 * (f_ & b_).mean(); r[f"{nm}: none %"] = 100 * (~f_ & ~b_).mean()
        calls.append(r)
    Cdf = pd.DataFrame(calls); Cdf.to_csv(f"{OUT}/calls{TAG}.csv", index=False); pd.set_option("display.width", 250); print(Cdf.round(1).T.to_string())
