#!/usr/bin/env python3
"""direction_L_motifs_12k.py  (2026-11-22, user: "benchmark the networks on L for direction ... fan-out vs feed-forward ... also regulated
mutual ... box-plot with total 12k clones - how well does this metric differentiate between the three"). NOT FINAL.

yscher's L rule (endo2 direction PDF) on the triplet motifs of identifying_motifs, 12,000 clones per system, exactly the systems and clone
split of paper_analysis/identifying_motifs/analysis_code/twin_cross_correlation_z_scores_motifs_12k.py (100 systems per motif: fan-out =
merged 6k replicate pairs 2p, 2p+1; feed-forward / mutual regulation = 50 merged 6k pairs + 50 simulated 12k replicates; t_a = 1 h, t_b = 20 h,
split 1:1:2 -> 3000 twin pairs at t_a, 3000 at t_b, 6000 cross pairs; seed 101010 + p; sister at t_a from the same RandomState).
Wiring (regulator -> target): fan_out 1->2, 1->3 | feed_forward + 2->3 | mutual_regulation + 2->3, 3->2.
Per system and each ordered pair x -> y:
  rho_dag(x->y) = mean_c z_c(x) z'_c(y) over the cross pairs (z, z' = standardised ranks of the cross cells at t_a / t_b, as the package)
  k = rho_s,ta(x,y) / h_y,ta (package clone_twin_stats_matrix at t_a); sigma_k = delete-one-twin-clone jackknife (ranks fixed)
  L(x->y) = rho_dag(x->y) - k rho_dag(y->y);   sigma_L^2 = Var(e) Var(z'_y) / (m - 1) + rho_dag(y->y)^2 sigma_k^2, e = z(x) - k z(y)
  z_L = L / sigma_L;  z_dag = rho_dag / sqrt(Var Var / (m - 1));  p_dir = max(p(rho_dag), p(L)) (normal p, exact re-pairing moments),
  1 if rho_dag and L differ in sign. Checked: rho_dag and rho_s_ta against the 12k figure csv.
Outputs: analysis_data/direction_L_motifs_12k_20261122/{direction_L_per_system.csv, summary.csv} (+ plot by plot_direction_L_motifs_12k.py)
Env: N_SYSTEMS (default 100), JOBS (default 2), MOTIFS (default all three)
"""
import importlib.util, multiprocessing as mp, os, sys, time
import numpy as np, pandas as pd
from scipy.stats import norm
R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; sys.path.insert(0, f"{R}/code/TwINFER/package")
from twinfer.inference.covariance_decomposition_z_scores import _split_clones, clone_twin_stats_matrix, CloneStructure, _gene_block, average_rank
AC = f"{R}/code/TwINFER/paper_analysis/identifying_motifs/analysis_code"; sys.path[:0] = [AC, f"{R}/code/TwINFER/paper_analysis/causal_direction_inference/analysis_code"]
spec = importlib.util.spec_from_file_location("m12k", f"{AC}/twin_cross_correlation_z_scores_motifs_12k.py"); m12k = importlib.util.module_from_spec(spec); spec.loader.exec_module(m12k)
from twin_cross_correlation_z_scores_motifs import find_file, COLUMNS, GENES, N_CLONES
OUT = f"{R}/analysis_data/direction_L_motifs_12k_20261122"; os.makedirs(OUT, exist_ok=True)
REF = f"{R}/final_figure_data/identifying_motifs/analysis_data/twin_cross_correlation_z_scores_motifs_12k.csv"
N_SYSTEMS = int(os.environ.get("N_SYSTEMS", "100")); JOBS = int(os.environ.get("JOBS", "2"))
MOTIF_LIST = os.environ.get("MOTIFS", "fan_out,feed_forward,mutual_regulation").split(",")
EDGES = {"fan_out": {(1, 2), (1, 3)}, "feed_forward": {(1, 2), (1, 3), (2, 3)}, "mutual_regulation": {(1, 2), (1, 3), (2, 3), (3, 2)}}
TA, TB, SPLIT = 1, 20, (1, 1, 2)


def load(job):
    kind, motif, p = job[0], job[1], job[2]
    if kind == "merged_6k":
        parts = []
        for k, rep in enumerate((2 * p, 2 * p + 1)):
            t = pd.read_csv(find_file(R, motif, rep), usecols=COLUMNS); t = t[t.time_step.isin([TA, TB])].copy(); t["clone_id"] += N_CLONES * k; parts.append(t)
        return pd.concat(parts, ignore_index=True)
    t = pd.read_csv(m12k.find_file_12k(R, motif, job[3]), usecols=COLUMNS); return t[t.time_step.isin([TA, TB])]


def score(job):
    motif, p = job[1], job[2]; table = load(job)
    A = table[table.time_step == TA].set_index(["clone_id", "replicate"]); B = table[table.time_step == TB].set_index(["clone_id", "replicate"])
    both = sorted(set(A.index.get_level_values(0)) & set(B.index.get_level_values(0))); rng = np.random.RandomState(101010 + p)
    twins_a, twins_b, cross = _split_clones(both, SPLIT, rng); sa = rng.randint(1, 3, len(cross))
    # t_a: twin pairs + one sister of each cross pair (as the package)
    meas = list(zip(np.repeat(twins_a, 2), np.tile([1, 2], len(twins_a)))) + list(zip(cross, sa))
    cells = A.reindex(meas); vals = cells[GENES].to_numpy(float); clone = cells.index.get_level_values(0).to_numpy()
    st = clone_twin_stats_matrix(vals, vals, clone, keys=["rho_s", "h_x", "h_y"])
    s = CloneStructure(clone); b = _gene_block(s, vals); ra, rb, M = b["ra"], b["rb"], b["M"]           # twin pairs (all clones of 2 cells, wp = 1)
    # cross: x at t_a (sister sa), y at t_b (other sister)
    xa = A.reindex(list(zip(cross, sa)))[GENES].to_numpy(float); yb = B.reindex(list(zip(cross, 3 - sa)))[GENES].to_numpy(float); m = len(cross)
    std = lambda v: (lambda r: (r - r.mean()) / r.std())(average_rank(v))
    Z0 = np.column_stack([std(xa[:, g]) for g in range(3)]); Z1 = np.column_stack([std(yb[:, g]) for g in range(3)])
    rows = []
    for i in range(3):
        for j in range(3):
            if i == j: continue
            rd = (Z0[:, i] * Z1[:, j]).mean(); syy = (Z0[:, j] * Z1[:, j]).mean()
            C, hy = st["rho_s"][i, j], st["h_y"][i, j]; k = C / hy
            # jackknife of k over the t_a twin clones (ranks and centring fixed)
            cxy = 0.5 * (ra[:, i] * rb[:, j] + rb[:, i] * ra[:, j]); mx, my = 0.5 * (ra[:, i] ** 2 + rb[:, i] ** 2), 0.5 * (ra[:, j] ** 2 + rb[:, j] ** 2); hyy = ra[:, j] * rb[:, j]
            Cj = (cxy.sum() - cxy) / np.sqrt((mx.sum() - mx) * (my.sum() - my)); hj = (hyy.sum() - hyy) / (my.sum() - my); kj = Cj / hj
            assert np.isclose(cxy.sum() / np.sqrt(mx.sum() * my.sum()), C, rtol=1e-6) and np.isclose(hyy.sum() / my.sum(), hy, rtol=1e-6)
            n = len(kj); sk = np.sqrt((n - 1) / n * ((kj - kj.mean()) ** 2).sum())
            e = Z0[:, i] - k * Z0[:, j]; L = (e * Z1[:, j]).mean()
            sd_d = np.sqrt(Z0[:, i].var() * Z1[:, j].var() / (m - 1)); sd_L = np.sqrt(e.var() * Z1[:, j].var() / (m - 1) + syy ** 2 * sk ** 2)
            zd, zL = rd / sd_d, L / sd_L; pv = max(2 * norm.sf(abs(zd)), 2 * norm.sf(abs(zL))) if np.sign(zd) == np.sign(zL) else 1.0
            rows.append(dict(motif=motif, system=p, source=job[0], x=i + 1, y=j + 1, direction=f"{i + 1}->{j + 1}", edge=(i + 1, j + 1) in EDGES[motif],
                             rho_dag=rd, rho_dag_yy=syy, rho_s_ta=C, h_y_ta=hy, k=k, sigma_k=sk, L=L, sigma_L=sd_L, z_dag=zd, z_L=zL, p_dir=pv))
    return rows


def jobs_for(motif):
    n_sim = 0 if motif == "fan_out" else N_SYSTEMS // 2; n_mer = N_SYSTEMS - n_sim
    return [("merged_6k", motif, p) for p in range(n_mer)] + [("simulated_12k", motif, n_mer + k, k) for k in range(n_sim)]


if __name__ == "__main__":
    t0 = time.time(); jobs = [j for mo in MOTIF_LIST for j in jobs_for(mo)]
    with mp.Pool(JOBS) as pool:
        res = []
        for k, r in enumerate(pool.imap(score, jobs)):
            res += r
            if k % 25 == 0: print(f"[{time.time() - t0:.0f}s] {k + 1}/{len(jobs)}", flush=True)
    D = pd.DataFrame(res); D.to_csv(f"{OUT}/direction_L_per_system{os.environ.get('TAG', '')}.csv", index=False)
    # check against the 12k figure csv (package rho_dag_xy / rho_dag_yx and rho_s_ta of the unordered pairs)
    ref = pd.read_csv(REF, usecols=["motif", "rep", "gene_x", "gene_y", "rho_dag_xy", "rho_dag_yx", "rho_s_ta"])
    ref = ref.dropna(subset=["rep"]); ref["rep"] = ref.rep.astype(int)
    ref["x"] = ref.gene_x.str.extract(r"gene_(\d)")[0].astype(int); ref["y"] = ref.gene_y.str.extract(r"gene_(\d)")[0].astype(int)
    fw = D.merge(ref, left_on=["motif", "system", "x", "y"], right_on=["motif", "rep", "x", "y"]); rv = D.merge(ref, left_on=["motif", "system", "y", "x"], right_on=["motif", "rep", "x", "y"])
    print(f"check vs figure csv: max |rho_dag diff| fw {np.abs(fw.rho_dag - fw.rho_dag_xy).max():.2e}, rv {np.abs(rv.rho_dag - rv.rho_dag_yx).max():.2e}, "
          f"max |rho_s_ta diff| {np.abs(fw.rho_s_ta_x - fw.rho_s_ta_y).max():.2e} ({len(fw)} + {len(rv)} rows)")
    S = D.groupby(["motif", "direction", "edge"], sort=False).agg(n=("z_L", "size"), median_z_L=("z_L", "median"), median_z_dag=("z_dag", "median"), median_k=("k", "median"),
                                                                  pct_p_dir_lt_005=("p_dir", lambda v: 100 * (v < 0.05).mean())).reset_index()
    S.to_csv(f"{OUT}/summary{os.environ.get('TAG', '')}.csv", index=False); pd.set_option("display.width", 200); print(S.round(3).to_string(index=False))
