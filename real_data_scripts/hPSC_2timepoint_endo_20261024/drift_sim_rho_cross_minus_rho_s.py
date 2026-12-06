#!/usr/bin/env python3
"""Does |rho_cross| - |rho_s(t_b)| separate an edge from a shared drifting state? Two-gene drift simulations (A_B = no edge, A_to_B = gene_1 activates gene_2). NOT FINAL.
Data  : _archive/drift_lowhigh_Kramp_6k_20261201/drift_lowhigh_Kramp/<A_B|A_to_B>, replicates 0-99, 6,000 clones, gene_*_mRNA as simulated.
        Both sisters of a clone drift to the low or the high k_on branch over 10 h after division (k_on of both genes changes at the same time).
Design: disjoint random clones: cross clones (one sister at t_a, the other at t_b) and twin clones (both sisters at t_b). full = 3,000 cross / 1,500 twins; endo2 size = 216 cross / 417 twins (5 draws per replicate).
Score : rho_cross = Pearson of centred ranks over the cross clones (package average_rank); rho_s = C of the package's clone_twin_stats at t_b; score = |rho_cross| - |rho_s|;
        z = score / sqrt(1 / N_cross + sigma_C^2). xy = gene_1 (t_a) -> gene_2 (t_b), yx = gene_2 (t_a) -> gene_1 (t_b).
usage: drift_sim_rho_cross_minus_rho_s.py <t_a> <t_b> <out prefix>
"""
import glob, re, sys
import numpy as np, pandas as pd
R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; sys.path.insert(0, f"{R}/code/TwINFER/package")
from twinfer.inference.covariance_decomposition_z_scores import clone_twin_stats, average_rank
# TA, TB, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; D = f"{R}/final_figure_data/heterogeneity_vs_regulation/simulation_data/drift_lowhigh_Kramp"; REPS = range(100)   # [2026-12-01] data moved, see next line
# TA, TB, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; D = f"{R}/final_figure_data/extended_figures/drift_simulation/simulation_data/drift_lowhigh_Kramp"; REPS = range(100)   # [2026-12-01] archived, see next line
TA, TB, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; D = f"{R}/_archive/drift_lowhigh_Kramp_6k_20261201/drift_lowhigh_Kramp"; REPS = range(100)
def cor(a, b): a, b = average_rank(a) - np.mean(average_rank(a)), average_rank(b) - np.mean(average_rank(b)); return (a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum())
def one(w, rng, nc, nt):
    ids = rng.permutation(w.index.get_level_values(0).unique().to_numpy()); cr, tw = ids[:nc], ids[nc:nc + nt]; s = rng.integers(1, 3, nc)
    a = w.loc[[(TA, c, k) for c, k in zip(cr, s)] if False else pd.MultiIndex.from_arrays([cr, np.full(nc, TA), s])]; b = w.loc[pd.MultiIndex.from_arrays([cr, np.full(nc, TB), 3 - s])]
    xy, yx = cor(a.gene_1_mRNA.values, b.gene_2_mRNA.values), cor(a.gene_2_mRNA.values, b.gene_1_mRNA.values)
    t = w.loc[pd.MultiIndex.from_arrays([np.repeat(tw, 2), np.full(2 * nt, TB), np.tile([1, 2], nt)])]; st = clone_twin_stats(t.gene_1_mRNA.values, t.gene_2_mRNA.values, np.repeat(tw, 2))
    se = np.sqrt(1 / nc + st["sigma_C"] ** 2); return dict(rho_cross_xy=xy, rho_cross_yx=yx, rho_s=st["C"], rho_tb=st["rho"], score_xy=abs(xy) - abs(st["C"]), score_yx=abs(yx) - abs(st["C"]), z_xy=(abs(xy) - abs(st["C"])) / se, z_yx=(abs(yx) - abs(st["C"])) / se)
rows = []
for net in ("A_B", "A_to_B"):
    fs = {int(re.search(r"_rep_(\d+)_", f).group(1)): f for f in glob.glob(f"{D}/{net}/df_rows*.csv")}
    for r in REPS:
        d = pd.read_csv(fs[r], usecols=["time_step", "gene_1_mRNA", "gene_2_mRNA", "clone_id", "replicate"]); d = d[d.time_step.isin([TA, TB])]; w = d.set_index(["clone_id", "time_step", "replicate"]).sort_index(); rng = np.random.default_rng(101010 + r)
        rows.append(dict(network=net, rep=r, design="full 3000/1500", draw=0, **one(w, rng, 3000, 1500)))
        for k in range(5): rows.append(dict(network=net, rep=r, design="endo2 216/417", draw=k, **one(w, rng, 216, 417)))
        if r % 20 == 0: print(net, r, flush=True)
T = pd.DataFrame(rows); T.to_csv(f"{OUT}_per_replicate.csv", index=False); S = []
for (n, de), x in T.groupby(["network", "design"]):
    for lab, c in (("gene_1 -> gene_2", "xy"), ("gene_2 -> gene_1", "yx")):
        S.append(dict(network=n, design=de, direction=lab, n=len(x), mean_rho_tb=x.rho_tb.mean(), mean_rho_cross=x[f"rho_cross_{c}"].mean(), mean_rho_s=x.rho_s.mean(), mean_score=x[f"score_{c}"].mean(), sd_score=x[f"score_{c}"].std(), median_z=x[f"z_{c}"].median(), pct_z_gt_1p96=100 * (x[f"z_{c}"] > 1.96).mean(), pct_score_gt_0=100 * (x[f"score_{c}"] > 0).mean()))
    print(n, de, "score_xy > score_yx: %.1f %%" % (100 * (x.score_xy > x.score_yx).mean()))
S = pd.DataFrame(S); S.to_csv(f"{OUT}_summary.csv", index=False); pd.set_option("display.width", 250); print(S.round(3).to_string(index=False))
