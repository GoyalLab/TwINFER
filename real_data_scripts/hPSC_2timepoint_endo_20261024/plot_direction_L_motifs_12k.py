#!/usr/bin/env python3
"""plot_direction_L_motifs_12k.py  (2026-11-22) - box plots of z_L (yscher's L rule) for the three triplet motifs, 12,000 clones per system,
100 systems per motif (data: direction_L_motifs_12k.py). NOT FINAL.
(a) z_L for all six ordered pairs, by motif; (b) the 2-3 pair: z_L(2->3), z_L(3->2) and their difference (asymmetry).
Writes <OUT>/direction_L_motifs_12k_boxplots.{pdf,png} + _plot_data.csv and auc_2_3.csv (how well each quantity separates two motifs)."""
import glob, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; OUT = f"{R}/analysis_data/direction_L_motifs_12k_20261122"
for f in glob.glob(f"{R}/code/TwINFER/package/twinfer/plotting/assets/fonts/*.ttf"): font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
MOT = [("fan_out", "Fan-out (1→2, 1→3)", "#2a78d6"), ("feed_forward", "Feed-forward (+2→3)", "#eb6834"), ("mutual_regulation", "Regulated mutual (+2→3, 3→2)", "#1baf7a")]
DIRS = ["1->2", "2->1", "1->3", "3->1", "2->3", "3->2"]
D = pd.read_csv(f"{OUT}/direction_L_per_system.csv")
W = D.pivot_table(index=["motif", "system"], columns="direction", values="z_L").reset_index(); W["2->3 minus 3->2"] = W["2->3"] - W["3->2"]


def auc(a, b):
    a, b = np.asarray(a), np.asarray(b); return (np.mean(a[:, None] > b[None, :]) + 0.5 * np.mean(a[:, None] == b[None, :]))


fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [2, 1.15]})
plot_rows = []
for ax, cols, title in ((axes[0], DIRS, "a  z_L, every ordered pair"), (axes[1], ["2->3", "3->2", "2->3 minus 3->2"], "b  pair 2–3")):
    for gi, c in enumerate(cols):
        for mi, (m, lab, colr) in enumerate(MOT):
            v = W.loc[W.motif == m, c].dropna().to_numpy(); pos = gi + (mi - 1) * 0.26
            bp = ax.boxplot(v, positions=[pos], widths=0.22, patch_artist=True, showfliers=True,
                            flierprops=dict(marker="o", markersize=1.5, markerfacecolor=colr, markeredgewidth=0, alpha=0.6),
                            medianprops=dict(color="black", linewidth=0.8), whiskerprops=dict(linewidth=0.5), capprops=dict(linewidth=0.5),
                            boxprops=dict(linewidth=0.5))
            bp["boxes"][0].set_facecolor(colr); bp["boxes"][0].set_alpha(0.85)
            plot_rows += [dict(panel=title[0], quantity=c, motif=m, system=s, value=x) for s, x in zip(W.loc[W.motif == m, "system"], W.loc[W.motif == m, c])]
    ax.axhline(1.96, color="0.6", lw=0.5, ls="--"); ax.axhline(-1.96, color="0.6", lw=0.5, ls="--"); ax.axhline(0, color="0.8", lw=0.5)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c.replace("->", "→").replace(" minus ", " −\n") for c in cols])
    ax.set_title(title, loc="left", fontsize=8, fontweight="bold"); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("z_L = L / σ_L"); axes[1].set_ylabel("z_L")
axes[0].legend(handles=[matplotlib.patches.Patch(facecolor=c, label=l) for _, l, c in MOT], frameon=False, fontsize=7, loc="upper right")
fig.text(0.01, 0.005, "12,000 clones per system (3,000 twins at 1 h, 3,000 at 20 h, 6,000 cross pairs), 100 systems per motif; dashed: ±1.96.", fontsize=6, color="0.35")
fig.tight_layout(rect=(0, 0.03, 1, 1))
for ext in ("pdf", "png"): fig.savefig(f"{OUT}/direction_L_motifs_12k_boxplots.{ext}", dpi=200, transparent=(ext == "pdf"))
pd.DataFrame(plot_rows).to_csv(f"{OUT}/direction_L_motifs_12k_boxplots_plot_data.csv", index=False)
rows = []
for c in ["2->3", "3->2", "2->3 minus 3->2"]:
    for (a, la, _), (b, lb, _) in (((MOT[0]), (MOT[1])), ((MOT[0]), (MOT[2])), ((MOT[1]), (MOT[2]))):
        x, y = W.loc[W.motif == a, c].dropna(), W.loc[W.motif == b, c].dropna(); A = auc(y, x)
        rows.append(dict(quantity=c, motif_a=a, motif_b=b, auc_b_gt_a=A, separation=max(A, 1 - A)))
U = pd.DataFrame(rows); U.to_csv(f"{OUT}/auc_2_3.csv", index=False); print(U.round(3).to_string(index=False))
