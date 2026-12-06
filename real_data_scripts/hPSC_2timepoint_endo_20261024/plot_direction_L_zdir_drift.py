#!/usr/bin/env python3
"""plot_direction_L_zdir_drift.py (2026-11-22) - box plots of z_dir (sandwich, as the package) and z_L for A_B / A_to_B, single state vs drift
(data: direction_L_zdir_drift.py, 200 systems each). NOT FINAL. Writes <OUT>/direction_L_zdir_drift_boxplots.{pdf,png} + _plot_data.csv."""
import glob
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; OUT = f"{R}/analysis_data/direction_L_zdir_drift_20261122"
for f in glob.glob(f"{R}/code/TwINFER/package/twinfer/plotting/assets/fonts/*.ttf"): font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
D = pd.read_csv(f"{OUT}/per_system.csv")
SC = [("A_B", "single", "A, B\nsingle state"), ("A_B", "drift", "A, B\ndrift"), ("A_to_B", "single", "A→B\nsingle state"), ("A_to_B", "drift", "A→B\ndrift")]
DIR = [("1->2", "A→B direction", "#2a78d6"), ("2->1", "B→A direction", "#eb6834")]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8)); rows = []
for ax, col, title in ((axes[0], "z_dir_sw", "a  z_dir (package, sandwich SDs)"), (axes[1], "z_L", "b  z_L (L rule)")):
    for si, (net, kind, lab) in enumerate(SC):
        for di, (d, dl, c) in enumerate(DIR):
            v = D[(D.network == net) & (D.kind == kind) & (D.direction == d)][col].to_numpy(); pos = si + (di - 0.5) * 0.32
            bp = ax.boxplot(v, positions=[pos], widths=0.27, patch_artist=True, flierprops=dict(marker="o", markersize=1.5, markerfacecolor=c, markeredgewidth=0, alpha=0.6),
                            medianprops=dict(color="black", lw=0.8), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5), boxprops=dict(lw=0.5))
            bp["boxes"][0].set_facecolor(c); bp["boxes"][0].set_alpha(0.85)
            rows += [dict(panel=title[0], metric=col, network=net, kind=kind, direction=d, value=x) for x in v]
    for y in (1.96, -1.96): ax.axhline(y, color="0.6", lw=0.5, ls="--")
    ax.axhline(0, color="0.8", lw=0.5); ax.set_xticks(range(4)); ax.set_xticklabels([s[2] for s in SC]); ax.set_title(title, loc="left", fontsize=8, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("z"); axes[1].legend(handles=[matplotlib.patches.Patch(facecolor=c, label=l) for _, l, c in DIR], frameon=False, fontsize=7, loc="upper left")
fig.text(0.01, 0.005, "6,000 clones per system (1 h -> 20 h; 1,500 / 1,500 twins, 3,000 cross pairs), 200 systems each; drift = clones ramp to a low or high k_on branch over 10 h after division; dashed: ±1.96.", fontsize=6, color="0.35")
fig.tight_layout(rect=(0, 0.03, 1, 1))
for ext in ("pdf", "png"): fig.savefig(f"{OUT}/direction_L_zdir_drift_boxplots.{ext}", dpi=200, transparent=(ext == "pdf"))
pd.DataFrame(rows).to_csv(f"{OUT}/direction_L_zdir_drift_boxplots_plot_data.csv", index=False)
