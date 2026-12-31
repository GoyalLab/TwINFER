#!/usr/bin/env python3
"""Butterfly plot: share of direction calls TF -> target vs target -> TF for four methods, with the stand-in share and its p value.

Figure   : final_plots/hesc_data_analysis/direction_vs_standins.pdf and .png (Illustrator-editable: Arial, fonttype 42, no clips, transparent).
Input    : plot data csv written by analysis_code/direction_vs_standins.py; no analysis happens here.
Usage    : python3 plot_direction_vs_standins.py [plot_data.csv] [output folder]      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires : pandas, matplotlib.      Runtime: seconds."""
# %% Imports
import glob, os, sys
from pathlib import Path
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# %% Settings
HERE = Path(__file__).resolve()
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", HERE.parents[5]))
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "final_figure_data/hesc_data_analysis/plot_data/direction_vs_standins_plot_data.csv"
OUTDIR = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "final_plots/hesc_data_analysis"; OUTDIR.mkdir(parents=True, exist_ok=True)
for f in glob.glob(str(HERE.parents[3] / "package/twinfer/plotting/assets/fonts/*.ttf")): font_manager.fontManager.addfont(f)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "cm",
                     "font.size": 8, "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": 0})
METHODS = ["TwINFER", "GRNBoost2", "GENIE3", "SCODE"]
PURPLE, ORANGE, INK, GREY = "#998ec3", "#f1a340", "#0b0b0b", "#52514e"      # purple = TF -> target, orange = target -> TF

R = pd.read_csv(CSV, index_col="method").loc[METHODS]
calls = R.TF_forward + R.TF_reverse; assert calls.nunique() == 1
fig, ax = plt.subplots(figsize=(4.8, 2.8))
ax.axvline(0, color=INK, lw=.8, zorder=3)
for i, (_, r) in enumerate(R.iterrows()):
    pf, pv, s = 100 * r.TF_share, 100 * (1 - r.TF_share), 100 * r.standin_share_pooled
    ax.barh(i, pf, height=.5, color=PURPLE, label="TF → target" if i == 0 else None)
    ax.barh(i, -pv, height=.5, color=ORANGE, label="target → TF" if i == 0 else None)
    ax.text(pf - 2, i, f"{pf:.0f}%", va="center", ha="right", fontweight="bold", color=INK)
    ax.text(-pv - 2.5, i, f"{pv:.0f}%", va="center", ha="right", fontweight="bold")
    ax.plot([s, s], [i - .34, i + .34], color=INK, lw=1.6, solid_capstyle="butt", zorder=4, label="stand-ins: % TF → target" if i == 0 else None)
    ax.text(s, i - .38, f"{s:.0f}%", ha="center", va="bottom", fontsize=6.5, color=GREY)
    ax.text(132, i, f"{r.p:.3f}" if r.p < .0995 else f"{r.p:.2f}", va="center", ha="center")
ax.text(132, -.75, "$p$", ha="center", va="center")
ax.set_xlim(-108, 142); ax.set_ylim(3.45, -1.0); ax.set_yticks(range(4)); ax.set_yticklabels([{"GENIE3": "GENIE3 (jitter)"}.get(m, m) for m in R.index])
ax.set_xticks([-100, -50, 0, 50, 100]); ax.set_xticklabels([100, 50, 0, 50, 100])
ax.spines["bottom"].set_bounds(-100, 100); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]
ax.set_xlabel(f"share of calls (%)\nbars: {int(calls.iloc[0])} calls per method"); ax.xaxis.set_label_coords(108 / 250, -.12)
h, l = ax.get_legend_handles_labels(); o = [l.index(k) for k in ("target → TF", "TF → target", "stand-ins: % TF → target")]
ax.legend([h[j] for j in o], [l[j] for j in o], frameon=False, loc="lower center", bbox_to_anchor=(.42, 1.0), ncol=3, handlelength=1.1, columnspacing=1.0)
for art in fig.findobj():
    if hasattr(art, "set_clip_on"): art.set_clip_on(False)
ax.set_facecolor("none")
fig.savefig(OUTDIR / "direction_vs_standins.pdf", bbox_inches="tight", transparent=True)
fig.savefig(OUTDIR / "direction_vs_standins.png", bbox_inches="tight", dpi=300)
print("wrote", OUTDIR / "direction_vs_standins.pdf")
