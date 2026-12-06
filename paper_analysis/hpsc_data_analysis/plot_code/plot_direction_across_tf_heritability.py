#!/usr/bin/env python3
"""Fraction of direction calls TF -> target across four TF heritability groups: TwINFER calls, and the top 1 % of pairs of four methods.

Figure   : final_plots/hpsc_data_analysis/direction_across_tf_heritability.pdf and .png (Arial, fonttype 42, no clips, transparent).
           Grey bars = fraction of all pairs of the group in which the TF is the more heritable gene; dotted line = 0.5.
           Markers are shifted sideways so that overlapping points stay visible.
Input    : plot data csv written by analysis_code/direction_across_tf_heritability.py; no analysis happens here.
Usage    : python plot_direction_across_tf_heritability.py [plot_data.csv] [output folder]      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires : numpy, pandas, matplotlib.      Runtime: seconds."""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve()
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", HERE.parents[5]))
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "final_figure_data/hpsc_data_analysis/plot_data/direction_across_tf_heritability_plot_data.csv"
OUTDIR = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "final_plots/hpsc_data_analysis"; OUTDIR.mkdir(parents=True, exist_ok=True)
for f in glob.glob(str(HERE.parents[3] / "package/twinfer/plotting/assets/fonts/*.ttf")): font_manager.fontManager.addfont(f)
_mt.SHRINK_FACTOR = 0.85
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.size": 8,
                     "axes.linewidth": 0.6, "xtick.major.width": 0, "ytick.major.width": 0.6, "ytick.major.size": 2.5})
# method in the csv, legend label, colour, marker, line style, filled marker, sideways shift
# [2026-12-04 replaced: "GRNBoost2 refit" -> "GRNBoost2"]
# STYLE = [("TwINFER", "TwINFER, top 1 %", "#2a78d6", "o", (0, (4, 2)), False, -0.075), ("GRNBoost2 refit", "GRNBoost2 refit, top 1 %", "#eb6834", "s", "-", True, -0.025),
STYLE = [("TwINFER", "TwINFER, top 1 %", "#2a78d6", "o", (0, (4, 2)), False, -0.075), ("GRNBoost2", "GRNBoost2, top 1 %", "#eb6834", "s", "-", True, -0.025),
         ("GENIE3", "GENIE3, top 1 %", "#1baf7a", "^", "-", True, 0.025), ("SCODE", "SCODE, top 1 %", "#eda100", "D", "-", True, 0.075)]

D = pd.read_csv(CSV).sort_values(["method", "TF_h_group"])
g = D[D.method == "SCODE"]; assert len(g) == 4
x = np.arange(4)
fig = plt.figure(figsize=(4.6, 3.2)); ax = fig.add_axes([0.12, 0.19, 0.86, 0.62])
ax.bar(x, g.baseline_TF_more_h, width=0.56, color="#efeeea", lw=0, zorder=0)
ax.axhline(0.5, color="#a5a39c", lw=0.7, ls=(0, (1, 2)), zorder=1)
for m, lab, c, mk, ls, filled, shift in STYLE:
    d = D[D.method == m]; assert len(d) == 4
    ax.plot(x + shift, d.frac_TF_to_target, ls=ls, lw=1.5, color=c, marker=mk, ms=5.6 if mk != "D" else 5, mfc=c if filled else "white", mec=c if not filled else "white",
            mew=1.3 if not filled else 0.7, zorder=6 if m == "TwINFER" else 4, solid_capstyle="round")
calls = D[(D.method == "TwINFER calls") & (D.n_calls > 0)]
for r in calls.itertuples():
    k = r.TF_h_group - 1
    ax.plot(k - 0.16, r.frac_TF_to_target, "o", ms=7.5, color="#2a78d6", mec="white", mew=0.7, zorder=8)
    ax.annotate(f"{r.n_calls} calls", xy=(k - 0.2, r.frac_TF_to_target + 0.015), xytext=(k - 0.55, 1.03), color="#1c5aa6", fontsize=8, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#1c5aa6", shrinkA=2, shrinkB=3))
labels = [f"{r.h_low:.3f}–{r.h_high:.3f}" for r in g.itertuples()]
labels[-1] = f"≥ {g.h_low.iloc[-1]:.3f}"
ax.set_xticks(x); ax.set_xticklabels([f"{l}\n$n$ = {n}" for l, n in zip(labels, g.n_calls)], linespacing=1.5); ax.tick_params(axis="x", pad=3)
# [2026-12-04 replaced: the x axis sits at y = 0; was set_ylim(-0.035, 1.08)]
ax.set_xlim(-0.45, 3.45); ax.set_ylim(0, 1.08); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
ax.spines["left"].set_bounds(0, 1); [ax.spines[s].set_visible(False) for s in ("top", "right")]; ax.spines["bottom"].set_color("#a5a39c")
ax.set_ylabel("fraction TF → target"); ax.set_xlabel("TF heritability $h$ (0 h)", labelpad=5)
h = [Line2D([], [], ls="", marker="o", ms=7, color="#2a78d6", mec="white", label="TwINFER calls (BH 0.05)")]
h += [Line2D([], [], color=c, ls=ls, lw=1.5, marker=mk, ms=5, mfc=c if filled else "white", mec=c, mew=1.1 if not filled else 0, label=lab) for m, lab, c, mk, ls, filled, _ in STYLE]
h += [Patch(fc="#efeeea", ec="none", label="pairs with TF more heritable")]
fig.legend(handles=[h[0], h[1], h[5], h[2], h[3], h[4]], loc="upper center", bbox_to_anchor=(0.52, 0.995), ncol=2, frameon=False, fontsize=7.5, handlelength=2.2,
           columnspacing=1.6, labelspacing=0.45)
for a in fig.findobj():
    if hasattr(a, "set_clip_on"): a.set_clip_on(False)
ax.set_facecolor("none")
fig.savefig(OUTDIR / "direction_across_tf_heritability.pdf", transparent=True)
fig.savefig(OUTDIR / "direction_across_tf_heritability.png", dpi=400, facecolor="white")
print("wrote", OUTDIR / "direction_across_tf_heritability.pdf")
