#!/usr/bin/env python3
"""Top-K curves: fraction of TF -> target among the K highest-scoring edges (K = 1 ... 1000) of GRNBoost2, GENIE3 and SCODE; dashed vertical line at K = 22, the number of
TwINFER calls (21 TF -> target + 1 target -> TF, BH 0.1), and dashed horizontal line at their share TF -> target (21 / 22).

Figure   : final_plots/extended_figures/varying_top_k_hesc/top_k_curve.pdf and .png (Illustrator-editable: Arial, fonttype 42, no clips, transparent). Layout and colours of
           the earlier four_methods_topk_curve; no stand-ins.
Input    : final_figure_data/extended_figures/varying_top_k_hesc/plot_data/top_k_curve_vs_standins_plot_data.csv, written by analysis_code/top_k_curve_vs_standins.py
           (rows kind = "TF pairs" are plotted; the stand-in rows of the table are not); no analysis here.
Usage    : python plot_top_k_curve.py [plot_data.csv] [output.pdf]      Root = env TWINFER_PROJECT_ROOT, else six levels above the code folder.
Requires : pandas, matplotlib.      Runtime: seconds."""
import glob, os, sys
from pathlib import Path
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve()
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", HERE.parents[6]))
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "final_figure_data/extended_figures/varying_top_k_hesc/plot_data/top_k_curve_vs_standins_plot_data.csv"
PDF = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "final_plots/extended_figures/varying_top_k_hesc/top_k_curve.pdf"; PDF.parent.mkdir(parents=True, exist_ok=True)
for f in glob.glob(str(HERE.parents[4] / "package/twinfer/plotting/assets/fonts/*.ttf")): font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
TWINFER_CALLS = 22
D = pd.read_csv(CSV); COL = {"GRNBoost2": "#1b9e77", "GENIE3": "#7570b3", "SCODE": "#666666"}
# PT, PH = 156.0, 104.0; fig = plt.figure(figsize=(PT / 72, PH / 72))
PT, PH = 146.0, 104.0; fig = plt.figure(figsize=(PT / 72, PH / 72))
# ax = fig.add_axes([38 / PT, 24 / PH, 90 / PT, 70 / PH]); ax2 = fig.add_axes([140 / PT, 24 / PH, 12 / PT, 70 / PH], sharey=ax)   # [2026-12-07 "all" panel removed (user)]
ax = fig.add_axes([38 / PT, 24 / PH, 90 / PT, 70 / PH])
for m, c in COL.items():
    d = D[(D.method == m) & (D.kind == "TF pairs")]; ax.plot(d.K, d.tf_first_fraction, color=c, lw=0.5, label=m)
    # a = D[(D.method == m) & (D.kind == "TF pairs (all edges)")]; ax2.plot([0.5], a.tf_first_fraction, "o", color=c, ms=2.5, mew=0)   # [2026-12-07 removed]
ax.axvline(TWINFER_CALLS, color="k", lw=0.5, ls="--")
# [2026-12-07] horizontal dashed line = share of TwINFER calls TF -> target (TwINFER row of the butterfly plot data of hesc_data_analysis)
tw = pd.read_csv(ROOT / "final_figure_data/hesc_data_analysis/plot_data/direction_vs_standins_plot_data.csv", index_col="method").loc["TwINFER"]
assert int(tw.TF_forward + tw.TF_reverse) == TWINFER_CALLS
ax.axhline(tw.TF_share, color="k", lw=0.5, ls="--")
ax.text(1000, tw.TF_share - 0.02, "TwINFER", ha="right", va="top", fontsize=6)
ax.axhline(0.5, color="k", lw=0.5, ls=":")
ax.set_xscale("log"); ax.set_xlim(1, 1000); ax.set_ylim(0, 1); ax.set_yticks([0, 0.25, 0.5, 0.75]); ax.set_yticklabels(["0", "0.25", "0.5", "0.75"]); ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1000"]); ax.minorticks_off()
ax.set_xlabel("top-k edges"); ax.set_ylabel(r"fraction of TF$\rightarrow$target", labelpad=1); ax.legend(frameon=False, fontsize=6, loc="lower right", handlelength=0, handletextpad=0, borderaxespad=0.4, labelcolor="linecolor", labelspacing=0.2)
for a in fig.findobj():
    if hasattr(a, "set_clip_on"): a.set_clip_on(False)
ax.patch.set_visible(False)
fig.savefig(PDF, format="pdf", transparent=True); fig.savefig(PDF.with_suffix(".png"), dpi=800, facecolor="white"); print("wrote", PDF)
