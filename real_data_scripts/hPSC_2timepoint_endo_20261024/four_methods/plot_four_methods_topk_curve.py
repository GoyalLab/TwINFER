#!/usr/bin/env python3
"""NOT A FINAL FIGURE. Top-K curves: fraction of TF -> target among the K highest-scoring pairs (K = 1 ... 1000) of GRNBoost2, GENIE3 and SCODE; dashed lines at K = 13 and K = 40; the last column shows all edges (the whole universe of each method). Paper-style panel.

Figure   : analysis_data/hpsc_final_plots_moved_20261204/four_methods_topk_curve.pdf (Illustrator-editable: Arial, fonttype 42, no clips, transparent).
Input    : analysis_code/four_methods_top_calls.py -> plot_data/four_methods_topk_curve_plot_data.csv (columns method, kind, K, tf_first_fraction); no analysis happens here.
Usage    : python plot_four_methods_topk_curve.py [plot_data.csv] [output.pdf]      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires : numpy, pandas, matplotlib."""
import glob, os, sys
from pathlib import Path
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", Path(__file__).resolve().parents[5]))
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "final_figure_data/hpsc_data_analysis/plot_data/four_methods_topk_curve_plot_data.csv"
# [2026-12-04 replaced: not a final figure -> its PDFs / PNGs go to analysis_data/hpsc_final_plots_moved_20261204, not final_plots]
# PDF = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "final_plots/hpsc_data_analysis/four_methods_topk_curve.pdf"; PDF.parent.mkdir(parents=True, exist_ok=True)
PDF = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "analysis_data/hpsc_final_plots_moved_20261204/four_methods_topk_curve.pdf"; PDF.parent.mkdir(parents=True, exist_ok=True)
for f in glob.glob(str(ROOT / "code/TwINFER/package/twinfer/plotting/assets/fonts/*.ttf")): font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5})

D = pd.read_csv(CSV); COL = {"GRNBoost2": "#1b9e77", "GENIE3": "#7570b3", "SCODE": "#666666"}
PT, PH = 156.0, 104.0; fig = plt.figure(figsize=(PT / 72, PH / 72))                                                           # panel incl. text
ax = fig.add_axes([38 / PT, 24 / PH, 90 / PT, 70 / PH]); ax2 = fig.add_axes([140 / PT, 24 / PH, 12 / PT, 70 / PH], sharey=ax)   # top-K curves | all edges
for m, c in COL.items():
    d = D[(D.method == m) & (D.kind == "top-K curve")]; ax.plot(d.K, d.tf_first_fraction, color=c, lw=0.5, label=m)
    a = D[(D.method == m) & (D.kind == "all edges")]; ax2.plot([0.5], a.tf_first_fraction, "o", color=c, ms=2.5, mew=0)
for k in (13, 40): ax.axvline(k, color="k", lw=0.5, ls="--")
for a_ in (ax, ax2): a_.axhline(0.5, color="k", lw=0.5, ls=":")
ax.set_xscale("log"); ax.set_xlim(1, 1000); ax.set_ylim(0, 1); ax.set_yticks([0, 0.25, 0.5, 0.75]); ax.set_yticklabels(["0", "0.25", "0.5", "0.75"]); ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1000"]); ax.minorticks_off()
ax.set_xlabel("top-k edges"); ax.set_ylabel(r"fraction of TF$\rightarrow$target", labelpad=1); ax.legend(frameon=False, fontsize=6, loc="lower right", handlelength=0, handletextpad=0, borderaxespad=0.4, labelcolor="linecolor", labelspacing=0.2)
ax2.set_xlim(0, 1); ax2.set_xticks([0.5]); ax2.set_xticklabels(["all"]); ax2.tick_params(labelleft=False, left=False)
for a in fig.findobj():
    if hasattr(a, "set_clip_on"): a.set_clip_on(False)
for a_ in (ax, ax2): a_.patch.set_visible(False)
fig.savefig(PDF, format="pdf", transparent=True); fig.savefig(PDF.with_suffix(".png"), dpi=800, facecolor="white"); print("wrote", PDF)
