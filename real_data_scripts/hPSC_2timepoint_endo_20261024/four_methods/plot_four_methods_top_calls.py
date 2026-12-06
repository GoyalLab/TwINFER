#!/usr/bin/env python3
"""NOT A FINAL FIGURE. Bar plot of direction calls (TF -> target vs target -> TF): TwINFER and the top-N of GRNBoost2, GENIE3 and SCODE, as TWO separate PDFs: top-40 and top-13.

Figures  : analysis_data/hpsc_final_plots_moved_20261204/four_methods_top40_calls.pdf and four_methods_top13_calls.pdf (Illustrator-editable: Arial, fonttype 42, no clips, transparent).
Input    : plot data csv written by analysis_code/four_methods_top_calls.py (columns set, method, direction, calls); no analysis happens here.
Usage    : python plot_four_methods_top_calls.py [plot_data.csv] [output folder]      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires : numpy, pandas, matplotlib.      Runtime: seconds."""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", Path(__file__).resolve().parents[5]))
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "final_figure_data/hpsc_data_analysis/plot_data/four_methods_top_calls_plot_data.csv"
# [2026-12-04 replaced: not a final figure -> its PDFs / PNGs go to analysis_data/hpsc_final_plots_moved_20261204, not final_plots]
# OUTDIR = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "final_plots/hpsc_data_analysis"; OUTDIR.mkdir(parents=True, exist_ok=True)
OUTDIR = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "analysis_data/hpsc_final_plots_moved_20261204"; OUTDIR.mkdir(parents=True, exist_ok=True)
for f in glob.glob(str(ROOT / "code/TwINFER/package/twinfer/plotting/assets/fonts/*.ttf")): font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5})

D = pd.read_csv(CSV); ORDER = ["TwINFER", "GRNBoost2", "GENIE3", "SCODE"]; SETS = ["40 calls", "13 calls"]
DIRS = [("TF -> target", "#4d4d4d", r"TF$\rightarrow$target"), ("target -> TF", "#bdbdbd", r"target$\rightarrow$TF")]
LM, BM, TM, AH = 31.0, 28.0, 12.0, 74.0; H = BM + AH + TM; PW = 162.0                          # panel size in pt (width includes the text)
SPEC = {"40 calls": ("top-40", "four_methods_top40_calls", 50, [0, 10, 20, 30, 40]), "13 calls": ("top-13", "four_methods_top13_calls", 16, [0, 5, 10, 15])}   # label, file, y max, y ticks
# [2026-12-01, user: "remake this plot with no-hthreshold"] + the same two panels with NO h threshold (hq 0.5 set): Stage I = 13 calls (top-13), Stage II = 11 calls (top-11); data csv from the no-h block of four_methods_top_calls.py
CSV_NOH = CSV.with_name("four_methods_top_calls_noh_plot_data.csv"); DN = pd.read_csv(CSV_NOH)
SPEC_NOH = {"Stage I": ("top-13", "four_methods_top13_calls_noh_stage1", 16, [0, 5, 10, 15]), "Stage II": ("top-11", "four_methods_top11_calls_noh_stage2", 16, [0, 5, 10, 15])}
for s_, sp in SPEC_NOH.items(): assert f"top-{int(DN[(DN.set == s_)].N.iloc[0])}" == sp[0], (s_, sp)   # label = TwINFER's call count
# for s_, (title, name_, YM, YT) in SPEC.items():   # [2026-12-01 replaced: loop over both data sets]
# [2026-12-03, user: "no h filtered version for all the methods and increase the BH p-value to 0.1"] + no h threshold with TwINFER BH q <= 0.1: Stage I 22 calls (top-22), Stage II 14 calls (top-14)
DN1 = pd.read_csv(CSV.with_name("four_methods_top_calls_noh_bh0p1_plot_data.csv"))
SPEC_NOH1 = {"Stage I": ("top-22", "four_methods_top22_calls_noh_bh0p1_stage1", 25, [0, 5, 10, 15, 20, 25]), "Stage II": ("top-14", "four_methods_top14_calls_noh_bh0p1_stage2", 16, [0, 5, 10, 15])}
for s_, sp in SPEC_NOH1.items(): assert f"top-{int(DN1[(DN1.set == s_)].N.iloc[0])}" == sp[0], (s_, sp)
# for D, SP in ((D, SPEC), (DN, SPEC_NOH)):   # [2026-12-03 replaced: + BH 0.1 no-h panels]
for D, SP in ((D, SPEC), (DN, SPEC_NOH), (DN1, SPEC_NOH1)):
  for s_, (title, name_, YM, YT) in SP.items():
      fig = plt.figure(figsize=(PW / 72, H / 72)); ax = fig.add_axes([LM / PW, BM / H, (PW - LM - 3) / PW, AH / H]); XS = {m: j * 2.2 for j, m in enumerate(ORDER)}   # bar-pair positions
      for m, x0 in XS.items():
          for d, (dname, col, lab) in enumerate(DIRS):
              v = int(D[(D.method == m) & (D.set == s_) & (D.direction == dname)].calls.iloc[0]); x = x0 + d * 0.9
              ax.bar(x, v, 0.7, color=col, lw=0, label=lab if m == ORDER[0] else None); ax.text(x, v + 0.02 * YM, str(v), ha="center", va="bottom", fontsize=6)
      ax.set_xticks([x + 0.45 for x in XS.values()]); ax.set_xticklabels(list(XS), fontsize=5.5); ax.set_xlim(-0.6, 3 * 2.2 + 1.6); ax.set_ylim(0, YM); ax.set_yticks(YT)
      ax.set_ylabel("Calls"); ax.spines[["top", "right"]].set_visible(False)
      # group notation: a line under the top-K methods (TwINFER, which has calls and not a top-K list, stays outside) with the label centred below it
      x0, x1 = XS[ORDER[1]] - 0.4, XS[ORDER[-1]] + 1.3; tr = ax.get_xaxis_transform()
      ax.plot([x0, x1], [-0.2, -0.2], color="k", lw=0.5, transform=tr, clip_on=False); ax.text((x0 + x1) / 2, -0.23, title, ha="center", va="top", fontsize=6, transform=tr)
      ax.legend(frameon=False, fontsize=6, loc="upper right", handlelength=1, borderpad=0.2, labelspacing=0.2)
      for a in fig.findobj():                                                                         # no clips/masks (Illustrator)
          if hasattr(a, "set_clip_on"): a.set_clip_on(False)
      ax.patch.set_visible(False); fig.savefig(OUTDIR / f"{name_}.pdf", format="pdf", transparent=True); fig.savefig(OUTDIR / f"{name_}.png", dpi=500, facecolor="white"); plt.close(fig); print("wrote", OUTDIR / f"{name_}.pdf")
