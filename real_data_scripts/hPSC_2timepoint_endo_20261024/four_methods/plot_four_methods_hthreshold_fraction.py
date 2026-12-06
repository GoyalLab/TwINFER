#!/usr/bin/env python3
"""NOT A FINAL FIGURE. Fraction of TF -> target at each heritability threshold hq: TwINFER's calls, and the same number of top pairs of GRNBoost2 / SCODE (/ GENIE3 when present). Dots joined by a line; one PDF per stage.

Figure   : analysis_data/hpsc_final_plots_moved_20261204/four_methods_hthreshold_fraction_stage1.pdf and _stage2.pdf (Illustrator-editable: Arial, fonttype 42, no clips, transparent).
Input    : analysis_code/four_methods_hthreshold_fraction.py -> plot_data/four_methods_hthreshold_fraction_plot_data.csv (columns scheme, stage, hq, pairs, N, method, tf_to_target, target_to_tf, fraction); no analysis here.
x axis   : hq, evenly spaced; second tick line = N, the number of calls of TwINFER at that hq (= number of top pairs taken for the other methods).
Usage    : python plot_four_methods_hthreshold_fraction.py [plot_data.csv] [output_prefix]      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.   Requires: pandas, matplotlib."""
import glob, os, sys
from pathlib import Path
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", Path(__file__).resolve().parents[5]))
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "final_figure_data/hpsc_data_analysis/plot_data/four_methods_hthreshold_fraction_plot_data.csv"
# [2026-12-04 replaced: not a final figure -> its PDFs / PNGs go to analysis_data/hpsc_final_plots_moved_20261204, not final_plots]
# PRE = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "final_plots/hpsc_data_analysis/four_methods_hthreshold_fraction"; PRE.parent.mkdir(parents=True, exist_ok=True)
PRE = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "analysis_data/hpsc_final_plots_moved_20261204/four_methods_hthreshold_fraction"; PRE.parent.mkdir(parents=True, exist_ok=True)
for f in glob.glob(str(ROOT / "code/TwINFER/package/twinfer/plotting/assets/fonts/*.ttf")): font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5})

D = pd.read_csv(CSV); COL = {"TwINFER": "#000000", "GRNBoost2": "#1b9e77", "GENIE3": "#7570b3", "SCODE": "#666666"}
PT, PH = 190.0, 112.0
CONF = (("BH", "I", "stage1"), ("BH", "II", "stage2"), ("const0.05", "I", "constant_threshold_0p05_stage1"), ("const0.05", "II", "constant_threshold_0p05_stage2"), ("const0.05", "L", "constant_threshold_0p05_L"), ("p0.05_all_gates", "all", "p0p05_all_gates"),
        ("fixedN32", "I", "fixed32calls_stage1"),
        ("raw0.05", "I", "raw_p0p05_stage1"), ("raw0.05", "II", "raw_p0p05_stage2"),
        ("BH0.1", "I", "bh_fdr0p1_stage1"), ("BH0.1", "II", "bh_fdr0p1_stage2"), ("BH0.2", "I", "bh_fdr0p2_stage1"), ("BH0.2", "II", "bh_fdr0p2_stage2"),
        ("strata_BH0.1", "I", "strata_bh_fdr0p1_stage1"), ("strata_BH0.1", "II", "strata_bh_fdr0p1_stage2"), ("strata_BH0.2", "I", "strata_bh_fdr0p2_stage1"), ("strata_BH0.2", "II", "strata_bh_fdr0p2_stage2"))
# [2026-12-02, user: "yes do the three strata and plot"] strata_* schemes: three disjoint strata of max(q_h0_x, q_h0_y), BH within each; x tick = stratum, calls; no point where N = 0
SLAB = {0.001: r"$\leq$0.001", 0.05: "0.001-0.05", 0.5: ">0.05"}   # [2026-12-02, user: "slightly less conservative"] BH per hq set at FDR 0.1 / 0.2   # [2026-12-02, user: "threshold the direction p-value by 0.05 instead of the BH-corrected"] TwINFER = raw p_dir <= 0.05 per hq set   # [2026-12-01, user: "keep the number of calls the same across the different h-filters - 32"] TwINFER = 32 smallest p_dir per hq set
# scheme BH = BH per hq set; scheme const0.05 = the p cutoff of the hq 0.05 set kept for every hq ("0.05 constant threshold"); stage L = L-statistic p-values on the Stage I pairs
for sch, st, tag in CONF:
    d0 = D[(D.scheme == sch) & (D.stage == st)]; hqs = sorted(d0.hq.unique()); pos = {h: i for i, h in enumerate(hqs)}; Nn = d0[d0.method == "TwINFER"].set_index("hq").N
    fig = plt.figure(figsize=(PT / 72, PH / 72)); ax = fig.add_axes([36 / PT, 30 / PH, 148 / PT, 74 / PH])
    for m, c in COL.items():
        d = d0[d0.method == m].sort_values("hq"); d = d[d.N > 0]   # [2026-12-02] strata: a stratum with no TwINFER call has no fraction
        if len(d): ax.plot([pos[h] for h in d.hq], d.fraction, "-o", color=c, lw=0.5, ms=2.5, mew=0, label=m)
    ax.axhline(0.5, color="k", lw=0.5, ls=":")
    ax.set_xlim(-0.4, len(hqs) - 0.6); ax.set_ylim(0, 1.02); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    # ax.set_xticks(range(len(hqs))); ax.set_xticklabels([f"{h:g}\n{int(Nn[h])}" for h in hqs], fontsize=6); ax.minorticks_off()   # [2026-12-02 replaced: stratum labels]
    STR = sch.startswith("strata"); ax.set_xticks(range(len(hqs))); ax.set_xticklabels([f"{SLAB[h] if STR else f'{h:g}'}\n{int(Nn[h])}" for h in hqs], fontsize=6); ax.minorticks_off()
    ax.set_xlabel("heritability q stratum / calls" if STR else "heritability q threshold / calls", labelpad=1); ax.set_ylabel(r"fraction of TF$\rightarrow$target", labelpad=1)
    # legend: coloured names in one row at the bottom, no marker (the marker overlapped the text)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=COL[m], lw=0, label=m) for m in COL if (d0.method == m).any()], frameon=False, fontsize=6, loc="lower center", ncol=4, handlelength=0, handletextpad=0, columnspacing=1.2, borderaxespad=0.3, labelcolor="linecolor")
    for a in fig.findobj():
        if hasattr(a, "set_clip_on"): a.set_clip_on(False)
    ax.patch.set_visible(False); out = Path(f"{PRE}_{tag}.pdf")
    fig.savefig(out, format="pdf", transparent=True); fig.savefig(out.with_suffix(".png"), dpi=800, facecolor="white"); print("wrote", out); plt.close(fig)
