#!/usr/bin/env python3
"""GRNBoost2, GENIE3 and SCODE direction on the pairs TwINFER tested in the endo2 direction pipeline (TF with its target and both stand-in sets). NOT FINAL.
Inputs : direction_pipeline/<list>_allstandins/tested_pairs.csv.gz (direction_pipeline_endo2.py, STANDINS=all),
         direction_pipeline/other_methods/{grnboost2,genie3}/links_<run>.csv.gz (other_methods_arboreto.py; every gene is regulator and target),
         direction_pipeline/other_methods/scode/scode_<run>_<time>/meanA.txt (other_methods_scode.sh; rows/cols in the order of other_methods/inputs/genes.txt).
Scores : GRNBoost2 / GENIE3: importance share s(x->y) = I(x->y) / sum over all regulators x' of I(x'->y); unreported link = 0.
         SCODE: dx/dt = A x, A[i, j] = effect of gene j on gene i, so score(x->y) = |meanA[y, x]|.
Per pair: "first gene larger" = score(x->y) > score(y->x), x = TF or stand-in, y = target. Counted over pairs with a score > 0 in at least one direction.
Agreement: of TwINFER's L-rule "first leads" calls (Stage I), % where the method also has x->y larger.
Genes missing from the other-method inputs (built from the earlier nochip/relevant runs): those pairs are left out and counted (column pairs_missing_gene).
usage: compare_other_methods_direction.py
Output: direction_pipeline/other_methods/comparison/{direction_summary.csv, direction_pairs.csv.gz, direction_vs_twinfer.pdf, _preview.png, _plot_data.csv}
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
# R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; P = f"{R}/analysis_data/hPSC_2timepoint_endo_20261024/direction_pipeline"; OM = f"{P}/other_methods"; OUT = f"{OM}/comparison"   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
R = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; P = f"{R}/analysis_data/hpsc_cross_correlation"; OM = f"{P}/other_methods"; OUT = f"{OM}/comparison"
os.makedirs(OUT, exist_ok=True)
G = open(f"{OM}/inputs/genes.txt").read().split(); gi = pd.Series(np.arange(len(G)), index=G)
TP = {"T0": "0 h", "T15": "15 h", "ALL": "pooled"}
RUNS = [(m, f"{m}_{t}", f"{'GRNBoost2' if m == 'grnboost2' else 'GENIE3'}, {TP[t]}") for m in ("grnboost2", "genie3") for t in TP]
RUNS += [("scode", f"scode_{t}_{k}", f"SCODE, {TP[t]}, {lab}") for t in TP for k, lab in (("dpt", "DPT"), ("dptendo", "DPT endo branch"), ("dptmeso", "DPT meso branch"))]
RUNS += [("scode", "scode_ALL_realtime", "SCODE, pooled, real time")]
SCORE = {}
for m, run, lab in RUNS:
    if m == "scode":
        A = np.abs(np.loadtxt(f"{OM}/scode/{run}/meanA.txt")); assert A.shape == (len(G), len(G)), (run, A.shape); SCORE[run] = A.T   # SCORE[x, y] = |A[y, x]| = x -> y
    else:
        L = pd.read_csv(f"{OM}/{m}/links_{run.split('_')[1]}.csv.gz"); L["share"] = L.importance / L.groupby("target").importance.transform("sum")
        S = np.zeros((len(G), len(G))); S[gi[L.TF].values, gi[L.target].values] = L.share.values; SCORE[run] = S   # SCORE[x, y] = share of x for y
# SETS = {"TF with its target": "TF", "Stand-in (yscher 5-feature)": "5-feature stand-in", "Stand-in (time-matched)": "time-matched stand-in"}   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
SETS = {"TF with its target": "TF", "Stand-in (yscher 5-feature)": "5-feature stand-in", "Stand-in (time-matched)": "time-matched stand-in", "Stand-in (h-matched)": "h-matched stand-in"}
LISTS = {"nochip": "no ChIP filter", "relevant": "relevant ChIP list", "anycell": "full ChIP list (any cell type)"}
pairs, summ = [], []
for li in LISTS:
    # T = pd.read_csv(f"{P}/{li}_allstandins/tested_pairs.csv.gz"); ok = T.x.isin(gi.index) & T.y.isin(gi.index)   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
    T = pd.read_csv(f"{P}/{li}_allstandins_repairing/tested_pairs.csv.gz"); ok = T.x.isin(gi.index) & T.y.isin(gi.index)
    for m, run, lab in RUNS:
        Tk = T[ok]; S = SCORE[run]; fw, rv = S[gi[Tk.x].values, gi[Tk.y].values], S[gi[Tk.y].values, gi[Tk.x].values]
        # D = Tk[["set", "x", "y", "stage2", "z_L_fw", "z_L_rv", "call_L_stage1", "call_L_stage12"]].assign(list=li, run=run, method=lab, score_fw=fw, score_rv=rv); pairs.append(D)   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
        D = Tk[["set", "x", "y", "stage2", "z_L_fw", "z_L_rv", "call_L_stage1", "call_L_stage12", "call_repairing_stage1", "call_repairing_stage12"]].assign(list=li, run=run, method=lab, score_fw=fw, score_rv=rv); pairs.append(D)
        for lv, keep in (("Stage I", np.ones(len(D), bool)), ("Stage I + II", D.stage2.values)):
            for s in SETS:
                d = D[keep & (D.set == s).values]; lk = (d.score_fw > 0) | (d.score_rv > 0); c = d[f"call_L_{'stage1' if lv == 'Stage I' else 'stage12'}"]
                # fl = c == "first leads"; tl = c == "target leads"   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
                fl = c == "first leads"; tl = c == "target leads"
                cr = d[f"call_repairing_{'stage1' if lv == 'Stage I' else 'stage12'}"]; rf_ = cr.isin(["first leads", "both"]); rt_ = cr.isin(["target leads", "both"])   # yscher re-pairing test (d)
                summ.append(dict(list=li, level=lv, set=s, run=run, method=lab, pairs=len(d), pairs_missing_gene=int(((T.set == s) & ~ok & (T.stage2 if lv != "Stage I" else True)).sum()),
                                 pairs_with_score=int(lk.sum()), pct_first_larger=100 * (d.score_fw > d.score_rv)[lk].mean() if lk.any() else np.nan,
                                 twinfer_first_leads=int(fl.sum()), pct_agree_first_leads=100 * (d.score_fw > d.score_rv)[fl & lk].mean() if (fl & lk).any() else np.nan,
                                 # twinfer_target_leads=int(tl.sum()), pct_agree_target_leads=100 * (d.score_rv > d.score_fw)[tl & lk].mean() if (tl & lk).any() else np.nan))   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
                                 twinfer_target_leads=int(tl.sum()), pct_agree_target_leads=100 * (d.score_rv > d.score_fw)[tl & lk].mean() if (tl & lk).any() else np.nan,
                                 repairing_first_leads=int(rf_.sum()), pct_agree_repairing_first=100 * (d.score_fw > d.score_rv)[rf_ & lk].mean() if (rf_ & lk).any() else np.nan,
                                 repairing_target_leads=int(rt_.sum()), pct_agree_repairing_target=100 * (d.score_rv > d.score_fw)[rt_ & lk].mean() if (rt_ & lk).any() else np.nan))
A = pd.concat(pairs, ignore_index=True); A.to_csv(f"{OUT}/direction_pairs.csv.gz", index=False, compression="gzip")
S = pd.DataFrame(summ); S.to_csv(f"{OUT}/direction_summary.csv", index=False); S.to_csv(f"{OUT}/direction_vs_twinfer_plot_data.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(S[S.level == "Stage I"].pivot_table(index="method", columns=["list", "set"], values="pct_first_larger", sort=False).round(1).to_string())

for f_ in ("Arial.ttf", "Arial Bold.ttf"): fm.fontManager.addfont(f"{R}/code/TwINFER/package/twinfer/plotting/assets/fonts/{f_}")
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": ["Arial"], "font.family": "sans-serif", "mathtext.fontset": "cm", "axes.labelsize": 9, "axes.titlesize": 9.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 8, "axes.linewidth": .5})
# COL = {"TF with its target": "#2F6DB5", "Stand-in (yscher 5-feature)": "#9A9A9A", "Stand-in (time-matched)": "#E0662C"}; MK = {"TF with its target": "o", "Stand-in (yscher 5-feature)": "s", "Stand-in (time-matched)": "^"}   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
COL = {"TF with its target": "#2F6DB5", "Stand-in (yscher 5-feature)": "#9A9A9A", "Stand-in (time-matched)": "#E0662C", "Stand-in (h-matched)": "#3A9A5B"}
MK = {"TF with its target": "o", "Stand-in (yscher 5-feature)": "s", "Stand-in (time-matched)": "^", "Stand-in (h-matched)": "D"}
# labs = [r[2] for r in RUNS]; xx = np.arange(len(labs)); off = dict(zip(SETS, (-.22, 0, .22)))   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
labs = [r[2] for r in RUNS]; xx = np.arange(len(labs)); off = dict(zip(SETS, (-.27, -.09, .09, .27)))
COLS = [("Stage I", "pct_first_larger", "% of pairs: first gene $\\rightarrow$ target larger"), ("Stage I + II", "pct_first_larger", "% of pairs: first gene $\\rightarrow$ target larger"),
        # ("Stage I", "pct_agree_first_leads", "% of TwINFER 'first leads' calls\nwith first gene $\\rightarrow$ target larger")]   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
        ("Stage I", "pct_agree_first_leads", "% of TwINFER 'first leads' calls\nwith first gene $\\rightarrow$ target larger"),
        ("Stage I", "pct_agree_repairing_first", "% of re-pairing test 'first leads' calls\nwith first gene $\\rightarrow$ target larger")]
# fig, ax = plt.subplots(3, 3, figsize=(17, 14), gridspec_kw=dict(hspace=.75, wspace=.22, top=.85, bottom=.12))   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
fig, ax = plt.subplots(3, 4, figsize=(22, 14), gridspec_kw=dict(hspace=.75, wspace=.22, top=.85, bottom=.12))
for i, li in enumerate(LISTS):
    for j, (lv, col, yl) in enumerate(COLS):
        a = ax[i, j]; a.axhline(50, c="#555555", lw=.8, ls="--")
        for s in SETS:
            d = S[(S.list == li) & (S.level == lv) & (S.set == s)].set_index("method").reindex(labs)
            a.scatter(xx + off[s], d[col], s=22, c=COL[s], marker=MK[s], lw=.4, edgecolor="white", zorder=3, label=SETS[s])
        d0 = S[(S.list == li) & (S.level == lv)].groupby("set").agg(n=("pairs", "first"), c=("twinfer_first_leads", "first")).reindex(list(SETS))
        # info = ", ".join(f"{SETS[s]} {int(d0.loc[s, 'c' if j == 2 else 'n']):,}" for s in SETS)   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
        # a.set_title(f"{LISTS[li]}, {lv}\n{'calls' if j == 2 else 'pairs'}: {info}", loc="left", fontsize=8.5)
        d0 = d0.join(S[(S.list == li) & (S.level == lv)].groupby("set").agg(r=("repairing_first_leads", "first")))
        info = ", ".join(f"{SETS[s]} {int(d0.loc[s, {2: 'c', 3: 'r'}.get(j, 'n')]):,}" for s in SETS)
        a.set_title(f"{LISTS[li]}, {lv}\n{'calls' if j >= 2 else 'pairs'}: {info}", loc="left", fontsize=8.5)
        a.set_xticks(xx); a.set_xticklabels(labs, rotation=60, ha="right", rotation_mode="anchor"); a.set_ylim(0, 100); a.set_ylabel(yl); a.set_facecolor("none")
        for v in (2.5, 5.5): a.axvline(v, c="#DDDDDD", lw=.6)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
# ax[0, 0].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.22), ncol=3)   # [2026-11-19] overlapped the rules
h_, l_ = ax[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(.065, .9), ncol=3)
# M_ = int(pd.read_csv(f"{P}/anycell_allstandins/funnel.csv").set_index("step").loc["clones at both times (m)", "n"])   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
M_ = int(pd.read_csv(f"{P}/anycell_allstandins_repairing/funnel.csv").set_index("step").loc["clones at both times (m)", "n"])
fig.suptitle(f"GRNBoost2, GENIE3 and SCODE direction on the pairs TwINFER tested (endo2; {M_} cross clones)", x=.07, ha="left", fontsize=12, fontweight="bold", y=.995)
RL = [("Pairs", r"TwINFER's tested pairs (first gene = TF or its stand-in, $y$ = target); Stage I at 15 h, both heritable at 0 h; Stage II: $|z_{\rho\Delta}| > 1.96$."),
      ("Input", r"$\log(1+\mathrm{CP10k})$ of the clone-labelled cells on the tested genes; one run per time point and one on both pooled."),
      ("Scores", r"GRNBoost2 / GENIE3: share $s(x\rightarrow y) = I(x\rightarrow y)/\sum_{x'} I(x'\rightarrow y)$, no link $= 0$;  SCODE: $|A_{yx}|$ of $dx/dt = Ax$ (mean of 6 runs)."),
      ("Direction", r"first gene larger $\Leftrightarrow$ score$(x\rightarrow y) >$ score$(y\rightarrow x)$, over pairs with a score in at least one direction; no significance test."),
      # ("TwINFER", r"right column: of TwINFER's L-rule 'first leads' calls (Stage I), % where the method agrees.")]   # [2026-11-19 replaced: user: new stand-ins, results in analysis_data/hpsc_cross_correlation]
      ("TwINFER", r"column 3: of TwINFER's L-rule 'first leads' calls (Stage I), % where the method agrees; column 4: same for yscher's re-pairing test."),
      ("Stand-ins", r"5-feature: $h$ (0 h, 15 h), detection, own $\rho^\dagger$;  time-matched: expression change only;  h-matched: $h$ (0 h) only, TFs with $h > 0.2$.")]
yv = .975
for n_, (h_, r_) in enumerate(RL):
    fig.text(.07, yv, f"{n_ + 1}. {h_}", fontsize=8, fontweight="bold", va="center"); fig.text(.14, yv, r_, fontsize=8, va="center", color="#333"); yv -= .014
for art in fig.findobj():
    if hasattr(art, "set_clip_on"): art.set_clip_on(False)
fig.savefig(f"{OUT}/direction_vs_twinfer.pdf", transparent=True, dpi=300, bbox_inches="tight"); fig.savefig(f"{OUT}/direction_vs_twinfer_preview.png", dpi=70, facecolor="white", bbox_inches="tight")
