"""Distribution plots: how the z-scores of Figure 2 shift under capture thinning and a cell-level capture factor.

Input    : the tables of score_capture_thinning.py in --data-dir (fig<F>_<condition>.csv).
Plots    : one PDF (+ PNG preview) per figure and series, rows = statistics, x = scenario (heterogeneity_vs_regulation, causal_direction_inference) or motif : gene pair (identifying_motifs),
           one box per condition inside each group (100 systems per box; whiskers 1.5 IQR, no outliers drawn), dashed lines at +-1.96.
           Series  uniform   : none, uniform p 0.9 / 0.8 / 0.5
                   cell_raw  : none, cell factor (CV 0.3), cell factor + p 0.9 / 0.8 / 0.5 (raw counts)
                   cell_norm : the same, counts divided by the cell factor (the best library-size normalisation)
           heterogeneity_vs_regulation: N = 3,000 twin pairs (the final setting), statistics z_rho, z_rho_s, z_rho_Delta.
           causal_direction_inference, identifying_motifs: z_rho_tb, z_rho_s_tb, z_rho_Delta_tb (twin pairs at 20 h), z_dag_xy, z_dag_yx (cross pairs);
           identifying_motifs also z_rho_dag_minus_rho_s_xy, z_rho_dag_minus_rho_s_yx (direction score).
Tables   : <out-dir>/plot_data/<figure>_<series>_plot_data.csv (the plotted values: group, condition, statistic, value) and
           <out-dir>/summary_<figure>.csv: per group, condition and statistic the median z and the fraction with |z| > 1.96, plus the
           change of both against condition none.
Usage    : python plot_capture_thinning.py [--data-dir DIR] [--out-dir DIR]
Requires : numpy, pandas, matplotlib.
"""
import sys
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402
from matplotlib import font_manager                                     # noqa: E402

FONTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "package", "twinfer", "plotting", "assets", "fonts")
for f in glob.glob(os.path.join(FONTS, "*.ttf")):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "mathtext.fontset": "cm"})

SERIES = {
    "uniform": ["none", "uniform_p0.9", "uniform_p0.8", "uniform_p0.5"],
    "cell_raw": ["none", "cell_cv0.3", "both_p0.9_cv0.3", "both_p0.8_cv0.3", "both_p0.5_cv0.3"],
    "cell_norm": ["none", "cell_cv0.3_norm", "both_p0.9_cv0.3_norm", "both_p0.8_cv0.3_norm", "both_p0.5_cv0.3_norm"],
}
LABEL = {"none": "no thinning", "uniform_p0.9": "p 0.9", "uniform_p0.8": "p 0.8", "uniform_p0.5": "p 0.5",
         "cell_cv0.3": "cell CV 0.3", "both_p0.9_cv0.3": "cell + p 0.9", "both_p0.8_cv0.3": "cell + p 0.8", "both_p0.5_cv0.3": "cell + p 0.5"}
LABEL.update({f"{k}_norm": f"{v}, normalised" for k, v in LABEL.items() if k != "none" and not k.startswith("uniform")})
# library-size normalisation (score_capture_libsize.py): log1p CP10k with M background UMIs per cell, next to raw and ideal (/s)
for _pre, _lab in (("cell_cv0.3", "cell"), ("both_p0.5_cv0.3", "cell + p 0.5")):
    SERIES[f"{_lab.replace(' + p 0.5', '_p0.5')}_lib".replace("cell", "cell", 1)] = (
        # ["none", _pre, f"{_pre}_norm", f"{_pre}_libnet"] + [f"{_pre}_lib{m}" for m in (200, 1000, 5000)])
        # ["none", _pre, f"{_pre}_norm"] + [f"{_pre}_lib{m}" for m in (200, 1000, 5000)])   # network-only (libnet, z -20 to -70) dropped
        ["none", _pre] + [f"{_pre}_lib{m}" for m in (200, 1000, 5000)])   # /s (ideal) also dropped here (user); it is in the cell_norm plots
                                                                        # from the plots: it squeezed the axes; still in summary_fig<F>.csv
    LABEL[f"{_pre}_norm"] = f"{_lab}, /s (ideal)"
    LABEL[f"{_pre}_libnet"] = f"{_lab}, CP10k network genes only"
    # M = background UMIs per cell (all other genes; expected count at s = 1, p = 1) used in the library size
    LABEL.update({f"{_pre}_lib{m}": f"{_lab}, CP10k, library {m} UMIs" for m in (200, 1000, 5000)})
LABEL["cell_cv0.3"] = "cell CV 0.3 (raw)"
LABEL.update({f"both_p{p}_cv0.3_norm": f"cell + p {p}, /s (ideal)" for p in ("0.9", "0.8")})
STATS = {2: ["z_rho", "z_rho_s", "z_rho_Delta"],
         3: ["z_rho_tb", "z_rho_s_tb", "z_rho_Delta_tb", "z_dag_xy", "z_dag_yx"]}
STATS[4] = STATS[3] + ["z_rho_dag_minus_rho_s_xy", "z_rho_dag_minus_rho_s_yx"]
GROUP_ORDER = {2: ["A_B (single state)", "A_to_B (single state)", "A_to_B (two states)", "A_B (two states)"],
               3: ["A_B", "A_to_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A", "A_and_B"]}


def load(data_dir, figure):
    """Read the z-score tables of one figure (fig<N>_*.csv, not the directed ones) and add the ``group`` column (scenario, or motif : gene pair); heterogeneity_vs_regulation keeps N = 3000."""
    frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(data_dir, f"fig{figure}_*.csv"))) if "_directed_" not in f]
    t = pd.concat(frames, ignore_index=True)
    if figure == 2:
        t = t[t.N == 3000].copy()
        t["group"] = t.scenario
    elif figure == 3:
        t["group"] = t.scenario
    else:
        t["group"] = t.motif + " : " + t.gene_x.str.replace("_mRNA", "") + " - " + t.gene_y.str.replace("_mRNA", "")
    return t


def group_order(figure, t):
    """Order of the groups on the x axis: the fixed order of the figure, else motif by motif (fan out, feed forward, mutual regulation)."""
    if figure in GROUP_ORDER:
        return [g for g in GROUP_ORDER[figure] if g in set(t.group)]
    order = []
    for motif in ["fan_out", "feed_forward", "mutual_regulation"]:
        order += sorted(g for g in t.group.unique() if g.startswith(motif + " "))
    return order


def plot_series(t, figure, series, conds, out_dir):
    """Box plots of the z-scores of one figure, one row per statistic, one box per capture condition within each group; saves the plot and returns the plotted values."""
    groups, stats = group_order(figure, t), STATS[figure]
    colours = plt.cm.Greys(np.linspace(0.15, 0.85, len(conds)))
    width = 0.8 / len(conds)
    fig, axes = plt.subplots(len(stats), 1, figsize=(max(3.5, 0.55 * len(groups) * len(conds) / 2.2), 1.25 * len(stats)), squeeze=False)
    rows = []
    for ax, stat in zip(axes[:, 0], stats):
        for ci, cond in enumerate(conds):
            data = [t[(t.group == g) & (t.condition == cond)][stat].dropna().to_numpy() for g in groups]
            pos = np.arange(len(groups)) - 0.4 + width * (ci + 0.5)
            bp = ax.boxplot(data, positions=pos, widths=width * 0.85, showfliers=False, patch_artist=True,
                            medianprops=dict(color="black", linewidth=0.6), whiskerprops=dict(linewidth=0.5),
                            capprops=dict(linewidth=0.5), boxprops=dict(linewidth=0.5))
            for patch in bp["boxes"]:
                patch.set_facecolor(colours[ci])
            for g, d in zip(groups, data):
                rows += [dict(group=g, condition=cond, statistic=stat, value=v) for v in d]
        for y in (-1.96, 1.96):
            ax.axhline(y, linestyle="--", linewidth=0.5, color="black")
        ax.axhline(0, linewidth=0.3, color="grey")
        ax.set_ylabel(stat.replace("_minus_", "\n_minus_"), fontsize=7)   # the long name z_rho_dag_minus_rho_s_xy on two lines so that it fits the panel height
        ax.set_xticks(np.arange(len(groups)))
        ax.set_xticklabels(groups if ax is axes[-1, 0] else [], rotation=30, ha="right", fontsize=6)
        ax.set_xlim(-0.6, len(groups) - 0.4)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colours[i], edgecolor="black", linewidth=0.5) for i in range(len(conds))]
    axes[0, 0].legend(handles, [LABEL[c] for c in conds], ncol=len(conds), fontsize=6, frameon=False, loc="lower left",
                      bbox_to_anchor=(0, 1.02))
    name = {2: "fig2_heterogeneity_vs_regulation", 3: "fig3_causal_direction", 4: "fig4_motifs"}[figure]
    fig.suptitle(f"{name}: {series}", fontsize=8, y=1.0)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}_{series}.{ext}"), dpi=min(150, 1900 / fig.get_size_inches()[0]) if ext == "png" else None, transparent=(ext == "pdf"),
                    bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "plot_data", f"{name}_{series}_plot_data.csv"), index=False)


def summary(t, figure, out_dir):
    """Median z and fraction with |z| > 1.96 per group, condition and statistic, with the change against the condition ``none``; written to ``summary_fig<N>.csv``."""
    rows = []
    for (g, cond), d in t.groupby(["group", "condition"]):
        for stat in STATS[figure]:
            v = d[stat].dropna()
            rows.append(dict(group=g, condition=cond, statistic=stat, n=len(v), median_z=v.median(), frac_abs_z_gt_1p96=(v.abs() > 1.96).mean()))
    s = pd.DataFrame(rows)
    base = s[s.condition == "none"].set_index(["group", "statistic"])
    s["median_change_vs_none"] = s.apply(lambda r: r.median_z - base.loc[(r.group, r.statistic), "median_z"], axis=1)
    s["frac_change_vs_none"] = s.apply(lambda r: r.frac_abs_z_gt_1p96 - base.loc[(r.group, r.statistic), "frac_abs_z_gt_1p96"], axis=1)
    s.to_csv(os.path.join(out_dir, f"summary_fig{figure}.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join((os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first")), "analysis_data", "capture_thinning_20261129"))
    ap.add_argument("--out-dir", default=None, help="default <data-dir>/plots")
    a = ap.parse_args()
    out = a.out_dir or os.path.join(a.data_dir, "plots")
    os.makedirs(os.path.join(out, "plot_data"), exist_ok=True)
    for figure in (2, 3, 4):
        if not glob.glob(os.path.join(a.data_dir, f"fig{figure}_none.csv")):
            print(f"figure {figure}: no tables yet, skipped")
            continue
        t = load(a.data_dir, figure)
        for series, conds in SERIES.items():
            plot_series(t, figure, series, [c for c in conds if c in set(t.condition)], out)
        summary(t, figure, out)
        print(f"figure {figure}: plots and summary written to {out}")
