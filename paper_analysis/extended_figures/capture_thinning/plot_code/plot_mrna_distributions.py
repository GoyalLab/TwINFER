"""Per-cell mRNA count distributions of the Figure 2, 3 and 4 simulations under the capture conditions of score_capture_thinning.py.

The observed counts are made with score_capture_thinning.measure and the same seeds as the scoring ([figure, condition index, configuration
index, system]), so these are the counts that were scored. Only count conditions are shown (no normalised ones):
  uniform series : none, uniform p 0.9 / 0.8 / 0.5
  cell series    : none, cell factor CV 0.3, cell factor + p 0.9 / 0.8 / 0.5
Cells    : every measured cell of systems 0 .. n_systems-1 (default 1: system 0 only). Figure 2: both sisters of every clone at 20 h, per stored
           configuration (the two-state scenarios combine a low and a high k_on configuration; both shown). Figures 3, 4: all cells at the
           two scored time points (1 h and 20 h) pooled.
Plot     : one PDF (+ PNG preview) per figure; rows = configuration, columns = gene x series; probability distribution (PDF, one
           line per condition): fraction of cells with each count (linear y), the last
           point = the pooled tail (>= x max, x max = 99.9th percentile of condition none, at least 5).
Tables   : <out-dir>/plot_data/mrna_distribution_fig<F>_plot_data.csv (configuration, gene, condition, count, n_cells, fraction, cumulative_fraction, mean).
Usage    : python plot_mrna_distributions.py [--n-systems 1] [--out-dir DIR]   (single process, login node is fine)
Requires : numpy, pandas, matplotlib, the twinfer-code environment (imports the final analysis code via score_capture_thinning).
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402
from matplotlib import font_manager                                     # noqa: E402

import sys                                                             # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis_code"))   # [2026-12-06] score_capture_thinning lives in ../analysis_code
import score_capture_thinning as sct                                    # noqa: E402

FONTS = os.path.join(sct.PROJECT, "code/TwINFER/package/twinfer/plotting/assets/fonts")
for f in glob.glob(os.path.join(FONTS, "*.ttf")):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "mathtext.fontset": "cm"})

CONDS = sct.conditions(0.3)
INDEX = {c[0]: i for i, c in enumerate(CONDS)}                          # seed index = position in the scoring condition list
SERIES = {"uniform": ["none", "uniform_p0.9", "uniform_p0.8", "uniform_p0.5"],
          "cell": ["none", "cell_cv0.3", "both_p0.9_cv0.3", "both_p0.8_cv0.3", "both_p0.5_cv0.3"]}
LABEL = {"none": "no thinning", "uniform_p0.9": "p 0.9", "uniform_p0.8": "p 0.8", "uniform_p0.5": "p 0.5", "cell_cv0.3": "cell CV 0.3",
         "both_p0.9_cv0.3": "cell + p 0.9", "both_p0.8_cv0.3": "cell + p 0.8", "both_p0.5_cv0.3": "cell + p 0.5"}
COUNT_CONDS = SERIES["uniform"] + SERIES["cell"][1:]


def observed(counts, cname, seed):
    _, p, cv, norm = CONDS[INDEX[cname]]
    return sct.measure(counts, p, cv, norm, np.random.default_rng(seed))


def load(figure, n):
    """{configuration: (genes, [(configuration index, system, counts (cells, genes))])} with the scoring's configuration index."""
    systems = set(range(n))
    if figure == 2:
        f2 = sct.fig2
        archives = sorted({f2.archive_name(kind, c) for _, kind, source in f2.SCENARIOS for c in source})
        sim = os.path.join(sct.FFD, "heterogeneity_vs_regulation", "simulation_data", f2.MERGED_FOLDER)
        out = {}
        for ai, a in enumerate(archives):
            _, raw = f2.load_merged_archive((os.path.join(sim, f"{a}.tar.gz"), systems))
            out[a] = (f2.GENES, [(ai, k, np.stack([raw[k][g].reshape(-1) for g in f2.GENES], axis=1)) for k in sorted(raw)])
        return out
    if figure == 3:
        f3 = sct.fig3
        sim = os.path.join(sct.FFD, "causal_direction_inference", "simulation_data")
        out = {}
        for si, s in enumerate(f3.SCENARIOS):
            _, raw = f3.load_merged_systems((sim, s, systems, [1, 20]))
            out[s] = (f3.GENES, [(si, k, raw[k][f3.GENES].to_numpy()) for k in sorted(raw)])
        return out
    f4 = sct.fig4
    out = {}
    for mi, m in enumerate(f4.MOTIFS):
        jobs = [j for j in f4.system_jobs(sct.PROJECT, m, 100, [1, 20], [1, 1, 2]) if j[3] in systems]
        merged = {j[3] for j in jobs if j[0] == "merged_6k"}
        raw = dict(f4.load_merged_systems((sct.PROJECT, m, merged, (1, 20), merged))[1]) if merged else {}
        for j in jobs:
            if j[0] == "simulated_12k":
                t = pd.read_csv(f4.find_file_12k(sct.PROJECT, m, j[4]), usecols=f4.COLUMNS)
                raw[j[3]] = t[t["time_step"].isin([1, 20])]
        out[m] = (f4.GENES, [(mi, k, raw[k][f4.GENES].to_numpy()) for k in sorted(raw)])
    return out


def distributions(figure, data):
    rows = []
    for conf, (genes, systems) in data.items():
        obs = {c: np.concatenate([observed(x, c, [figure, INDEX[c], ci, k]) for ci, k, x in systems]) for c in COUNT_CONDS}
        for gi, g in enumerate(genes):
            xmax = max(5, int(np.ceil(np.percentile(obs["none"][:, gi], 99.9))))
            for c in COUNT_CONDS:
                v = obs[c][:, gi].astype(np.int64)
                n = len(v)
                for k in range(xmax + 1):
                    m = (v >= k) if k == xmax else (v == k)
                    rows.append(dict(configuration=conf, gene=g.replace("_mRNA", ""), condition=c, count=k, tail=k == xmax,
                                     n_cells=n, fraction=m.sum() / n, mean=v.mean()))
    d = pd.DataFrame(rows)
    # CDF: fraction of cells with at most `count` molecules (the last, pooled tail point reaches 1)
    d["cumulative_fraction"] = d.groupby(["configuration", "gene", "condition"]).fraction.cumsum()
    return d


def plot(figure, d, out_dir):
    confs, genes = list(dict.fromkeys(d.configuration)), list(dict.fromkeys(d.gene))
    cols = [(g, s) for g in genes for s in SERIES]
    H = 1.15 * len(confs)                                               # figure height (inches): legend rows are 0.16 in apart
    fig, axes = plt.subplots(len(confs), len(cols), figsize=(1.55 * len(cols), H), squeeze=False)
    for r, conf in enumerate(confs):
        for c, (g, s) in enumerate(cols):
            ax = axes[r, c]
            conds = SERIES[s]
            shades = plt.cm.Greys(np.linspace(0.3, 0.95, len(conds)))
            width = 0.84 / len(conds)                                   # grouped histogram: one bar per condition at each count
            for ci, cond in enumerate(conds):
                q = d[(d.configuration == conf) & (d.gene == g) & (d.condition == cond)]
                # ax.plot(q["count"], q.fraction.clip(lower=1e-5), marker="o", markersize=1.6, linewidth=0.6, color=shades[ci],
                #         label=LABEL[cond])                             # first version: lines on log y (user asked for a histogram)
                # ax.bar(q["count"] - 0.42 + width * (ci + 0.5), q.fraction, width=width, color=shades[ci], edgecolor="black",
                #        linewidth=0.2, label=LABEL[cond])              # second version: grouped histogram (user asked for a CDF)
                # ax.step(q["count"], q.cumulative_fraction, where="post", linewidth=0.7, color=shades[ci], label=LABEL[cond])
                #                                                      # third version: CDF (user asked for the PDF instead)
                ax.plot(q["count"], q.fraction, marker="o", markersize=1.8, linewidth=0.7, color=shades[ci], label=LABEL[cond])
            xmax = int(q["count"].max())
            # ax.set_yscale("log")
            # ax.set_ylim(1e-5, 1.2)
            # ax.set_ylim(0, None)
            # ax.set_xlim(-0.6, xmax + 0.6)
            # ax.set_ylim(0, 1.02)
            ax.set_ylim(0, None)
            ax.set_xlim(-0.3, xmax + 0.3)
            ax.set_xticks(range(0, xmax + 1, max(1, (xmax + 1) // 5)))
            ax.tick_params(labelsize=5.5, length=2, width=0.5)
            # ax.legend(fontsize=4, frameon=False, loc="upper right", handlelength=1.2)   # per-panel legends covered the curves
            if r == 0 and c < len(SERIES):                              # one legend per series, above the figure (means: plot_data csv)
                h, lab = ax.get_legend_handles_labels()
                fig.legend(h, [f"{s}: {x}" for x in lab], ncol=len(lab), fontsize=5.5, frameon=False, loc="lower left",
                           bbox_to_anchor=(0.01, 1.0 + 0.16 / H * c), handlelength=1.0, columnspacing=0.8)
            if r == 0:
                ax.set_title(f"{g}: {s}", fontsize=6.5)
            if c == 0:
                ax.set_ylabel(f"{conf}\nfraction of cells", fontsize=6)
            if r == len(confs) - 1:
                ax.set_xlabel(f"mRNA per cell (last = {xmax}+)", fontsize=6)
    name = {2: "fig2_heterogeneity_vs_regulation", 3: "fig3_causal_direction", 4: "fig4_motifs"}[figure]
    fig.suptitle(f"{name}: observed mRNA per cell", fontsize=8, y=1.0 + 0.55 / H)
    fig.tight_layout(rect=(0, 0, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"mrna_distribution_{name}.{ext}"), dpi=130 if ext == "png" else None,
                    transparent=(ext == "pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-systems", type=int, default=1)
    ap.add_argument("--out-dir", default=os.path.join(sct.PROJECT, "analysis_data", "capture_thinning_20261129", "plots"))
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out_dir, "plot_data"), exist_ok=True)
    for figure in (2, 3, 4):
        d = distributions(figure, load(figure, a.n_systems))
        d.to_csv(os.path.join(a.out_dir, "plot_data", f"mrna_distribution_fig{figure}_plot_data.csv"), index=False)
        plot(figure, d, a.out_dir)
        print(f"figure {figure}: {d.configuration.nunique()} configurations, {int(d.n_cells.iloc[0])} cells per configuration", flush=True)
