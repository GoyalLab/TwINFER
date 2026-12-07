"""AUPRC x base rate of TwINFER and the seven BEELINE methods across one property of the six-gene random networks (network_sweep), one time point (20 h), 6000 clones, undirected pairs.

SIGNED version (--signed): the project's signed AUPRC x base rate (paper_analysis/benchmarks/analysis_code/signed_scoring.py), only the methods whose output has a sign (TwINFER, SPEARMAN, PPCOR, SCSGL); TwINFER's sign is the sign of
z_rho_Delta (t20_all) or of rho_cross (directed); files <figure>_signed_auprc_x and <figure>_signed_directed_auprc_x.
Two figures per scheme (--factors), three schemes (--schemes; |rho_cross| and the new metric are separate plots):
  cross_time  the directed scoring with plain |rho_cross| as TwINFER (X at 1 h with Y at 20 h)  -> <figure>_cross_time_auprc_x.pdf
  t20_all   one time point, TwINFER |z_rho_Delta|, undirected pairs  -> <figure>_auprc_x.pdf
  directed  the new directed metric, every ordered pair (X -> Y) scored against the directed matrix: TwINFER = |rho_cross| - |rho_s| (absolute values subtracted, rho_s = C of the twin pairs at 20 h),
            the thin light-blue line = |rho_cross| alone; BEELINE on the same clone split (see analysis_code/compute_metrics.py --directed_only)  -> <figure>_directed_auprc_x.pdf
Figures (230 pt wide, 6 pt text; the legend is its own PDF, synthetic_sweep_<scheme>_legend.pdf):
  edge_count    5, 9 and 13 edges, all edges positive (density)
  sign          9 edges: all negative, balanced (50% positive), all positive
  cycle_length  the pure cycles of 3, 4, 5 and 6 genes (one network each; the error bar is the standard deviation over its 10 simulation replicates)
Every group has 3 random networks (the independent units), each simulated 10 times. One line per method through the average of the three network means; the solid error bars are the standard
deviation ACROSS the three networks (n = 3). The methods are drawn with a small horizontal offset (+-0.18) so that they do not sit exactly on each other. Every method on the same 12,000 cells at 20 h: TwINFER |z_rho_Delta| of the twin
pairs (scheme t20_all) and the BEELINE methods. AUPRC x base rate: 1.0 (black dashed line) = a random ranking. No title.

PDFs: <output>/sweeps/<scoring>/ with scoring = unsigned_undirected, cross_time, directed or signed (inferred_networks: directed or cross_time). Default output: <project>/final_plots/benchmarks/<synthetic_network|real_network>.
Inputs  : <plot_data>/replicates.csv (t20_all), replicates_directed.csv (directed)   (analysis_code/compute_metrics.py)
Outputs : <plot_data>/synthetic_<figure>[_directed]_auprc_x.csv (the plotted values: average of the network means, sd across the 3 networks, and per network the mean and the sd over its 10 replicates),
          <output>/<figure>[_directed]_auprc_x.pdf (default <project>/final_plots/benchmarks/synthetic_network), figure = edge_count or sign
Usage   : source env.sh; python plot_sweep_by_factor.py [--factors edge_count sign] [--schemes t20_all directed] [--plot_data DIR] [--output DIR]
Requires: numpy, pandas, matplotlib
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

import twinfer
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"],
                     "mathtext.fontset": "cm", "axes.labelsize": 6, "axes.titlesize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2})

FACTORS = {"edge_count": dict(types=["grn_n6_e5_pos100_density", "grn_n6_e9_pos100_center", "grn_n6_e13_pos100_density"], labels=["5 edges", "9 edges", "13 edges"],
                              xlabel="six-gene random networks, all positive"),
           "sign": dict(types=["grn_n6_e9_pos0_sign_ratio", "grn_n6_e9_pos50_sign_ratio", "grn_n6_e9_pos100_center"], labels=["All negative", "Balanced", "All positive"],
                        xlabel="six-gene random networks, 9 edges"),
           # [2026-11-10 added] cycle length: the four pure cycles of 3, 4, 5 and 6 genes (one network each, 10 simulation replicates: the error bar is the standard deviation over the replicates)
           "cycle_length": dict(types=["cycle_g3", "cycle_g4", "cycle_g5", "cycle_g6"], labels=["3", "4", "5", "6"], xlabel="number of genes in cycle", set="cycle_networks")}
# BEELINE = ["GENIE3", "GRNBOOST2", "PEARSON", "PIDC", "PPCOR", "SCODE", "SCSGL"]      [2026-11-12: SPEARMAN replaces PEARSON]
BEELINE = ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
# METHODS = {"t20_all": ["TwINFER"] + BEELINE, "directed": ["TwINFER", "TwINFER |rho_cross|"] + BEELINE}      [2026-11-09 replaced: |rho_cross| has its own plots (scheme cross_time)]
METHODS = {"t20_all": ["TwINFER"] + BEELINE, "directed": ["TwINFER"] + BEELINE, "cross_time": ["TwINFER"] + BEELINE}
# [2026-11-12: PEARSON -> SPEARMAN in the colour table below (same colour)]
COLOR = {"TwINFER": "#2a78d6", "TwINFER |rho_cross|": "#8fbbec", "GENIE3": "#eb6834", "GRNBOOST2": "#1baf7a", "SPEARMAN": "#eda100", "PIDC": "#e87ba4", "PPCOR": "#008300", "SCODE": "#4a3aa7", "SCSGL": "#e34948"}
TWINFER_LABEL = {"t20_all": r"TwINFER $|z_{\rho_{\Delta}}|$", "cross_time": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$", "directed": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}| - |\rho_{s}|$"}
# LABEL = {"TwINFER |rho_cross|": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$", "GRNBOOST2": "GRNBoost2"}      [2026-11-25 replaced]
LABEL = {"SPEARMAN": "co-expression", "TwINFER |rho_cross|": r"TwINFER $|\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}|$", "GRNBOOST2": "GRNBoost2"}      # [2026-11-25] 'SPEARMAN' shown as 'co-expression' in every benchmark plot


# SIGNED_METHODS = ["TwINFER", "PEARSON", "PPCOR", "SCSGL"]                      # the methods whose output has a sign      [2026-11-12: every method has a sign now]
SIGNED_METHODS = ["TwINFER", "GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
SIGNED_LABEL = {"t20_all": r"TwINFER $z_{\rho_{\Delta}}$ (signed)", "cross_time": r"TwINFER $\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}$ (signed)", "directed": r"TwINFER $\hat{\rho}^{\dagger}_{x(t_{1}) \to y(t_{2})}$ - $|\rho_{s}|$ (signed)"}


def network_table(plot_data, types, scheme, signed=False, set_name="six_gene_random_networks"):
    """One row per method, network type (group) and network: mean and standard deviation over its 10 simulation replicates."""
    if signed:
        table = pd.read_csv(Path(plot_data) / "replicates_signed.csv")
        table = table[table.design == scheme]
    elif scheme == "t20_all":
        table = pd.read_csv(Path(plot_data) / "replicates.csv")
        table = table[table.scheme == "t20_all"]
    else:
        table = pd.read_csv(Path(plot_data) / "replicates_directed.csv")
        if scheme == "cross_time":                                                       # plain |rho_cross| as TwINFER: drop the new metric, rename |rho_cross|
            table = table[table.method != "TwINFER"].assign(method=lambda x: x.method.replace({"TwINFER |rho_cross|": "TwINFER"}))
        else:                                                                           # the new metric only
            table = table[table.method != "TwINFER |rho_cross|"]
    table = table[(table.set == set_name) & table.network_type.isin(types)].copy()
    table["group"] = table.network_type.map({t: i for i, t in enumerate(types)})
    if set_name == "cycle_networks":                                              # one network per group: its 10 simulation replicates are the units
        out = table.groupby(["method", "group"]).auprc_x.agg(mean="mean", sd="std", n_replicates="count").reset_index().assign(network_replicate=1)
        assert (out.n_replicates == 10).all(), "expected 10 simulation replicates per pure cycle"
        return out
    table["network_replicate"] = table.network.str.extract(r"_rep(\d+)$")[0].astype(int) + 1
    out = table.groupby(["method", "group", "network_replicate"]).auprc_x.agg(mean="mean", sd="std", n_replicates="count").reset_index()
    assert (out.n_replicates == 10).all() and out.groupby(["method", "group"]).size().eq(3).all(), "expected 3 networks x 10 simulation replicates"
    return out


PAGE_W, PAGE_H = 230.0 / 72.0, 150.0 / 72.0                                    # 230 pt wide; text in real points (6 pt)


def folder_of(output, scheme, signed):
    folder = Path(output) / "sweeps" / ("signed" if signed else {"t20_all": "unsigned_undirected", "cross_time": "cross_time", "directed": "directed"}[scheme])
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def legend_figure(scheme, output, signed=False):
    """The legend of the sweep plots of one scheme as its own small PDF (the plots themselves are 230 pt wide and have no legend)."""
    from matplotlib.lines import Line2D
    methods = SIGNED_METHODS if signed else METHODS[scheme]
    handles = [Line2D([], [], color=COLOR[m], lw=1.6 if m == "TwINFER" else 0.8, marker="o", ms=3 if m == "TwINFER" else 2, label=((SIGNED_LABEL if signed else TWINFER_LABEL)[scheme]) if m == "TwINFER" else LABEL.get(m, m)) for m in methods]
    fig = plt.figure(figsize=(2.4, 0.18 * len(methods) + 0.2))
    fig.legend(handles=handles, loc="center", frameon=False, fontsize=6, handlelength=2.0)
    fig.savefig(folder_of(output, scheme, signed) / f"synthetic_sweep_{'signed_' if signed else ''}{scheme}_legend.pdf", format="pdf", bbox_inches="tight", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)


def figure(name, scheme, plot_data, output, signed=False):
    spec, methods = FACTORS[name], (SIGNED_METHODS if signed else METHODS[scheme])
    stem = {"t20_all": f"{name}_auprc_x", "directed": f"{name}_directed_auprc_x", "cross_time": f"{name}_cross_time_auprc_x"}[scheme]
    if signed:
        stem = stem.replace(f"{name}_", f"{name}_signed_", 1)
    set_name = spec.get("set", "six_gene_random_networks")
    networks = network_table(plot_data, spec["types"], scheme, signed, set_name)
    if set_name == "cycle_networks" and not set(methods) <= set(networks.method):
        print(f"skipped {name} {scheme}: BEELINE results of the pure cycles are missing in this scheme")
        return False
    networks = networks[networks.method.isin(methods)]
    if set_name == "cycle_networks":                                              # error bar = sd over the 10 simulation replicates of the cycle
        stats = networks.rename(columns={"mean": "average", "sd": "sd_over_replicates"})[["method", "group", "average", "sd_over_replicates"]]
        err = "sd_over_replicates"
        out = stats.copy()
    else:                                                                          # error bar = sd across the three random networks (n = 3)
        stats = networks.groupby(["method", "group"]).agg(average=("mean", "mean"), sd_between_networks=("mean", "std")).reset_index()
        err = "sd_between_networks"
        wide = networks.pivot(index=["method", "group"], columns="network_replicate", values=["mean", "sd"])
        wide.columns = [f"network_{r}_{what}" for what, r in wide.columns]
        out = stats.merge(wide.reset_index(), on=["method", "group"])
    out["group"] = out.group.map(dict(enumerate(spec["labels"])))
    out.to_csv(Path(plot_data) / f"synthetic_{stem}.csv", index=False)
    fig, ax = plt.subplots(figsize=(PAGE_W, PAGE_H))                              # exactly 230 x 150 pt (no tight cropping)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.97, bottom=0.22)
    x0 = np.arange(len(spec["types"]), dtype=float) * 4 + 5 if set_name != "cycle_networks" else np.arange(len(spec["types"]), dtype=float) * 4 + 3     # evenly spaced groups
    offsets = np.linspace(-0.55, 0.55, len(methods))                              # small horizontal jitter so that the methods do not sit exactly on each other
    for method, offset in zip(methods, offsets):
        g = stats[stats.method == method].sort_values("group")
        main = method == "TwINFER"
        ax.errorbar(x0 + offset, g["average"], yerr=g[err], color=COLOR[method], lw=1.5 if main else 0.7, marker="o", ms=3.2 if main else 2.0,
                    markerfacecolor=COLOR[method], markeredgecolor=COLOR[method], elinewidth=0.8 if main else 0.5, capsize=1.6 if main else 1.2, capthick=0.8 if main else 0.5, zorder=5 if main else 3)
    ax.axhline(1, color="black", ls=(0, (4, 2)), lw=0.8, zorder=1)
    lo, hi = ax.get_ylim()                                             # small gap below the chance line (1.0) so that it does not sit on the x axis
    ax.set_ylim(min(lo, 1 - 0.06 * (hi - 1)), hi)
    ax.set_xticks(x0)
    ax.set_xticklabels(spec["labels"])
    ax.set_xlim(x0[0] - 1.8, x0[-1] + 1.8)
    ax.set_xlabel(spec["xlabel"])
    ax.set_ylabel("AUPRC × base rate")
    ax.set_facecolor("none")
    for artist in fig.findobj():                                       # no clips / masks (Illustrator-editable PDF)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(folder_of(output, scheme, signed) / f"synthetic_{stem}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    return True


# [2026-11-10 replaced by the 230 pt version above (10 x 6.5 in page, 14-18 pt text, legend inside); old function kept in the scratchpad backup plot_sweep_by_factor.before_230pt.py


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--factors", nargs="+", default=list(FACTORS), choices=list(FACTORS))
    parser.add_argument("--signed", action="store_true", help="signed scoring (replicates_signed.csv, only the methods that give a sign: TwINFER, SPEARMAN, PPCOR, SCSGL); files <figure>_signed_*")
    parser.add_argument("--schemes", nargs="+", default=["t20_all", "cross_time", "directed"], choices=["t20_all", "cross_time", "directed"])
    parser.add_argument("--plot_data", default=str(FIGURE / "plot_data"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks" / "synthetic_network"))
    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    for scheme in args.schemes:
        for name in args.factors:
            figure(name, scheme, args.plot_data, args.output, args.signed)
        legend_figure(scheme, args.output, args.signed)


if __name__ == "__main__":
    main()
