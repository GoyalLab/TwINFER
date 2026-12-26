"""Box plots across motifs in the layout of the reference figure (panels b and c): rho_dag, z_rho_dag_minus_rho_s, z_rho_Delta.
Figure   : extended_figures / comparison_fan_in. Networks: RM = regulated mutual, fan-in, FFL = feed-forward loop, fan-out (triplets; gene 1 = Z, 2 = X, 3 = Y),
           plus X->Y and X<->Y (two-gene networks, gene 1 = X, 2 = Y) in the X/Y panels. 100 systems of 12,000 clones, t1 = 1 h, t2 = 20 h.
Produces : final_plots/extended_figures/comparison_fan_in/
           rho_cross_motifs.pdf/png   twin cross-correlation rho_dag, 2x2 (Z->X, Z->Y, X->Y, Y->X)
           z_rho_dag_minus_rho_s_motifs.pdf/png       z-score of |rho_dag| - |rho_s| (column z_rho_dag_minus_rho_s of the tables, package direction test), 2x2
           z_rho_Delta_motifs.pdf/png z_rho_Delta (t2) of the pairs Z-X, Z-Y, X-Y, 1x3
           z_rho_motifs.pdf/png       z_rho (t2, gene co-expression, column z_rho_tb), same 1x3 layout
Inputs   : final_figure_data/{identifying_motifs,extended_figures/comparison_fan_in,causal_direction_inference}/analysis_data/...
Plot data: final_figure_data/extended_figures/comparison_fan_in/plot_data/comparison_fan_in_plot_data.csv (every plotted value).
Size     : every figure is 470 pt wide in total (2x2 grids 470 x 391.7 pt, 1x3 row 470 x 148.8 pt).
Usage    : python plot_comparison_fan_in.py
"""
import os, pathlib, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from paper_analysis.plot_helpers import figure_style as fs

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = pathlib.Path(os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
OUT_DIR = PROJECT / "final_plots/extended_figures/comparison_fan_in"
PLOT_DATA = PROJECT / "final_figure_data/extended_figures/comparison_fan_in/plot_data/comparison_fan_in_plot_data.csv"
OUT_DIR.mkdir(parents=True, exist_ok=True); PLOT_DATA.parent.mkdir(parents=True, exist_ok=True)
FFD = PROJECT / "final_figure_data"
fs.register_arial(("Arial.ttf", "Arial Bold.ttf"))
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": [fs.text_font()], "mathtext.fontset": "cm",
                     "axes.labelsize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.titlesize": 11})
WIDTH = 470 / 72   # total figure width 470 pt (user 2026-12-09); no bbox_inches="tight" so the saved width is exact
T = {"fig4": pd.read_csv(FFD / "identifying_motifs/analysis_data/twin_cross_correlation_z_scores_motifs_12k.csv"),
     "fan_in": pd.read_csv(FFD / "extended_figures/comparison_fan_in/analysis_data/twin_cross_correlation_z_scores_fan_in_12k.csv"),
     "fig3": pd.read_csv(FFD / "causal_direction_inference/analysis_data/merged_12k_100systems/twin_cross_correlation_z_scores_12k.csv"),
     "two_gene_direction": pd.read_csv(FFD / "extended_figures/comparison_fan_in/analysis_data/direction_scores_two_gene_networks_12k.csv")}
GENE = {"Z": "gene_1_mRNA", "X": "gene_2_mRNA", "Y": "gene_3_mRNA"}
ARROW, BOTH = r"$\rightarrow$", r"$\rightleftarrows$"
NET = {"mutual_regulation": ("fig4", "RM"), "fan_in": ("fan_in", "Fan-in"), "feed_forward": ("fig4", "FFL"), "fan_out": ("fig4", "Fan-out"),
       "A_to_B": ("fig3", f"X{ARROW}Y"), "A_and_B": ("fig3", f"X{BOTH}Y")}
TRIP = ["mutual_regulation", "fan_in", "feed_forward", "fan_out"]
ALL = TRIP + ["A_to_B", "A_and_B"]
COL = {"ZX": "#0274b3", "ZY": "#e6a025", "XY": "#d26127", "YX": "#029d74"}


def rows(net, a, b, direction_score=False):
    """rows of the pair with gene a as 'x' and gene b as 'y' (two-gene networks: a=X -> gene_1, b=Y -> gene_2; their direction scores have their own table)"""
    src = NET[net][0]
    t = T[src]
    if src == "fig3":
        t = T["two_gene_direction"] if direction_score else t
        return t[t.scenario == net]
    return t[(t.motif == net) & (t.gene_x == GENE[a]) & (t.gene_y == GENE[b])]


def values(net, kind, a, b):
    """Per-system values of the quantity kind (rho, rho_rev, zdir, zdir_rev, zdelta) for the pair (a, b) in network net."""
    if kind == "rho":  return rows(net, a, b)["rho_dag_xy"]
    if kind == "rho_rev": return rows(net, b, a)["rho_dag_xy"] if False else rows(net, a, b)["rho_dag_yx"]
    if kind == "zdir":  return rows(net, a, b, direction_score=True)["z_rho_dag_minus_rho_s_xy"]
    if kind == "zdir_rev": return rows(net, a, b, direction_score=True)["z_rho_dag_minus_rho_s_yx"]
    if kind == "zrho": return rows(net, a, b)["z_rho_tb"]
    if kind == "zdelta": return rows(net, a, b)["z_rho_Delta_tb"]


def panel(ax, kind, a, b, nets, colour, title, ylabel=None, hline=(0,)):
    """Draw one box plot per network of the values of kind for the pair (a, b) on ax; returns the plotted values as rows for the plot-data csv."""
    for y in hline:
        ax.axhline(y, color="grey", lw=0.8, ls=(0, (5, 3)))
    vals = [values(n, kind, a, b).dropna().to_numpy() for n in nets]
    bp = ax.boxplot(vals, positions=range(len(nets)), widths=0.6, patch_artist=True, showfliers=True, manage_ticks=False,
                    flierprops=dict(marker="o", markersize=3, markerfacecolor="none", markeredgecolor=colour, markeredgewidth=1))
    bp["boxes"][0].set  # noqa
    for b_ in bp["boxes"]: b_.set(facecolor="none", edgecolor=colour, linewidth=1.5)
    for l in bp["whiskers"] + bp["caps"] + bp["medians"]: l.set(color=colour, linewidth=1.5)
    ax.axvline(0.5, color="grey", lw=0.8, ls=(0, (3, 3)))                     # RM | the rest, as in the reference
    ax.set_xticks(range(len(nets)), [NET[n][1] for n in nets])
    if len(nets) > 4:                                                         # six labels do not fit side by side at 470 pt width
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(nets) - 0.4)
    ax.set_title(title)
    if ylabel: ax.set_ylabel(ylabel)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    return [dict(panel=title, network=n, system=i, value=v) for n, vv in zip(nets, [values(n, kind, a, b).dropna() for n in nets]) for i, v in enumerate(vv)]


def grid(fname, kind, ylabel, hline=(0,)):
    """Make the 2x2 figure (Z->X, Z->Y, X->Y, Y->X) of kind; returns the figure and the plotted rows."""
    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, WIDTH * 7.5 / 9))
    spec = [(axs[0, 0], "ZX", "Z", "X", TRIP, "", r"Z $\rightarrow$ X"), (axs[0, 1], "ZY", "Z", "Y", TRIP, "_", r"Z $\rightarrow$ Y"),
            (axs[1, 0], "XY", "X", "Y", ALL, "", r"X $\rightarrow$ Y"), (axs[1, 1], "YX", "X", "Y", ALL, "_rev", r"Y $\rightarrow$ X")]
    out = []
    for ax, c, a, b, nets, rev, title in spec:
        k = kind + ("_rev" if c == "YX" else "")
        out += panel(ax, k, a, b, nets, COL[c], title, ylabel if c in ("ZX", "XY") else None, hline)
    fig.tight_layout()
    return fig, out


def save(fig, stem):
    """Save the figure as stem.pdf and stem.png in the output folder and close it."""
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", dpi=300, transparent=(ext == "pdf"))
    plt.close(fig)


data = []
fig, out = grid("rho", "rho", r"twin cross-correlation $\hat{\rho}^{\dagger}$"); save(fig, "rho_cross_motifs"); data += [dict(plot="rho_cross", **o) for o in out]
fig, out = grid("zdir", "zdir", r"$z$-score of $|\hat{\rho}^{\dagger}| - |\hat{\rho}_s|$", hline=(-1.96, 1.96)); save(fig, "z_rho_dag_minus_rho_s_motifs"); data += [dict(plot="z_rho_dag_minus_rho_s", **o) for o in out]
for kind, plot, stem, ylabel in [("zrho", "z_rho", "z_rho_motifs", r"$z$-score of $\hat{\rho}$"), ("zdelta", "z_rho_Delta", "z_rho_Delta_motifs", r"$z$-score of $\hat{\rho}_\Delta$")]:
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, WIDTH * 3.8 / 12), sharey=True)
    for ax, (c, a, b, nets, title) in zip(axs, [("ZX", "Z", "X", TRIP, "Z - X"), ("ZY", "Z", "Y", TRIP, "Z - Y"), ("XY", "X", "Y", ALL, "X - Y")]):
        out = panel(ax, kind, a, b, nets, COL[c], title, ylabel if c == "ZX" else None, hline=(-1.96, 1.96))
        data += [dict(plot=plot, **o) for o in out]
    fig.tight_layout(); save(fig, stem)
pd.DataFrame(data).to_csv(PLOT_DATA, index=False)
print(pd.DataFrame(data).groupby(["plot", "panel", "network"]).value.agg(["size", "median"]).round(3).to_string())
