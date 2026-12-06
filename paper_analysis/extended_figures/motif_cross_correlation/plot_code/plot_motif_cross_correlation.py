"""Cross-time and twin z-scores of the X, Y pair across motifs and two-gene networks, and Z -> X / Z -> Y in the triplets
(extended figure: motif_cross_correlation).

Figure   : extended_figures / motif_cross_correlation. Networks (user order): fan-in, fan-out, regulated mutual, feed-forward loop (Figure 4
           triplets; gene 1 = Z, gene 2 = X, gene 3 = Y) and X -> Y, X <-> Y (Figure 3 networks A_to_B, A_and_B; gene 1 = X, gene 2 = Y).
Produces : final_plots/extended_figures/motif_cross_correlation/
             z_cross_xy_yx.pdf   z of rho_dag x(t1) -> y(t2) (orange) and y(t1) -> x(t2) (green), six networks
             z_cross_zx_zy.pdf   z of rho_dag z(t1) -> x(t2) (blue) and z(t1) -> y(t2) (yellow), the four triplets
             z_rho_s_xy.pdf      z_rho_s of the pair X, Y, six networks (two identical boxes in the x -> y / y -> x colours, as Figure 4)
             z_rho_delta_xy.pdf  z_rho_Delta of the pair X, Y, six networks (one box, colour of the true X-Y edge, as Figure 4)
Colours  : Figure 4 (identifying_motifs/plot_code/plot_z_scores_motifs.py): one colour per direction, Z -> X #0274b3, Z -> Y #e6a025,
           X -> Y #d26127, Y -> X #029d74, drawn whether or not the network has that edge; a direction without an edge in the network gets a
           dashed box (the X, Y plot of Figure 4). z_rho_Delta: blue #2c52a0 when X and Y share an activating edge, grey #8C8C8C without edge.
           Edges from the connectivity matrices (simulation_example_input_data/connectivity_matrix_<motif>.txt); all edges are activations.
Inputs   : Figure 4  final_figure_data/identifying_motifs/analysis_data/twin_cross_correlation_z_scores_motifs_12k.csv
           fan-in    final_figure_data/extended_figures/motif_cross_correlation/analysis_data/twin_cross_correlation_z_scores_fan_in_12k.csv
                     (analysis_code/score_fan_in.py: the Figure 4 analysis on the fan-in systems)
           Figure 3  final_figure_data/causal_direction_inference/analysis_data/merged_12k_100systems/twin_cross_correlation_z_scores_12k.csv
           All: 100 systems of 12,000 clones, t1 = 1 h, t2 = 20 h, split 1 : 1 : 2 (3000 twin pairs at t2, 6000 cross clones).
Plot data: final_figure_data/extended_figures/motif_cross_correlation/plot_data/motif_cross_correlation_plot_data.csv
           (plot, network, statistic, direction, has_edge, system, value): every plotted value.
Style    : Illustrator-editable (Arial, cm math, fonttype 42, no clips/masks, transparent PDF), 8 pt axis text, 6 pt legend, 0.5 pt lines,
           unfilled boxes, outliers as small open circles; dashed grey lines at +-1.96.
Usage    : python plot_motif_cross_correlation.py
"""
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

matplotlib.use("Agg")
HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
FONT_DIR = REPO / "package" / "twinfer" / "plotting" / "assets" / "fonts"
for font_file in ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]:
    fm.fontManager.addfont(str(FONT_DIR / font_file))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.sans-serif": ["Arial"], "font.family": "sans-serif",
                     "mathtext.fontset": "cm", "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "lines.linewidth": 0.5})

PROJECT = os.environ.get("TWINFER_PROJECT_ROOT", str(HERE.parents[5]))
FFD = os.path.join(PROJECT, "final_figure_data")
FIG4_TABLE = os.path.join(FFD, "identifying_motifs", "analysis_data", "twin_cross_correlation_z_scores_motifs_12k.csv")
FAN_IN_TABLE = os.path.join(FFD, "extended_figures", "motif_cross_correlation", "analysis_data", "twin_cross_correlation_z_scores_fan_in_12k.csv")
FIG3_TABLE = os.path.join(FFD, "causal_direction_inference", "analysis_data", "merged_12k_100systems", "twin_cross_correlation_z_scores_12k.csv")
PLOT_DATA = os.path.join(FFD, "extended_figures", "motif_cross_correlation", "plot_data", "motif_cross_correlation_plot_data.csv")
OUT_DIR = os.path.join(PROJECT, "final_plots", "extended_figures", "motif_cross_correlation")
CONNECTIVITY = REPO / "simulation_example_input_data"

ARROW, BOTH = r"$\!\rightarrow\!$", r"$\!\leftrightarrow\!$"            # Arial letters, Computer Modern arrows
# network key -> (source table, label); triplets: gene 1 = Z, 2 = X, 3 = Y; two-gene networks: gene 1 = X, 2 = Y
NETWORKS = {"fan_in": ("fan_in", "Fan-in"), "fan_out": ("fig4", "Fan-out"), "mutual_regulation": ("fig4", "Regulated\nmutual"),
            "feed_forward": ("fig4", "Feed-forward\nloop"), "A_to_B": ("fig3", f"X{ARROW}Y"), "A_and_B": ("fig3", f"X{BOTH}Y")}
TRIPLETS = ["fan_in", "fan_out", "mutual_regulation", "feed_forward"]
TWO_GENE_EDGES = {"A_to_B": {("X", "Y")}, "A_and_B": {("X", "Y"), ("Y", "X")}}   # Figure 3 wiring (A = X, B = Y)
GENE_OF = {"Z": "gene_1_mRNA", "X": "gene_2_mRNA", "Y": "gene_3_mRNA"}          # triplets
DIRECTION_COLOURS = {("Z", "X"): "#0274b3", ("Z", "Y"): "#e6a025", ("X", "Y"): "#d26127", ("Y", "X"): "#029d74"}   # Figure 4
ACTIVATION, NO_EDGE = "#2c52a0", "#8C8C8C"                                      # Figure 4 z_rho_Delta colours
NO_EDGE_DASH = (0, (2.5, 1.2))                                                  # Figure 4: dashed box = no edge in that direction
THRESHOLD = 1.96
YLABELS = {"z_rho_s": "z-score of twin-shared\ncorrelation $z_{\\hat{\\rho}_s}$", "z_rho_Delta": "z-score of twin-difference\ncorrelation $z_{\\hat{\\rho}_\\Delta}$",
           "z_cross": "z-score of twin\ncross-correlation $z_{\\hat{\\rho}^{\\dagger}}$"}   # [2026-11-30] Figure 2 wording, plain "z-score"; hats as before (only rho without)
SUB = {("X", "Y"): r"x(t_1) \rightarrow y(t_2)", ("Y", "X"): r"y(t_1) \rightarrow x(t_2)",
       ("Z", "X"): r"z(t_1) \rightarrow x(t_2)", ("Z", "Y"): r"z(t_1) \rightarrow y(t_2)"}
# layout (points)
PT = 1 / 72
LEFT, RIGHT, BOTTOM, AX_H, TOP = 44.0, 6.0, 30.0, 110.0, 30.0
# AX_W = {6: 220.0, 4: 150.0}   # [2026-11-30 replaced: the two-line network names overlapped]
AX_W = {6: 290.0, 4: 195.0}


def triplet_edges(motif):
    A = np.loadtxt(CONNECTIVITY / f"connectivity_matrix_{motif}.txt", delimiter=",")
    names = ["Z", "X", "Y"]
    return {(names[i], names[j]) for i in range(3) for j in range(3) if A[i, j] != 0}


EDGES = {m: triplet_edges(m) for m in TRIPLETS} | TWO_GENE_EDGES


def pair_rows(network, regulator, target, tables):
    """Rows of the pair (regulator, target) with columns z_xy = regulator(t1) -> target(t2), z_yx = target(t1) -> regulator(t2)."""
    source = NETWORKS[network][0]
    if source == "fig3":
        t = tables["fig3"]
        return t[t.scenario == network].rename(columns={"rep": "system"})            # gene_1 = X, gene_2 = Y; regulator X, target Y
    t = tables[source]
    t = t[(t.motif == network) & (t.gene_x == GENE_OF[regulator]) & (t.gene_y == GENE_OF[target])]
    return t.rename(columns={"rep": "system"})


def long_data(tables):
    rows = []
    def add(plot, network, statistic, direction, values, systems):
        has_edge = direction in EDGES[network] if direction else bool(EDGES[network] & {("X", "Y"), ("Y", "X")})
        rows.append(pd.DataFrame(dict(plot=plot, network=network, statistic=statistic, direction="->".join(direction) if direction else "",
                                      has_edge=has_edge, system=systems, value=values)))
    for network in NETWORKS:
        d = pair_rows(network, "X", "Y", tables)
        add("z_cross_xy_yx", network, "z_dag", ("X", "Y"), d.z_dag_xy, d.system)
        add("z_cross_xy_yx", network, "z_dag", ("Y", "X"), d.z_dag_yx, d.system)
        add("z_rho_s_xy", network, "z_rho_s_tb", None, d.z_rho_s_tb, d.system)
        add("z_rho_delta_xy", network, "z_rho_Delta_tb", None, d.z_rho_Delta_tb, d.system)
    for network in TRIPLETS:
        for target in ("X", "Y"):
            d = pair_rows(network, "Z", target, tables)
            add("z_cross_zx_zy", network, "z_dag", ("Z", target), d.z_dag_xy, d.system)
    return pd.concat(rows, ignore_index=True)


def draw_box(ax, values, pos, width, colour, dashed):
    box = ax.boxplot(values, positions=[pos], widths=width, patch_artist=True, showfliers=True, manage_ticks=False,
                     flierprops=dict(marker="o", markersize=1.5, markerfacecolor="none", markeredgecolor=colour, markeredgewidth=0.5))
    style = NO_EDGE_DASH if dashed else "-"
    box["boxes"][0].set(facecolor="none", edgecolor=colour, linewidth=0.5, linestyle=style)
    for line in box["whiskers"] + box["caps"] + box["medians"]:
        line.set(color=colour, linewidth=0.5, linestyle=style)


# def plot(data, name, networks, series, ylabel, legend, path):   # [2026-11-30 replaced: symmetric statistics drawn per direction (Figure 4)]
def plot(data, name, networks, series, ylabel, legend, path, symmetric=False):
    """series: list of (direction or None, colour or None); colour None = the z_rho_Delta edge colour.
    symmetric: [2026-11-30] a pair statistic (z_rho_s, z_rho_Delta) drawn as two identical boxes, one per direction of the series, each
    dashed when the network has no edge in that direction (Figure 4, z_rho_and_direction_XY)."""
    ax_w = AX_W[len(networks)]
    W, H = LEFT + ax_w + RIGHT, BOTTOM + AX_H + TOP
    fig = plt.figure(figsize=(W * PT, H * PT))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([LEFT / W, BOTTOM / H, ax_w / W, AX_H / H])
    ax.set_facecolor("none")
    for y in (THRESHOLD, -THRESHOLD):
        ax.axhline(y, color="#808080", linewidth=0.5, linestyle=(0, (6, 2)))
    width = 0.8 / len(series)
    for i, network in enumerate(networks):
        for j, (direction, colour) in enumerate(series):
            key = "->".join(direction) if direction else ""
            if symmetric:                                           # [2026-11-30] the same values for both directions, edge per direction
                d = data[(data["plot"] == name) & (data.network == network)]
                has_edge = direction in EDGES[network]
            else:
                d = data[(data["plot"] == name) & (data.network == network) & (data.direction == key)] if direction else data[(data["plot"] == name) & (data.network == network)]
                has_edge = bool(d.has_edge.iloc[0])
            box_colour = colour if colour else (ACTIVATION if has_edge else NO_EDGE)
            dashed = bool(direction) and not has_edge
            draw_box(ax, d.value.dropna().to_numpy(), i + 1 + (j - (len(series) - 1) / 2) * width, width * 0.8, box_colour, dashed)
    ax.set_xticks(range(1, len(networks) + 1), [NETWORKS[n][1] for n in networks])
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(0.4, len(networks) + 0.6)
    ax.set_ylabel(ylabel, labelpad=1.5)
    if legend:
        ax.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False, ncol=len(legend), handlelength=2.0,
                  borderaxespad=0.0, columnspacing=1.0, handletextpad=0.4)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_linewidth(0.5)
    for artist in fig.findobj():                                   # no clips/masks (Illustrator)
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(path, format="pdf", facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    print(path)


def main():
    os.makedirs(os.path.dirname(PLOT_DATA), exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    tables = {"fig4": pd.read_csv(FIG4_TABLE), "fan_in": pd.read_csv(FAN_IN_TABLE), "fig3": pd.read_csv(FIG3_TABLE)}
    data = long_data(tables)
    data.to_csv(PLOT_DATA, index=False)                            # exactly what is plotted
    line = lambda colour, label, style="-": Line2D([], [], color=colour, linewidth=0.5, linestyle=style, label=label)
    no_edge = line("black", "no edge", NO_EDGE_DASH)
    xy, yx, zx, zy = ("X", "Y"), ("Y", "X"), ("Z", "X"), ("Z", "Y")
    all_networks = list(NETWORKS)
    plot(data, "z_cross_xy_yx", all_networks, [(xy, DIRECTION_COLOURS[xy]), (yx, DIRECTION_COLOURS[yx])],
         YLABELS["z_cross"],
         [line(DIRECTION_COLOURS[xy], f"${SUB[xy]}$"), line(DIRECTION_COLOURS[yx], f"${SUB[yx]}$"), no_edge], os.path.join(OUT_DIR, "z_cross_xy_yx.pdf"))
    plot(data, "z_cross_zx_zy", TRIPLETS, [(zx, DIRECTION_COLOURS[zx]), (zy, DIRECTION_COLOURS[zy])],
         YLABELS["z_cross"],
         [line(DIRECTION_COLOURS[zx], f"${SUB[zx]}$"), line(DIRECTION_COLOURS[zy], f"${SUB[zy]}$"), no_edge], os.path.join(OUT_DIR, "z_cross_zx_zy.pdf"))
    # [2026-11-30 replaced (user): z_rho_s and z_rho_Delta both as two boxes per network in the X->Y / Y->X colours, dashed without that edge
    #  (Figure 4); axis labels as Figure 2 (plain "z-score")]
    # plot(data, "z_rho_s_xy", all_networks, [(None, DIRECTION_COLOURS[xy]), (None, DIRECTION_COLOURS[yx])], ...)
    # plot(data, "z_rho_delta_xy", all_networks, [(None, None)], ...)
    xy_legend = [line(DIRECTION_COLOURS[xy], f"X{ARROW}Y"), line(DIRECTION_COLOURS[yx], f"Y{ARROW}X"), no_edge]
    plot(data, "z_rho_s_xy", all_networks, [(xy, DIRECTION_COLOURS[xy]), (yx, DIRECTION_COLOURS[yx])], YLABELS["z_rho_s"], xy_legend,
         os.path.join(OUT_DIR, "z_rho_s_xy.pdf"), symmetric=True)
    plot(data, "z_rho_delta_xy", all_networks, [(xy, DIRECTION_COLOURS[xy]), (yx, DIRECTION_COLOURS[yx])], YLABELS["z_rho_Delta"], xy_legend,
         os.path.join(OUT_DIR, "z_rho_delta_xy.pdf"), symmetric=True)


if __name__ == "__main__":
    main()
