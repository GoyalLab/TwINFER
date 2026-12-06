"""The three TwINFER z-scores over time, and the joint protein, of single-state edges that TwINFER calls scenario 3 or 4 (real networks).

Question it answers: is a true edge of two single-state genes called "regulation + heterogeneity" or "heterogeneity" because the pair has a hidden second state, or because the sisters still share the correlation of the mother cell?
Selection : one edge per network, chosen in replicate --rep; the same gene pair is then followed in every replicate of --reps. The label of Figure 1 is the scenario that most replicates call at 20 h for that pair (majority scenario, with the number of replicates). Candidates: ground-truth edges whose two genes are not multi-state (not both bimodal or shoulder, states_common.py) and that TwINFER calls scenario 3 or 4 at 20 h in
            <plot_data>/real_pair_groups_<label>.csv (classify_pair_motifs.py). The edge whose |z_rho| is closest to the median |z_rho| of the candidates of its network is shown (no hand picking).
Figure 1  : top row |z_rho|, |z_rho_s| and |z_rho_Delta| (absolute values, as in the scenario call; the csv holds the signed values); middle row rho = S, the within-cell Spearman correlation; bottom row rho_Delta, the correlation of the sister\n            differences (twin_stats r_delta; z_rho_Delta = rho_Delta sqrt(N)); signed, every replicate (thin lines) and their median (thick line) (twinfer.inference.covariance_decomposition_z_scores.twin_stats on the mRNA of all 12,000 twin pairs) at every hour 1-48 after the division, one panel per edge.
            Grey dashed lines = the thresholds of the scenario call (|z_rho| and |z_rho_Delta| > 1.96, |z_rho_s| > 2.326); the vertical line marks 20 h, the time of the scenario call.
Figure 2  : (replicate --rep only) the protein of the two genes of each edge at 20 h in the 24,000 cells of all 12,000 clones (log10(1 + protein)), and the pair-level two-cluster test of classify_pair_states.py
            (Gaussian mixture of two components; the pair is multi-state when the Mahalanobis distance D between the components is >= 2.4 and the smaller component holds >= 10% of the cells).
No titles (the text in each panel names the edge); Arial, fonttype 42, no clips, transparent PDF.

Inputs  : <plot_data>/real_pair_groups_<label>.csv, <simulation_folder>/<network>/{<network>_rep<k>_div<T>_twins.csv, gene_order.txt}
Outputs : <output>/real_network/state_scenario/real_edge_z_over_time_<label>.pdf and real_edge_protein_scatter_<label>.pdf
          <plot_data>/real_edge_selection_<label>.csv, real_edge_z_over_time_<label>.csv, real_edge_protein_scatter_<label>.csv, real_edge_scenario_by_replicate_<label>.csv  (the plotted values)
Usage   : source env.sh; python plot_edge_z_over_time.py --label n12000 [--networks HSC GSD ...] [--rep 0] [--reps 0 1 ... 9] [--replot] [--preview DIR]
Requires: numpy, pandas, matplotlib, scikit-learn, twinfer
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from plot_scenario_by_truth import BENCH, ROOT, plt
from states_common import read_protein
from classify_pair_states import pair_call
from twinfer.inference.covariance_decomposition_z_scores import twin_stats_or_nan

CODE = Path(__file__).resolve().parents[1]
ZCOLOUR = {"z_rho": "#2a78d6", "z_rho_s": "#eb6834", "z_rho_Delta": "#1baf7a"}
ZLABEL = {"z_rho": r"$|z_{\rho}|$", "z_rho_s": r"$|z_{\rho_{s}}|$", "z_rho_Delta": r"$|z_{\rho_{\Delta}}|$"}
THRESHOLD = {"z_rho": 1.96, "z_rho_s": 2.326, "z_rho_Delta": 1.96}
DIVISION = {"EMT": 600}                                          # every other network: 200 h
PAGE_WIDTH, PAGE_HEIGHT = 460 / 72, 125 / 72


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_edges(groups, networks, rep):
    """One edge per network: the candidate whose |z_rho| is closest to the median |z_rho| of the candidates."""
    chosen = []
    for net in networks:
        c = groups[(groups.network == net) & (groups.rep == rep) & groups.edge & ~groups.multi_state_incl_shoulder & groups.scenario.isin([3, 4])]
        if c.empty:
            print(net, "no candidate edge in replicate", rep)
            continue
        median = c.z_rho.abs().median()
        chosen.append(c.iloc[(c.z_rho.abs() - median).abs().argsort().iloc[0]])
    return pd.DataFrame(chosen).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default="n12000")
    parser.add_argument("--networks", nargs="+", default=["HSC", "GSD", "VSC", "B_cell_activation", "Pluripotent"])
    parser.add_argument("--rep", type=int, default=0, help="replicate in which the edges are chosen (and the scatter is drawn)")
    parser.add_argument("--reps", nargs="+", type=int, default=list(range(10)), help="replicates of the z-score time courses")
    # parser.add_argument("--simulation_folder", default=str(ROOT / "simulation_data" / "real_networks_rule_model_12k"))   # [2026-11-17 replaced: final simulation folder, no links]
    parser.add_argument("--simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"))
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks"))
    parser.add_argument("--replot", action="store_true", help="redraw the figures from the saved plot data csv files")
    parser.add_argument("--preview", default=None, help="folder: also save low-resolution pngs (for looking only)")
    args = parser.parse_args()
    plot_data = BENCH / "real_network" / "plot_data"
    run_twinfer = load(CODE / "real_network" / "analysis_code" / "run_twinfer.py", "real_run_twinfer")

    if args.replot:                                              # redraw from the saved plot data (no simulation files are read)
        z = pd.read_csv(plot_data / f"real_edge_z_over_time_{args.label}.csv")
        sel = pd.read_csv(plot_data / f"real_edge_selection_{args.label}.csv")
        pts = pd.read_csv(plot_data / f"real_edge_protein_scatter_{args.label}.csv")
    else:
        groups = pd.read_csv(plot_data / f"real_pair_groups_{args.label}.csv")
        selection = select_edges(groups, args.networks, args.rep)
        rows, points, selected = [], [], []
        for _, e in selection.iterrows():
            net, rep = e.network, int(e.rep)
            folder = Path(args.simulation_folder) / net
            names = pd.read_csv(folder / "gene_order.txt", sep="\t").set_index("gene").name
            n_genes = len(names)
            a, b = int(e.gene_1.split("_")[1]) - 1, int(e.gene_2.split("_")[1]) - 1
            for r in args.reps:
                path = folder / f"{net}_rep{r}_div{DIVISION.get(net, 200)}_twins.csv"
                d = run_twinfer.read_mrna(path, n_genes, tuple(range(1, 49)))
                for t, dt in d.groupby("time_step"):
                    dt = dt.sort_values(["clone_id", "replicate"])
                    x, y = dt[f"gene_{a + 1}_mRNA"].to_numpy(float).reshape(-1, 2), dt[f"gene_{b + 1}_mRNA"].to_numpy(float).reshape(-1, 2)
                    s = twin_stats_or_nan(x, y)
                    rows.append(dict(network=net, rep=r, gene_1=e.gene_1, gene_2=e.gene_2, name_1=names[e.gene_1], name_2=names[e.gene_2], time_after_division_h=int(t),
                                     # z_rho=s["z_rho"], z_rho_s=s["z_rho_s"], z_rho_Delta=s["z_rho_Delta"], rho=s["S"], rho_s=s["C"], rho_Delta=s["r_delta"]))   # [2026-11-18 renamed: C -> rho_s]
                                     z_rho=s["z_rho"], z_rho_s=s["z_rho_s"], z_rho_Delta=s["z_rho_Delta"], rho=s["S"], rho_s=s["rho_s"], rho_Delta=s["r_delta"]))
                print(net, names[e.gene_1], names[e.gene_2], "replicate", r, "done", flush=True)
            path = folder / f"{net}_rep{rep}_div{DIVISION.get(net, 200)}_twins.csv"
            p = read_protein(path, n_genes, t=20)
            px, py = p[f"gene_{a + 1}_protein"].to_numpy(float), p[f"gene_{b + 1}_protein"].to_numpy(float)
            call = pair_call(px, py)
            selected.append(dict(network=net, rep=rep, gene_1=e.gene_1, gene_2=e.gene_2, name_1=names[e.gene_1], name_2=names[e.gene_2], scenario_called=int(e.scenario), motif=e.motif,
                                 z_rho=e.z_rho, z_rho_s=e.z_rho_s, z_rho_Delta=e.z_rho_Delta, D_pair=call["D_pair"], w_min=call["w_min"], rho_all=call["rho_all"], rho_within=call["rho_within"],
                                 multi_state_pair=call["multi_state_pair"], n_cells=len(px)))
            points.append(pd.DataFrame(dict(network=net, rep=rep, gene_1=e.gene_1, gene_2=e.gene_2, protein_1=px, protein_2=py)))
            print(net, names[e.gene_1], names[e.gene_2], "called", int(e.scenario), "D_pair %.2f, smaller component %.0f%%" % (call["D_pair"], 100 * call["w_min"]), flush=True)
        z, sel, pts = pd.DataFrame(rows), pd.DataFrame(selected), pd.concat(points)
        z.to_csv(plot_data / f"real_edge_z_over_time_{args.label}.csv", index=False)
        sel.to_csv(plot_data / f"real_edge_selection_{args.label}.csv", index=False)
        pts.to_csv(plot_data / f"real_edge_protein_scatter_{args.label}.csv", index=False)

    # scenario called at 20 h in every replicate (same gene pair): the label of Figure 1 is the majority scenario
    called = pd.read_csv(plot_data / f"real_pair_groups_{args.label}.csv").dropna(subset=["scenario"])
    called["scenario"] = called.scenario.astype(int)
    counts = called.merge(sel[["network", "gene_1", "gene_2"]], on=["network", "gene_1", "gene_2"]).groupby(["network", "gene_1", "gene_2"]).scenario.value_counts().unstack(fill_value=0)
    counts = counts.reindex(columns=[1, 2, 3, 4], fill_value=0)
    counts.columns = [f"replicates_called_{c}" for c in counts.columns]
    counts["majority_scenario"] = counts.values.argmax(1) + 1
    counts["majority_count"] = counts[[f"replicates_called_{c}" for c in (1, 2, 3, 4)]].max(1)
    counts["n_replicates"] = counts[[f"replicates_called_{c}" for c in (1, 2, 3, 4)]].sum(1)
    tied = [[c for c in (1, 2, 3, 4) if row[f"replicates_called_{c}"] == row["majority_count"]] for _, row in counts.iterrows()]
    counts["figure_label"] = [f"scenarios {' and '.join(map(str, t))} tied | {m} of {n} replicates each" if len(t) > 1 else f"majority scenario {t[0]} | {m} of {n} replicates"
                              for t, m, n in zip(tied, counts.majority_count, counts.n_replicates)]
    sel = sel.drop(columns=[c for c in counts.columns if c in sel.columns]).merge(counts.reset_index(), on=["network", "gene_1", "gene_2"], how="left")
    sel.to_csv(plot_data / f"real_edge_selection_{args.label}.csv", index=False)
    counts.reset_index().to_csv(plot_data / f"real_edge_scenario_by_replicate_{args.label}.csv", index=False)

    folder = Path(args.output) / "real_network" / "state_scenario"
    folder.mkdir(parents=True, exist_ok=True)
    k = len(sel)
    fig, axes = plt.subplots(3, k, figsize=(PAGE_WIDTH, 290 / 72), squeeze=False)
    RAW = (("rho", r"$\rho$", "z_rho"), ("rho_Delta", r"$\rho_{\Delta}$", "z_rho_Delta"))            # raw correlation, its y label, the colour of its z-score
    for col, (_, e) in enumerate(sel.iterrows()):
        d = z[(z.network == e.network) & (z.gene_1 == e.gene_1) & (z.gene_2 == e.gene_2)]
        ax = axes[0][col]
        for name in ("z_rho", "z_rho_s", "z_rho_Delta"):
            for r, dr in d.groupby("rep"):
                ax.plot(dr.time_after_division_h, dr[name].abs(), color=ZCOLOUR[name], linewidth=0.4, alpha=0.35)
            median = d.assign(a=d[name].abs()).groupby("time_after_division_h").a.median()
            ax.plot(median.index, median.values, color=ZCOLOUR[name], linewidth=1.2, label=ZLABEL[name])
        for name in ("z_rho", "z_rho_s"):
            ax.axhline(THRESHOLD[name], color="#9a9a9a", linewidth=0.5, linestyle=(0, (3, 2)))
        ax.text(0.0, 1.03, f"{e.network.replace('_activation', '')}\n{e.name_1} - {e.name_2}\n{e.figure_label.replace(' | ', chr(10))}", transform=ax.transAxes, ha="left", va="bottom", fontsize=5.5, linespacing=1.1)
        for row, (name, label, colour) in enumerate(RAW, start=1):                                  # raw correlations (signed)
            ax = axes[row][col]
            for r, dr in d.groupby("rep"):
                ax.plot(dr.time_after_division_h, dr[name], color=ZCOLOUR[colour], linewidth=0.4, alpha=0.35)
            median = d.groupby("time_after_division_h")[name].median()
            ax.plot(median.index, median.values, color=ZCOLOUR[colour], linewidth=1.2)
            ax.axhline(0, color="#9a9a9a", linewidth=0.5)
            if col == 0:
                ax.set_ylabel(label, fontsize=6.5, labelpad=2)
        for row in range(3):
            ax = axes[row][col]
            ax.axvline(20, color="#444444", linewidth=0.5)
            ax.set_xlim(0, 48); ax.set_xticks([0, 12, 24, 36, 48])
            ax.tick_params(labelsize=6, length=2, labelbottom=(row == 2))
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[2][col].set_xlabel("hours after division", fontsize=6.5)
    axes[0][0].set_ylabel("|z-score|", fontsize=6.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=5.5, frameon=False, loc="upper center", ncol=3, handlelength=1.4, bbox_to_anchor=(0.5, 1.01))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.82, bottom=0.08, wspace=0.42, hspace=0.30)
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(folder / f"real_edge_z_over_time_{args.label}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    if args.preview:
        Path(args.preview).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(args.preview) / f"real_edge_z_over_time_{args.label}.png", dpi=300, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, k, figsize=(PAGE_WIDTH, PAGE_HEIGHT), squeeze=False)
    for ax, (_, e) in zip(axes[0], sel.iterrows()):
        d = pts[(pts.network == e.network) & (pts.gene_1 == e.gene_1) & (pts.gene_2 == e.gene_2)]
        ax.scatter(np.log10(1 + d.protein_1), np.log10(1 + d.protein_2), s=0.4, alpha=0.15, color="#333333", linewidths=0, rasterized=True)
        ax.set_xlabel(f"{e.name_1}, log10(1 + protein)", fontsize=5.2); ax.set_ylabel(f"{e.name_2}, log10(1 + protein)", fontsize=5.2, labelpad=1)
        ax.tick_params(labelsize=5.5, length=2)
        ax.text(0.0, 1.03, f"{e.network.replace('_activation', '')}\n{e.name_1} - {e.name_2}\nD = {e.D_pair:.2f}\nsmaller component {100 * e.w_min:.0f}%", transform=ax.transAxes, ha="left", va="bottom", fontsize=5.2, linespacing=1.1)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.subplots_adjust(left=0.05, right=0.975, top=0.72, bottom=0.27, wspace=0.62)
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    fig.savefig(folder / f"real_edge_protein_scatter_{args.label}.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True, dpi=300)
    if args.preview:
        fig.savefig(Path(args.preview) / f"real_edge_protein_scatter_{args.label}.png", dpi=300, facecolor="white")
    plt.close(fig)
    print(sel[["network", "name_1", "name_2", "scenario_called", "motif", "D_pair", "w_min", "rho_all", "rho_within", "multi_state_pair"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
