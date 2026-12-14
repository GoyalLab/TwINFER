"""Sister correlation of every single gene over time, for the protein half-life test (simulate_rule_model_protein_half_life.py): B cell, protein half-life 10 h and the baseline 45 h, twins followed for 100 h.

Quantity : h of one gene = the correlation between the two sisters of a clone in the rank of that gene (twinfer twin_stats: h = mean over clones of r_1 r_2 / mean over clones and sisters of r^2, ranks over both sisters of all clones, centred),
           computed at every hour 1-100 after the division for the mRNA (what the z-scores use) and for the protein. h = 1 at the division (identical sisters) and decays as the sisters lose what they inherited.
Question : does the memory of a single gene decay with the protein half-life (time constant half-life / ln 2 = 14.4 h and 64.9 h) while the shared correlation of a pair (rho_s) decays at the same rate for both?
Panels   : (1) h of the protein, (2) h of the mRNA, median over the 10 genes, thick = mean of the replicates, thin = single replicates; solid = 10 h, dashed = 45 h. Thin black dotted line = c + a exp(-t / tau) fitted to the mean (tau in the legend).
Input    : <simulation_data>/protein_half_life_test_<half-life>h/B_cell_activation/B_cell_activation_rep<k>_div200_twins.csv
Outputs  : <analysis_data>/paper_analysis/real_networks/protein_half_life_test/gene_sister_correlation.csv (half-life, replicate, hour, gene, h_mrna, h_protein), <plot_data>/protein_half_life_gene_sister_correlation.csv (the plotted values and fits),
           <output>/real_network/state_scenario/real_protein_half_life_gene_sister_correlation.pdf
Usage    : source env.sh; python score_gene_sister_correlation.py [--preview PNG]
"""
# %% Imports
import argparse
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from twinfer.inference.covariance_decomposition_z_scores import average_rank
from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
CODE = Path(__file__).resolve().parents[4]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import twinfer
FONTS = Path(twinfer.__file__).parent / "plotting" / "assets" / "fonts"
for font in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / font).exists():
        font_manager.fontManager.addfont(str(FONTS / font))
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"]})

NETWORK, DIVISION = "B_cell_activation", 200
STYLE = {10: "-", 45: (0, (3, 2))}


# %% Functions
def read_columns(path, n_genes, hours):
    """time_step, clone_id, replicate, mRNA and protein of every gene for the given hours (awk selects first: the files are large)."""
    header = open(path).readline().strip().split(",")
    keep = ["time_step", "clone_id", "replicate"] + [f"gene_{g + 1}_{s}" for g in range(n_genes) for s in ("mRNA", "protein")]
    fields = ",".join(f"${header.index(c) + 1}" for c in keep)
    condition = " || ".join(f"${header.index('time_step') + 1}=={t}" for t in hours)
    out = subprocess.run(["awk", "-F,", "-v", "OFS=,", f"NR>1 && ({condition}) {{print {fields}}}", str(path)], capture_output=True, text=True, check=True).stdout
    return pd.read_csv(io.StringIO(out), header=None, names=keep)


def sister_correlation(x):
    """h of one gene; x: (clones, 2)."""
    r = average_rank(x.ravel()).reshape(len(x), 2)
    r = r - r.mean()
    return (r[:, 0] * r[:, 1]).mean() / ((r * r).sum(1) / 2).mean()


def decay(x, a, tau, c):
    """Exponential decay c + a exp(-x / tau)."""
    return c + a * np.exp(-x / tau)


def main():
    """Command line entry point of the script: sister correlation of every single gene over time, for the protein half-life test (simulate_rule_model_protein_half_life.py): B cell, protein half-life 10 h and the baseline 45 h, twins followed for 100 h."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--half_lives", nargs="+", type=int, default=[10, 45])
    parser.add_argument("--reps", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--hours", type=int, default=100)
    parser.add_argument("--output", default=str(ROOT / "final_plots" / "benchmarks"))
    parser.add_argument("--preview", default=None)
    args = parser.parse_args()
    out = ROOT / "analysis_data" / "paper_analysis" / "real_networks" / "protein_half_life_test"
    out.mkdir(parents=True, exist_ok=True)
    table_file = out / "gene_sister_correlation.csv"
    if table_file.exists():
        table = pd.read_csv(table_file)
    else:
        rows = []
        for hl in args.half_lives:
            folder = ROOT / "simulation_data" / f"protein_half_life_test_{hl}h" / NETWORK
            n_genes = len(pd.read_csv(folder / "gene_order.txt", sep="\t"))
            for rep in args.reps:
                for start in range(1, args.hours + 1, 10):                                 # 10 hours at a time (memory)
                    d = read_columns(folder / f"{NETWORK}_rep{rep}_div{DIVISION}_twins.csv", n_genes, range(start, min(start + 10, args.hours + 1)))
                    for t, dt in d.groupby("time_step"):
                        dt = dt.sort_values(["clone_id", "replicate"])
                        for g in range(n_genes):
                            rows.append(dict(half_life=hl, rep=rep, time=int(t), gene=f"gene_{g + 1}", h_mrna=sister_correlation(dt[f"gene_{g + 1}_mRNA"].to_numpy(float).reshape(-1, 2)),
                                             h_protein=sister_correlation(dt[f"gene_{g + 1}_protein"].to_numpy(float).reshape(-1, 2))))
                print("half-life", hl, "replicate", rep, "done", flush=True)
        table = pd.DataFrame(rows)
        table.to_csv(table_file, index=False)
    fig, axes = plt.subplots(1, 2, figsize=(310 / 72, 125 / 72))
    values, fits = [], []
    for ax, col, label in zip(axes, ("h_protein", "h_mrna"), ("sister correlation h of the protein", "sister correlation h of the mRNA")):
        for hl in args.half_lives:
            per_rep = table[table.half_life == hl].groupby(["rep", "time"])[col].median().reset_index()
            for _, dr in per_rep.groupby("rep"):
                ax.plot(dr.time, dr[col], color="#2a78d6", linewidth=0.4, alpha=0.3, linestyle=STYLE[hl])
            m = per_rep.groupby("time")[col].mean()
            p, _ = curve_fit(decay, m.index.values.astype(float), m.values, p0=[m.values[0], 20, m.values[-1]], maxfev=20000)
            ax.plot(m.index, m.values, color="#2a78d6", linewidth=1.2, linestyle=STYLE[hl], label=f"{hl} h: tau = {p[1]:.0f} h, plateau {p[2]:.2f}")
            ax.plot(m.index, decay(m.index.values.astype(float), *p), color="black", linewidth=0.5, linestyle=":")
            values += [dict(quantity=col, half_life=hl, time=int(t), value=v) for t, v in m.items()]
            fits.append(dict(quantity=col, half_life=hl, a=p[0], tau_h=p[1], plateau=p[2], protein_time_constant_h=hl / np.log(2)))
        ax.axvline(20, color="#cccccc", linewidth=0.5)
        ax.set_xlabel("hours after division", fontsize=6.5); ax.set_ylabel(label, fontsize=6.5)
        ax.set_xlim(0, args.hours); ax.set_ylim(0, 1.02); ax.tick_params(labelsize=6, length=2)
        ax.legend(fontsize=5, frameon=False, loc="upper right", handlelength=2.0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.subplots_adjust(left=0.11, right=0.965, top=0.97, bottom=0.22, wspace=0.38)
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)
    folder = Path(args.output) / "real_network" / "state_scenario"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "real_protein_half_life_gene_sister_correlation.pdf", format="pdf", facecolor="none", edgecolor="none", transparent=True)
    if args.preview:
        fig.savefig(args.preview, dpi=300, facecolor="white")
    plt.close(fig)
    pd.DataFrame(values).to_csv(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "plot_data" / "protein_half_life_gene_sister_correlation.csv", index=False)
    f = pd.DataFrame(fits)
    f.to_csv(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "plot_data" / "protein_half_life_gene_sister_correlation_fits.csv", index=False)
    print(f.round(3).to_string(index=False))


# %% Main
if __name__ == "__main__":
    main()
