#!/usr/bin/env python3
"""Network of TwINFER's direction calls (hESC endoderm, 15 h).

Figure   : final_plots/hesc_data_analysis/twinfer_calls_network.pdf and .png (Arial, fonttype 42, no clips, transparent).
           Edges point to the called target; colour = rho_dag of the called direction, arrow = positive, bar = negative; dashed = shared (z_rho_s q <= 0.05
           over the drawn pairs). Nodes: TFs black, targets of two TFs orange, other targets white.
Input    : plot data csv written by analysis_code/twinfer_calls_network.py; node positions are the layout below; no analysis happens here.
Usage    : python3 plot_twinfer_calls_network.py [plot_data.csv] [output folder]      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires : numpy, pandas, matplotlib, twinfer (package/).      Runtime: seconds."""
# %% Imports
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
from matplotlib import font_manager
from matplotlib.lines import Line2D
# %% Settings
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "package"))     # REMINDER: replace with the pip-installed twinfer at release
from twinfer.plotting.network_plots import make_reds_blues_colormap, plot_grn

ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", HERE.parents[5]))
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "final_figure_data/hesc_data_analysis/plot_data/twinfer_calls_network_plot_data.csv"
OUTDIR = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "final_plots/hesc_data_analysis"; OUTDIR.mkdir(parents=True, exist_ok=True)
for f in glob.glob(str(HERE.parents[3] / "package/twinfer/plotting/assets/fonts/Arial*.ttf")): font_manager.fontManager.addfont(f)
_mt.SHRINK_FACTOR = 0.9     # keeps nested subscripts above 6 pt
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.sans-serif": ["Arial"], "font.family": "sans-serif", "mathtext.fontset": "cm"})

# %% layout
# layout: gene -> (x, y, label side)
POS = {"NANOG": (.34, .92, "r"), "HEBP2": (.60, .73, "r"), "POU5F1": (.34, .54, "r"), "VIM": (.60, .36, "r"), "GATA6": (.34, .17, "r"),
       "APOE": (.13, .67, "l"), "DDT": (.13, .54, "l"), "CGNL1": (.13, .41, "l"), "TAGLN": (.13, .24, "l"), "WDPCP": (.13, .10, "l"),
       "SOX17": (1.19, .60, "br"), "FAM184A": (1.19, .30, "r"), "PRDM1": (1.19, .08, "r"),
       "HAND1": (1.79, .74, "l"), "CSMD2": (2.01, .98, "r"), "ELMO1": (2.01, .86, "r"), "FST": (2.01, .74, "r"), "PDLIM3": (2.01, .62, "r"), "SERPINB9": (2.01, .50, "r"),
       "MESP1": (1.79, .30, "l"), "FGF17": (2.01, .30, "r"), "TSC22D3": (1.79, .10, "l"), "TBXT": (2.01, .10, "r")}
FAN = ["APOC1", "ARSL", "FTH1", "KRT18", "PTMA", "S100A10", "SFRP1"]     # targets drawn on a circle around SOX17
for g, a, side in zip(FAN, np.deg2rad([190, 157, 124, 91, 58, 25, -8]), ["l", "l", "t", "t", "t", "r", "r"]):
    POS[g] = (1.19 + .29 * np.cos(a), .60 + .29 * np.sin(a), side)

A = pd.read_csv(CSV)
G = list(POS); genes = set(A.regulator) | set(A.target); assert set(G) == genes, set(G) ^ genes
idx = {g: i for i, g in enumerate(G)}
pos = {i: np.array(POS[g][:2]) for g, i in idx.items()}
m = np.zeros((len(G), len(G))); edge_style = {}
for r in A.itertuples():
    m[idx[r.regulator], idx[r.target]] = r.rho_dag
    if r.shared: edge_style[(idx[r.regulator], idx[r.target])] = "--"
tfs = set(A.x)                                                             # x of every pair is the TF
n_tfs = A.assign(other=np.where(A.dir == "fw", A.y, A.x)).groupby("y").x.nunique()
two = set(n_tfs[n_tfs > 1].index)
node_style = {idx[g]: dict(facecolor="#1a1a1a" if g in tfs else ("#f1a340" if g in two else "white"), edgecolor="#1a1a1a", linewidth=.6) for g in G}
vmax = float(np.ceil(A.rho_dag.abs().max() * 10) / 10)

W, H, XL, YL, NR = 7.9, 4.7, (-.08, 2.22), (0.0, 1.05), .022
fig = plt.figure(figsize=(W, H)); axh = W * (YL[1] - YL[0]) / (XL[1] - XL[0]); ax = fig.add_axes([0, (H - axh) / H, 1, axh / H])
plot_grn(m, node_labels=[""] * len(G), ax=ax, show_colorbar=False, fixed_pos=pos, vmin=-vmax, vmax=vmax, font_size=4, label_font_size=6, node_radius=NR, figsize=(20, 20),
         edge_linewidth=1.0, node_edge_width=.6, edge_halo=False, label_halo=False, terminal_depth_step=0.0, edge_styles=edge_style, node_styles=node_style,
         terminal_spread=0.8, terminal_angle_tolerance=0.8)
ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect("equal"); ax.axis("off")
for g, (x, y, side) in POS.items():
    dx, dy, ha, va = {"r": (.032, 0, "left", "center"), "l": (-.032, 0, "right", "center"), "t": (0, .035, "center", "bottom"), "br": (.025, -.05, "left", "top")}[side]
    ax.text(x + dx, y + dy, g, ha=ha, va=va, fontsize=8, fontweight="bold" if g in tfs else "normal", zorder=8)
lax = fig.add_axes([0, 0, 1, (H - axh) / H]); lax.axis("off"); top = (H - axh) * 72; lax.set_xlim(0, W * 72); lax.set_ylim(0, top)
h = [Line2D([], [], marker="o", ls="", ms=7, mfc=c, mec="#1a1a1a", mew=.6, label=t) for c, t in (("#1a1a1a", "TF"), ("#f1a340", "target of 2 TFs"), ("white", "target of 1 TF"))]
h += [Line2D([], [], color="0.35", lw=1, ls="-", label="$z_{\\hat{\\rho}_s}$ not significant"), Line2D([], [], color="0.35", lw=1, ls="--", label="$z_{\\hat{\\rho}_s}$ significant (BH $q\\leq$ 0.05)")]
lax.legend(handles=h, loc="upper center", bbox_to_anchor=(.5, .98), ncol=5, frameon=False, fontsize=8, handletextpad=.4, columnspacing=1.0)
cmap = make_reds_blues_colormap(-vmax, vmax); x0, y0, w, hh = W * 36 - 35, top - 40, 70, 7
for u in range(60): lax.add_patch(plt.Rectangle((x0 + w * u / 60, y0), w / 60 + .2, hh, fc=cmap((u + .5) / 60), ec="none"))
lax.add_patch(plt.Rectangle((x0, y0), w, hh, fc="none", ec="black", lw=.5))
for xv, t in ((x0, f"-{vmax:.1f}"), (x0 + w / 2, "0"), (x0 + w, f"{vmax:.1f}")): lax.text(xv, y0 - 2, t, ha="center", va="top", fontsize=8)
lax.text(x0 - 5, y0 + hh / 2, "$\\hat{\\rho}^\\dagger$", ha="right", va="center", fontsize=8)
for o in fig.findobj():
    if hasattr(o, "set_clip_on"): o.set_clip_on(False)
for a_ in (ax, lax): a_.set_facecolor("none")
fig.savefig(OUTDIR / "twinfer_calls_network.pdf", transparent=True)
fig.savefig(OUTDIR / "twinfer_calls_network.png", dpi=250, facecolor="white")
print("wrote", OUTDIR / "twinfer_calls_network.pdf", "| edges", int((m != 0).sum()), "| dashed", len(edge_style), "| targets of 2 TFs", sorted(two))
