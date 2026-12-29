#!/usr/bin/env python3
"""Networks of the 15 most co-expressed TFs (hESC endoderm, 15 h): co-expression (left) and TwINFER (right).

Figure   : final_plots/hesc_data_analysis/tf_network_top15.pdf and .png (Arial, fonttype 42, no clips, transparent).
           Left: every Stage I pair, colour = Spearman rho. Right: Stage I pairs with |z_rho_Delta| > 1.96, colour = z_rho_Delta; dashed = shared;
           arrow / bar heads = called direction (raw p_dir <= 0.05).
Input    : plot data csv written by analysis_code/tf_network_top15.py; the circle order is the layout below; no analysis happens here.
Usage    : python plot_tf_network_top15.py [plot_data.csv] [output folder]      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires : numpy, pandas, matplotlib, twinfer (package/).      Runtime: seconds."""
# %% Imports
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
# %% Settings
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "package"))     # REMINDER: replace with the pip-installed twinfer at release
from twinfer.plotting.network_plots import make_reds_blues_colormap, plot_grn

ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", HERE.parents[5]))
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "final_figure_data/hesc_data_analysis/plot_data/tf_network_top15_plot_data.csv"
OUTDIR = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "final_plots/hesc_data_analysis"; OUTDIR.mkdir(parents=True, exist_ok=True)
for f in glob.glob(str(HERE.parents[3] / "package/twinfer/plotting/assets/fonts/Arial*.ttf")): font_manager.fontManager.addfont(f)
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": ["Arial"], "font.family": "sans-serif", "mathtext.fontset": "cm"})
ORDER = ["HAND1", "MSX1", "LHX1", "TBX3", "MESP1", "ZEB2", "TCF4", "HES1", "SOX17", "PRDM1", "FOXA2", "GATA6", "MESP2", "POU5F1", "IRX3"]   # clockwise from the top
SPACING = dict(terminal_spread=0.8, terminal_angle_tolerance=1.8, reciprocal_separation=0.6, reciprocal_curve=0.3)
PW, GAP, LH, HEAD = 260, 20, 92, 2.5          # panel width, gap and legend height in pt; arrow / bar head size


# %% Functions
def colourbar(lax, x0, y0, w, h, vmax, label):
    """Draw a horizontal red-white-blue colour bar from -vmax to vmax with its end labels and ``label`` on the left."""
    cmap = make_reds_blues_colormap(-vmax, vmax); xs = np.linspace(x0, x0 + w, 61)
    for u, v in zip(xs[:-1], xs[1:]): lax.add_patch(plt.Rectangle((u, y0), v - u, h, fc=cmap((u - x0) / w), ec="none"))
    lax.add_patch(plt.Rectangle((x0, y0), w, h, fc="none", ec="black", lw=0.5))
    for xv, t in [(x0, f"-{vmax:.1f}"), (x0 + w / 2, "0"), (x0 + w, f"{vmax:.1f}")]: lax.text(xv, y0 - 2, t, ha="center", va="top", fontsize=6)
    lax.text(x0 - 5, y0 + h / 2, label, ha="right", va="center", fontsize=6)


# %% Run
A = pd.read_csv(CSV)
K = len(ORDER); assert set(ORDER) == set(A.x) | set(A.y)
idx = {g: i for i, g in enumerate(ORDER)}; ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, K, endpoint=False)
pos = {i: np.array([0.5 + 0.34 * np.cos(a), 0.5 + 0.34 * np.sin(a)]) for i, a in enumerate(ang)}
W, H = 2 * PW + GAP, PW + LH
fig = plt.figure(figsize=(W / 72, H / 72))
S, TE = A[A.pass_stage1_15h], A[A.twinfer_edge]
vco, vtw = float(np.ceil(S.s15_rho.abs().max() * 10) / 10), float(np.ceil(TE.tw15_z_rho_Delta.abs().max()))
for k, mode in enumerate(["coexpression", "twinfer"]):
    x0 = k * (PW + GAP); ax = fig.add_axes([x0 / W, LH / H, PW / W, PW / H])
    m = np.zeros((K, K)); undirected, edge_style = set(), {}
    for p in (S if mode == "coexpression" else TE).itertuples():
        i, j = idx[p.x], idx[p.y]
        if mode == "coexpression":
            m[i, j] = p.s15_rho; undirected.add((i, j)); continue
        z = p.tw15_z_rho_Delta; edges = []
        if p.call_fw: m[i, j] = z; edges.append((i, j))
        if p.call_rv: m[j, i] = z; edges.append((j, i))
        if not edges: m[i, j] = z; undirected.add((i, j)); edges = [(i, j)]
        if p.shared:
            for e in edges: edge_style[e] = "--"
    vmax = vco if mode == "coexpression" else vtw
    nr = 0.022 * 10 / K * PW / 230
    plot_grn(m, **SPACING, node_labels=[""] * K, ax=ax, show_colorbar=False, fixed_pos=pos, vmin=-vmax, vmax=vmax, font_size=4, label_font_size=6,
             node_radius=nr, figsize=(8 * HEAD * 0.022 / nr,) * 2, edge_linewidth=0.8, node_edge_width=0.4, label_distance=1.4, label_anchored=True, label_fontweight="normal",
             label_halo=False, edge_halo=False, terminal_depth_step=0.0, undirected_edges=undirected, edge_styles=edge_style)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_facecolor("none")
    for t, a in zip(ORDER, ang):
        c, s = np.cos(a), np.sin(a); xx, yy = 0.5 + 0.34 * c, 0.5 + 0.34 * s
        ax.text(xx + 0.05 * c, yy + 0.05 * s, t, ha="left" if c > 0.25 else "right" if c < -0.25 else "center", va="center", fontsize=8, zorder=7)
    lax = fig.add_axes([x0 / W, 0, PW / W, LH / H]); lax.axis("off"); lax.set_xlim(0, PW); lax.set_ylim(0, LH); lax.set_facecolor("none")
    if mode == "coexpression":
        colourbar(lax, 120, LH - 12, 90, 7, vmax, "Spearman $\\rho$ (15 h)")   # over all cells, also those of single-cell clones: no hat
        lax.plot([30, 48], [44, 44], color="0.3", lw=0.8); lax.text(54, 44, "co-expressed pair ($|z_\\rho| \\geq$ 3.05)", va="center", fontsize=6)
        lax.text(54, 31, "blue: positive;  red: negative", va="center", fontsize=6)
    else:
        colourbar(lax, 120, LH - 12, 90, 7, vmax, "$z_{\\hat{\\rho}_\\Delta}$ (15 h)")
        for row, (ls, txt) in enumerate([("-", "solid: $|z_{\\hat{\\rho}_\\Delta}|$ > 1.96, $z_{\\hat{\\rho}_s}$ not significant"),
                                         ("--", "dashed: $|z_{\\hat{\\rho}_\\Delta}|$ > 1.96 and $z_{\\hat{\\rho}_s}$ significant (BH $q \\leq$ 0.05)")]):
            yy = 57 - 13 * row; lax.plot([30, 48], [yy, yy], ls=ls, color="0.3", lw=0.8); lax.text(54, yy, txt, va="center", fontsize=6)
for o in fig.findobj():
    if hasattr(o, "set_clip_on"): o.set_clip_on(False)
fig.savefig(OUTDIR / "tf_network_top15.pdf", transparent=True)
fig.savefig(OUTDIR / "tf_network_top15.png", dpi=250, facecolor="white")
print("wrote", OUTDIR / "tf_network_top15.pdf", "| co-expression edges", len(S), "| TwINFER edges", len(TE))
