#!/usr/bin/env python3
"""GRNBoost2 and GENIE3 networks of the 15 most co-expressed TFs (hPSC endoderm), laid out like tf_network_top15.

Figure   : final_plots/hpsc_data_analysis/tf_network_top15_grnboost2_genie3.pdf and .png (Arial, fonttype 42, no clips, transparent).
           Left GRNBoost2, right GENIE3: all 105 TF pairs, no threshold (a pair with importance 0 in both directions has no edge); one arrow per pair, from the method's regulator to its target (the larger of the
           two directions); colour = the method's edge weight (importance / total importance into the target), each panel with its own scale; heavier edges on top.
           No sign of regulation.
Input    : plot data csv written by analysis_code/tf_network_top15_methods.py; the circle order is the layout below; no analysis happens here.
Usage    : python plot_tf_network_top15_methods.py [plot_data.csv] [output folder]      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires : numpy, pandas, matplotlib, twinfer (package/).      Runtime: seconds."""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
from matplotlib import font_manager
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "package"))     # REMINDER: replace with the pip-installed twinfer at release
from twinfer.plotting.network_plots import plot_grn

ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", HERE.parents[5]))
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "final_figure_data/hpsc_data_analysis/plot_data/tf_network_top15_methods_plot_data.csv"
OUTDIR = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "final_plots/hpsc_data_analysis"; OUTDIR.mkdir(parents=True, exist_ok=True)
for f in glob.glob(str(HERE.parents[3] / "package/twinfer/plotting/assets/fonts/Arial*.ttf")): font_manager.fontManager.addfont(f)
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42, "font.sans-serif": ["Arial"], "font.family": "sans-serif", "mathtext.fontset": "cm"})
ORDER = ["HAND1", "MSX1", "LHX1", "TBX3", "MESP1", "ZEB2", "TCF4", "HES1", "SOX17", "PRDM1", "FOXA2", "GATA6", "MESP2", "POU5F1", "IRX3"]   # clockwise from the top
# [2026-12-04 replaced: less clutter where several edges meet one node - smaller heads, ends spread further, white halo under edges, thinner lines]
# SPACING = dict(terminal_spread=0.8, terminal_angle_tolerance=1.8, reciprocal_separation=0.6, reciprocal_curve=0.3)
SPACING = dict(terminal_spread=1.4, terminal_angle_tolerance=2.4, reciprocal_separation=0.6, reciprocal_curve=0.3)
PW, GAP, LH, HEAD = 260, 20, 92, 1.35         # panel width, gap and legend height in pt; arrow / bar head size


# one hue, light to dark: the weight has no sign (red / blue stay reserved for repression / activation)
WEIGHT_CMAP = LinearSegmentedColormap.from_list("weight", plt.get_cmap("Purples")(np.linspace(0.15, 1.0, 256)))


def colourbar(lax, x0, y0, w, h, vmin, vmax, label):
    xs = np.linspace(x0, x0 + w, 61)
    for u, v in zip(xs[:-1], xs[1:]): lax.add_patch(plt.Rectangle((u, y0), v - u, h, fc=WEIGHT_CMAP((u - x0) / w), ec="none"))
    lax.add_patch(plt.Rectangle((x0, y0), w, h, fc="none", ec="black", lw=0.5))
    for xv, t in [(x0, f"{vmin:.3f}"), (x0 + w, f"{vmax:.3f}")]: lax.text(xv, y0 - 2, t, ha="center", va="top", fontsize=6)
    lax.text(x0 - 5, y0 + h / 2, label, ha="right", va="center", fontsize=6)


A = pd.read_csv(CSV)
K = len(ORDER); assert set(ORDER) == set(A.x) | set(A.y)
idx = {g: i for i, g in enumerate(ORDER)}; ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, K, endpoint=False)
pos = {i: np.array([0.5 + 0.34 * np.cos(a), 0.5 + 0.34 * np.sin(a)]) for i, a in enumerate(ang)}
LH = 66
W, H = 2 * PW + GAP, PW + LH
fig = plt.figure(figsize=(W / 72, H / 72))
from_colour = lambda c: tuple(np.round(to_rgba(c), 4))
for k, method in enumerate(["GRNBoost2", "GENIE3"]):
    # [2026-12-04 replaced: no threshold - every pair is drawn; was the top pairs only]
    # E = A[(A.method == method) & A.edge]
    E = A[A.method == method].sort_values("score")
    x0 = k * (PW + GAP); ax = fig.add_axes([x0 / W, LH / H, PW / W, PW / H])
    m = np.zeros((K, K))
    lo, hi = float(np.floor(E.score.min() * 1000) / 1000), float(np.ceil(E.score.max() * 1000) / 1000)
    norm = Normalize(lo, hi); colours = {}
    for p in E.itertuples():
        e = (idx[p.regulator], idx[p.target]); m[e] = p.score; colours[e] = WEIGHT_CMAP(norm(p.score))
    nr = 0.022 * 10 / K * PW / 230
    plot_grn(m, **SPACING, node_labels=[""] * K, ax=ax, show_colorbar=False, fixed_pos=pos, vmin=-hi, vmax=hi, edge_colors=colours, font_size=4, label_font_size=6,
             node_radius=nr, figsize=(8 * HEAD * 0.022 / nr,) * 2, edge_linewidth=0.7, node_edge_width=0.4, label_distance=1.4, label_anchored=True, label_fontweight="normal",
             label_halo=False, edge_halo=False, terminal_depth_step=0.0)
    # heavier edges on top: raise every artist drawn in an edge's colour by the rank of its weight
    order = {from_colour(colours[(idx[p.regulator], idx[p.target])]): n for n, p in enumerate(E.itertuples())}
    raised = 0
    for art in list(ax.lines) + list(ax.patches):
        for get in ("get_color", "get_facecolor", "get_edgecolor"):
            if hasattr(art, get):
                key = from_colour(getattr(art, get)())
                if key in order:
                    art.set_zorder(4.0 + 0.9 * order[key] / len(E)); raised += 1; break
    assert raised >= len(E), (method, raised)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_facecolor("none")
    for t, a in zip(ORDER, ang):
        c, s = np.cos(a), np.sin(a); xx, yy = 0.5 + 0.34 * c, 0.5 + 0.34 * s
        ax.text(xx + 0.05 * c, yy + 0.05 * s, t, ha="left" if c > 0.25 else "right" if c < -0.25 else "center", va="center", fontsize=8, zorder=7)
    lax = fig.add_axes([x0 / W, 0, PW / W, LH / H]); lax.axis("off"); lax.set_xlim(0, PW); lax.set_ylim(0, LH); lax.set_facecolor("none")
    lax.text(PW / 2, LH - 8, (f"{method}: all {len(E)} TF pairs" if (E.score > 0).all() else f"{method}: all {int((E.score > 0).sum())} of {len(E)} TF pairs with a weight"), ha="center", va="center", fontsize=8)
    colourbar(lax, 120, LH - 28, 90, 7, lo, hi, "edge weight")
    lax.text(PW / 2, 14, "arrow: regulator to target; weight: share of the target's total importance", ha="center", va="center", fontsize=6)
for o in fig.findobj():
    if hasattr(o, "set_clip_on"): o.set_clip_on(False)
fig.savefig(OUTDIR / "tf_network_top15_grnboost2_genie3.pdf", transparent=True)
fig.savefig(OUTDIR / "tf_network_top15_grnboost2_genie3.png", dpi=250, facecolor="white")
print("wrote", OUTDIR / "tf_network_top15_grnboost2_genie3.pdf", "| edges per method", int(len(A) / 2))
