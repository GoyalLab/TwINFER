#!/usr/bin/env python3
"""Venn diagram of the top-1000 co-expression, shared and unshared TF-target pair lists, vemurafenib-treated and untreated melanoma (Figure 5).

Figure   : real_data_analysis_and_melanoma (Figure 5).
Produces : venn_top1000_fm01_fm06_160pt_zrho_v3_common_genefilter_pct.pdf (+ .png), 160 pt wide. Two area-proportional three-circle Venn
           diagrams side by side (vemurafenib-treated, untreated): co-expression |z_rho| (blue), shared |z_rho_s| (orange), unshared
           |z_rho_Delta| (yellow). Every circle is one list of 1000 pairs, so the label of a region is its pairs as % of one list; no outlines.
Input    : plot_data/melanoma_venn_regions.csv (analysis_code/melanoma_tf_enrichment_gsea/build_pair_lists.py): columns dataset, region
           (in co-expression, shared, unshared as 0/1, e.g. "110"), pairs. No analysis is done here; the circle layout is fitted to the counts.
Layout   : circle areas proportional to the list sizes; the three centre distances are fitted (least squares on a grid, Nelder-Mead) so that the
           seven region areas approach the pair counts; each label sits at the innermost point of its region.
Style    : Illustrator-editable (Arial + Computer Modern math, fonttype 42, no clips/masks, transparent PDF).
Usage    : python plot_melanoma_venn.py [--plot-data-dir DIR] [--out-dir DIR]
Requires : matplotlib, numpy, pandas, scipy.
"""
# %% Imports
import sys
import argparse
import os
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize

matplotlib.use("Agg")
# %% Settings
FONT_DIR = pathlib.Path(__file__).resolve().parents[3] / "package" / "twinfer" / "plotting" / "assets" / "fonts"   # Arial shipped with the package
for font_file in fm.findSystemFonts(fontpaths=[str(FONT_DIR)]):
    fm.fontManager.addfont(font_file)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["Arial"],
                     "mathtext.fontset": "cm", "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "font.size": 8})

ROOT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
N = 1000                                                  # pairs per list
PANELS = (("FM01", "vemurafenib-treated"), ("FM06", "untreated"))
COL = ["#2b83ba", "#fdae61", "#ffffbf"]                   # circle fill: co-expression, shared, unshared (order of the region code)
TXT = ["#2b83ba", "#fdae61", "#c4b100"]                   # key text colours (darker yellow so that it is readable)
NAMES = [r"co-expression ($|z_{\rho}|$)", r"shared ($|z_{\rho_{s}}|$)", r"unshared ($|z_{\rho_{\Delta}}|$)"]
WPT, GAP, KEY_SIZE = 160.0, 0.25, 8.6                     # figure width (pt), gap between the panels (data units), key text size (pt)
CODES = ["100", "010", "001", "110", "101", "011", "111"]


# %% Functions
def prop_layout(sizes, cnt, u=0.0962):
    """Area-proportional 3-set layout: circle i has area sizes[i] * u; the centres are fitted so that the 7 region areas approach cnt * u
    (least squares on a grid). Returns centres, radii, region label points and the achieved region sizes (in pairs)."""
    r = np.sqrt(np.array(sizes, float) * u / np.pi)
    tgt = np.array([cnt.get(c, 0) for c in CODES], float)

    def lens(r1, r2, d):
        """Area of the overlap of two circles of radii r1 and r2 whose centres are d apart."""
        if d >= r1 + r2:
            return 0.0
        if d <= abs(r1 - r2):
            return np.pi * min(r1, r2) ** 2
        a1 = np.arccos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1))
        a2 = np.arccos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
        return r1 * r1 * (a1 - np.sin(2 * a1) / 2) + r2 * r2 * (a2 - np.sin(2 * a2) / 2)

    def d_for(i, j, inter):                               # centre distance whose lens area holds `inter` pairs
        """Centre distance of circles i and j whose overlap holds ``inter`` pairs (bisection)."""
        if inter <= 0:
            return r[i] + r[j] + 0.25
        lo, hi = abs(r[i] - r[j]), r[i] + r[j]
        for _ in range(60):
            mid = (lo + hi) / 2
            if lens(r[i], r[j], mid) > inter * u:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    c = {k: cnt.get(k, 0) for k in CODES}
    d0 = [d_for(0, 1, c["110"] + c["111"]), d_for(0, 2, c["101"] + c["111"]), d_for(1, 2, c["011"] + c["111"])]

    def centres(d):
        """Centres of the three circles from the three centre distances."""
        d12, d13, d23 = d
        x3 = (d13 ** 2 - d23 ** 2 + d12 ** 2) / (2 * d12)
        return np.array([[0.0, 0.0], [d12, 0.0], [x3, -np.sqrt(max(d13 ** 2 - x3 ** 2, 0.0))]])

    g = np.arange(-5.0, 5.0, 0.03)
    X, Y = np.meshgrid(g, g)
    cell = 0.03 ** 2

    def masks(C):
        """Boolean masks of the seven Venn regions on the pixel grid for circle centres C."""
        m = [((X - C[i, 0]) ** 2 + (Y - C[i, 1]) ** 2) <= r[i] ** 2 for i in range(3)]
        return {"100": m[0] & ~m[1] & ~m[2], "010": m[1] & ~m[0] & ~m[2], "001": m[2] & ~m[0] & ~m[1], "110": m[0] & m[1] & ~m[2],
                "101": m[0] & m[2] & ~m[1], "011": m[1] & m[2] & ~m[0], "111": m[0] & m[1] & m[2]}

    def err(d):
        """Squared error between the pixel areas of the seven regions and their pair counts for the three centre distances d."""
        d = np.maximum(d, 0.05)
        if d[0] + 1e-6 < abs(d[1] - d[2]) or d[0] > d[1] + d[2]:
            return 1e6
        M = masks(centres(d))
        return float(sum((M[k].sum() * cell / u - t) ** 2 for k, t in zip(CODES, tgt)))

    best = minimize(err, d0, method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 400})
    C = centres(np.maximum(best.x, 0.05))
    M = masks(C)
    ach = {k: float(M[k].sum() * cell / u) for k in CODES}

    def inner(mask, xs, ys):                              # innermost point of a region
        """Innermost point of a region (largest distance to its border), used to place its label."""
        d = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        j = np.unravel_index(np.argmax(d), d.shape)
        return (float(xs[j]), float(ys[j]))

    anch, gf = {}, np.arange(-5.0, 5.0, 0.004)
    for k in CODES:
        mem = [i for i, ch in enumerate(k) if ch == "1"]
        non = [i for i, ch in enumerate(k) if ch == "0"]
        if M[k].sum() >= 3:
            anch[k] = inner(M[k], X, Y)
            continue
        if len(mem) >= 2:                                 # tiny region: fine grid inside the member circles' overlap, outside the others
            x0_, x1_ = max(C[i, 0] - r[i] for i in mem), min(C[i, 0] + r[i] for i in mem)
            y0_, y1_ = max(C[i, 1] - r[i] for i in mem), min(C[i, 1] + r[i] for i in mem)
            if x0_ < x1_ and y0_ < y1_:
                fx, fy = np.meshgrid(gf[(gf >= x0_) & (gf <= x1_)], gf[(gf >= y0_) & (gf <= y1_)])
                ins = np.ones(fx.shape, bool)
                for i in mem:
                    ins &= ((fx - C[i, 0]) ** 2 + (fy - C[i, 1]) ** 2) <= r[i] ** 2
                if ins.any():
                    out = ins.copy()
                    for i in non:
                        out &= ((fx - C[i, 0]) ** 2 + (fy - C[i, 1]) ** 2) > r[i] ** 2
                    if out.any():
                        anch[k] = inner(out, fx, fy)
                        continue
                    sc = np.min([np.hypot(fx - C[i, 0], fy - C[i, 1]) - r[i] for i in non], axis=0) if non else np.zeros(fx.shape)
                    sc = np.where(ins, sc, -np.inf)
                    j = np.unravel_index(np.argmax(sc), sc.shape)
                    anch[k] = (float(fx[j]), float(fy[j]))
                    continue
            cen = C[mem].mean(0)
            anch[k] = (float(cen[0]), float(cen[1]))
            continue
        v = C[mem[0]] - C.mean(0)
        cen = C[mem[0]] + r[mem[0]] * 0.6 * v / np.hypot(*v)
        anch[k] = (float(cen[0]), float(cen[1]))
    return C, r, anch, ach


# %% Main
if __name__ == "__main__":
    figure_data = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma")
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-data-dir", default=os.path.join(figure_data, "plot_data"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "final_plots", "real_data_analysis_and_melanoma", "tf_enrichment_fm01_fm06"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    regions = pd.read_csv(os.path.join(args.plot_data_dir, "melanoma_venn_regions.csv"), dtype={"region": str})

    panels = []
    for ds, label in PANELS:
        cnt = {r.region: int(r.pairs) for r in regions[regions.dataset == ds].itertuples() if r.pairs > 0}
        s = 100.0 / N                                     # the layout grid is sized for lists of ~100: fit on counts scaled to 100, scale back
        C, R, anch, ach = prop_layout([N * s] * 3, {k: v * s for k, v in cnt.items()})
        print(ds, "achieved region sizes", {k: round(v / s, 1) for k, v in ach.items()}, "target", {k: cnt.get(k, 0) for k in ach})
        panels.append((label, C, R, anch, cnt))

    off_x, shifts = 0.0, []                               # both panels on one axes, side by side
    for k, (label, C, R, anch, cnt) in enumerate(panels):
        lo, hi = (C[:, 0] - R).min(), (C[:, 0] + R).max()
        cy = ((C[:, 1] - R).min() + (C[:, 1] + R).max()) / 2
        if k:
            off_x += GAP
        shifts.append((off_x - lo, -cy, off_x + (hi - lo) / 2))
        off_x += hi - lo
    W = off_x
    HT = 1.15 * max((C[:, 1] + R).max() - (C[:, 1] - R).min() for _, C, R, _, _ in panels)
    fig = plt.figure(figsize=(WPT / 72, 1.9))
    ax = fig.add_axes([0, 0.34, 1, 0.66])
    ax.set_xlim(0, W)
    ax.set_ylim(-HT / 2 - 0.1, HT / 2 + 0.55)
    ax.set_aspect("equal")
    ax.axis("off")
    for (label, C, R, anch, cnt), (sx, sy, cx) in zip(panels, shifts):
        for i in range(3):
            ax.add_patch(plt.Circle((C[i, 0] + sx, C[i, 1] + sy), R[i], facecolor=COL[i], alpha=0.6, edgecolor="none", lw=0))
        for k, (x, y) in anch.items():
            if cnt.get(k, 0) > 0:
                pct = 100 * cnt[k] / N
                ax.text(x + sx, y + sy, f"{pct:.0f}%" if pct >= 1 else f"{pct:.1f}%", ha="center", va="center", fontsize=6)
        ax.text(cx, HT / 2 + 0.05, label, ha="center", va="bottom", fontsize=6, fontweight="bold", linespacing=1.0)
    key = fig.add_axes([0, 0, 1, 0.30])
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)
    key.axis("off")
    for i in range(3):
        key.text(0.5, 0.80 - 0.32 * i, NAMES[i], ha="center", va="center", fontsize=KEY_SIZE, color=TXT[i])
    for art in fig.findobj():
        if hasattr(art, "set_clip_on"):
            art.set_clip_on(False)
    out = os.path.join(args.out_dir, "venn_top1000_fm01_fm06_160pt_zrho_v3_common_genefilter_pct.pdf")
    fig.savefig(out, format="pdf", facecolor="none", edgecolor="none", transparent=True, bbox_inches="tight", pad_inches=0)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0)
    print("wrote", out)
