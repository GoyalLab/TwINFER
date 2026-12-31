"""Table of delta rho = rho - Q with h floored at 0 in Q:
    Q_floored = rho_s + rho_Delta sqrt((1 - max(h_x, 0))(1 - max(h_y, 0)))

rho, rho_s, rho_Delta, h_x, h_y, sigma_rho are the stored per-pair values (rho = Spearman over twin cells, each
cell once; rho_s, rho_Delta, h over every within-group sister pair; sigma_rho = package null SD with h floored).
Only Q changes. The unfloored columns are recomputed here too and must equal delta_rho_unfloored_h.csv.

Reads plot_data_rho_minus_Q.csv.gz (FM01, FM06, hESC), more_<dataset>_pairs.csv.gz and
delta_rho_unfloored_h.csv from
    $TWINFER_PROJECT_ROOT/analysis_data/coexpression_decomposition_identity_check;
writes coexpression_decomposition_identity_check.csv to
    $TWINFER_PROJECT_ROOT/final_figure_data/supplementary_analysis/coexpression_decomposition_identity_check/analysis_data.

Run: export TWINFER_PROJECT_ROOT=<project folder> (or source env.sh), then
     python3 check_coexpression_decomposition_identity.py"""

import os
import sys
import numpy as np
import pandas as pd

PROJECT = os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit(
    "TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"
)
# inputs (per-pair values)
D = f"{PROJECT}/analysis_data/coexpression_decomposition_identity_check"
# the table
OUT = f"{PROJECT}/final_figure_data/supplementary_analysis/coexpression_decomposition_identity_check/analysis_data"
os.makedirs(OUT, exist_ok=True)
COLS = ["rho", "rho_s", "rho_Delta", "h_x", "h_y", "sigma_rho"]
P = pd.read_csv(f"{D}/plot_data_rho_minus_Q.csv.gz", usecols=["dataset"] + COLS)
# the input file has the former name
P["dataset"] = P.dataset.str.replace("hPSC", "hESC")
src = [(d, g[COLS].reset_index(drop=True)) for d, g in P.groupby("dataset", sort=False)]
for d in [
    "LARRY_d2",
    "LARRY_d4",
    "LARRY_d6",
    "CellTag_d2",
    "CellTag_d4",
    "Watermelon_naive",
    "Watermelon_lag",
    "Watermelon_late",
    "PeTrace_E9.5",
    "SpaceBar",
    "DTT_E13.5",
]:
    src.append((d, pd.read_csv(f"{D}/more_{d}_pairs.csv.gz", usecols=COLS)))
# dataset names of the input files -> names in the table
NAMES = {
    "FM01": "melanoma_treated_FM01",
    "FM06": "melanoma_untreated_FM06",
    "LARRY_d2": "mouse_LSK_LARRY_d2",
    "LARRY_d4": "mouse_LSK_LARRY_d4",
    "LARRY_d6": "mouse_LSK_LARRY_d6",
    "CellTag_d2": "mouse_LSK_CellTag_d2",
    "CellTag_d4": "mouse_LSK_CellTag_d4",
    "Watermelon_naive": "breast_cancer_Watermelon_naive",
    "PeTrace_E9.5": "mouse_embryo_PEtracer_E9.5",
    "DTT_E13.5": "mouse_embryo_DTT_E13.5",
    "SpaceBar": "melanoma_xenograft_SpaceBar",
    "Watermelon_lag": "breast_cancer_Watermelon_lag",
    "Watermelon_late": "breast_cancer_Watermelon_late",
}
src = [(NAMES.get(d, d), t) for d, t in src]

for d, t in src:
    t["gap_unfloored"] = t.rho - (t.rho_s + t.rho_Delta * np.sqrt((1 - t.h_x) * (1 - t.h_y)))
    t["gap_floored"] = t.rho - (
        t.rho_s + t.rho_Delta * np.sqrt((1 - t.h_x.clip(lower=0)) * (1 - t.h_y.clip(lower=0)))
    )
    t["any_h_negative"] = (t.h_x < 0) | (t.h_y < 0)


def row(name, X, nds):
    """Summary of delta rho over the gene pairs X, with h floored at 0 and as estimated (nds = number of
    datasets in X)."""
    out = dict(
        dataset=name,
        n_datasets=nds,
        n_gene_pairs=len(X),
        frac_pairs_with_h_below_0=X.any_h_negative.mean(),
        median_sigma_rho=X.sigma_rho.median(),
    )
    for lab in ("floored", "unfloored"):
        g = X[f"gap_{lab}"]
        z = g / X.sigma_rho
        a, za = g.abs(), z.abs()
        out.update(
            {
                f"mean_{lab}": g.mean(),
                f"sd_{lab}": g.std(),
                f"median_{lab}": g.median(),
                f"mean_in_SE_{lab}": z.mean(),
                f"sd_in_SE_{lab}": z.std(),
                f"abs_p5_{lab}": a.quantile(0.05),
                f"abs_p50_{lab}": a.median(),
                f"abs_p95_{lab}": a.quantile(0.95),
                f"abs_in_SE_p50_{lab}": za.median(),
                f"abs_in_SE_p95_{lab}": za.quantile(0.95),
                f"summary_{lab}": f"{g.mean():.3f} +- {g.std():.3f}",
                f"summary_in_SE_{lab}": f"{z.mean():.1f} +- {z.std():.1f}",
            }
        )
    return out


rows = [row(d, t, 1) for d, t in src]
names = [d for d, _ in src]
for lab, keep in (
    ("POOLED all datasets", names),
    ("POOLED all except DTT", [d for d in names if d != "mouse_embryo_DTT_E13.5"]),
    ("POOLED all except SpaceBar", [d for d in names if d != "melanoma_xenograft_SpaceBar"]),
    (
        "POOLED all except DTT and SpaceBar",
        [d for d in names if d not in ("mouse_embryo_DTT_E13.5", "melanoma_xenograft_SpaceBar")],
    ),
):
    rows.append(row(lab, pd.concat([t for d, t in src if d in keep]), len(keep)))


# equal weight per dataset, two versions:
#   "equal weight (n each)": a random n pairs of every dataset (n = smallest dataset of the set, seed 20261128),
#                            then pooled as above.
#   "equal weight (1/n_d)": no draw, every pair weighted 1 / (pairs of its dataset); weighted mean and SD
#                           (weights summing to 1, no ddof).
def weighted_row(name, parts):
    """Weighted mean and SD of delta rho over several datasets, every dataset with the same total weight."""
    X = pd.concat([t.assign(w=1.0 / len(t)) for t in parts])
    w = X.w / X.w.sum()
    out = dict(
        dataset=name,
        n_datasets=len(parts),
        n_gene_pairs=len(X),
        frac_pairs_with_h_below_0=(w * X.any_h_negative).sum(),
        median_sigma_rho=np.nan,
    )
    for lab in ("floored", "unfloored"):
        g = X[f"gap_{lab}"]
        z = g / X.sigma_rho
        m, s = (w * g).sum(), np.sqrt((w * (g - (w * g).sum()) ** 2).sum())
        mz, sz = (w * z).sum(), np.sqrt((w * (z - (w * z).sum()) ** 2).sum())
        out.update(
            {
                f"mean_{lab}": m,
                f"sd_{lab}": s,
                f"mean_in_SE_{lab}": mz,
                f"sd_in_SE_{lab}": sz,
                f"summary_{lab}": f"{m:.3f} +- {s:.3f}",
                f"summary_in_SE_{lab}": f"{mz:.1f} +- {sz:.1f}",
            }
        )
    return out


rng = np.random.default_rng(20261128)
for lab, keep in (
    ("all datasets", names),
    ("all except DTT", [d for d in names if d != "mouse_embryo_DTT_E13.5"]),
    ("all except SpaceBar", [d for d in names if d != "melanoma_xenograft_SpaceBar"]),
    (
        "all except DTT and SpaceBar",
        [d for d in names if d not in ("mouse_embryo_DTT_E13.5", "melanoma_xenograft_SpaceBar")],
    ),
):
    parts = [t for d, t in src if d in keep]
    n = min(len(t) for t in parts)
    rows.append(
        row(
            f"EQUAL WEIGHT ({n} each) {lab}",
            pd.concat([t.iloc[rng.choice(len(t), n, replace=False)] for t in parts]),
            len(keep),
        )
    )
    rows.append(weighted_row(f"EQUAL WEIGHT (1/n_d) {lab}", parts))
R = pd.DataFrame(rows)

# check: the unfloored columns must equal the stored table
old = pd.read_csv(f"{D}/delta_rho_unfloored_h.csv")
for a, b in (
    ("mean_unfloored", "mean_delta_rho"),
    ("sd_unfloored", "sd_delta_rho"),
    ("mean_in_SE_unfloored", "mean_delta_rho_in_SE"),
):
    assert np.allclose(R[a].to_numpy()[: len(old)], old[b].to_numpy(), rtol=1e-6, atol=1e-12), a
R.to_csv(f"{OUT}/coexpression_decomposition_identity_check.csv", index=False)
pd.set_option("display.width", 250)
print(
    R[
        [
            "dataset",
            "n_gene_pairs",
            "frac_pairs_with_h_below_0",
            "summary_floored",
            "summary_in_SE_floored",
            "abs_p50_floored",
            "abs_p95_floored",
            "abs_in_SE_p50_floored",
            "abs_in_SE_p95_floored",
            "summary_unfloored",
        ]
    ].to_string(index=False)
)
