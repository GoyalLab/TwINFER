"""Top-100 TF-target tables with the melanoma figure's filters (build_pair_lists.py), from the lists of every
TF-gene pair (score_all_tf_gene_pairs.py).

q-values and scenarios are read from the lists: their BH includes CENPA, which the lists do not report as a TF.
Order: BH of z_rho over all pairs of the dataset (Stage I, q <= 0.05); BH of z_rho_s and z_rho_Delta over
Stage I pairs; then regulators without CENPA, and non-TF targets without exclusion_list_B / MALAT1 / NEAT1 /
XIST / FIRRE / MT-*.
Mouse symbols are upper-cased to match the human lists. Ties: |z| to 9 decimals, then TF, gene.
Genes that the data has under another name than the two lists: gene_names_to_match.csv (match_gene_names.py).
Usage: python top100_figure_filters.py DATASET [DATA_FOLDER [NAMES.csv]]   (default: the final folders)"""

import json
import os
import sys
import numpy as np
import pandas as pd
from real_data_loaders import GENOME

ROOT = os.environ["TWINFER_PROJECT_ROOT"]
ds = sys.argv[1]
FIG = f"{ROOT}/final_figure_data/real_data_analysis_and_melanoma"
SUP = (
    sys.argv[2]
    if len(sys.argv) > 2
    else f"{ROOT}/final_figure_data/supplementary_analysis/top_pair_z_scores/analysis_data"
)
names = sys.argv[3] if len(sys.argv) > 3 else f"{FIG}/input_folder/gene_names_to_match.csv"
src = f"{SUP}/all_tf_gene_pairs/{ds}/all_tf_gene_pairs.csv.gz"
Z = ["z_rho", "z_rho_s", "z_rho_Delta"]
T = pd.concat(
    [
        c.astype({"TF": str, "gene": str})
        for c in pd.read_csv(
            src,
            usecols=["TF", "gene", "p_rho_Delta", "q_rho", "q_rho_s", "q_rho_Delta", "inference_scenario"] + Z,
            keep_default_na=True,
            chunksize=1_000_000,
        )
    ],
    ignore_index=True,
)
T["TF"], T["gene"] = T.TF.astype("category"), T.gene.astype("category")
q, qs, qd, sc = (T[c].to_numpy() for c in ("q_rho", "q_rho_s", "q_rho_Delta", "inference_scenario"))
st = q <= 0.05
lam = {l.strip() for l in open(f"{FIG}/input_folder/TF_names_v_1.01.txt") if l.strip()}
exc = set(json.load(open(f"{FIG}/input_folder/exclusion_list_B.json"))["_union_all"])
N = pd.read_csv(names)
N = N[N.species == ("mouse" if GENOME.get(ds, "hg38") == "mm10" else "human")]
lam |= set(N.gene[N.use == "TF"])
exc |= set(N.gene[N.use == "excluded target"])


def flag(col, f):
    """Apply a test to the upper-case gene names of a column; one True or False per row."""
    return np.array([f(c.upper()) for c in T[col].cat.categories])[T[col].cat.codes]


reg = flag("TF", lambda s: s in lam and s != "CENPA")
bad = flag(
    "gene",
    lambda s: (s not in lam or s == "CENPA")
    and (s in exc or s in {"MALAT1", "NEAT1", "XIST", "FIRRE"} or s.startswith("MT-")),
)
idx = np.flatnonzero(st & reg & ~bad)
L = T.iloc[idx]
tf, ge = L.TF.astype(str).to_numpy(), L.gene.astype(str).to_numpy()
tops = {z: idx[np.lexsort((ge, tf, -L[z].abs().round(9).to_numpy()))[:100]] for z in Z}
need = np.unique(np.concatenate(list(tops.values())))
full, a = [], 0
for c in pd.read_csv(src, chunksize=1_000_000):  # all columns, only the rows needed
    full.append(c.loc[c.index.isin(need)])
    a += len(c)
full = pd.concat(full)
assert a == len(T) and len(full) == len(need)
full = full.drop(
    columns=[c for c in ("q_rho", "q_rho_s", "q_rho_Delta", "stage1", "inference_scenario") if c in full]
)
full = full.assign(
    q_rho=q[full.index], q_rho_s=qs[full.index], q_rho_Delta=qd[full.index], inference_scenario=sc[full.index]
)
R = pd.concat(
    [full.loc[i].assign(ranked_by=z, rank=np.arange(1, len(i) + 1)) for z, i in tops.items()],
    ignore_index=True,
)
cnt = dict(
    dataset=ds,
    chip_filter=False,
    candidate_pairs=len(T),
    stage1_pairs=int(st.sum()),
    stage1_after_TF_filter=int((st & reg).sum()),
    listed_pairs=len(idx),
)
R = R.assign(dataset=ds, chip_filter=cnt["chip_filter"], candidate_pairs=len(T), listed_pairs=len(idx))
cols = (
    ["dataset", "chip_filter", "ranked_by", "rank", "TF", "gene", "rho", "rho_s", "rho_Delta", "h_x", "h_y"]
    + Z
    + [
        "n_eff",
        "p_rho_Delta",
        "q_rho",
        "q_rho_s",
        "q_rho_Delta",
        "inference_scenario",
        "candidate_pairs",
        "listed_pairs",
    ]
)
out = f"{SUP}/top100_tables_figure_filters/without_chip"
os.makedirs(out, exist_ok=True)
R[cols].to_csv(f"{out}/top100_{ds}.csv", index=False)
json.dump(cnt, open(f"{out}/counts_{ds}.json", "w"))
print(cnt, {z: len(i) for z, i in tops.items()}, flush=True)
