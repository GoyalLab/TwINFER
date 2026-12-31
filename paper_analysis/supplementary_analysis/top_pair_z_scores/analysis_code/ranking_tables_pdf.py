#!/usr/bin/env python3
"""PDF of the top-100 TF-target pairs of every dataset in three rankings side by side: unshared, shared,
co-expression.

Listed pairs = Stage I pairs (q_rho <= 0.05 in the list) after the filters of top100_figure_filters.py: no CENPA
(histone) as TF, no non-TF target in exclusion_list_B or MALAT1/NEAT1/XIST/FIRRE/MT-*. All listed pairs are
ranked by |z_rho_Delta| (unshared), |z_rho_s| (shared) and |rho| (co-expression);
Genes that the data has under another name than the two lists: gene_names_to_match.csv.
ties: |score| to 9 decimals, then TF, gene. The two z rankings are checked against
top100_tables_figure_filters/without_chip/top100_<DATASET>.csv.

Usage: python3 ranking_tables_pdf.py rank DATASET DATA_FOLDER [NAMES.csv]
           -> <DATA_FOLDER>/ranking_tables/without_chip/<DATASET>.csv + .json
       python3 ranking_tables_pdf.py tex  DATA_FOLDER
           -> <DATA_FOLDER>/ranking_tables/coexpression_decomposition_without_chip_SI.tex
       page = revtex4-1 reprint, one column; every table fills the text width
       then: module load texlive/2026; pdflatex (twice, longtable)
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from real_data_loaders import GENOME

ROOT = os.environ["TWINFER_PROJECT_ROOT"]
FIG = f"{ROOT}/final_figure_data/real_data_analysis_and_melanoma/input_folder"
# score -> short name of its rank column
SCORES = {"z_rho_Delta": "D", "z_rho_s": "s", "rho": "r"}
NAMES = {
    "melanoma_untreated_FM06": "Melanoma, untreated",
    "melanoma_treated_FM01": "Melanoma, vemurafenib-treated",
    "mouse_LSK_LARRY_d2": "LARRY, day 2",
    "mouse_LSK_LARRY_d4": "LARRY, day 4",
    "mouse_LSK_LARRY_d6": "LARRY, day 6",
    "hESC_0h": "hESC endoderm, 0 h",
    "hESC_15h": "hESC endoderm, 15 h",
    "mouse_LSK_CellTag_d2": "CellTag, day 2.5",
    "mouse_LSK_CellTag_d4": "CellTag, day 5",
    "t_cell_Michaels_T1": "T-cell progenitors (Michaels), day 5",
    "t_cell_Michaels_T2": "T-cell progenitors (Michaels), day 10",
    "breast_cancer_Watermelon_naive": "Watermelon, naive",
    "mouse_embryo_PEtracer_E9.5": "PEtracer, E9.5",
    "mouse_embryo_DTT_E13.5": "DTT, E13.5",
    "melanoma_xenograft_SpaceBar": "SpaceBar",
}


def rank(ds, data, names=f"{FIG}/gene_names_to_match.csv"):
    """Rank the listed pairs of one dataset by the three scores, check them against the top-100 table and save
    the top 100 of each."""
    src = f"{data}/all_tf_gene_pairs/{ds}/all_tf_gene_pairs.csv.gz"
    lam = {x.strip() for x in open(f"{FIG}/TF_names_v_1.01.txt") if x.strip()}
    exc = set(json.load(open(f"{FIG}/exclusion_list_B.json"))["_union_all"])
    N = pd.read_csv(names)
    N = N[N.species == ("mouse" if GENOME.get(ds, "hg38") == "mm10" else "human")]
    lam |= set(N.gene[N.use == "TF"])
    exc |= set(N.gene[N.use == "excluded target"])
    lam -= {"CENPA"}
    keep_tf = lambda s: s in lam
    keep_gene = lambda s: s in lam or not (
        s in exc or s in {"MALAT1", "NEAT1", "XIST", "FIRRE"} or s.startswith("MT-")
    )
    parts, n = [], 0
    for c in pd.read_csv(
        src,
        usecols=["TF", "gene", "q_rho", *SCORES],
        dtype={"TF": "category", "gene": "category"},
        chunksize=1_000_000,
    ):
        n += len(c)
        ok = (c.q_rho <= 0.05).to_numpy()
        for col, f in (("TF", keep_tf), ("gene", keep_gene)):
            ok &= np.array([f(x.upper()) for x in c[col].cat.categories])[c[col].cat.codes]
        parts.append(c.loc[ok, ["TF", "gene", *SCORES]])
    cats = {col: sorted(set().union(*(p[col].cat.categories for p in parts))) for col in ("TF", "gene")}
    T = pd.concat(
        [p.assign(**{col: p[col].cat.set_categories(cats[col]) for col in cats}) for p in parts],
        ignore_index=True,
    )
    del parts
    tf, gene = T.TF.cat.codes.to_numpy(), T.gene.cat.codes.to_numpy()  # codes are alphabetical
    counts = json.load(open(f"{data}/top100_tables_figure_filters/without_chip/counts_{ds}.json"))
    assert (n, len(T)) == (counts["candidate_pairs"], counts["listed_pairs"]), (n, len(T), counts)
    top = {}
    for s, short in SCORES.items():
        order = np.lexsort((gene, tf, -T[s].abs().round(9).to_numpy()))
        r = np.empty(len(T), dtype=np.int64)
        r[order] = np.arange(1, len(T) + 1)
        T["rank_" + short] = r
        top[s] = order[:100]
    old = pd.read_csv(f"{data}/top100_tables_figure_filters/without_chip/top100_{ds}.csv")
    out = []
    for s, i in top.items():
        t = T.iloc[i].astype({"TF": str, "gene": str})
        # same pairs in the same order as the top-100 table
        if s != "rho":
            o = old[old.ranked_by == s]
            assert (t.TF.to_numpy() == o.TF.to_numpy()).all() and (
                t.gene.to_numpy() == o.gene.to_numpy()
            ).all(), f"{ds} {s}: differs from the top-100 table"
        out.append(t.assign(ranked_by=s))
    folder = f"{data}/ranking_tables/without_chip"
    os.makedirs(folder, exist_ok=True)
    pd.concat(out).to_csv(f"{folder}/{ds}.csv", index=False)
    json.dump(counts, open(f"{folder}/{ds}.json", "w"))
    print(ds, f"{n:,} scored, {len(T):,} listed: agrees with the top-100 table", flush=True)


def tex(data):
    """Write the LaTeX file with an overview and the three rankings of every dataset."""
    esc = lambda x: str(x).replace("_", r"\_")
    folder = f"{data}/ranking_tables/without_chip"
    have = [d for d in NAMES if os.path.exists(f"{folder}/{d}.json")]
    missing = [NAMES[d] for d in NAMES if d not in have]
    cand = "Candidate pairs are every TF with every detected gene (no ChIP-seq filter)."
    L = [
        r"\documentclass[reprint,showpacs,onecolumn,letterpaper]{revtex4-1}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{mathpazo,booktabs,longtable,array}",
        r"\setlength{\parindent}{0pt}",
        r"\newcommand{\zD}{z_{\rho_\Delta}}\newcommand{\zs}{z_{\rho_s}}",
        # revtex sets longtables in \small otherwise
        r"\makeatletter\def\table@hook{\footnotesize}\makeatother",
        r"\pdfpagewidth=\paperwidth \pdfpageheight=\paperheight",
        # no table or page numbers: the pages go into the SI
        r"\begin{document}\pagestyle{empty}\thispagestyle{empty}",
        r"\setlength{\LTcapwidth}{\textwidth}",
        r"\begin{center}{\Large\bfseries Co-expression Decomposition}\\[3pt]"
        + r"Without the ChIP-seq filter\end{center}",
        r"\textbf{How to read the tables.} Each table ranks the same listed pairs "
        r"(Stage I pairs after the gene filter) three ways: \emph{unshared}, by $|\zD|$; "
        r"\emph{shared}, by $|\zs|$; \emph{co-expression}, by $|\hat\rho|$ over the cells "
        r"of clones with at least two cells. ``Other ranks'' gives the pair's rank in the other two lists "
        r"($\Delta$ = unshared, s = shared, $\rho$ = co-expression). "
        + cand
        + r" TFs and genes are detected in at least 5\,\% of these cells."
        + (" Not included yet: " + ", ".join(missing) + "." if missing else ""),
        r"\medskip",
        "",
        r"\noindent\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrll@{}}"
        r"\toprule System & Scored pairs & Listed pairs & $|\zD|$, unshared top 100 & $|\zs|$, shared top 100\\ \midrule",
    ]
    data_of = {
        d: (pd.read_csv(f"{folder}/{d}.csv", keep_default_na=False), json.load(open(f"{folder}/{d}.json")))
        for d in have
    }
    for d, (T, c) in data_of.items():
        span = {s: T[T.ranked_by == s][s].abs() for s in ("z_rho_Delta", "z_rho_s")}
        L.append(
            f"{NAMES[d]} & {c['candidate_pairs']:,} & {c['listed_pairs']:,} & "
            + " & ".join(f"{v.iloc[0]:.2f} to {v.iloc[-1]:.2f}" for v in span.values())
            + r"\\"
        )
    L += [r"\bottomrule\end{tabular*}"]
    sym = {"D": r"$\Delta$", "s": "s", "r": r"$\rho$"}
    for d, (T, c) in data_of.items():
        head = (
            r"\toprule \# & \multicolumn{2}{c}{\textbf{unshared}, $|\zD|$} & "
            r"\multicolumn{2}{c}{\textbf{shared}, $|\zs|$} & "
            r"\multicolumn{2}{c}{\textbf{co-expression}, $|\hat\rho|$}\\"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7} "
            r"& pair & other ranks & pair & other ranks & pair & other ranks\\ \midrule"
        )
        L += [
            r"\clearpage{\footnotesize\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{0.88}",
            # filll: stronger than the \fill revtex puts on both sides
            r"\begin{longtable}{@{\extracolsep{0pt plus 1filll}}r llllll@{}}",
            rf"\multicolumn{{7}}{{c}}{{{NAMES[d]}: "
            rf"top {min(100, c['listed_pairs'])} of {c['listed_pairs']:,} listed pairs in each ranking.}}\\[3pt]",
            head + r"\endfirsthead",
            head + r"\endhead",
            r"\bottomrule\endfoot",
        ]
        B = {s: T[T.ranked_by == s] for s in SCORES}
        for k in range(100):
            cells = []
            for s, me in SCORES.items():
                x = B[s].iloc[k]
                cells += [
                    f"{esc(x.TF)}--{esc(x.gene)}",
                    ", ".join(f"{sym[o]} {x['rank_' + o]:,}" for o in SCORES.values() if o != me),
                ]
            L.append(f"{k + 1} & " + " & ".join(cells) + r"\\")
        L += [r"\end{longtable}}"]
    L.append(r"\end{document}")
    open(f"{data}/ranking_tables/coexpression_decomposition_without_chip_SI.tex", "w").write("\n".join(L))
    print(len(have), "datasets; missing:", missing)


if __name__ == "__main__":
    {"rank": rank, "tex": tex}[sys.argv[1]](*sys.argv[2:])
