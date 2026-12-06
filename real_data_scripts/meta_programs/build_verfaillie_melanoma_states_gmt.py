"""
build_verfaillie_melanoma_states_gmt.py -- proliferative and invasive melanoma-state gene sets (Verfaillie et al. 2015).

Purpose
    Two broad melanoma-specific gene sets for the annotation of target genes: the genes higher in proliferative
    (MITF/SOX10-high) vs invasive (AXL-high) melanoma cultures. Taken whole from the published differential expression,
    no hand selection.

Source
    Verfaillie et al. 2015, Nat Commun 6:6683, Supplementary Data 1 (ncomms7683-s2.xlsx): DESeq2 results, invasive vs
    proliferative cultures (12,430 genes). Downloaded from the Europe PMC supplementary-files API of PMC4403341 into
    analysis_data/gene_set_libraries/melanoma_state_sources/.
    Direction check: positive log2FC = proliferative (MITF +5.2, SOX10 +6.4, MLANA +7.6), negative = invasive (AXL -6.2, WNT5A -4.9).
    Rule: adjusted p < 0.05 and |log2FC| >= 1. It gives 772 proliferative and 643 invasive genes, the counts the paper reports.
    (The Hoek 2006/2008 proliferative/invasive lists are not in this supplement and are NOT included.)

Output
    analysis_data/fm01/gsea/gene_sets/melanoma_states_verfaillie2015.Hs.symbols.gmt   (2 sets)

Usage
    ~/.conda/envs/twinfer-code/bin/python build_verfaillie_melanoma_states_gmt.py

Requirements: pandas, openpyxl.
"""
import os

import pandas as pd

ROOT = os.environ.get("TWINFER_PROJECT_ROOT", "/gpfs/projects/b1255/hzhang/TwINFER_KA")
SRC = f"{ROOT}/analysis_data/gene_set_libraries/melanoma_state_sources/verfaillie2015/ncomms7683-s2.xlsx"
OUT = f"{ROOT}/analysis_data/fm01/gsea/gene_sets/melanoma_states_verfaillie2015.Hs.symbols.gmt"
URL = "https://doi.org/10.1038/ncomms7683"
PADJ, LFC = 0.05, 1.0

d = pd.read_excel(SRC)
d = d.rename(columns={d.columns[0]: "gene"})
sig = d[d.padj < PADJ]
sets = {"VERFAILLIE_2015_PROLIFERATIVE": sig[sig.log2FoldChange >= LFC].gene,
        "VERFAILLIE_2015_INVASIVE": sig[sig.log2FoldChange <= -LFC].gene}
with open(OUT, "w") as fh:
    for name, genes in sets.items():
        genes = sorted(set(genes.astype(str)))
        fh.write("\t".join([name, URL] + genes) + "\n")
        print(name, len(genes))
print("wrote", OUT)
