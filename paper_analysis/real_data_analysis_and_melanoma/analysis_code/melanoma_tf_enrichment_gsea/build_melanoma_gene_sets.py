#!/usr/bin/env python3
"""Build the melanoma-specific gene-set library of the melanoma GSEA heatmap (17 sets).

Figure   : real_data_analysis_and_melanoma (Figure 5), melanoma GSEA: input of gsea_target_sets.py (library "melanoma_specific").
Sets     : every set is taken whole from its source; no gene is added or removed by hand.
             Verfaillie et al. 2015 (Nat Commun 6:6683) proliferative / invasive melanoma states (2 sets): Supplementary Data 1
               (ncomms7683-s2.xlsx, DESeq2 invasive vs proliferative cultures, 12,430 genes), adjusted p < 0.05 and |log2FC| >= 1;
               positive log2FC = proliferative (MITF, SOX10, MLANA up), negative = invasive (AXL, WNT5A up). 772 and 643 genes, the counts
               the paper reports. The sets are larger than the usual 500-gene cap; gsea_target_sets.py allows up to 1,000 for this library.
             MSigDB C2 v2024.1 (15 sets): SOX10 targets (PURWIN_*, 3), MITF-M targets and regulation (REACTOME_*MITF_M*, 7),
               neural crest (LEE_NEURAL_CREST_STEM_CELL_UP/DN, WP_NEURAL_CREST_*, 5).
Input    : input_folder/gene_set_sources/verfaillie2015_ncomms7683-s2.xlsx   (Europe PMC supplementary files of PMC4403341)
           input_folder/gene_set_sources/c2.all.v2024.1.Hs.symbols.gmt      (MSigDB C2, all curated sets, v2024.1)
Output   : input_folder/melanoma_specific.v2024.1.Hs.symbols.gmt   (Verfaillie sets first, then the C2 sets in the order of C2_SETS)
Usage    : python build_melanoma_gene_sets.py [--out-dir DIR]      (login node, seconds)
Requires : pandas, openpyxl.
"""
# %% Imports
import argparse
import os
import sys

import pandas as pd

# %% Settings
ROOT = os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first")
INPUT = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma", "input_folder")
SOURCES = os.path.join(INPUT, "gene_set_sources")
VERFAILLIE_XLSX = os.path.join(SOURCES, "verfaillie2015_ncomms7683-s2.xlsx")
C2_GMT = os.path.join(SOURCES, "c2.all.v2024.1.Hs.symbols.gmt")
OUT_NAME = "melanoma_specific.v2024.1.Hs.symbols.gmt"

VERFAILLIE_URL = "https://doi.org/10.1038/ncomms7683"
PADJ, LFC = 0.05, 1.0                         # adjusted p and |log2 fold change| cutoffs of the Verfaillie sets
C2_SETS = ["PURWIN_A375_SOX10_TARGETS", "PURWIN_MEWO_SOX10_TARGETS", "PURWIN_A375_MEWO_COMMON_SOX10_TARGETS",
           "REACTOME_MITF_M_DEPENDENT_GENE_EXPRESSION", "REACTOME_MITF_M_REGULATED_MELANOCYTE_DEVELOPMENT",
           "REACTOME_REGULATION_OF_MITF_M_DEPENDENT_GENES_INVOLVED_IN_PIGMENTATION",
           "REACTOME_REGULATION_OF_MITF_M_DEPENDENT_GENES_INVOLVED_IN_CELL_CYCLE_AND_PROLIFERATION",
           "REACTOME_REGULATION_OF_MITF_M_DEPENDENT_GENES_INVOLVED_IN_APOPTOSIS",
           "REACTOME_REGULATION_OF_MITF_M_DEPENDENT_GENES_INVOLVED_IN_LYSOSOME_BIOGENESIS_AND_AUTOPHAGY",
           "REACTOME_TRANSCRIPTIONAL_AND_POST_TRANSLATIONAL_REGULATION_OF_MITF_M_EXPRESSION_AND_ACTIVITY",
           "LEE_NEURAL_CREST_STEM_CELL_UP", "LEE_NEURAL_CREST_STEM_CELL_DN",
           "WP_NEURAL_CREST_DIFFERENTIATION", "WP_NEURAL_CREST_CELL_MIGRATION_IN_CANCER", "WP_NEURAL_CREST_CELL_MIGRATION_DURING_DEVELOPMENT"]


# %% Functions
def verfaillie_lines(path):
    """The two Verfaillie 2015 sets as .gmt lines (name, source URL, sorted unique genes): proliferative, then invasive."""
    table = pd.read_excel(path)
    table = table.rename(columns={table.columns[0]: "gene"})
    sig = table[table.padj < PADJ]
    sets = {"VERFAILLIE_2015_PROLIFERATIVE": sig[sig.log2FoldChange >= LFC].gene,
            "VERFAILLIE_2015_INVASIVE": sig[sig.log2FoldChange <= -LFC].gene}
    return [(name, "\t".join([name, VERFAILLIE_URL] + sorted(set(genes.astype(str))))) for name, genes in sets.items()]


def gmt_lines(path):
    """{set name: its .gmt line} of a .gmt file."""
    with open(path) as handle:
        return {line.split("\t", 1)[0]: line.rstrip("\n") for line in handle if line.strip()}


def main():
    """Write the 17-set melanoma-specific library and print the size of every set."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=INPUT)
    out_dir = ap.parse_args().out_dir
    verfaillie = verfaillie_lines(VERFAILLIE_XLSX)
    c2 = gmt_lines(C2_GMT)
    missing = [name for name in C2_SETS if name not in c2]
    assert not missing, f"sets not in {C2_GMT}: {missing}"
    lines = verfaillie + [(name, c2[name]) for name in C2_SETS]
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, OUT_NAME)
    with open(out, "w") as handle:
        handle.writelines(line + "\n" for _, line in lines)
    for name, line in lines:
        print(f"{name}\t{len([g for g in line.split(chr(9))[2:] if g])}")
    print(f"wrote {len(lines)} sets to {out}")


# %% Main
if __name__ == "__main__":
    main()
