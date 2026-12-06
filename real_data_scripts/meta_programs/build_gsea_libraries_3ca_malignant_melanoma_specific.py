#!/usr/bin/env python3
"""
build_gsea_libraries_3ca_malignant_melanoma_specific.py  (2026-11-23)  NOT FINAL

User (2026-11-23): GSEA of the FM01 / FM06 all-TF target rankings WITHOUT GO; libraries = 3CA malignant (40) + Hallmark (50) +
melanoma-specific sets (Verfaillie proliferative/invasive, SOX10 and MITF targets, neural crest), BH within each library.
This script writes the two new .gmt files (Hallmark is used as downloaded). Every set is taken whole from its source, no gene editing.

Sources (already on disk)
    3CA malignant: MSigDB C4:3CA v2024.1 (Gavish et al. 2023, Nature 618:598), the 40 GAVISH_3CA_MALIGNANT_METAPROGRAM_* sets;
                   the 108 non-malignant cell-type programs (T/B cells, macrophages, endothelial, fibroblasts, epithelium) left out.
    melanoma-specific (17 sets):
        Verfaillie et al. 2015 (Nat Commun 6:6683) proliferative / invasive  <- melanoma_states_verfaillie2015.Hs.symbols.gmt
                                                                                 (build_verfaillie_melanoma_states_gmt.py)
        SOX10 targets: PURWIN_* (3)          MSigDB C2 v2024.1
        MITF-M targets / regulation: REACTOME_*MITF_M* (7)
        neural crest: LEE_NEURAL_CREST_STEM_CELL_UP/DN, WP_NEURAL_CREST_* (3)
    Note: the Verfaillie sets have 643-772 genes (above the usual 500 cap); the GSEA script allows up to 1000 for this library.

Outputs (analysis_data/fm01/gsea/gene_sets/)
    c4.3ca_malignant.v2024.1.Hs.symbols.gmt      (40 sets)
    melanoma_specific.v2024.1.Hs.symbols.gmt     (17 sets)
usage: python build_gsea_libraries_3ca_malignant_melanoma_specific.py
"""
import os

ROOT = "/gpfs/projects/b1255/hzhang/TwINFER_KA"; GS = f"{ROOT}/analysis_data/fm01/gsea/gene_sets"
C4, C2, VERF = f"{GS}/c4.3ca.v2024.1.Hs.symbols.gmt", f"{GS}/c2.all.v2024.1.Hs.symbols.gmt", f"{GS}/melanoma_states_verfaillie2015.Hs.symbols.gmt"
C2_SETS = ["PURWIN_A375_SOX10_TARGETS", "PURWIN_MEWO_SOX10_TARGETS", "PURWIN_A375_MEWO_COMMON_SOX10_TARGETS",
           "REACTOME_MITF_M_DEPENDENT_GENE_EXPRESSION", "REACTOME_MITF_M_REGULATED_MELANOCYTE_DEVELOPMENT",
           "REACTOME_REGULATION_OF_MITF_M_DEPENDENT_GENES_INVOLVED_IN_PIGMENTATION",
           "REACTOME_REGULATION_OF_MITF_M_DEPENDENT_GENES_INVOLVED_IN_CELL_CYCLE_AND_PROLIFERATION",
           "REACTOME_REGULATION_OF_MITF_M_DEPENDENT_GENES_INVOLVED_IN_APOPTOSIS",
           "REACTOME_REGULATION_OF_MITF_M_DEPENDENT_GENES_INVOLVED_IN_LYSOSOME_BIOGENESIS_AND_AUTOPHAGY",
           "REACTOME_TRANSCRIPTIONAL_AND_POST_TRANSLATIONAL_REGULATION_OF_MITF_M_EXPRESSION_AND_ACTIVITY",
           "LEE_NEURAL_CREST_STEM_CELL_UP", "LEE_NEURAL_CREST_STEM_CELL_DN",
           "WP_NEURAL_CREST_DIFFERENTIATION", "WP_NEURAL_CREST_CELL_MIGRATION_IN_CANCER", "WP_NEURAL_CREST_CELL_MIGRATION_DURING_DEVELOPMENT"]


def lines(path):
    return {l.split("\t", 1)[0]: l.rstrip("\n") for l in open(path) if l.strip()}


def main():
    c4, c2, verf = lines(C4), lines(C2), lines(VERF)
    mal = sorted(k for k in c4 if k.startswith("GAVISH_3CA_MALIGNANT_METAPROGRAM_"))
    assert len(mal) == 40, len(mal)
    missing = [k for k in C2_SETS if k not in c2]; assert not missing, missing
    assert len(verf) == 2, list(verf)
    with open(f"{GS}/c4.3ca_malignant.v2024.1.Hs.symbols.gmt", "w") as f: f.writelines(c4[k] + "\n" for k in mal)
    with open(f"{GS}/melanoma_specific.v2024.1.Hs.symbols.gmt", "w") as f:
        f.writelines(verf[k] + "\n" for k in verf); f.writelines(c2[k] + "\n" for k in C2_SETS)
    for k in list(verf) + C2_SETS:
        print(f"{k}\t{len([g for g in (verf.get(k) or c2[k]).split(chr(9))[2:] if g])}")
    print("wrote 40 + 17 sets to", GS)


if __name__ == "__main__":
    main()
