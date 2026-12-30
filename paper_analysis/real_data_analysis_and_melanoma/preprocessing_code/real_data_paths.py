"""Where the data of Figure 4 (real_data_analysis_and_melanoma) lives: the one place the preprocessing scripts take their paths from.

Figure   : real_data_analysis_and_melanoma (Figure 4), preprocessing_code.
Purpose  : every build script imports these constants instead of writing absolute paths. Raw inputs are read through the symbolic links in
           raw_data/; rebuilt outputs are written to
           REBUILD, never to final_data, so that a rerun can be compared with the final files without overwriting them.
Layout   : <PROJECT_ROOT>/final_figure_data/real_data_analysis_and_melanoma/
             raw_data/      links to the raw downloads
             final_data/    links to the final objects
             input_folder/  small input tables
             analysis_data/preprocessing_rebuild/   output of the build scripts when they are rerun (REBUILD)
Environment variables (all optional)
           TWINFER_PROJECT_ROOT  project root (required)
           REAL_DATA_RAW         raw_data folder (default <figure>/raw_data)
           REAL_DATA_REBUILD      output folder of rebuilds (default <figure>/analysis_data/preprocessing_rebuild)
Usage    : scripts of the sub-folders do  sys.path.insert(0, <preprocessing_code>)  and  from real_data_paths import RAW, FINAL, REBUILD, ...
"""
# %% Imports
import sys
import os

# %% Settings
PROJECT_ROOT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
FIGURE = os.path.join(PROJECT_ROOT, "final_figure_data", "real_data_analysis_and_melanoma")
RAW = os.environ.get("REAL_DATA_RAW", os.path.join(FIGURE, "raw_data"))
FINAL = os.path.join(FIGURE, "final_data")
INPUT = os.path.join(FIGURE, "input_folder")
REBUILD = os.environ.get("REAL_DATA_REBUILD", os.path.join(FIGURE, "analysis_data", "preprocessing_rebuild"))

# %% raw data (links, see raw_data/)
FATEMAP_RAW = os.path.join(RAW, "FateMap_GEO_and_barcode_tables")             # GEO GSE233766 matrices, starcode barcode tables
WATERMELON_RAW = os.path.join(RAW, "Watermelon_cellranger_and_barcodes")
LARRY_RAW = os.path.join(RAW, "LARRY_authors_zips_and_barcode_fastq")
CELLTAG_GEO = os.path.join(RAW, "CellTag3_GEO_copy")
MICHAELS_GEO = os.path.join(RAW, "Michaels_GEO")                                 # GEO GSE248549: matrices of T1 and T2 (+ pools)
MICHAELS_TLB_FASTQ = os.path.join(RAW, "Michaels_TLB_fastq")                     # T-cell lineage-barcode FASTQs (SRA)
DTT_GEO = os.path.join(RAW, "DTT_GEO_GSE341627")
DTT_REPO = os.path.join(RAW, "DTT_authors_repo_tree")
