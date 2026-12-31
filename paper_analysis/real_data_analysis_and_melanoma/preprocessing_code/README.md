# Preprocessing: from raw data to the matrices of the real-data figure

These scripts turn the raw data of each dataset into the cell x gene count matrix and the clone (or sister-pair) labels that the real-data
analyses read (`../analysis_code/`). One folder per dataset; each folder's README lists the source of the raw data, the scripts in run order
and what they produce.

| Dataset | System | Raw data | Folder |
|---|---|---|---|
| Melanoma, treated and untreated | WM989 cells, FateMap barcodes, with or without vemurafenib (FM01 / FM06 in GEO) | GEO GSE233766 + FateMap lineage-barcode tables | `melanoma_FM01_FM06/` |
| Breast cancer, naive / lag / late | T47D cells, Watermelon barcodes | Cell Ranger output + barcode table (singletCode study, Zhang, Melzer et al. 2024, Cell Genomics, doi 10.1016/j.xgen.2024.100592; data: figshare, doi 10.6084/m9.figshare.25478680) | `breast_cancer_Watermelon/` |
| hESC endoderm T0 / T15 | human pluripotent stem cells, endoderm differentiation | sequencing run of this study (see the data availability statement of the paper) | `../../hesc_data_analysis/preprocessing_code/` |
| LARRY day 2 / 4 / 6 | mouse LSK cells in vitro (Weinreb et al. 2020) | GEO GSE140802 (library zips + barcode FASTQ) | `mouse_LSK_LARRY/` |
| CellTag day 2.5 / 5.0 | mouse LSK cells, CellTag-multi (Jindal et al. 2024, Nature Biotechnology, doi 10.1038/s41587-023-01931-4) | GEO GSM6681127-GSM6681135 + the authors' clone tables | `mouse_LSK_CellTag/` |
| T cells T1 / T2 | human T-cell progenitors (Michaels et al. 2024) | GEO GSE248549 + TLB amplicon FASTQs (SRA SRR26941209-12, -15, -16, -19, -20) | `t_cell_Michaels/` |
| Mouse embryo, DNA Typewriter | E13.5 embryo, DNA Typewriter tree (Yu et al.) | GEO GSE341627 + github.com/shendurelab/dtt-mouse | `mouse_embryo_DTT/` |
| Mouse embryo, PEtracer | mouse embryos E7.5-E10.0 (E9.5 used) | Zenodo record 23088914 | `mouse_embryo_PEtracer/` |
| Melanoma xenograft | melanoma xenograft sections, spatial barcodes | cell x gene tables provided by the authors (Kinsler et al., Nature Methods, doi 10.1038/s41592-025-02968-w) | `melanoma_xenograft_SpaceBar/` |

## Setup
1. Python: the twinfer environment (`package/environment.yml`, then `pip install -e package/`; it includes scanpy, anndata and singletCode).
   Extra tools for some datasets only: Cell Ranger and bcl-convert (hESC, only to start from the sequencer output), starcode (hESC barcodes),
   python 3.10 with igraph < 0.10 (CellTag; `mouse_LSK_CellTag/environment_celltag_py310.yml`).
2. Put the raw data in one folder with the sub-folder names below (links are fine) and tell the scripts where it is: either
   `export REAL_DATA_RAW=/path/to/raw_data`, or `export TWINFER_PROJECT_ROOT=/path/to/project` with the data in
   `<project>/final_figure_data/real_data_analysis_and_melanoma/raw_data`. All paths are defined in `real_data_paths.py`.

   | Sub-folder of raw_data | Content |
   |---|---|
   | `FateMap_GEO_and_barcode_tables` | GSE233766 matrices, `Processed_FM01_.../<FM>/step*StarcodeShavedReads.txt` |
   | `Watermelon_cellranger_and_barcodes` | `T47D-<stage>-<replicate>/` Cell Ranger output, `Watermelon_barcode_cellID_UMIcounts.csv` |
   | `LARRY_authors_zips_and_barcode_fastq` | the 15 library zips, the barcode FASTQ |
   | `CellTag3_GEO_copy` | the 9 Cell Ranger h5 files, `all_samples.csv`, the authors' master clone table |
   | `Michaels_GEO`, `Michaels_TLB_fastq` | GEO matrices; TLB amplicon FASTQs |
   | `DTT_GEO_GSE341627`, `DTT_authors_repo_tree` | GEO matrices; the dtt-mouse repository (tree, support data) |
   | `PEtracer_zenodo_23088914`, `SpaceBar_authors_tables` | the authors' files |
3. Outputs go to `REAL_DATA_REBUILD` (default `<figure>/analysis_data/preprocessing_rebuild/`), one sub-folder per dataset.

## Running
Each folder has a launcher (`run_*.sbatch` for SLURM; it can also be run with `bash`). Submit with an explicit log file, e.g.
`sbatch -o logs/%x_%j.out melanoma_FM01_FM06/run_call_clones_and_filter_cells.sbatch`. Order within a dataset is given in its README;
datasets are independent of each other. `shared_functions.py` holds the steps used by several datasets (loading counts, clone calling, cell filters).

## Known limitations
- T-cell clones: a rerun gives about the same clones as the table used in the figure, with other clone names (see `t_cell_Michaels/README.md`).
- PEtracer and SpaceBar start from the authors' processed objects (no raw reads are processed here).
- Cell Ranger needs the 10x GRCh38-2024-A reference (`CELLRANGER_REF`).
