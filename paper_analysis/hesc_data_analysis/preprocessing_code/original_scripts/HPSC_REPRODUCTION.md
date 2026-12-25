# hPSC dataset: what reproduces exactly, and what does not

Target file: `datasets/twinfer2026_run1plus2/twinfer2026_run1plus2_counts_mito20_min200genes.h5ad`
(54,961 cells x 38,606 genes; obs: cell_id, clone_c5, clone_id, n_genes_by_counts, pct_counts_mt,
timepoint, total_counts, total_counts_mt; `uns` empty, no provenance recorded).
No script in the repository writes this file; every reference to it is a read.

## 1. Cell QC — reproduced exactly

Rule: cellranger `filtered_feature_bc_matrix.h5`, then keep cells with
`pct_counts_mt < 20` and `n_genes_by_counts >= 200`, with `var_names_make_unique()` and
mitochondrial genes identified by the `MT-` prefix.

Sources differ per timepoint ("run1plus2"):

| timepoint | cellranger source | cellranger cells | after QC | in h5ad | match |
|---|---|---|---|---|---|
| T0 | `<Hanxiao project folder>/TwINFER_2026scRNAseq/cellranger_out/T0h` | 13,777 | 13,713 | 13,713 | yes |
| T10 | `.../TwINFER_2026scRNAseq/cellranger_10x/T10h` | 18,051 | 18,032 | 18,032 | yes |
| T15 | `.../TwINFER_2026scRNAseq/cellranger_10x/T15h` | 23,250 | 23,216 | 23,216 | yes |

`cellranger_out` (and its copy in the group's shared folder) gives 17,956 and 23,179 for
T10 and T15 — 76 and 37 too few — and `cellranger_10x` has no T0, so the h5ad mixes the two runs.

Observed post-QC extremes, consistent with the thresholds: max `pct_counts_mt` 19.967,
min `n_genes_by_counts` 380, min `total_counts` 501.

## 2. `clone_id` — reproduced exactly

`clone_id` = the singletCode singlets of `sidereaction_merged_2runs/stepFour`, restricted to
QC-passing cells. Singlets are the union of the three singlet categories:
`single_barcode_singlets`, `dominant_umi_singlets`, `multi_barcode_singlets`.

| timepoint | singlets ∩ QC | clone_id cells | identical |
|---|---|---|---|
| T0 | 4,196 | 4,196 | yes |
| T10 | 5,496 | 5,496 | yes |
| T15 | 7,487 | 7,487 | yes |

The single T10 cell present in the singlet list but absent from `clone_id` (CACCAGACATGCTCAC) fails QC.
Other barcode runs do not reproduce it: `sidereaction/stepFour` gives 4,276 / 5,595 / 7,583,
`sidereaction_merged/stepFour` 4,276 / 5,595 / 7,584, `sidereaction_merged_2runs/stepFourd7`
4,199 / 5,498 / 7,481.

## 3. `clone_c5` — reproduced exactly

Rule, per timepoint, on `<Hanxiao project folder>/TwINFER_2026scRNAseq/sidereaction_merged_2runs/stepThree/{T0,T10,T15}/stepThreeStarcodeShavedReads.txt`:

1. **Sample sheet:** one row per read, columns `cellID` and `BC50StarcodeD8` (renamed `barcode`), plus `sample`.
   Reads are not deduplicated by UMI for this step.
2. **singletCode** (`pylibs/singletCode`, `get_singlets`) with
   `min_umi_cutoff = 5`, `umi_cutoff_ratio = 0` (so the cutoff is exactly 5 rather than
   max(round(7.5e-6 × n_reads), 2) = 17 / 22 / 28), `umi_dominant_threshold = 30`, `umi_diff_threshold = 0`.
   Keep cells labelled `Singlet`.
3. **Barcode per cell:** among that cell's reads, deduplicate on (cellID, UMI, barcode); take the barcode with the
   most unique UMIs; break ties by the alphabetically first barcode.
4. Restrict to QC-passing cells (section 1).

| check | clone_c5 | rebuilt | identical |
|---|---|---|---|
| cells with a clone, T0 / T10 / T15 | 5,981 / 7,845 / 10,617 | 5,981 / 7,845 / 10,617 | yes |
| barcode string per cell | 24,443 | 24,443 | 24,443 / 24,443 |
| T0: cells in clones 2–50 / within-sample twin pairs | 842 / 594 | 842 / 594 | yes |
| T10 | 1,774 / 1,034 | 1,774 / 1,034 | yes |
| T15 | 3,467 / 2,260 | 3,467 / 2,260 | yes |
| cross-sample T10 × T15 pairs | 232 | 232 | yes |

Each parameter is needed; neighbouring settings miss (cells at T0 / T10 / T15):

| cutoff | dom | diff | T0 | T10 | T15 |
|---|---|---|---|---|---|
| 5 | 30 | 0 | **5,981** | **7,845** | **10,617** |
| 5 | 30 | 50 | 4,968 | 6,534 | 9,178 |
| 5 | 10 | 0 | 4,905 | 6,549 | 9,170 |
| 5 | 10 | 50 | 4,391 | 5,851 | 8,376 |
| 3 | 30 | 0 | 6,162 | 8,129 | 10,875 |
| 2 | 30 | 0 | 6,146 | 7,623 | 9,883 |
| default (ratio, 2, 10, 50) | | | 4,196 | 5,496 | 7,487 |

Other barcode choices miss: `BC50StarcodeD2` / `D4` / `D6` give 5,720 / 5,963 / 5,981-with-a-different-cell-set at T0;
the top barcode by raw reads matches 23,169 of 24,443; by unique UMIs with a read-count tie-break, 5,749 / 7,597 / 10,185 of
5,981 / 7,845 / 10,617; singletCode on a UMI-deduplicated sheet changes the cell set (6,350 at T0).

Verified by `exports/_probe_tmp/fanout_delta/c5_partition.py` (job 7810533).

## 4. `clone_id` versus `clone_c5`

`clone_id` is the default-parameter singletCode (ratio cutoff 17 / 22 / 28, dominant 10, diff 50); `clone_c5` is the
cutoff-5 variant. Where both exist (16,467 cells) they agree on the barcode in 100.0% of cells. The analysis uses
`clone_c5`.

| timepoint | clone_c5: clones 2–50 / cells | clone_id: clones 2–50 / cells |
|---|---|---|
| T0 | 387 / 842 | 234 / 493 |
| T10 | 843 / 1,774 | 563 / 1,170 |
| T15 | 1,586 / 3,467 | 1,038 / 2,219 |

## 5. Status for hPSC_diff_endo

The dataset `<Hanxiao project folder>/twinfer_diff/` (copy: raw_data/hPSC_endo_cellranger_and_fastq_Hanxiao) already contains cellranger output for
`endo_T0`, `endo_T1` and `A2`, and singletCode output at `sidereaction/stepFourd7`.

The full recipe (sections 1 and 3) applies to it directly: cellranger output for `endo_T0` and `endo_T1` under
`cellranger_out/`, and the starcode read table under `sidereaction/stepThreed7/`.
