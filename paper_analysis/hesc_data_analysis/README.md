# hesc_data_analysis

Figures from the two-time-point (0 h, 15 h) hESC endoderm lineage-tracing dataset: from the count matrix (h5ad) and ChIP-Atlas to the PDFs.

| Figure (`final_plots/hesc_data_analysis/`) | Shows | `analysis_code/` | `plot_code/` |
|---|---|---|---|
| `endo2_pca_distance_twins_vs_random_normalized.pdf` | Transcriptome distance of twin pairs against random pairs | `pca_distance_twins_vs_random.py` | `plot_pca_distance_twins_vs_random.py` |
| `direction_vs_standins.pdf` | Share of direction calls TF -> target for TwINFER, GRNBoost2, GENIE3 and SCODE, against matched stand-in genes | `direction_vs_standins.py` | `plot_direction_vs_standins.py` |
| `direction_across_tf_heritability.pdf` | The same share across four groups of TF heritability | `direction_across_tf_heritability.py` | `plot_direction_across_tf_heritability.py` |
| `twinfer_calls_network.pdf` | Network of TwINFER's direction calls | `twinfer_calls_network.py` | `plot_twinfer_calls_network.py` |
| `tf_network_top15.pdf` | The 15 most co-expressed TFs: co-expression network and TwINFER network | `tf_network_top15.py` | `plot_tf_network_top15.py` |
| `tf_network_top15_grnboost2_genie3.pdf` | The same TFs: GRNBoost2 and GENIE3 networks, all pairs, edges coloured by weight | `tf_network_top15_methods.py` | `plot_tf_network_top15_methods.py` |

## Layout

```
preprocessing_code/       Cell Ranger and barcode reads -> h5ad, clone labels, ChIP-Atlas edges (see its README)
analysis_code/inference/  h5ad + clone labels + ChIP edges -> pair statistics, stand-ins, direction tests, method fits
analysis_code/            tables -> the plot data of each figure
plot_code/                plot data -> PDF; reads only the plot data
```

Data are outside the repository, under `$TWINFER_PROJECT_ROOT`: `final_figure_data/hesc_data_analysis/{preprocessing, analysis_data, input_folder, plot_data}` and `final_plots/hesc_data_analysis/`.

## Inputs

| Input | Set in |
|---|---|
| Count matrix (h5ad, raw counts; `obs`: `cell_id`, `timepoint`) | `preprocessing_code/settings.json` |
| Lineage-barcode reads (clone calling) | `preprocessing_code/settings.json` |
| ChIP-Atlas Target Genes tables and experiment list; Lambert et al. 2018 TF catalogue | `preprocessing_code/settings.json` |
| Exclusion list B (genes removed from the targets) | `analysis_code/inference/settings.json` |

## Run

```bash
source /path/to/TwINFER/env.sh      # your edited copy of env.sh.example (TWINFER_PROJECT_ROOT, TWINFER_PYTHON); see paper_analysis/README.md
```

**1. Preprocessing** (`preprocessing_code/`):

```bash
$TWINFER_PYTHON build_h5ad.py           # count matrix (or sbatch run_build_h5ad.sbatch)
$TWINFER_PYTHON call_clones.py          # clone label of every cell
$TWINFER_PYTHON match_gene_names.py     # genes that ChIP-Atlas, the TF catalogue or the exclusion list have under another name
$TWINFER_PYTHON chip_atlas_peak_targets.py   # targets of TBXT and ZUP1 from their ChIP-Atlas peak files
$TWINFER_PYTHON chip_atlas_edges.py     # TF -> gene edges
```

Cells used: co-expression, its shared part and its twin-specific part (`z_rho`, `z_rho_s`, `z_rho_Delta`) use clones with at least two cells at that time point. The twin cross-correlation uses the clones found at both time points, also those with one cell at each.
Stage I and the direction calls use the package's Benjamini-Hochberg function at FDR 0.05.

**2. Inference** (`analysis_code/inference/`; edit `cluster_settings.sh` first, submit from that folder). A job can start when the jobs named under "after" are done.

| Step | Command | After | Time |
|---|---|---|---|
| PCA, pseudotime | `sbatch run_pseudotime.sbatch` | preprocessing | 5 min |
| Pair statistics, then refit inputs | `sbatch run_pairs.sbatch` | PCA, pseudotime | 20 min |
| Stand-in genes | `sbatch run_standins.sbatch` | pair statistics | 20 min |
| Direction test (20 tasks) | `sbatch run_direction.sbatch` | stand-ins | 15 min each |
| Top-15 TFs | `$TWINFER_PYTHON tf_top15.py` | preprocessing | 3 min |
| Fits on the heritable genes | `sbatch run_grnboost2.sbatch`, `run_genie3.sbatch`, `run_scode.sbatch` | pair statistics | 20 / 60 / 30 min |
| Fits on all genes | `$TWINFER_PYTHON all_gene_inputs.py`, then `sbatch run_grnboost2_all.sbatch` (4 tasks), `run_genie3_all.sbatch` | pair statistics | 1.5 h / about 1 h per task |
| SCODE on all genes | `$TWINFER_PYTHON all_gene_inputs.py --scode`, `DATASET=all_genes bash run_scode.sh split`, `sbatch run_scode_all.sbatch` (10 tasks), then `DATASET=all_genes bash run_scode.sh average` (`source cluster_settings.sh` first) | all-gene inputs, pseudotime | 1.5 h per task |

SCODE follows its authors' protocol (Matsumoto et al. 2017): z = 4, 100 iterations, 100 fits with different random starts on all cells but 1,000, and the mean of the 50 fits with the smallest error on those 1,000 cells. The benchmark uses BEELINE's settings instead (z = 10, 1,000 iterations, mean of 6 fits). Every SCODE fit is seeded; GRNBoost2 and GENIE3 use seed 666.

GENIE3 is run on the normalised values plus a small random number (1e-5 to 1e-3, seed 3), as in the benchmark, so that equal values, mostly zeros, are no longer tied. In the fits on all genes every gene is a candidate regulator; GENIE3 is fitted for the target genes with heritability > 0, the only ones that are compared. It saves every target when it is finished: submit `run_genie3_all.sbatch` again to fit the missing ones.

In `direction_vs_standins` every method takes the same number of calls (TwINFER's number) in the data and in every draw of stand-in genes.

**3. Figures** (`analysis_code/`, `plot_code/`):

```bash
$TWINFER_PYTHON analysis_code/link_inputs.py
for f in pca_distance_twins_vs_random direction_vs_standins direction_across_tf_heritability twinfer_calls_network tf_network_top15 tf_network_top15_methods; do
    $TWINFER_PYTHON analysis_code/$f.py && $TWINFER_PYTHON plot_code/plot_$f.py
done
```
