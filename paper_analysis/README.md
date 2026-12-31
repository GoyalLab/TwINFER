# paper_analysis

The code behind the figures of the TwINFER paper (bioRxiv [10.64898/2026.02.22.707230](https://doi.org/10.64898/2026.02.22.707230)). Every folder uses the `twinfer` package (`package/`) for the statistics and the simulations. One simulator is not in the package: the real networks with Boolean rules (`benchmarks/real_network/simulation_code/simulate_real_networks.py`).

## Before you run anything: where to set things

```bash
cp env.sh.example env.sh      # in the repository root; env.sh is your own copy
# edit SECTION A of env.sh: TWINFER_PROJECT_ROOT (your project folder) and TWINFER_PYTHON (python of the twinfer environment)
source env.sh                 # in every shell, and before every sbatch
```

| What | Where it is set |
|---|---|
| project folder, python interpreter | `env.sh`, section A (required: a script stops with a message naming the missing variable) |
| BEELINE, LARRY folders | `env.sh`, section B (only for those parts) |
| SLURM account, partition, time, memory | the `#SBATCH` lines at the top of each `run_*.sbatch` / `run_*.sh`, or on the command line: `sbatch -A <account> -p <partition> run_x.sbatch` |
| options of one figure (number of replicates, shuffles, ...) | the `*_settings.json` next to its scripts |

Launchers write their logs to `<project folder>/…/logs/` (the folder is created by the launcher); SLURM's own `slurm-<jobid>.out` in the submit folder only holds start-up errors.

| Folder | Shows |
|---|---|
| [`figure_1_network/`](figure_1_network/) | Simulation of the 14-gene network (12,000 clones per replicate); `simulation_code/` only. |
| [`heterogeneity_vs_regulation/`](heterogeneity_vs_regulation/) | Two-gene simulations (no regulation / regulation, one state / two states): the three z-scores separate regulation from heterogeneity. |
| [`parameter_scan/`](parameter_scan/) | 25,000 random parameter sets for each of four two-gene networks (no link, activation, mutual regulation, repression), single- and two-state: ROC curves of the three z-scores and of the direction. |
| [`causal_direction_inference/`](causal_direction_inference/) | Two genes in six scenarios, 12,000 clones each; twin cross-correlations give the direction of regulation. |
| [`identifying_motifs/`](identifying_motifs/) | Fan-out, feed-forward and mutual-regulation motifs told apart by the twin cross-correlation z-scores. |
| [`benchmarks/`](benchmarks/) | Benchmarks against BEELINE methods and co-expression on synthetic and seven real (published) networks; `beeline/` runs the BEELINE methods. |
| [`real_data_analysis_and_melanoma/`](real_data_analysis_and_melanoma/) | Real lineage-tracing datasets: preprocessing into twin matrices, transcriptomic distance, co-expression decomposition of candidate pairs, melanoma examples, TF enrichment. |
| [`hesc_data_analysis/`](hesc_data_analysis/) | hESC-to-endoderm clones: direction of TF regulation against stand-ins and other methods, TF networks. |
| [`extended_figures/`](extended_figures/) | Extended figures: binomial division, capture thinning, drift, dropout, effect of time, motif twin cross-correlation, null distributions, size effect. |
| [`supplementary_analysis/`](supplementary_analysis/) | Supplementary analyses: more benchmark methods, compute needs, network properties, SCSGL densities, top pairs of the real datasets, check of the co-expression decomposition. |
| [`plot_helpers/`](plot_helpers/) | Shared plot style and page helpers used by the figure scripts. |

## Layout of a figure folder

```
<figure>/
├── README.md
├── simulation_code/     scripts that made the simulations (+ SLURM launchers, README with the settings)
├── preprocessing_code/  real data only: raw data -> final matrices
├── analysis_code/       simulations or final matrices -> analysis tables
└── plot_code/           analysis / plot tables -> PDF figures
```

## Data

**`replicate` has two meanings.** In the archives, their manifests and all result tables, the replicate is the number of the simulation (0-99).
Inside a simulation file, the column `replicate` is the twin: 1 or 2, the two sister cells of the clone `clone_id`.

Simulations and analysis tables are not in the repository (they are tens of GB). The scripts read and write them under a project folder:

```
$TWINFER_PROJECT_ROOT/
├── final_figure_data/<figure>/
│   ├── input_folder/      connectivity matrices, parameter sheets and other inputs of the simulations
│   ├── simulation_data/   simulation outputs
│   ├── analysis_data/     analysis tables
│   └── plot_data/         the exact data of each plot (when it differs from an analysis table)
└── final_plots/<figure>/  the PDF figures
```

Set the project folder before running a script:

```bash
export TWINFER_PROJECT_ROOT=/path/to/project
```

Every script starts with a header that names its inputs, outputs and an example command. The figure READMEs give the run order.
