# benchmarks / beeline

Runs the seven BEELINE network-inference methods that TwINFER is compared with, on the benchmark simulations of `synthetic_network/` and `real_network/`:

| method | what it uses | software |
|---|---|---|
| PIDC | partial information decomposition | Julia (NetworkInference) |
| PPCOR | partial correlation (p < 0.01) | R (ppcor) |
| SCODE | linear ODE along pseudotime (z 4, 200 iterations, 2 repeats) | R (MASS) |
| SCSGL | signed graph learning, correlation kernel (densities 0.45) | python 3.8 + R 4.1 |
| PEARSON | Pearson correlation | python (BEELINE env) |
| GRNBOOST2 | gradient boosting (arboreto) | python 3.10 (arboreto) |
| GENIE3 | random forests (arboreto) | python 3.10 (arboreto) |

The method settings are the ones in `beeline_settings*.json` (`algorithms` block). The stochastic methods are seeded (`"seed": 0`), so a rerun gives the same edge lists. GENIE3 and GRNBoost2 get the seed through arboreto. SCODE gets `set.seed(seed + repeat)` in R.

## Files

| File / folder | Does |
|---|---|
| `run_beeline.py` | Driver. One SLURM array task = one (run, group) pair of the settings file. It writes one BEELINE config per (network, replicate) and runs `beeline_core/BLRunner.py` on them, several at the same time. |
| `run_beeline.sbatch` | SLURM array for `beeline_settings.json` (synthetic 6,000-clone runs and the real networks). |
| `run_beeline_synthetic_12k_clones.sbatch` | The same for `beeline_settings_synthetic_12k_clones.json`, main and grnboost2 tasks. |
| `run_beeline_synthetic_12k_clones_genie3.sbatch` | The GENIE3 tasks of the 12,000-clone set (large-memory partition, 6 GENIE3 processes at a time). |
| `beeline_settings.json` | Settings: software paths, methods, groups, input/output folders of every run. |
| `beeline_settings_synthetic_12k_clones.json` | Same environment, methods and groups; the runs are the 12,000-clone synthetic set. |
| `beeline_core/` | Copy of BEELINE (`BLRunner.py`, `BLRun/` runners, `Algorithms/` method scripts) and `Beeline_local_changes_vs_upstream_37464085.patch`. See "Changes to BEELINE" below. |
| `environments/` | `build_beeline_envs.sh` rebuilds the three conda envs (`BEELINE`, `grnboost310`, `scsgl`) from `<env>_explicit.txt` (exact conda packages) and `<env>_pip.txt` (pip packages). |

## Input and output

```
input_dir/<network>/GroundTruthNetwork.csv
input_dir/<network>/simrep<k>/ExpressionData.csv     genes x cells
input_dir/<network>/simrep<k>/PseudoTime.csv
        -> output_dir/<network>/simrep<k>/<METHOD>/rankedEdges.csv
```

The inputs are written by `synthetic_network/analysis_code/build_beeline_inputs.py` (6,000-clone set), `synthetic_network/analysis_code/run_analysis_12k_clones.py prepare` (12,000-clone set) and `real_network/analysis_code/build_beeline_inputs.py`. The `compute_metrics*.py` scripts of `synthetic_network/` and `real_network/` read the `rankedEdges.csv` files.

## Settings file

| key | meaning |
|---|---|
| `environment` | Software installed outside the repository: `beeline_python` (runs `BLRunner.py`), `arboreto_python` (GENIE3, GRNBoost2), `scsgl_env`, `julia_depot` (PIDC packages), `r_lib` (PPCOR, SCODE), `modules` (loaded by the sbatch scripts). |
| `seed` | Random seed of GENIE3, GRNBoost2 and SCODE; `null` = unseeded, as in the original BEELINE. |
| `algorithms` | BEELINE algorithm entries with their parameters. |
| `groups` | Methods run together in one task (`main` = PIDC, PPCOR, SCODE, SCSGL, PEARSON; `grnboost2`; `genie3`). `workers` = pieces run at the same time; `null` = one per core of the job. |
| `runs` | `input_dir` and `output_dir` of every run. |
| `only` | Restrict a run to some `runs`, `networks` or `replicates` (empty = all). |
| `config_dir` | Where the per-piece BEELINE configs and their logs go. |

The paths in the settings files are absolute. Change them to your own folders before running.

## Run

```bash
export TWINFER_PROJECT_ROOT=/path/to/project
source env.sh                                    # from the repository root
cd paper_analysis/benchmarks/beeline

# once: build the method environments, then put their paths in the "environment" block
bash environments/build_beeline_envs.sh

# the python of the BEELINE env ("beeline_python" in the settings file)
BEELINE_PYTHON=$(python3 -c "import json; print(json.load(open('beeline_settings.json'))['environment']['beeline_python'])")

# list the tasks (nothing is run): task number, run, group, number of pieces
$BEELINE_PYTHON run_beeline.py beeline_settings.json list

# one task by hand, or a dry run that only writes the configs and prints the commands
$BEELINE_PYTHON run_beeline.py beeline_settings.json 0 --dry_run
$BEELINE_PYTHON run_beeline.py beeline_settings.json 0

# all tasks on SLURM (24 tasks for beeline_settings.json, 18 for the 12,000-clone file)
sbatch --array=0-23 run_beeline.sbatch
sbatch --array=0,1,3,4,6,7,9,10,12,13,15,16 run_beeline_synthetic_12k_clones.sbatch
sbatch --array=2,5,8,11,14,17               run_beeline_synthetic_12k_clones_genie3.sbatch
```

Edit the `#SBATCH` account, partition, cores and memory to match your cluster. Tasks can be resumed: a method whose `rankedEdges.csv` already exists is skipped, so a task that hit the time limit can be submitted again.

Compute: the `main` group takes about 3 min and GRNBoost2 under 1 min per 10-gene, 24,000-cell piece. GENIE3 takes about 1.5 min, ~4 cores and up to 18 GB per piece (up to 33 GB on the largest inputs). That is why the GENIE3 group runs fewer pieces at a time.

## Changes to BEELINE

`beeline_core/` is taken from BEELINE (https://github.com/Murali-group/Beeline, commit 37464085, GPL-3.0, `beeline_core/LICENSE`). Only the seven methods above are kept. The method algorithms are unchanged. The changes come in two steps.

**1. Running without Docker** (`beeline_core/Beeline_local_changes_vs_upstream_37464085.patch`, a `git diff` against upstream 37464085):

- `BLRun/*Runner.py`: each method is called directly (arboreto python, Julia, Rscript, the scSGL env) instead of through `docker run`, because Docker is not available on the cluster. The `/usr/bin/time -v` timing of BEELINE is kept.
- `BLRunner.py`: new options `--skip-populated` (skip a method whose output folder is already filled; this is how a task resumes), `--yes` (overwrite without asking, needed under SLURM) and `--reverse` (go through the runs in reverse order).
- `utils/environment.yml`, `utils/setupAnacondaVENV.sh`: the BEELINE env without the documentation packages, built with mamba.

The patch covers the whole BEELINE checkout, so it also lists runners of methods that are not kept here (GRISLI, GRNVBEM, JUMP3, LEAP, SCRIBE, SINCERITIES, SINGE) and the `utils/` files. In this folder, `environments/` replaces `utils/`.

**2. Changes in this repository** (on top of the patch):

- `BLRun/settings.py` (new): reads the `environment` block and `seed` of the settings file named by `$BEELINE_SETTINGS` (set by `run_beeline.py`). After step 1, the runners had the software paths written into them.
- `BLRun/genie3Runner.py`, `grnboost2Runner.py`, `pidcRunner.py`, `ppcorRunner.py`, `scodeRunner.py`, `scsglRunner.py`: software paths from `settings.py`. GENIE3, GRNBoost2 and SCODE also pass the seed.
- `Algorithms/ARBORETO/runArboreto.py`: optional `--seed`, passed to arboreto's `genie3` / `grnboost2`.
- `Algorithms/SCODE/SCODE_src/SCODE.R`, `run_R.rb`: optional seed argument; `set.seed(seed + repeat)` for each SCODE repeat.
- `BLRunner.py`: only the seven runners are imported. `run_beeline.py` calls it with `--yes --skip-populated`.
- Docstrings and `# %%` cell markers added (comments only).

The `README.md` files in `beeline_core/Algorithms/*/` and the `Dockerfile`s come from BEELINE. They describe how each method was added to BEELINE, and the runs here do not use them. Here the methods run from the conda envs above, not from Docker.
