# The other network-inference methods

Runs the methods TwINFER is compared with on the synthetic and real benchmark networks, and on the 14-gene network (figure_1_network). The scripts are adapted from [BEELINE](https://github.com/Murali-group/Beeline) (commit 37464085, GPL-3.0).

| Method | Code used | Settings |
|---|---|---|
| PIDC | NetworkInference.jl 0.1.0, Julia 1.10 | default |
| PPCOR | ppcor 1.1, R 4.2 | every pair ranked by its partial correlation |
| SCODE | [authors' repository](https://github.com/hmatsu1226/SCODE), commit d481cd8 | z 10, 1,000 iterations, mean of 6 runs |
| SCSGL | [authors' repository](https://github.com/Single-Cell-Graph-Learning/scSGL), commit 7fb2a01 | correlation kernel, positive and negative edge densities 0.45 |
| GRNBoost2, GENIE3 | arboreto 0.1.6 | default |
| GENIE3 (jitter) | arboreto 0.1.6 | counts + a random number between 1e-5 and 1e-3 |

GENIE3 (jitter) is our addition. Many cells have the same low count, and GENIE3 scores no better than chance on such ties. The very small random number breaks the ties without changing the order of different counts. The main figures show GENIE3 (jitter), labelled GENIE3, the supplement the default GENIE3.

Co-expression (Spearman correlation) is computed by `../analysis_code/compute_spearman_baseline.py`.

## Files

| File | Does |
|---|---|
| `run_other_methods.py` | runs one task: one data set with one group of methods |
| `run_other_methods.sbatch` | the same for all tasks on a SLURM cluster |
| `settings.json` | paths, parameters, data sets |
| `beeline_core/` | our copy of BEELINE |
| `environments/` | the packages of the three conda environments, and a script that builds them |

## Run

```bash
source env.sh                                              # from the repository root
cd paper_analysis/benchmarks/beeline
bash environments/build_beeline_envs.sh                    # once
```

Put the paths of the environments and of the data in `settings.json`. Then

```bash
$TWINFER_PYTHON run_other_methods.py settings.json list             # show the tasks
$TWINFER_PYTHON run_other_methods.py settings.json 0                # run the first one
```

with the python named `beeline_python` in the settings, or submit all tasks as described in `run_other_methods.sbatch`. Finished results are skipped, so a stopped task can be submitted again. A method that fails is named at the end of the log.

Input: `<input_dir>/<network>/GroundTruthNetwork.csv` and `<input_dir>/<network>/replicate<k>/{ExpressionData.csv, PseudoTime.csv}`, written by the `build_beeline_inputs.py` scripts of the synthetic and real networks.
Output: `<output_dir>/<network>/replicate<k>/<METHOD>/rankedEdges.csv`.

## Changes to BEELINE

- The methods run directly instead of in Docker containers. The paths come from `settings.json`.
- GENIE3, GRNBoost2, SCODE and SCSGL get a random seed, so a run can be repeated.
- PPCOR: BEELINE gives pairs with p > 0.01 a weight of 0. Here every pair keeps its partial correlation.
- SCODE: the authors' newer code, included unchanged, and the regulator and target of each edge are no longer swapped. Settings, citation and licence note: `beeline_core/Algorithms/SCODE/README.md`.
- SCSGL: the authors' newer code.
- GENIE3 (jitter) was added. Methods that are not used were removed.
- `BLRunner.py`: options to skip finished results, to overwrite without asking and to reverse the order.

BEELINE's own evaluation is not used. The scores are computed by `compute_metrics.py` of the synthetic and real networks.
