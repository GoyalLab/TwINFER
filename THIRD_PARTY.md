# Third-party code and data used by this repository

Updated 2026-12-06. Only what the final figure and benchmark pipelines use is listed.

## BEELINE (Murali-group/Beeline), GNU GPL v3
Upstream: https://github.com/Murali-group/Beeline, commit 37464085 (merge of PR #139), branch master.
- `paper_analysis/benchmarks/beeline/beeline_core/`: the copy of BEELINE that runs the benchmark methods (`run_beeline.py` in the folder above it). It holds `BLRunner.py`, the method runners in `BLRun/` and the method scripts in `Algorithms/` (ARBORETO, PIDC, PPCOR, SCODE, SCSGL; SCSGL carries its own LICENSE). Files are unchanged from the BEELINE checkout, except that the paths of the installed software come from `BLRun/settings.py`. License: `beeline_core/LICENSE` (GPL v3).
- `benchmarks/beeline/vendored/` (the only content left in the top-level `benchmarks/` folder): a reference copy of the BEELINE evaluation, plotting and runner code (`BLEval/`, `BLPlot/`, `BLRun/`, `utils/`, `BLRunner.py`, `BLEvaluator.py`, `BLPlotter.py`). It is not run. The synthetic and the real-network benchmarks both run BEELINE through `paper_analysis/benchmarks/beeline/run_beeline.py` and its `beeline_core/`. License and original README: `vendored/LICENSE`, `vendored/README.md`. The runners of unused methods are kept only because `BLRun/__init__` imports them all.
- Methods run in the benchmarks: PIDC, PPCOR, SCODE, SCSGL, PEARSON, GRNBoost2, GENIE3 (GRNBoost2 and GENIE3 through arboreto).
- Local changes to the vendored copy are listed in the patch `_archive/nonfinal_code_20261206/benchmarks/beeline/patches/Beeline_local_changes_vs_upstream_37464085.patch` (archived, kept for reference).
- The runs need the separate conda environment `BEELINE` (see `env.sh`, `BEELINE_PYTHON`) and the environment files in `paper_analysis/benchmarks/beeline/environments/`.

## BoolODE (Murali-group/BoolODE), upstream commit ba8884a
Not vendored and not run. It is used for its data only:
- The curated Boolean rule files and initial conditions of the networks mCAD, VSC, HSC and GSD (`data/` of the BoolODE checkout). `paper_analysis/benchmarks/real_network/simulation_code/make_rule_files.py` builds the rule files of the real-network benchmark from them; the simulations (`simulate_real_networks_rule_model_ssa.py`) read the files written there.
- The rule-file format (`Gene<TAB>Rule`). The rules of the three generated networks (B cell, EMT, pluripotent) are written in the same format from the signed edges.
- The simulations themselves are TwINFER's own Gillespie / SSA code, not BoolODE's simulator.
- The rule files the final simulations read are written by `make_rule_files.py` into `final_figure_data/benchmarks/real_network/input_folder/rules/`; the BoolODE checkout (`TWINFER_BOOLODE_PATH` in `env.sh`, default `<project root>/code/BoolODE`) is only needed to rebuild them.

## Data sources used by the figures
- ChIP-Atlas (TF-target lists, experiment list), MSigDB hallmark gene sets and the melanoma gene sets are read from `final_figure_data/real_data_analysis_and_melanoma/input_folder/` and `final_figure_data/hpsc_data_analysis/input_folder/`; see the README of each figure for the source and date of each file.

## Code from collaborators
- `real_data_scripts/hPSC_2timepoint_endo_20261024/yscher_copy_endo2_direction_test_rho_dag_and_L.py`: copy of yscher's direction test of the 2-way endoderm dataset (read-only reference; the original stays in yscher's folder).
- Clone calls (singletCode) and candidate lists of yscher are read from yscher's folders and are not copied into this repository.
