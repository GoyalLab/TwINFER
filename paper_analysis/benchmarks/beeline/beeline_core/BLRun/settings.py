"""[2026-12-01] Environment of the BEELINE methods (software installed outside the repository), read from the "environment" block of
the settings file named by $BEELINE_SETTINGS (default: paper_analysis/benchmarks/beeline/beeline_settings.json).
Why: the runners of the original checkout (code/Beeline/BLRun) had these paths written into them (<checkout>/julia_depot, <checkout>/r_lib,
~/.conda/envs/grnboost310, ~/.conda/envs/scsgl); here they are settings, so the copy in the repository runs against any install.
"""
import json
import os
from pathlib import Path

SETTINGS_FILE = Path(os.environ.get("BEELINE_SETTINGS", Path(__file__).resolve().parents[2] / "beeline_settings.json"))
with open(SETTINGS_FILE) as _handle:
    # ENV = json.load(_handle)["environment"]   # [2026-12-02 replaced: + the "seed" setting]
    _SETTINGS = json.load(_handle)
ENV = _SETTINGS["environment"]
# [2026-12-02] random seed of the stochastic methods (GENIE3, GRNBoost2: arboreto's seed; SCODE: set.seed(seed + repeat) in R).
# Missing or null = unseeded, as in the original BEELINE (the runs before 2026-12-02).
SEED = _SETTINGS.get("seed")
SEED_ARGS = [] if SEED is None else [f"--seed={int(SEED)}"]

JULIA_DEPOT = Path(ENV["julia_depot"])          # Julia packages of PIDC (NetworkInference, LightGraphs)
R_LIBS_USER = Path(ENV["r_lib"])                # R library of PPCOR (ppcor) and SCODE (MASS)
ARBORETO_PYTHON = Path(ENV["arboreto_python"])  # python of the conda env with arboreto (GENIE3, GRNBoost2)
SCSGL_ENV = Path(ENV["scsgl_env"])              # conda env of scSGL (python 3.8 + R 4.1 + rpy2)
