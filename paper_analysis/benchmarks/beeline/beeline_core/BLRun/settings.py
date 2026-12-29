"""Paths of the software the methods need, and the random seed, from the settings file named by $BEELINE_SETTINGS
(default: ../../settings.json). Set by run_other_methods.py."""
# %% Imports
import json
import os
from pathlib import Path

# %% Settings
SETTINGS_FILE = Path(os.environ.get("BEELINE_SETTINGS", Path(__file__).resolve().parents[2] / "settings.json"))
_SETTINGS = json.loads(os.path.expandvars(SETTINGS_FILE.read_text()))    # paths may contain environment variables
ENV = _SETTINGS["environment"]
# random seed of the stochastic methods (GENIE3, GRNBoost2: arboreto's seed; SCODE: set.seed(seed + repeat) in R).
# Missing or null = unseeded, as in the original BEELINE.
SEED = _SETTINGS.get("seed")
SEED_ARGS = [] if SEED is None else [f"--seed={int(SEED)}"]

JULIA_DEPOT = Path(ENV["julia_depot"])          # Julia packages of PIDC (NetworkInference, LightGraphs)
R_LIBS_USER = Path(ENV["r_lib"])                # R library of PPCOR (ppcor) and SCODE (MASS)
ARBORETO_PYTHON = Path(ENV["arboreto_python"])  # python of the conda env with arboreto (GENIE3, GRNBoost2)
SCODE_DIR = Path(__file__).resolve().parents[1] / "Algorithms" / "SCODE"      # the authors' SCODE scripts
SCSGL_ENV = Path(ENV["scsgl_env"])              # conda env of scSGL (python 3.8 + R 4.1 + rpy2)
