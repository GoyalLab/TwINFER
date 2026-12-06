#!/bin/bash
#SBATCH -A b1042
#SBATCH -p genomics
#SBATCH -N 1
# BEELINE launcher that uses all the cores of its job: the run is split into one BLRunner process per (network, replicate) and WORKERS of them run at the same time.
# Why: run_beeline.sh runs ONE BLRunner process (~1 core for the main methods and GRNBOOST2; GENIE3 ~8 cores); measured on the baseline jobs (see reference note beeline-launcher-single-vs-parallel).
# How  : the config of the run (benchmarks/beeline/runs/<run>.env -> CONFIG) is read; for every enabled network and replicate a sub-config is written to <Beeline>/config-files/_<run>_per_rep/<network>_rep<k>.yaml
#        that lists the runs simrep<k>_n<N>_* of that replicate explicitly (BLRunner's 'runs' field), then WORKERS BLRunner processes work through the sub-configs (xargs -P).
#        Different (network, replicate) pieces write to different run folders of the output directory, so they cannot collide; --skip-populated resumes a killed run (finished runs have a rankedEdges.csv).
# Usage: source env.sh (or export TWINFER_CODE_ROOT, TWINFER_PROJECT_ROOT, TWINFER_BEELINE_PATH);  bash run_beeline_parallel.sh <run-name> <workers> [--dry-run]
#        sbatch <resources> --output=<logdir>/beeline_%j.out run_beeline_parallel.sh <run-name> <workers>        (run-name = file in runs/<run-name>.env; resources: 16 cores for 16 workers)
# Test settings (environment): ONLY_DATASETS=mCAD,VSC  ONLY_REPS=0,1  OUTPUT_DIR_OVERRIDE=<dir>  restrict the pieces / redirect the output.
set -eo pipefail
: "${TWINFER_CODE_ROOT:?set TWINFER_CODE_ROOT}"; : "${TWINFER_PROJECT_ROOT:?set TWINFER_PROJECT_ROOT}"; : "${TWINFER_BEELINE_PATH:?set TWINFER_BEELINE_PATH}"
RUN="${1:?usage: run_beeline_parallel.sh <run-name> <workers> [--dry-run]}"; WORKERS="${2:?workers}"; DRY=0; [ "${3:-}" = "--dry-run" ] && DRY=1
ENVFILE="${TWINFER_CODE_ROOT}/benchmarks/beeline/runs/${RUN}.env"; [ -f "$ENVFILE" ] || { echo "no such run: $ENVFILE" >&2; exit 2; }
CONFIG=""; MODULES=""; LOG_DIR_REL=""; DESC=""
source "$ENVFILE"
BEELINE_PYTHON="${BEELINE_PYTHON:-/home/gzu5140/.conda/envs/BEELINE/bin/python}"
LOG_DIR="${TWINFER_PROJECT_ROOT}/${LOG_DIR_REL}"; mkdir -p "$LOG_DIR"
if [ -n "$MODULES" ] && [ "$DRY" = 0 ]; then module load $MODULES; fi
cd "$TWINFER_BEELINE_PATH"
echo "[$(date)] run: $RUN ($DESC), $WORKERS workers"
SUBDIR="config-files/_${RUN}_per_rep"; rm -rf "$SUBDIR"; mkdir -p "$SUBDIR"
# sub-configs: one per (network, replicate); prints their paths
SUBCONFIGS=$("$BEELINE_PYTHON" - "$CONFIG" "$SUBDIR" <<'PYEOF'
import os, re, sys
from pathlib import Path
import yaml
config_path, subdir = sys.argv[1], Path(sys.argv[2])
cfg = yaml.safe_load(open(config_path)); only_ds = os.environ.get("ONLY_DATASETS"); only_rep = os.environ.get("ONLY_REPS")
only_ds = set(only_ds.split(",")) if only_ds else None; only_rep = set(only_rep.split(",")) if only_rep else None
if os.environ.get("OUTPUT_DIR_OVERRIDE"):
    cfg["output_settings"]["output_dir"] = os.environ["OUTPUT_DIR_OVERRIDE"]
input_dir = Path.cwd() / cfg["input_settings"]["input_dir"]
for ds in cfg["input_settings"]["datasets"]:
    if not ds.get("should_run", [True])[0] or (only_ds and ds["dataset_id"] not in only_ds):
        continue
    runs_by_rep = {}
    for d in sorted((input_dir / ds["dataset_id"]).iterdir()):
        m = re.match(r"simrep(\d+)_", d.name)
        if d.is_dir() and m:
            runs_by_rep.setdefault(m.group(1), []).append({"run_id": d.name})
    for rep, runs in sorted(runs_by_rep.items(), key=lambda kv: int(kv[0])):
        if only_rep and rep not in only_rep:
            continue
        sub = dict(cfg); sub["input_settings"] = dict(cfg["input_settings"])
        sub["input_settings"]["datasets"] = [dict(dataset_id=ds["dataset_id"], should_run=[True], groundTruthNetwork=ds.get("groundTruthNetwork", "GroundTruthNetwork.csv"), runs=runs)]
        path = subdir / f"{ds['dataset_id']}_rep{rep}.yaml"; yaml.safe_dump(sub, open(path, "w"), sort_keys=False); print(path)
PYEOF
)
N=$(echo "$SUBCONFIGS" | grep -c . || true); echo "$N sub-configs (network x replicate) in $SUBDIR"
[ "$N" -gt 0 ] || { echo "nothing to run" >&2; exit 3; }
run_one() { cfg="$1"; name=$(basename "$cfg" .yaml); "$BEELINE_PYTHON" BLRunner.py --config "$cfg" --yes --skip-populated > "${LOG_DIR}/${RUN_NAME}_${name}.out" 2> "${LOG_DIR}/${RUN_NAME}_${name}.err"; }
export -f run_one; export BEELINE_PYTHON LOG_DIR; export RUN_NAME="$RUN"
if [ "$DRY" = 1 ]; then echo "$SUBCONFIGS" | head -5 | sed 's/^/dry-run: BLRunner.py --config /'; echo "... ($N in total, $WORKERS at a time)"; exit 0; fi
echo "$SUBCONFIGS" | xargs -P "$WORKERS" -I CFG bash -c 'run_one "$@"' _ CFG
echo "[$(date)] done: $RUN"
