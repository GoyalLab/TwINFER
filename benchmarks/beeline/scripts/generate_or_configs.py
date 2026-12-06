"""BEELINE configs and run files for the NEW 'or' baseline simulations (simulate_rule_model_or_baseline.py; inputs from network_benchmarks/to_beeline/build_or_beeline_inputs.py).
Same layout as generate_new_k_configs.py: two designs (same_t20, cross_t1_20), each with a main config (PIDC, PPCOR, SCODE, SCSGL, PEARSON), a GRNBOOST2 config and a GENIE3 config,
same algorithm settings as config_real_networks_t20_all.yaml; every run sub-directory simrep<k>_n<N>_* of a dataset is one run. EMT (division 600 h) has its own configs (suffix _div600).
Writes  : <Beeline>/config-files/config_or_<design><suffix><kind>.yaml  and  benchmarks/beeline/runs/or_<design><suffix><kind>.env   (kind: '' main, _grnboost2, _genie3)
Output of the runs -> analysis_data/paper_analysis/real_networks/beeline_or_<design><suffix>/
Usage   : source env.sh; python generate_or_configs.py
"""
import copy
import os
from pathlib import Path

import yaml

from twinfer.utils.paths import get_data_root, get_external_repo_path

ROOT = get_data_root().parent
BEELINE = get_external_repo_path("beeline")
RUNS = Path(__file__).resolve().parents[1] / "runs"
TEMPLATE = BEELINE / "config-files/config_real_networks_t20_all.yaml"
VARIANTS = {"": ["mCAD", "VSC", "HSC", "GSD", "Pluripotent", "B_cell_activation"], "_div600": ["EMT"]}      # input / output folder suffix -> networks (EMT at the 600 h division)
TAG = os.environ.get("OR_TAG", "or")      # names the set (baseline: or); changes folder, config and run-file names
DESIGNS = {"same_t20": f"rule_model_{TAG}_same_t20", "cross_t1_20": f"rule_model_{TAG}_cross_t1_20"}
KINDS = (("", {"PIDC", "PPCOR", "SCODE", "SCSGL", "PEARSON"}), ("_grnboost2", {"GRNBOOST2"}), ("_genie3", {"GENIE3"}))
SBATCH_HINT = "-A b1042 -p genomics -N 1 --cpus-per-task=16 --mem 64GB -t 24:00:00"

base = yaml.safe_load(open(TEMPLATE))
for suffix, nets in VARIANTS.items():
    for design, folder in DESIGNS.items():
        for kind, on in KINDS:
            name = f"{TAG}_{design}{suffix}{kind}"
            cfg = copy.deepcopy(base)
            cfg["input_settings"]["input_dir"] = f"inputs/{folder}{suffix}"
            for alg in cfg["input_settings"]["algorithms"]:
                alg["should_run"] = [alg["algorithm_id"] in on]
            cfg["input_settings"]["datasets"] = [dict(dataset_id=n, should_run=[True], scan_run_subdirectories=True, groundTruthNetwork="GroundTruthNetwork.csv") for n in nets]
            cfg["output_settings"]["output_dir"] = str(ROOT / f"analysis_data/paper_analysis/real_networks/beeline_{TAG}_{design}{suffix}")
            out = BEELINE / f"config-files/config_{name}.yaml"
            yaml.safe_dump(cfg, open(out, "w"), sort_keys=False)
            algs = [a["algorithm_id"] for a in cfg["input_settings"]["algorithms"] if a["should_run"][0]]
            what = "EMT (division 600 h)" if suffix else f"{len(nets)} networks"
            env = (f"# Settings for run_beeline.sh -- BEELINE ({', '.join(algs)}) on the 'or' baseline rule-model simulations ({design}{suffix})\n"
                   f'DESC="{name}: {", ".join(algs)} on {what} x 10 replicates x 5 clone numbers"\n'
                   f"MODE=single\nCONFIG=config-files/config_{name}.yaml\nREVERSE=0\nSKIP_POPULATED=1\nREDIRECT_NAME={kind[1:]}\n"
                   f"LOG_DIR_REL=analysis_data/paper_analysis/real_networks/beeline_{TAG}_{design}{suffix}/logs\n"
                   f'MODULES="{"julia/1.10.2 " if kind == "" else ""}R/4.2.3 ruby/3.1.0-gcc-4.8.5"\n'
                   f'SBATCH_HINT="{SBATCH_HINT}"\n')
            (RUNS / f"{name}.env").write_text(env)
            if TAG != "or" and kind == "" and not suffix:      # main config, six networks: one BEELINE process per network in parallel (a single process uses 1 of its CPUs)
                par = (f"# Settings for run_beeline.sh -- same runs as {name}, one BEELINE process per network in parallel (finished runs are skipped)\n"
                       f'DESC="{name}_parallel: {", ".join(algs)} on {what} x 10 replicates x 5 clone numbers, one process per network"\nMODE=per_dataset\nBASE_CONFIG=config-files/config_{name}.yaml\nSUBCONFIG_DIR_NAME=_{name}_per_dataset\n'
                       f'LOG_DIR_REL=analysis_data/paper_analysis/real_networks/beeline_{TAG}_{design}{suffix}/logs\nMODULES="julia/1.10.2 R/4.2.3 ruby/3.1.0-gcc-4.8.5"\nSBATCH_HINT="-A b1042 -p genomics -N 1 --cpus-per-task=8 --mem 32GB -t 24:00:00"\n')
                (RUNS / f"{name}_parallel.env").write_text(par)
            print("wrote", out.name, "+", f"{name}.env", nets, algs)
