"""BEELINE configs for the rule-model runs with per-regulator K (inputs from network_benchmarks/to_beeline/build_new_k_beeline_inputs.py): two designs, each with a main config
(PIDC, PPCOR, SCODE, SCSGL, PEARSON), a GRNBOOST2 config and a GENIE3 config, same algorithm settings as config_real_networks_t20_all.yaml. Datasets: mCAD, VSC, HSC, GSD, Pluripotent
(every run sub-directory simrep<k>_n<N>_* is one run). Output -> analysis_data/paper_analysis/real_networks/beeline_new_k_<design>/.
Usage   : source env.sh; python generate_new_k_configs.py
"""
import copy
from pathlib import Path

import yaml

from twinfer.utils.paths import get_data_root, get_external_repo_path

ROOT = get_data_root().parent
BEELINE = get_external_repo_path("beeline")
TEMPLATE = BEELINE / "config-files/config_real_networks_t20_all.yaml"
# NETS = ["mCAD", "VSC", "HSC", "GSD", "Pluripotent"]      # [2026-11-08 replaced: B cell and EMT added]
# NETS = ["mCAD", "VSC", "HSC", "GSD", "Pluripotent", "B_cell_activation", "EMT"]      # [2026-11-08 replaced: EMT runs at the 600 h division (inputs *_div600), the others at 200 h]
NETS = ["mCAD", "VSC", "HSC", "GSD", "Pluripotent", "B_cell_activation"]
VARIANTS = {"": NETS, "_div600": ["EMT"]}      # input-folder / output-folder suffix -> networks
DESIGNS = {"same_t20": "rule_model_new_k_same_t20", "cross_t1_20": "rule_model_new_k_cross_t1_20"}
MAIN = {"PIDC", "PPCOR", "SCODE", "SCSGL", "PEARSON"}
# HEAVY = {"GENIE3", "GRNBOOST2"}      # [2026-11-07 replaced: GENIE3 and GRNBOOST2 now run as separate jobs]

base = yaml.safe_load(open(TEMPLATE))
for suffix, nets in VARIANTS.items():
  for design, folder in DESIGNS.items():
    for kind, on in (("", MAIN), ("_grnboost2", {"GRNBOOST2"}), ("_genie3", {"GENIE3"})):
        cfg = copy.deepcopy(base)
        cfg["input_settings"]["input_dir"] = f"inputs/{folder}{suffix}"
        for alg in cfg["input_settings"]["algorithms"]:
            alg["should_run"] = [alg["algorithm_id"] in on]
        cfg["input_settings"]["datasets"] = [dict(dataset_id=n, should_run=[True], scan_run_subdirectories=True, groundTruthNetwork="GroundTruthNetwork.csv") for n in nets]
        cfg["output_settings"]["output_dir"] = str(ROOT / f"analysis_data/paper_analysis/real_networks/beeline_new_k_{design}{suffix}")
        out = BEELINE / f"config-files/config_new_k_{design}{suffix}{kind}.yaml"
        yaml.safe_dump(cfg, open(out, "w"), sort_keys=False); print("wrote", out.name, nets, "| algorithms on:", [a["algorithm_id"] for a in cfg["input_settings"]["algorithms"] if a["should_run"][0]])
        if suffix:      # run file for run_beeline.sh, copied from the 200 h one
            src = Path(__file__).resolve().parents[1] / "runs" / f"new_k_{design}{kind}.env"; text = src.read_text()
            text = text.replace(f"config_new_k_{design}{kind}.yaml", f"config_new_k_{design}{suffix}{kind}.yaml").replace(f"beeline_new_k_{design}/logs", f"beeline_new_k_{design}{suffix}/logs")
            text = text.replace(f"new_k_{design}{kind}:", f"new_k_{design}{suffix}{kind}:").replace("5 networks", "EMT (division 600 h), 1 network")
            (src.parent / f"new_k_{design}{suffix}{kind}.env").write_text(text)
