"""Run the BEELINE methods (GENIE3, GRNBoost2, PEARSON, PIDC, PPCOR, SCODE, SCSGL) on the synthetic-network simulations.

Every simulation file (6000 clones = twin pairs) gives one BEELINE dataset of 12,000 cells, expression = gene_<i>_mRNA, in two schemes
(the same cells that run_twinfer.py scores, so every method sees the same input):
  t20_all  both sisters of all 6000 clones at 20 h after the division; PseudoTime = 20 for every cell (a single snapshot, no ordering)
  t1_t20   the clone split of the twinfer package (multiple_time_points, seed 101010): 1500 twin pairs measured at 1 h, 1500 at 20 h and 3000 cross
           clones with one sister at 1 h and the other at 20 h; PseudoTime = the measurement time (1 or 20)
Steps: (1) write the BEELINE inputs, (2) write the two BEELINE configs per set, (3) run BLRunner.py on them.
GENIE3 and GRNBoost2 get their own config (memory); the other five share one. Same algorithm settings as in the paper
(PPCOR pVal 0.01; SCODE z 4, nIter 200, nRep 2; SCSGL pos/neg density 0.45, correlation).

Inputs  : <project>/final_figure_data/benchmarks/synthetic_network/simulation_data/network_configurations_6k_clones/<set>/df_*.csv  and  <input_folder>/<set>/<network>.txt
Outputs : <simulation_data>/beeline_input/<scheme>/<set>/<network>/{GroundTruthNetwork.csv, simrep<k>/{ExpressionData.csv, PseudoTime.csv}}   [2026-12-01: was <analysis_data>/beeline_input; --input_root]
          <analysis_data>/beeline_config/<scheme>/<set>_main.yaml, <set>_genie3_grnboost2.yaml
          <analysis_data>/beeline_output/<scheme>/<set>/<network>/simrep<k>/<METHOD>/rankedEdges.csv     (read by compute_metrics.py)
Usage   : source env.sh
          python run_beeline.py --prepare_only            # inputs + configs of both schemes only (fast, no BEELINE needed)
          python run_beeline.py --dry_run                 # print the BLRunner commands
          python run_beeline.py                           # run BEELINE; run this inside a SLURM job, e.g.
              sbatch --array=0-3 --cpus-per-task=16 --mem=32G -t 48:00:00 ... --wrap "python run_beeline.py --task $SLURM_ARRAY_TASK_ID"
          --schemes t20_all (or t1_t20) runs one scheme only. --task i runs only config i of the list (the order is scheme, set, group, shard; --groups, --shards and --sets change the list; --dry_run prints it) (0 = six_gene main, 1 = six_gene GENIE3+GRNBoost2, 2 = cycle_chain main, 3 = cycle_chain GENIE3+GRNBoost2)
          resumable: BLRunner skips algorithms whose output already exists
Requires: [2026-12-01] the BEELINE copy in paper_analysis/benchmarks/beeline/beeline_core (its software paths: beeline/beeline_settings.json; the full runs
          are easier with beeline/run_beeline.sbatch), formerly a BEELINE checkout ($TWINFER_BEELINE_PATH, BLRunner.py + Algorithms/), the BEELINE conda env ($BEELINE_PYTHON), and, as in the BEELINE
          install here, `module load julia/1.10.2 R/4.2.3 ruby/3.1.0-gcc-4.8.5` before running
Runtime : hours per config (630 datasets x 7 methods); inputs and configs take about 20 minutes per scheme
"""
import argparse
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from twinfer.inference.covariance_decomposition_z_scores import _split_clones
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
SCHEMES = ("t20_all", "t1_t20")
SETS = ("six_gene_random_networks", "cycle_chain_autoreg_networks", "cycle_networks")
FILE = re.compile(r"^df_(grn_.+?_rep\d+)_rep(\d+)_\d{8}_\d{6}_ncells_\d+_\1_rep\2_[0-9a-fA-F]+\.csv$")
ALGORITHMS = [
    {"algorithm_id": "PIDC", "image": "grnbeeline/pidc:base", "should_run": [True]},
    {"algorithm_id": "GENIE3", "image": "grnbeeline/arboreto:base", "should_run": [False]},
    {"algorithm_id": "GRNBOOST2", "image": "grnbeeline/arboreto:base", "should_run": [False]},
    {"algorithm_id": "PPCOR", "image": "grnbeeline/ppcor:base", "should_run": [True], "params": {"pVal": [0.01]}},
    {"algorithm_id": "SCODE", "image": "grnbeeline/scode:base", "should_run": [True], "params": {"z": [4], "nIter": [200], "nRep": [2]}},
    {"algorithm_id": "SCSGL", "image": "grnbeeline/scsgl:base", "should_run": [True],
     "params": {"pos_density": [0.45], "neg_density": [0.45], "assoc": ["correlation"]}},
    {"algorithm_id": "PEARSON", "image": "local", "should_run": [True]},
]


def algorithms(group):
    """group 'main': everything except GENIE3 / GRNBOOST2; group 'genie3_grnboost2': only those two."""
    out = []
    for a in ALGORITHMS:
        a = {k: (list(v) if isinstance(v, list) else v) for k, v in a.items()}
        a["should_run"] = [(a["algorithm_id"] in ("GENIE3", "GRNBOOST2")) == (group == "genie3_grnboost2")]
        out.append(a)
    return out


def ground_truth(matrix_file, out_file):
    """Signed matrix (rows = regulators, columns = targets) -> BEELINE edge list Gene1, Gene2, Type."""
    matrix = pd.read_csv(matrix_file, header=None).to_numpy()
    edges = [(f"gene_{i + 1}", f"gene_{j + 1}", "+" if matrix[i, j] > 0 else "-")
             for i in range(len(matrix)) for j in range(len(matrix)) if matrix[i, j] != 0]
    pd.DataFrame(edges, columns=["Gene1", "Gene2", "Type"]).to_csv(out_file, index=False)
    return len(matrix)


def cells_of_scheme(table, scheme, t1, t2, seed=101010, split=(1, 1, 2)):
    """The 12,000 cells of a scheme. table: cell_id, time_step, replicate, clone_id, genes.
    t1_t20: the split of infer_with_twinfer (multiple_time_points): RandomState(seed), _split_clones of the sorted clone ids, then the sister measured at t1
    of every cross clone is drawn with rng.randint(1, 3); the other sister is measured at t2."""
    if scheme == "t20_all":
        return table[table.time_step == t2].sort_values(["clone_id", "replicate"]).reset_index(drop=True)
    rng = np.random.RandomState(seed)
    twins_a, twins_b, cross = _split_clones(sorted(table.clone_id.unique()), split, rng)
    sister_a = rng.randint(1, 3, len(cross))
    key = table.set_index(["clone_id", "replicate", "time_step"])
    wanted = [(c, r, t1) for c in twins_a for r in (1, 2)] + [(c, r, t2) for c in twins_b for r in (1, 2)] \
        + [(c, s, t1) for c, s in zip(cross, sister_a)] + [(c, 3 - s, t2) for c, s in zip(cross, sister_a)]
    return key.loc[wanted].reset_index()


def simulations_of_set(args, name):
    """[(network, replicate, path, matrix_file)] of one set. cycle_networks: the pure cycles cycle_g3 ... cycle_g6 from <cycle_simulation_folder>/cyclic_g<n>/ (simulate_cyclic_networks.py)."""
    out = []
    if name == "cycle_networks":
        for n in (3, 4, 5, 6):
            matrix = Path(args.input_folder) / name / f"cycle_g{n}.txt"
            for path in sorted((Path(args.cycle_simulation_folder) / f"cyclic_g{n}").glob("df_*.csv")):
                m = re.search(rf"_cyclic_g{n}_rep_(\d+)_[0-9a-fA-F]+\.csv$", path.name)
                if m and matrix.exists():
                    out.append((f"cycle_g{n}", int(m.group(1)), path, matrix))
        return out
    for path in sorted((Path(args.simulation_folder) / name).glob("df_*.csv")):
        m = FILE.match(path.name)
        matrix = Path(args.input_folder) / name / f"{m.group(1)}.txt" if m else None
        if m and matrix.exists():
            out.append((m.group(1), int(m.group(2)), path, matrix))
    return out


def write_inputs(args):
    for scheme in args.schemes:
        for name in args.sets:
            for network, replicate, path, matrix in simulations_of_set(args, name):
                # net_dir = Path(args.output) / "beeline_input" / scheme / name / network      # [2026-12-01 replaced: inputs live next to the simulations]
                net_dir = Path(args.input_root) / scheme / name / network
                run_dir = net_dir / f"simrep{replicate}"
                if (run_dir / "ExpressionData.csv").exists() and (run_dir / "PseudoTime.csv").exists():
                    continue
                net_dir.mkdir(parents=True, exist_ok=True)
                n_genes = ground_truth(matrix, net_dir / "GroundTruthNetwork.csv")
                genes = [f"gene_{i + 1}_mRNA" for i in range(n_genes)]
                table = pd.read_csv(path, usecols=["cell_id", "time_step", "replicate", "clone_id"] + genes)
                table = cells_of_scheme(table, scheme, args.t1, args.t2)
                # assert len(table) == 12000, f"{path.name}: {len(table)} cells"   # [2026-12-02 replaced: 12k-clone simulations give 24,000 cells]
                n_cells = 2 * int(re.search(r"_ncells_(\d+)_", path.name).group(1))      # [2026-12-02] both sisters of every clone (t20_all) or the 1:1:2 split (t1_t20)
                assert len(table) == n_cells, f"{path.name}: {len(table)} cells, expected {n_cells}"
                labels = [f"cell{c}_t{t}" for c, t in zip(table.cell_id, table.time_step)]
                expression = table[genes].T
                expression.columns, expression.index = labels, [f"gene_{i + 1}" for i in range(n_genes)]
                run_dir.mkdir(exist_ok=True)
                expression.to_csv(run_dir / "ExpressionData.csv")
                pd.DataFrame({"PseudoTime1": table.time_step.to_numpy()}, index=labels).to_csv(run_dir / "PseudoTime.csv")
                print("input", scheme, name, network, replicate, flush=True)


def write_configs(args, write=True):
    """One yaml per (scheme, set, group[, shard]); returns them in the order of --task. --groups restricts the groups (main = PIDC, PPCOR, SCODE, SCSGL, PEARSON; genie3_grnboost2), --shards n splits the datasets
    of every config over n yamls (dataset i goes to shard i mod n) so that the shards run as separate array tasks. write=False only returns the paths (they must exist: run_only)."""
    configs = []
    for scheme in args.schemes:
        for name in args.sets:
            # input_dir = Path(args.output) / "beeline_input" / scheme / name      # [2026-12-01 replaced]
            input_dir = Path(args.input_root) / scheme / name
            datasets = [{"dataset_id": p.name, "should_run": [True], "scan_run_subdirectories": True, "groundTruthNetwork": "GroundTruthNetwork.csv"}
                        for p in sorted(input_dir.iterdir()) if (p / "GroundTruthNetwork.csv").exists()]
            for group in args.groups:
                for shard in range(args.shards):
                    config = {"input_settings": {"input_dir": str(input_dir), "algorithms": algorithms(group), "datasets": datasets[shard::args.shards]},
                              "output_settings": {"output_dir": str(Path(args.output) / "beeline_output" / scheme / name), "experiment_id": ""}}
                    tag = "" if args.shards == 1 else f"_shard{shard + 1}of{args.shards}"
                    path = Path(args.output) / "beeline_config" / scheme / f"{name}_{group}{tag}.yaml"
                    if write:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        yaml.dump(config, open(path, "w"), sort_keys=False)
                    elif not path.exists():
                        raise SystemExit(f"{path} does not exist: run `python run_beeline.py ... --prepare_only` with the same arguments first")
                    configs.append(path)
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    # parser.add_argument("--cycle_simulation_folder", default=str(ROOT / "simulation_data" / "synthetic_network"), help="folder with cyclic_g3 ... cyclic_g6 (set cycle_networks)")   # [2026-11-17 replaced: final simulation folder, no links]
    parser.add_argument("--cycle_simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "synthetic_network" / "simulation_data"), help="folder with cyclic_g3 ... cyclic_g6 (set cycle_networks)")
    # parser.add_argument("--simulation_folder", default=str(ROOT / "simulation_data" / "network_configurations_6k_clones"))   # [2026-11-17 replaced: final simulation folder, no links]
    parser.add_argument("--simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "synthetic_network" / "simulation_data" / "network_configurations_6k_clones"))
    parser.add_argument("--input_folder", default=str(FIGURE / "input_folder"))
    parser.add_argument("--output", default=str(FIGURE / "analysis_data"))
    parser.add_argument("--input_root", default=str(FIGURE / "simulation_data" / "beeline_input"), help="where the BEELINE inputs are written / read")   # [2026-12-01]
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=SCHEMES)
    parser.add_argument("--t1", type=int, default=1)
    parser.add_argument("--t2", type=int, default=20)
    # parser.add_argument("--beeline_path", default=os.environ.get("TWINFER_BEELINE_PATH", str(ROOT / "code" / "Beeline")))   # [2026-12-01 replaced: BEELINE copy in the repository]
    parser.add_argument("--beeline_path", default=str(Path(__file__).resolve().parents[2] / "beeline" / "beeline_core"))
    parser.add_argument("--beeline_settings", default=str(Path(__file__).resolve().parents[2] / "beeline" / "beeline_settings.json"), help="software paths of the BEELINE methods")   # [2026-12-01]
    parser.add_argument("--beeline_python", default=os.environ.get("BEELINE_PYTHON"), help="python of the BEELINE conda env (default: $BEELINE_PYTHON)")
    parser.add_argument("--groups", nargs="+", default=["main", "genie3_grnboost2"], choices=["main", "genie3_grnboost2"], help="which BEELINE groups (default both)")
    parser.add_argument("--shards", type=int, default=1, help="split every config over this many yamls (array tasks)")
    parser.add_argument("--run_only", action="store_true", help="do not write inputs or configs (prepare them once with --prepare_only); used by the SLURM tasks")
    parser.add_argument("--task", type=int, default=None, help="run only this config (see above)")
    parser.add_argument("--prepare_only", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    if not (args.prepare_only or args.dry_run or args.beeline_python):
        parser.error("set BEELINE_PYTHON (or --beeline_python): the python of the BEELINE conda env")
    if args.run_only:
        configs = write_configs(args, write=False)
    else:
        write_inputs(args)
        configs = write_configs(args)
    if args.prepare_only:
        return
    for i, config in enumerate(configs):
        if args.task is not None and i != args.task:
            continue
        command = [args.beeline_python, "BLRunner.py", "--config", str(config), "--yes", "--skip-populated"]
        print(i, " ".join(command), flush=True)
        if not args.dry_run:
            # subprocess.run(command, cwd=args.beeline_path, check=True)      # [2026-12-01 replaced: the runners read their software paths from the settings file]
            subprocess.run(command, cwd=args.beeline_path, check=True, env=dict(os.environ, BEELINE_SETTINGS=args.beeline_settings))


if __name__ == "__main__":
    main()
