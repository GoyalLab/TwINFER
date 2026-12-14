"""BEELINE inputs of the synthetic-network benchmark, from the simulations. One file; the BEELINE methods are then run by paper_analysis/benchmarks/beeline/run_beeline.py
(settings beeline_settings_synthetic_12k_clones.json: runs t20_all and t1_t20 x the three sets).

Figure   : benchmarks / synthetic_network.
Purpose  : every simulation file (one network, one replicate, N clones = twin pairs) gives one BEELINE dataset of 2N cells (expression = gene_<i>_mRNA, genes named gene_<i>), in two schemes
           (the same cells that run_twinfer.py scores, so every method sees the same input):
             t20_all  both sisters of all clones at 20 h after the division; PseudoTime = 20 for every cell (a single snapshot, no ordering)
             t1_t20   the clone split of the twinfer package (multiple_time_points, seed 101010, 1 : 1 : 2): twin pairs measured at 1 h, twin pairs at 20 h and cross clones with one
                      sister at 1 h and the other at 20 h; PseudoTime = the measurement time (1 or 20)
Input    : <project>/final_figure_data/benchmarks/synthetic_network/simulation_data/network_configurations_6k_clones/<set>/df_*.csv (cycle_networks: <simulation_data>/cyclic_g<n>/df_*.csv)
           and the connectivity matrices <input_folder>/<set>/<network>.txt
Output   : <input_root>/<scheme>/<set>/<network>/{GroundTruthNetwork.csv, simrep<k>/{ExpressionData.csv, PseudoTime.csv}}   (input_root default = <simulation_data>/beeline_input)
           existing simrep folders are kept, so the script can be rerun.
Usage    : source env.sh; python build_beeline_inputs.py [--schemes t20_all t1_t20] [--sets six_gene_random_networks cycle_chain_autoreg_networks cycle_networks]
                  [--simulation_folder DIR] [--cycle_simulation_folder DIR] [--input_folder DIR] [--input_root DIR]
History  : the input part of the former run_beeline.py (which also wrote BEELINE yamls and ran BLRunner; archived): the runs are now made by paper_analysis/benchmarks/beeline/run_beeline.py.
Requires : numpy, pandas, twinfer (project root only).
"""
# %% Imports
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from twinfer.inference.covariance_decomposition_z_scores import _split_clones
from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
SCHEMES = ("t20_all", "t1_t20")
SETS = ("six_gene_random_networks", "cycle_chain_autoreg_networks", "cycle_networks")
FILE = re.compile(r"^df_(grn_.+?_rep\d+)_rep(\d+)_\d{8}_\d{6}_ncells_\d+_\1_rep\2_[0-9a-fA-F]+\.csv$")


# %% Functions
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
    """Write the BEELINE inputs (ExpressionData.csv, PseudoTime.csv) of every scheme, set, network and replicate that does not have them yet."""
    for scheme in args.schemes:
        for name in args.sets:
            for network, replicate, path, matrix in simulations_of_set(args, name):
                net_dir = Path(args.input_root) / scheme / name / network
                run_dir = net_dir / f"simrep{replicate}"
                if (run_dir / "ExpressionData.csv").exists() and (run_dir / "PseudoTime.csv").exists():
                    continue
                net_dir.mkdir(parents=True, exist_ok=True)
                n_genes = ground_truth(matrix, net_dir / "GroundTruthNetwork.csv")
                genes = [f"gene_{i + 1}_mRNA" for i in range(n_genes)]
                table = pd.read_csv(path, usecols=["cell_id", "time_step", "replicate", "clone_id"] + genes)
                table = cells_of_scheme(table, scheme, args.t1, args.t2)
                n_cells = 2 * int(re.search(r"_ncells_(\d+)_", path.name).group(1))  # both sisters of every clone (t20_all) or the 1:1:2 split (t1_t20)
                assert len(table) == n_cells, f"{path.name}: {len(table)} cells, expected {n_cells}"
                labels = [f"cell{c}_t{t}" for c, t in zip(table.cell_id, table.time_step)]
                expression = table[genes].T
                expression.columns, expression.index = labels, [f"gene_{i + 1}" for i in range(n_genes)]
                run_dir.mkdir(exist_ok=True)
                expression.to_csv(run_dir / "ExpressionData.csv")
                pd.DataFrame({"PseudoTime1": table.time_step.to_numpy()}, index=labels).to_csv(run_dir / "PseudoTime.csv")
                print("input", scheme, name, network, replicate, flush=True)


def main():
    """Command line entry point of the script: bEELINE inputs of the synthetic-network benchmark, from the simulations."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    parser.add_argument("--cycle_simulation_folder", default=str(FIGURE / "simulation_data"), help="folder with cyclic_g3 ... cyclic_g6 (set cycle_networks)")
    parser.add_argument("--simulation_folder", default=str(FIGURE / "simulation_data" / "network_configurations_6k_clones"))
    parser.add_argument("--input_folder", default=str(FIGURE / "input_folder"))
    parser.add_argument("--input_root", default=str(FIGURE / "simulation_data" / "beeline_input"), help="where the BEELINE inputs are written")
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=SCHEMES)
    parser.add_argument("--t1", type=int, default=1)
    parser.add_argument("--t2", type=int, default=20)
    write_inputs(parser.parse_args())


# %% Main
if __name__ == "__main__":
    main()
