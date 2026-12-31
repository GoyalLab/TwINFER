"""Benchmark simulations with binomial division: restart the finished simulations at the division and share out the molecules at random.

The finished simulations gave both sisters an exact copy of the mother, so their rows at hour 0 are the mother cells at the division. Here
    1. the mother cells are read from hour 0 (promoters, mRNA, protein; for EMT also the miRNAs),
    2. all molecules are doubled, and each one goes to either sister with probability 0.5 (the promoter states are copied),
    3. the sisters run for 48 h with independent noise (exact Gillespie algorithm, same model and parameters as before).
The time before the division is not simulated again, so both kinds of division can be compared for the same mother cells.

Input     finished runs of simulate_synthetic_networks.py and simulate_real_networks.py (only read)
Output    <synthetic_output>/<set>/<file name of the input>          same columns and file names as the input
          <real_output>/<network>/<file name of the input>           + gene_order.txt, GroundTruthNetwork.csv
          next to every table: <name>_binomial_division.json         input file, seed and settings; written last, a finished run is skipped
Example
    source env.sh
    python3 simulate_binomial_division.py list      show the simulations and which are done (first the real, then the synthetic networks)
    python3 simulate_binomial_division.py 0 70      run simulations 0 and 70
    sbatch run_simulate_binomial_division.sbatch
Everything that can be changed is in simulation_settings.json; another settings file can be given as an argument.
"""
# %% Imports
import json
import os
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from numba import set_num_threads

from paper_analysis.benchmarks.analysis_code.read_settings import read_json_settings
from paper_analysis.benchmarks.real_network.simulation_code import simulate_real_networks as real
from paper_analysis.benchmarks.synthetic_network.simulation_code import simulate_synthetic_networks as synthetic
from twinfer.simulation import gillespie_simulations as gillespie

# %% Settings
MOLECULES = ("_mRNA", "_protein", "_RNA")        # ends of the column names that are shared out; _RNA = miRNAs of EMT


# %% Mother cells and division
def read_mothers(file, n_clones):
    """State of the mother cells at the division: table with one row per clone and one column per species (hour 0 of the finished simulation)."""
    start = pd.concat(chunk[(chunk.time_step == 0) & (chunk.clone_id < n_clones)] for chunk in pd.read_csv(file, chunksize=200_000))
    first, second = (start[start.replicate == sister].set_index("clone_id").sort_index().drop(columns=["cell_id", "time_step", "replicate"])
                     for sister in (1, 2))
    if len(first) != n_clones or not first.equals(second):
        raise ValueError(f"{file}: expected {n_clones} clones with two identical sisters at hour 0")
    return first


def divide(mothers, seed):
    """Double the molecules of every mother and split them binomially (p = 0.5). Returns the two sisters, tables like ``mothers``."""
    index = {name: i for i, name in enumerate(mothers.columns)}
    sisters = gillespie.divide_mother_cell_content(mothers.to_numpy().T, index, seed=seed, partition_suffixes=MOLECULES, p_major=0.5)
    return [pd.DataFrame(s.T, columns=mothers.columns) for s in sisters]


def random_seeds(name, seed, n_clones):
    """One seed for the division and one for each of the 2 x n_clones sisters; different for every simulation, the same in every run."""
    numbers = np.random.SeedSequence([seed, zlib.crc32(name.encode())]).generate_state(1 + 2 * n_clones)
    return int(numbers[0]), numbers[1:]


# %% Sisters after the division
def run_synthetic(matrix, sisters, hours, seeds, output):
    """Simulate the sisters of a synthetic network (model of the TwINFER simulator, additive regulation) and write their table."""
    n_genes, connectivity = gillespie.read_input_matrix(str(matrix))
    reactions, genes = gillespie.generate_reaction_network_from_matrix(connectivity, combinatorial_interaction_type="additive")
    parameters = gillespie.assign_parameters_to_genes(str(synthetic.INPUT_FOLDER / "parameters.csv"), genes, [0] * n_genes)
    parameters = gillespie.resolve_all_k_add(parameters, connectivity, genes, combinatorial_interaction_type="additive", verbose=False)
    _, parameters = gillespie.add_interaction_terms(parameters, connectivity, genes, combinatorial_interaction_type="additive")
    _, changes, rates, species = gillespie.setup_gillespie_params_from_reactions(
        gillespie.generate_initial_state_from_genes(genes), reactions, parameters)

    start = pd.concat(sisters)[list(species)].to_numpy(dtype=np.int64).T                      # species x cells: all first, then all second sisters
    times, stuck = np.arange(hours + 1), np.zeros(start.shape[1], dtype=np.int64)
    samples = gillespie.gillespie_simulation_all_cells(rates, changes, start, times, stuck, seeds)
    gillespie.validate_no_stuck_cells(stuck, label=output.name)

    table = gillespie.convert_samples_to_df(samples, species, time_points=times)
    n_clones = len(sisters[0])
    table["replicate"], table["clone_id"] = table.cell_id // n_clones + 1, table.cell_id % n_clones
    table.to_csv(f"{output}.tmp", index=False)
    os.replace(f"{output}.tmp", output)


def run_real(network, sisters, hours, seeds, output):
    """Simulate the sisters of a real network (model of simulate_real_networks.py) and write their table."""
    n_clones = len(sisters[0])
    start = pd.concat(sisters).sort_index(kind="stable")                                      # rows 2i and 2i+1 = sisters of clone i
    times = np.arange(hours + 1, dtype=float)

    def state(ending):
        return start[[c for c in start.columns if c.endswith(ending)]].to_numpy(dtype=np.int64)

    if network == "EMT":
        model, k_on = real.emt_model()
        nodes = np.hstack([state("_protein"), state("_RNA")])                                 # 17 genes, then 9 miRNAs
        A, M, X = real.ssa_cells_emt(state("_A"), state("_mRNA"), nodes, model.K.astype(float), model.W.astype(float), times, k_on, model.n_gene,
                                     float(model.prod_mirna), float(model.dr), float(real.MIRNA_C), seeds)
        columns = real.emt_columns(model.n_gene)
        values = lambda t: real.emt_values(model, A[:, t], M[:, t], X[:, t])
    else:
        rules_file = real.RULES / f"{network}_rules.txt"
        genes, code, edges = real.load_rules(rules_file)
        promoter = real.PromoterModel(genes, code, edges)
        k_on = real.compile_k_on(genes, pd.read_csv(rules_file, sep="\t").iloc[:, 1].astype(str).tolist(), promoter)
        K = np.array([real.protein_at_k_on(k) for k in promoter.k_on_at_half_max()])
        twins = real.ssa_cells(state("_A"), state("_mRNA"), state("_protein"), K, times, k_on, seeds)
        columns = real.gene_columns(len(genes))
        values = lambda t: real.gene_values(twins[:, t, 0], twins[:, t, 1], twins[:, t, 2])
    if columns != list(start.columns):
        raise ValueError(f"{network}: the columns of the finished simulation do not match the model")
    real.write_twin_file(str(output), n_clones, hours, columns, values)


# %% Run
def all_simulations(settings):
    """(kind, network or matrix file, input file or None, output folder, name) of every simulation, in the order of the task numbers."""
    simulations = []
    for network in settings["real_networks"]:
        for replicate in range(settings["real_replicates"]):
            name = f"{network}_replicate{replicate}"
            folder = Path(settings["real_input"]) / network
            simulations.append(("real", network, next(folder.glob(f"{name}_div*_twins.csv"), None), Path(settings["real_output"]) / network, name))
    synthetic_settings = read_json_settings(settings["synthetic_settings"])
    for matrix, folder, name in synthetic.all_simulations(synthetic_settings):
        output_folder = Path(settings["synthetic_output"]) / folder.relative_to(synthetic_settings["output_root"])
        simulations.append(("synthetic", matrix, next(folder.glob(f"df_{name}_*_{name}_*.csv"), None), output_folder, name))
    return simulations


def record_file(folder, name):
    """The file that is written last."""
    return folder / f"{name}_binomial_division.json"


def simulate(kind, network, source, folder, name, settings):
    """Divide the mother cells of one finished simulation and run the sisters."""
    if source is None:
        raise FileNotFoundError(f"{name}: no finished simulation found")
    output = folder / source.name
    if output.resolve() == source.resolve():
        raise ValueError(f"{name}: the output would replace the input")
    folder.mkdir(parents=True, exist_ok=True)
    set_num_threads(settings["threads"])
    started = time.time()

    division_seed, sister_seeds = random_seeds(name, settings["seed"], settings["n_clones"])
    mothers = read_mothers(source, settings["n_clones"])
    sisters = divide(mothers, division_seed)
    (run_real if kind == "real" else run_synthetic)(network, sisters, settings["twin_hours"], sister_seeds, output)
    if kind == "real":
        for file in ("gene_order.txt", "GroundTruthNetwork.csv"):
            shutil.copy(source.parent / file, folder / file)

    record = {"input": str(source), "division": "molecules doubled, then split binomially with p = 0.5; promoter states copied",
              "n_clones": settings["n_clones"], "twin_hours": settings["twin_hours"], "seed": settings["seed"], "threads": settings["threads"],
              "seconds": round(time.time() - started)}
    record_file(folder, name).write_text(json.dumps(record, indent=1))
    print(f"{name}: {record['seconds']} s, written to {output}", flush=True)


def main():
    """List the simulations, or run the chosen ones."""
    arguments = sys.argv[1:]
    file = next((a for a in arguments if a.endswith(".json")), Path(__file__).with_name("simulation_settings.json"))
    settings = read_json_settings(file)
    simulations = all_simulations(settings)
    chosen = [int(a) for a in arguments if a.isdigit()]
    if not chosen:
        for i, (kind, _, source, folder, name) in enumerate(simulations):
            print(i, kind, name, "done" if record_file(folder, name).exists() else "" if source else "NO INPUT", sep="\t")
    for i in chosen:
        kind, network, source, folder, name = simulations[i]
        if record_file(folder, name).exists():
            print(f"{name}: already done", flush=True)
        else:
            simulate(kind, network, source, folder, name, settings)


# %% Main
if __name__ == "__main__":
    main()
