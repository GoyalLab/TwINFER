"""Steps shared by the pulse and the oscillation simulator. All of them call the functions of `gillespie_simulations`."""
import argparse
import json
import os
import uuid
from datetime import datetime

import numpy as np
import pandas as pd
from numba import set_num_threads

from twinfer.simulation.gillespie_simulations import (
    add_interaction_terms, assign_parameters_to_genes, divide_mother_cell_content, generate_initial_state_from_genes,
    generate_reaction_network_from_matrix, get_promoter_indices, is_steady_state, read_input_matrix, resolve_all_k_add,
    setup_gillespie_params_from_reactions, validate_simulation_inputs)


def replace_rate(reactions, rate, gene, new_rate):
    """Replace the rate constant {rate_gene} by the expression ``new_rate`` in the one reaction that uses it; returns a new table."""
    placeholder = f"{{{rate}_{gene}}}"
    uses = reactions["propensity"].str.count(placeholder.replace("{", r"\{").replace("}", r"\}")).sum()
    if uses != 1:
        raise ValueError(f"{placeholder} should be used once in the reactions, but is used {uses} times")
    return reactions.assign(propensity=[expression.replace(placeholder, new_rate) for expression in reactions["propensity"]])


class Network:
    """Reactions, parameters and initial state of one parameter set, built as in `gillespie_simulations.process_param_set`.

    Attributes: genes, connectivity, reactions, parameters (with the Hill constants K), expected_protein, mode (how two regulators combine).
    """

    def __init__(self, rows, config):
        self.mode = config.get("combinatorial_interaction_type", "additive")
        n_genes, self.connectivity = read_input_matrix(config["path_to_connectivity_matrix"])
        if len(rows) < n_genes:
            raise ValueError(f"the network has {n_genes} genes, but only {len(rows)} parameter rows were given")
        self.reactions, self.genes = generate_reaction_network_from_matrix(self.connectivity, combinatorial_interaction_type=self.mode)
        parameters = assign_parameters_to_genes(config["param_csv"], self.genes, rows)
        n_matrix = np.zeros((n_genes, n_genes)) if config.get("n_matrix") is None else np.array(config["n_matrix"], dtype=float)
        for i, j in zip(*np.nonzero(self.connectivity)):
            if n_matrix[i, j] == 0:
                n_matrix[i, j] = parameters.get(f"{{n_{self.genes[i]}_to_{self.genes[j]}}}", 2.0)
        parameters = resolve_all_k_add(
            param_dict=parameters, connectivity_matrix=self.connectivity, gene_list=self.genes, k_add_list=config.get("k_add_list"),
            k_add_matrix=config.get("k_add_matrix"), use_csv_k_add=config.get("use_csv_k_add", True), combinatorial_interaction_type=self.mode)
        self.expected_protein, self.parameters = add_interaction_terms(
            param_dict=parameters, connectivity_matrix=self.connectivity, gene_list=self.genes, n_matrix=n_matrix, scale_K=config.get("scale_K"),
            use_given_K=config.get("use_given_K", False), K_to_use=config.get("K_to_use"), combinatorial_interaction_type=self.mode)

    def compile(self, reactions, extra_species=()):
        """Compile the reactions: (initial counts, change per reaction, rate function, index of every species, promoter indices)."""
        states = generate_initial_state_from_genes(self.genes)
        states = pd.concat([states, pd.DataFrame([{"species": name, "count": 0} for name in extra_species])], ignore_index=True)
        start, changes, rates, species = setup_gillespie_params_from_reactions(states, reactions, self.parameters)
        validate_simulation_inputs(self.connectivity, self.parameters, start, rates, changes, reactions, species)
        return start, changes, rates, species, get_promoter_indices(species, self.genes)

    def warn_if_not_steady(self, samples, time_points, label):
        """Print a warning if the protein levels before the division are not steady. Returns True if they are."""
        steady = is_steady_state(samples=samples, time_points=time_points, param_dict=self.parameters, interaction_matrix=self.connectivity,
                                 gene_list=self.genes, combinatorial_interaction_type=self.mode)
        if not steady:
            print(f"{label}: the cells may not be at steady state before the division. This is expected while a pulse or an oscillation is running.")
        return steady


def random_seeds(config, rows):
    """Seeds as in `gillespie_simulations`: (one per mother cell, one for the division, one per twin). Without config["seed"] every run differs."""
    n_cells, seed = config["n_cells"], config.get("seed")
    if seed is None:
        return None, 101010, None
    seeds = np.random.SeedSequence([seed, *(int(row) for row in rows)]).generate_state(3 * n_cells + 1)
    return seeds[:n_cells], int(seeds[n_cells]), seeds[n_cells + 1:]


def divide(mothers, species, config, division_seed):
    """Two daughters per mother (species x cells): exact copies, or a binomial split of mRNA and protein with config["divide_binomial"]."""
    if config.get("divide_binomial", False):
        return divide_mother_cell_content(mothers, species_index=species, seed=division_seed, p_major=config.get("p_major", 0.5))
    return mothers.copy(), mothers.copy()


def twin_time_points(config):
    """Hours after the division at which the twins are measured."""
    step = config["twin_measurement_resolution"]
    return np.arange(0, config["twin_simulation_time_after_division"] + step, step)


def label_twins(table, n_cells, n_times):
    """Add the sister (replicate 1 or 2) and the clone of every row. Cells 0 .. n-1 are the first sisters, n .. 2n-1 the second ones."""
    cell = np.repeat(np.arange(2 * n_cells), n_times)
    return table.assign(replicate=1 + cell // n_cells, clone_id=cell % n_cells)


def save_run(twins, before_division, rows, label, config, network, settings):
    """Write the twin table, the table of the cells before the division and one line of the log file; returns the path of the twin table."""
    run_id, timestamp = uuid.uuid4().hex[:8], datetime.now().strftime("%d%m%Y_%H%M%S")
    name = f"df_{label}_{timestamp}_ncells_{config['n_cells']}_{config['type']}_{run_id}.csv"
    os.makedirs(config["output_folder"], exist_ok=True)
    path = os.path.join(config["output_folder"], name)
    twins.to_csv(path, index=False)
    if config.get("save_before_division", True):
        before_division.to_csv(os.path.join(config["output_folder"], f"simulation_before_division_{name}"), index=False)
    record = {"id": run_id, "rows": [int(row) for row in rows], "n_cells": config["n_cells"], "type": config["type"], "timestamp": timestamp,
              "seed": config.get("seed"), **settings, "param_dict": network.parameters, "steady_state": list(map(float, network.expected_protein))}
    os.makedirs(os.path.dirname(os.path.abspath(config["log_file"])), exist_ok=True)
    with open(config["log_file"], "a") as log:
        log.write(json.dumps(record) + "\n")
    return path


def run_from_settings_file(process_param_set, description):
    """Command line of both simulators: one JSON file with the settings of process_param_set and "rows_to_use", a list of parameter sets."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("settings", help='JSON file with the settings; "rows_to_use" lists the parameter rows of every run, e.g. [[0, 0], [1, 1]]')
    with open(parser.parse_args().settings) as file:
        config = json.load(file)
    set_num_threads(config.get("number_of_cores_per_parameter", 4))
    for rows in config["rows_to_use"]:
        print("saved", process_param_set(rows, "row_" + "_".join(map(str, rows)), config))
