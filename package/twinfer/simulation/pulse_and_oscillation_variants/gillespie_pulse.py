"""Simulation in which the promoter activation rate (k_on) of some genes goes up and back down once, in half of the clones.

The factor on k_on rises linearly from 1 to pulse_factor during the first half of the pulse and falls back to 1 during the second half.
Everything else is the simulation of `gillespie_simulations`.

Run : python -m twinfer.simulation.pulse_and_oscillation_variants.gillespie_pulse settings.json
"""
import numpy as np

from twinfer.simulation.gillespie_simulations import convert_samples_to_df, gillespie_simulation_all_cells, run_simulation, validate_no_stuck_cells
from twinfer.simulation.pulse_and_oscillation_variants.common import (
    Network, divide, label_twins, random_seeds, replace_rate, run_from_settings_file, save_run, twin_time_points)


def add_pulse(reactions, genes, factor, start, duration):
    """Multiply k_on of ``genes`` by a triangular pulse. Times are hours since the start of the simulation."""
    middle, half = start + duration / 2, duration / 2
    for gene in genes:
        rate = f"{{k_on_{gene}}}"
        reactions = replace_rate(reactions, "k_on", gene, f"({rate}*(1.0 + {factor - 1.0!r}*max(0.0, 1.0 - abs(t - {middle!r})/{half!r})))")
    return reactions


def process_param_set(rows, label, base_config):
    """Simulate one parameter set: burn-in, division, twins. The first half of the clones gets the pulse.

    Parameters
    ----------
    rows : list of int
        Row of the parameter file for every gene.
    label : str
        Name of the run, used in the file names.
    base_config : dict
        The settings of `gillespie_simulations.process_param_set` (except log_pi_on and pop0_mat), and
        pulse_genes      genes with a pulse (default ["gene_1"])
        pulse_factor     largest factor on k_on (default 8)
        pulse_start      hours since the start of the simulation (default 1500). A pulse that starts at the division starts at
                         simulation_time_before_division
        pulse_duration   hours from start to end (default 15)

    Returns
    -------
    str
        Path of the saved twin table. Its column "state" is "up" for clones with the pulse and "down" for the others.
    """
    settings = {"pulse_genes": ["gene_1"], "pulse_factor": 8.0, "pulse_start": 1500.0, "pulse_duration": 15.0}
    settings = {name: base_config.get(name, default) for name, default in settings.items()}
    if settings["pulse_duration"] <= 0:
        raise ValueError("pulse_duration must be larger than 0")
    network = Network(rows, base_config)
    n_cells = base_config["n_cells"]
    mother_seeds, division_seed, twin_seeds = random_seeds(base_config, rows)
    pulsed = add_pulse(network.reactions, settings["pulse_genes"], float(settings["pulse_factor"]), float(settings["pulse_start"]),
                       float(settings["pulse_duration"]))
    # Clones of each half, with the reactions of that half.
    halves = [(np.arange(n_cells // 2), network.compile(pulsed)), (np.arange(n_cells // 2, n_cells), network.compile(network.reactions))]
    before = np.arange(0, base_config["simulation_time_before_division"], 1)
    after = twin_time_points(base_config)
    division = base_config["simulation_time_before_division"]
    species = halves[0][1][3]
    mothers = np.empty((n_cells, len(before), len(species)), dtype=np.int64)
    twins = np.empty((2 * n_cells, len(after), len(species)), dtype=np.int64)
    for clones, (start, changes, rates, _, promoters) in halves:
        mothers[clones] = run_simulation(rates, changes, start, before, len(clones), promoter_indices=promoters,
                                         cell_seeds=None if mother_seeds is None else mother_seeds[clones])
    network.warn_if_not_steady(mothers, before, label)
    daughters = np.concatenate(divide(mothers[:, -1, :].T, species, base_config, division_seed), axis=1)
    for clones, (_, changes, rates, _, _) in halves:
        cells = np.concatenate([clones, clones + n_cells])            # both sisters
        stuck = np.zeros(len(cells), dtype=np.int64)
        # The clock goes on after the division, so that the pulse is at the same time for all cells.
        twins[cells] = gillespie_simulation_all_cells(rates, changes, daughters[:, cells], (after + division).astype(float), stuck,
                                                      None if twin_seeds is None else twin_seeds[cells])
        validate_no_stuck_cells(stuck, label=label)
    twin_table = label_twins(convert_samples_to_df(twins, species, time_points=after), n_cells, len(after))
    twin_table["state"] = np.where(twin_table["clone_id"] < n_cells // 2, "up", "down")
    mother_table = convert_samples_to_df(mothers, species, time_points=before)
    mother_table["state"] = np.where(mother_table["cell_id"] < n_cells // 2, "up", "down")
    return save_run(twin_table, mother_table, rows, label, base_config, network, settings)


if __name__ == "__main__":
    run_from_settings_file(process_param_set, "Simulate twins with a pulse of promoter activation.")
