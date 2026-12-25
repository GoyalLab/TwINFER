"""Simulation in which the transcription rate of every gene oscillates, as with the cell cycle.

    k_prod_mRNA(t) = max(0, k_prod_mRNA * (1 + A * sin(OMEGA * t + phase)))

A is the amplitude of the gene (column "A" of the parameter file). The phase belongs to the cell and is shared by its genes. Everything else is
the simulation of `gillespie_simulations`.

Run : python -m twinfer.simulation.pulse_and_oscillation_variants.gillespie_oscillations settings.json
"""
import numpy as np

from twinfer.simulation.gillespie_simulations import convert_samples_to_df, gillespie_simulation_all_cells, run_simulation, validate_no_stuck_cells
from twinfer.simulation.pulse_and_oscillation_variants.common import (
    Network, divide, label_twins, random_seeds, replace_rate, run_from_settings_file, save_run, twin_time_points)

OMEGA = np.pi / 19.0      # one oscillation takes 38 h
PHASE = "Phi"             # the phase of a cell is stored like a molecule count that no reaction changes
PHASE_SCALE = 10000.0     # counts are whole numbers: count = phase in radians x PHASE_SCALE


def add_oscillation(reactions, genes):
    """Let the transcription rate of every gene oscillate."""
    for gene in genes:
        rate = f"{{k_prod_mRNA_{gene}}}"
        reactions = replace_rate(reactions, "k_prod_mRNA", gene,
                                 f"max(0.0, {rate}*(1 + {{A_{gene}}}*np.sin({float(OMEGA)!r}*t + {PHASE}/{PHASE_SCALE!r})))")
    return reactions


def phase_to_count(phase):
    """Phase in radians -> whole number stored in the simulation."""
    return np.round(np.mod(phase, 2 * np.pi) * PHASE_SCALE).astype(np.int64)


def draw_phases(n_cells, scenario, center, spread, seed):
    """Phase of every mother cell: 0 for all ("in_phase" or None), or normally distributed around ``center`` ("out_of_phase")."""
    if scenario in (None, "in_phase"):
        return np.zeros(n_cells)
    if scenario == "out_of_phase":
        return np.random.default_rng(seed).normal(center, spread, n_cells)
    raise ValueError(f'phi_scenario must be "in_phase" or "out_of_phase", but is {scenario!r}')


def draw_division_times(n_cells, division, spread, last_time, seed):
    """Hour at which every mother cell divides: normally distributed around ``division``, rounded to whole hours."""
    times = np.random.default_rng(seed).normal(division, spread, n_cells)
    return np.round(np.clip(times, 0, last_time)).astype(np.int64)


def process_param_set(rows, label, base_config):
    """Simulate one parameter set: burn-in, division, twins.

    Parameters
    ----------
    rows : list of int
        Row of the parameter file for every gene. The file needs the column "A".
    label : str
        Name of the run, used in the file names.
    base_config : dict
        The settings of `gillespie_simulations.process_param_set` (except log_pi_on and pop0_mat), and
        phi_scenario                      "in_phase" (default) or "out_of_phase": do the mother cells share one phase?
        phi_center, sigma_phi_population  mean (0) and spread (0.248) of the phases for "out_of_phase", radians
        phi_seed                          seed of the phases
        dephase_twins, sigma_phi_twin     shift the phase of every twin at the division (False), with this spread (0.04 radians)
        async_division, sigma_t_division  let the cells divide at different times (False), with this spread (1.5 h)
        division_time_seed                seed of the division times

    Returns
    -------
    str
        Path of the saved twin table. time_step counts from the division of the cell. With async_division, division_time is the hour at which the mother divided.
    """
    settings = {"phi_scenario": "in_phase", "phi_center": 0.0, "sigma_phi_population": 0.248, "phi_seed": None, "dephase_twins": False,
                "sigma_phi_twin": 0.04, "async_division": False, "sigma_t_division": 1.5, "division_time_seed": None}
    settings = {name: base_config.get(name, default) for name, default in settings.items()}
    network = Network(rows, base_config)
    missing = [gene for gene in network.genes if f"{{A_{gene}}}" not in network.parameters]
    if missing:
        raise ValueError(f'the parameter file has no amplitude (column "A") for {", ".join(missing)}')
    n_cells = base_config["n_cells"]
    mother_seeds, division_seed, twin_seeds = random_seeds(base_config, rows)
    start, changes, rates, species, promoters = network.compile(add_oscillation(network.reactions, network.genes), extra_species=[PHASE])

    # Mother cells. With different division times the simulation goes on for five spreads, so that late divisions are not cut off.
    last_hour = base_config["simulation_time_before_division"] - 1
    extra = int(np.ceil(5 * settings["sigma_t_division"])) if settings["async_division"] else 0
    before = np.arange(0, last_hour + extra + 1, 1)
    mothers_start = np.repeat(start[:, None], n_cells, axis=1)
    mothers_start[species[PHASE]] = phase_to_count(draw_phases(n_cells, settings["phi_scenario"], settings["phi_center"],
                                                               settings["sigma_phi_population"], settings["phi_seed"]))
    mothers = run_simulation(rates, changes, start, before, n_cells, promoter_indices=promoters, pop0_mat=mothers_start, cell_seeds=mother_seeds)
    network.warn_if_not_steady(mothers, before, label)

    # Division. The clock of the twins starts at 0, so the phase that the mother has reached is handed on to them.
    if settings["async_division"]:
        division_times = draw_division_times(n_cells, last_hour, settings["sigma_t_division"], before[-1], settings["division_time_seed"])
    else:
        division_times = np.full(n_cells, last_hour)
    at_division = mothers[np.arange(n_cells), division_times, :].T
    phase = at_division[species[PHASE]] / PHASE_SCALE + OMEGA * division_times
    noise = np.random.default_rng(np.random.SeedSequence([division_seed, 1]))
    daughters = divide(at_division, species, base_config, division_seed)
    for daughter in daughters:
        shift = noise.normal(0.0, settings["sigma_phi_twin"], n_cells) if settings["dephase_twins"] else 0.0
        daughter[species[PHASE]] = phase_to_count(phase + shift)

    # Twins.
    after = twin_time_points(base_config)
    stuck = np.zeros(2 * n_cells, dtype=np.int64)
    twins = gillespie_simulation_all_cells(rates, changes, np.concatenate(daughters, axis=1), after, stuck, twin_seeds)
    validate_no_stuck_cells(stuck, label=label)
    twin_table = label_twins(convert_samples_to_df(twins, species, time_points=after), n_cells, len(after))
    mother_table = convert_samples_to_df(mothers, species, time_points=before)
    if settings["async_division"]:
        twin_table["division_time"] = division_times[twin_table["clone_id"]]
    return save_run(twin_table, mother_table, rows, label, base_config, network, settings)


if __name__ == "__main__":
    run_from_settings_file(process_param_set, "Simulate twins with oscillating transcription.")
