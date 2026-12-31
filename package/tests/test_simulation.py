"""Tests of the simulators, with short simulations of few cells."""
import contextlib
import io
import os
import tempfile
import unittest

import numba
import numpy as np
import pandas as pd

from twinfer.simulation import gillespie_drift, gillespie_simulations
from twinfer.simulation.pulse_and_oscillation_variants import gillespie_oscillations, gillespie_pulse

from .common import INPUTS


def simulate(simulator, network="X_to_Y", **options):
    """Run a short simulation and return its twin table."""
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        settings = dict(path_to_connectivity_matrix=str(INPUTS / f"connectivity_matrix_{network}.txt"), param_csv=str(INPUTS / "median_parameter.csv"),
                        simulation_time_before_division=40, twin_simulation_time_after_division=6, twin_measurement_resolution=2, n_cells=20,
                        type="test", output_folder=folder, log_file=f"{folder}/log.jsonl", seed=7) | options
        return pd.read_csv(simulator.process_param_set([0, 1], "test", settings))


def drift_model(matrix, k_add=None):
    """Reactions and parameters of the drift simulator for a network."""
    reactions, genes = gillespie_drift.generate_reaction_network_from_matrix(matrix)
    parameters = gillespie_drift.assign_parameters_to_genes(INPUTS / "median_parameter.csv", genes, list(range(len(genes))))
    protein, parameters = gillespie_drift.add_interaction_terms(parameters, matrix, genes, k_add_matrix=k_add)
    start = gillespie_drift.generate_initial_state_from_genes(genes)
    return genes, protein, parameters, gillespie_drift.setup_gillespie_params_from_reactions(start, reactions, parameters)


class TestMainSimulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = simulate(gillespie_simulations)

    def test_table_of_twin_pairs(self):
        self.assertTrue((self.table.groupby(["clone_id", "time_step"]).size() == 2).all())
        self.assertEqual(self.table.clone_id.nunique(), 20)
        self.assertGreaterEqual(self.table.filter(regex="mRNA|protein").to_numpy().min(), 0)

    def test_time_step_is_in_hours(self):
        self.assertEqual(sorted(self.table.time_step.unique()), [0, 2, 4, 6])

    def test_sisters_start_the_same(self):
        start = self.table[self.table.time_step == 0].groupby("clone_id")[["gene_1_mRNA", "gene_1_protein", "gene_2_protein"]]
        self.assertTrue((start.nunique() == 1).all().all())

    def test_same_seed_same_result(self):
        pd.testing.assert_frame_equal(self.table, simulate(gillespie_simulations))


class TestChoiceOfParameterSets(unittest.TestCase):
    """Which parameter sets the command line simulates."""
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.parameters = pd.read_csv(INPUTS / "median_parameter.csv")
        self.settings = dict(path_to_connectivity_matrix=str(INPUTS / "connectivity_matrix_X_to_Y.txt"), param_csv=str(INPUTS / "median_parameter.csv"),
                             simulation_time_before_division=40, twin_simulation_time_after_division=2, twin_measurement_resolution=2, n_cells=5,
                             type="X_to_Y", output_folder=folder.name, log_file=f"{folder.name}/log.jsonl", seed=7, row_to_start=0, row_to_end=0)

    def selected(self, parameters=None, **options):
        with contextlib.redirect_stdout(io.StringIO()) as self.printed:
            parameters = self.parameters if parameters is None else parameters
            return gillespie_simulations.select_parameter_sets(parameters, 2, self.settings | options)

    def test_missing_and_incomplete_sets_do_not_stop_the_others(self):
        sheet = self.parameters[(self.parameters.pair_id != 1) & ~((self.parameters.pair_id == 2) & (self.parameters.gene_id > 1))]
        self.assertEqual(self.selected(sheet, row_to_end=3), [([0, 1], "row_0_1"), ([4, 9], "row_4_9")])
        self.assertIn("too few genes in parameter set(s) 2: the network connectivity_matrix_X_to_Y.txt has 2 genes", self.printed.getvalue())
        self.assertIn("parameter set(s) 1 not found", self.printed.getvalue())

    def test_extra_rows_are_ignored(self):
        for simulator in (gillespie_simulations, gillespie_drift):
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                extra = simulator.assign_parameters_to_genes(INPUTS / "median_parameter.csv", ["gene_1", "gene_2"], [0, 4, 2])
            self.assertEqual(extra, simulator.assign_parameters_to_genes(INPUTS / "median_parameter.csv", ["gene_1", "gene_2"], [0, 4]))
            self.assertIn("Using the first 2 parameters out of 3 rows", printed.getvalue())

    def test_too_few_genes_is_an_error(self):
        with self.assertRaisesRegex(SystemExit, "too few genes in parameter set.s. 0, 1: .* has 3 genes"):
            gillespie_simulations.select_parameter_sets(self.parameters, 3, self.settings | dict(row_to_end=1))
        for simulator in (gillespie_simulations, gillespie_drift, gillespie_pulse):
            with self.assertRaisesRegex(ValueError, "has 2 genes, but only 1 row"), contextlib.redirect_stdout(io.StringIO()):
                simulator.process_param_set([0], "row_0", self.settings)

    def test_only_the_same_simulation_is_skipped(self):
        for simulator in (gillespie_simulations, gillespie_drift):
            self.assertEqual(len(self.selected()), 1)
            with contextlib.redirect_stdout(io.StringIO()):
                path = simulator.process_param_set([0, 1], "row_0_1", self.settings)
            self.assertEqual(self.selected(), [])
            self.assertIn(path, self.printed.getvalue())
            for other in (dict(n_cells=6), dict(seed=8), dict(seed=None), dict(type="Y"), dict(twin_simulation_time_after_division=4),
                          dict(divide_binomial=True), dict(scale_K=np.ones((2, 2))), dict(param_csv="other.csv")):
                self.assertEqual(len(self.selected(**other)), 1, other)
            os.remove(path)

    def test_simulations_without_log_line_or_settings(self):
        path = f"{self.settings['output_folder']}/df_row_0_1_01012026_120000_ncells_5_X_to_Y_0123abcd.csv"
        open(path, "w").close()
        self.assertEqual(len(self.selected()), 1)                  # the seed of the file is not known
        self.assertEqual(self.selected(seed=None), [])


class TestDriftSimulator(unittest.TestCase):
    def test_same_seed_same_result(self):
        threads = numba.get_num_threads()
        try:
            tables = []
            for n in (1, min(2, threads)):
                numba.set_num_threads(n)
                tables.append(simulate(gillespie_drift))
        finally:
            numba.set_num_threads(threads)
        pd.testing.assert_frame_equal(*tables)
        self.assertFalse(tables[0].equals(simulate(gillespie_drift, seed=8)))

    def test_table_of_twin_pairs(self):
        table = simulate(gillespie_drift)
        self.assertTrue((table.groupby(["clone_id", "time_step"]).size() == 2).all())
        self.assertEqual(sorted(table.time_step.unique()), [0, 2, 4, 6])

    def test_the_two_halves_drift_apart(self):
        for network in ("X_Y", "X_to_Y", "X_rep_Y"):
            table = simulate(gillespie_drift, network, n_cells=200, twin_simulation_time_after_division=24)
            late = table[table.time_step == 24].groupby("state").gene_1_mRNA.mean()
            self.assertGreater(late["high"], 3 * late["low"], network)

    def test_other_networks_are_refused(self):
        with self.assertRaisesRegex(ValueError, "gene_1 -> gene_2"):
            simulate(gillespie_drift, "X_and_Y")

    def test_default_regulation_strength_follows_the_sign(self):
        _, _, parameters, _ = drift_model(np.array([[0, 1], [-1, 0]]))
        self.assertEqual(parameters["{k_add_gene_1_to_gene_2}"], 6.0)
        self.assertEqual(parameters["{k_add_gene_2_to_gene_1}"], 0.8)

    def test_rates_equal_the_main_simulator_and_are_never_negative(self):
        networks = {"two activators": [[0, 0, 1], [0, 0, 1], [0, 0, 0]], "two repressors": [[0, 0, -1], [0, 0, -1], [0, 0, 0]],
                    "activator and repressor": [[0, 0, 1], [0, 0, -1], [0, 0, 0]]}
        rng = np.random.default_rng(0)
        for name, matrix in networks.items():
            matrix = np.array(matrix)
            genes, protein, parameters, (start, changes, rates, species) = drift_model(matrix)
            # The main simulator with the same parameters, under the names it uses.
            main_parameters = dict(parameters)
            for i, j in zip(*np.nonzero(matrix)):
                edge = f"{genes[i]}_to_{genes[j]}"
                main_parameters[f"{{K_{edge}}}"] = parameters[f"{{k_{edge}}}"]
                main_parameters[f"{{k_add_{genes[j]}}}"] = parameters[f"{{k_add_{edge}}}"]
            reactions, _ = gillespie_simulations.generate_reaction_network_from_matrix(matrix)
            _, main_changes, main_rates, _ = gillespie_simulations.setup_gillespie_params_from_reactions(
                gillespie_simulations.generate_initial_state_from_genes(genes), reactions, main_parameters)
            same_change = gillespie_drift._first_reaction_with_same_change(changes)
            for _ in range(100):
                state = start.copy()
                for label, position in species.items():
                    state[position] = rng.integers(0, 2) if label[-1] in "AI" else rng.integers(0, 40)
                    if "protein" in label:
                        state[position] = rng.integers(0, int(4 * protein[0]))
                drift, main = np.zeros(len(changes)), np.zeros(len(main_changes))
                rates(drift, state, 0.0)
                gillespie_drift._floor_activation_rates(drift, same_change)
                main_rates(main, state, 0.0)
                self.assertGreaterEqual(drift.min(), 0, name)
                # Reactions with the same effect are compared together: drift lists one per regulator.
                together = [drift[(changes == change).all(axis=1)].sum() for change in main_changes]
                np.testing.assert_allclose(together, main, rtol=1e-9, atol=1e-9, err_msg=name)


class TestVariants(unittest.TestCase):
    def test_pulse_raises_expression_in_half_of_the_clones(self):
        table = simulate(gillespie_pulse, n_cells=100, pulse_start=40, twin_simulation_time_after_division=12)
        late = table[table.time_step == 12].groupby("state").gene_1_mRNA.mean()
        self.assertGreater(late["up"], 2 * late["down"])

    def test_oscillation_runs(self):
        parameters = pd.read_csv(INPUTS / "median_parameter.csv", index_col=0)
        with tempfile.TemporaryDirectory() as folder:
            parameters.assign(A=0.5).to_csv(f"{folder}/parameters.csv")
            table = simulate(gillespie_oscillations, param_csv=f"{folder}/parameters.csv", phi_scenario="in_phase", phi_seed=1)
        self.assertTrue((table.groupby(["clone_id", "time_step"]).size() == 2).all())
