"""Tests of infer_with_twinfer on the example simulation (gene 1 activates gene 2, no shared state)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from twinfer.inference.analytical_z_scores import twin_stats
from twinfer.inference.coexpression_decomposition_z_scores import classify_inference_scenario, infer_with_twinfer, sister_arrays
from twinfer.inference.numerical_z_scores import bootstrap_rho_s
from twinfer.simulation.sample_cells import sample_cells_once
from twinfer.utils.ranked_edges import pair_directions, ranked_edge_lists

from .common import GENES, example_twins

Z_SCORES = ["z_rho", "z_rho_s", "z_rho_Delta"]


class TestOneTimePoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = example_twins()
        cls.row = infer_with_twinfer(cls.table, GENES, time_points=[20]).iloc[0]

    def test_known_scores_and_scenario(self):
        np.testing.assert_allclose(self.row[Z_SCORES].astype(float), [7.8006, 0.6415, 5.2077], atol=1e-4)
        self.assertEqual(self.row.inference_scenario, 2)

    def test_same_as_twin_stats(self):
        _, sisters = sister_arrays(self.table, GENES, 20)
        stats = twin_stats(sisters[GENES[0]], sisters[GENES[1]])
        for name in Z_SCORES + ["rho", "rho_s", "rho_Delta", "p_rho_Delta"]:
            self.assertAlmostEqual(self.row[name], stats[name], places=9, msg=name)

    def test_numerical_agrees_with_analytical(self):
        numerical = infer_with_twinfer(self.table, GENES, time_points=[20], method="numerical", n_draws=1000).iloc[0]
        for name in ["sigma_rho", "sigma_rho_s", "sigma_rho_Delta"]:
            # With 1000 draws a standard deviation is known to about 2 %.
            self.assertAlmostEqual(numerical[name] / self.row[name], 1, delta=0.1, msg=name)
        self.assertEqual(numerical.inference_scenario, 2)
        self.assertEqual(numerical.rho_kept, 1)

    def test_numerical_uses_the_bootstrap_of_rho_s(self):
        few = self.table[self.table.clone_id.isin(self.table.clone_id.unique()[:300])]
        row = infer_with_twinfer(few, GENES, time_points=[20], method="numerical", n_draws=50, seed=5).iloc[0]
        clones, sisters = sister_arrays(few, GENES, 20)
        x, y = (sisters[gene].ravel() for gene in GENES)
        draws, _, info = bootstrap_rho_s(x, y, np.repeat(clones, 2), 50, np.append(5, 0))
        self.assertAlmostEqual(row.sigma_rho_s, draws.std(ddof=1), places=9)
        self.assertAlmostEqual(row.z_rho_s, info["z_rho_s_numerical"], places=9)

    def test_constant_gene_gives_no_score(self):
        # Clones of 2 to 7 cells: their unequal weights leave rounding errors in the ranks, which must not become a score.
        for seed in range(10):
            rng = np.random.default_rng(seed)
            clone = np.repeat(np.arange(200), rng.integers(2, 8, 200))
            cells = pd.DataFrame({"clone_id": clone, "a": rng.normal(size=len(clone)), "b": rng.normal(size=len(clone)), "zero": 0.0, "one": 1.0})
            result = infer_with_twinfer(cells, ["a", "b", "zero", "one"]).set_index(["gene_x", "gene_y"])
            alone = infer_with_twinfer(cells, ["a", "b"]).iloc[0]
            for pair, row in result.iterrows():
                if pair == ("a", "b"):
                    # The other pairs do not count as tests, so the q-value is the same without them.
                    self.assertEqual(row.q_rho, alone.q_rho)
                else:
                    self.assertTrue(row[["rho", "rho_s", "rho_Delta", "q_rho"] + Z_SCORES].isna().all(), pair)
                    self.assertTrue(pd.isna(row.inference_scenario), pair)

    def test_gene_that_varies_only_in_single_cells_gives_no_score(self):
        rng = np.random.default_rng(0)
        clone = np.append(np.repeat(np.arange(100), rng.integers(2, 8, 100)), np.arange(100, 150))
        cells = pd.DataFrame({"clone_id": clone, "a": rng.normal(size=len(clone)), "b": np.where(clone < 100, 0.0, rng.normal(size=len(clone)))})
        row = infer_with_twinfer(cells, ["a", "b"], include_singletons=True).iloc[0]
        self.assertTrue(row[["rho_s", "rho_Delta"] + Z_SCORES].isna().all())

    def test_few_clones_use_shuffles(self):
        few = self.table[self.table.clone_id.isin(self.table.clone_id.unique()[:15])]
        row = infer_with_twinfer(few, GENES, time_points=[20]).iloc[0]
        normal = lambda r: 2 * norm.sf(abs(r.z_rho_Delta))
        self.assertNotAlmostEqual(row.p_rho_Delta, normal(row), places=6)
        self.assertAlmostEqual(self.row.p_rho_Delta, normal(self.row), places=12)

    def test_pairs_of_regulators_and_targets(self):
        genes = [c for c in self.table if c.startswith("gene_") and c.endswith(("_mRNA", "_A"))]
        cells = self.table[self.table.clone_id < 500]
        n = len(genes)
        everything = infer_with_twinfer(cells, genes, time_points=[20])
        self.assertEqual(len(everything), n * (n - 1) / 2)
        # Genes in both lists: the same pairs, each once.
        both = infer_with_twinfer(cells, genes, time_points=[20], regulators=genes, targets=genes)
        pd.testing.assert_frame_equal(both, everything)
        # Only regulators: against all genes.
        self.assertEqual(len(infer_with_twinfer(cells, genes, time_points=[20], regulators=genes[:1])), n - 1)
        with self.assertRaisesRegex(ValueError, "targets needs regulators"):
            infer_with_twinfer(cells, genes, time_points=[20], targets=genes)

    def test_saved_result_and_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            infer_with_twinfer(self.table, GENES, time_points=[20], save_to=f"{folder}/result.csv")
            saved = pd.read_csv(f"{folder}/result.csv").iloc[0]
            settings = json.loads(Path(f"{folder}/result_settings.json").read_text())
        self.assertAlmostEqual(saved.z_rho, self.row.z_rho)
        self.assertEqual((settings["time_points"], settings["method"]), ([20], "analytical"))

    def test_wrong_input_is_rejected(self):
        missing_value, missing_clone = self.table.copy(), self.table.copy()
        missing_value[GENES[0]] = missing_value[GENES[0]].where(missing_value.index != missing_value.index[-1])
        missing_clone["clone_id"] = missing_clone["clone_id"].where(missing_clone.index != missing_clone.index[-1])
        t = [int(self.table.time_step.iloc[-1])]
        for table, options in [(missing_value, {}), (missing_clone, {}), (self.table.drop(columns="clone_id"), {}),
                               (self.table, dict(correction="x")), (self.table, dict(variance="x")), (self.table, dict(method="x")),
                               (self.table, dict(method="numerical", include_singletons=True)), (self.table, dict(method="numerical", n_draws=1)),
                               (self.table, dict(setting="two_time_points"))]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                infer_with_twinfer(table, GENES, time_points=t, **options)
        with self.assertRaisesRegex(ValueError, "specify which to use"):
            infer_with_twinfer(self.table, GENES)


class TestTwoTimePoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = example_twins()
        cls.cells = sample_cells_once(cls.table, [1, 20])
        cls.row = infer_with_twinfer(cls.cells, GENES, time_points=[1, 20]).iloc[0]

    def test_finds_the_direction(self):
        self.assertGreater(self.row.z_rho_dag_xy, 5)
        self.assertGreater(self.row.z_rho_dag_minus_rho_s_xy, 5)
        self.assertLess(self.row.z_rho_dag_minus_rho_s_yx, 1.96)

    def test_ranked_directions(self):
        result = self.row.to_frame().T.infer_objects()
        for time in (None, 1, 20):
            self.assertIn("z_rho_dag", ranked_edge_lists(result, time=time, significant_rho_only=False))
        ranked = ranked_edge_lists(result)["z_rho_dag"].iloc[0]
        self.assertEqual((ranked.source, ranked.target, ranked.directed), (GENES[0], GENES[1], True))
        with self.assertRaisesRegex(ValueError, "not a time point"):
            ranked_edge_lists(result, time=5)

    def test_rule_for_the_direction(self):
        # Scenario 2 uses z_rho_dag; with a shared state (scenario 3) the correlation must exceed rho_s.
        self.assertEqual(pair_directions(8, 7, 5, -1, 2), [(True, 8, True), (False, 7, True)])
        self.assertEqual(pair_directions(8, 7, 5, -1, 3), [(True, 8, True)])
        self.assertEqual(pair_directions(8, 7, 0, -1, 3), [(True, 8, False)])
        # Heterogeneity only: never directed; the row keeps the larger |z_rho_dag|.
        self.assertEqual(pair_directions(8, 7, 5, 4, 4), [(True, 8, False)])
        self.assertEqual(pair_directions(7, -8, 5, 4, 4), [(False, -8, False)])

    def test_numerical_agrees_with_analytical(self):
        numerical = infer_with_twinfer(self.cells, GENES, time_points=[1, 20], method="numerical", n_draws=500).iloc[0]
        for name in ["sigma_rho_t1", "sigma_rho_s_t2", "sigma_rho_Delta_t2", "sigma_rho_dag_xy", "sigma_rho_dag_yx"]:
            self.assertAlmostEqual(numerical[name] / self.row[name], 1, delta=0.15, msg=name)
        self.assertEqual(numerical.z_rho_dag_minus_rho_s_xy, self.row.z_rho_dag_minus_rho_s_xy)

    def test_cells_measured_twice_are_rejected(self):
        with self.assertRaises(ValueError):
            infer_with_twinfer(self.table, GENES, time_points=[1, 20])


class TestScenarios(unittest.TestCase):
    def test_four_scenarios(self):
        scenarios = classify_inference_scenario([0, 5, 5, 5], [5, 0, 5, 5], [5, 5, 5, 0])
        self.assertEqual(list(scenarios), [1, 2, 3, 4])

    def test_missing_z_score_gives_no_scenario(self):
        self.assertTrue(pd.isna(classify_inference_scenario(np.nan, 1, 1)[0]))
