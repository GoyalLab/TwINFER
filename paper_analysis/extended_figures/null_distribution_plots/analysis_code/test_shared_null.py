"""Run with python -m unittest discover -s <this directory> (twinfer installed)."""
import unittest

import numpy as np

from twinfer.inference.covariance_decomposition_z_scores import twin_stats, weighted_ranks
from twinfer.inference.shared_null import bootstrap_rho_s
from shuffle_nulls import twin_draws


class TestSharedNull(unittest.TestCase):
    def setUp(self):
        # Tied values and appreciable within-cell and sister correlations.
        rng = np.random.default_rng(387)
        state = rng.normal(size=(400, 1))
        self.x = np.round(state + rng.normal(size=(400, 2)))
        self.y = np.round(0.25*self.x + rng.normal(size=(400, 2)))

    def test_constraints_and_reranking(self):
        x, y = self.x, self.y
        draws, p, error = bootstrap_rho_s(x, y, n_draws=12, seed=21)
        self.assertLessEqual(error, 1e-8)
        self.assertAlmostEqual(p.sum(), 1.)
        self.assertTrue((p >= 0).all())

        def ranks(values):
            weights = np.repeat(p / 2, 2)
            centered = weighted_ranks(values.ravel(), weights) - 0.5
            return (centered / np.sqrt(weights @ centered**2)).reshape(values.shape)

        a, b = ranks(x), ranks(y)
        obs = twin_stats(x, y, variance="package")
        self.assertGreater(abs(obs["rho_s"]), 0.02)
        actual = [p @ (a*b[:, ::-1]).mean(1), p @ (a*b).mean(1),
                  p @ (a[:, 0]*a[:, 1]), p @ (b[:, 0]*b[:, 1])]
        np.testing.assert_allclose(actual, [0, obs["rho"], obs["h_x"], obs["h_y"]], atol=1e-8, rtol=0)
        rng = np.random.default_rng(21)
        for value in draws:
            indices = np.repeat(np.arange(len(p)), rng.multinomial(len(p), p))
            reference = twin_stats(x[indices], y[indices], variance="package")
            self.assertAlmostEqual(value, reference["rho_s"], places=12)

    def test_figure_default_and_legacy_random_streams(self):
        options = dict(n_shuffles=16, shuffle_seed=42, n_checked_against_package=3, twin_statistics={})
        new, info, error = twin_draws(self.x, self.y, options)
        self.assertEqual(info["null_method"], "constrained_bootstrap")
        self.assertLess(error, 1e-10)
        expected = bootstrap_rho_s(self.x, self.y, 16, 42)[0]
        np.testing.assert_array_equal(new["rho_s"], expected)
        options["twin_statistics"]["rho_s_null"] = "pair_permutation"
        old, _, _ = twin_draws(self.x, self.y, options)
        rng = np.random.RandomState(42)
        for k in range(16):
            y = self.y[rng.permutation(len(self.x))]
            ref = twin_stats(self.x, y, variance="package")
            self.assertAlmostEqual(old["rho_s"][k], ref["rho_s"])
            self.assertAlmostEqual(new["rho"][k], ref["rho"])
            flip = rng.rand(len(self.x)) < 0.5
            swapped = np.where(flip[:, None], self.y[:, ::-1], self.y)
            delta = twin_stats(self.x, swapped, variance="package")["r_delta"]
            self.assertAlmostEqual(new["rho_Delta"][k], delta)
        for key in ["rho", "rho_Delta"]:
            np.testing.assert_array_equal(old[key], new[key])

    def test_infeasible_fit_does_not_switch_nulls(self):
        perfect = np.repeat(np.arange(10), 2).reshape(-1, 2)
        with self.assertRaisesRegex(ValueError, "covariance bound"):
            bootstrap_rho_s(perfect, perfect)
        with self.assertRaisesRegex(ValueError, "Unknown rho_s_null"):
            twin_draws(self.x, self.y, dict(n_shuffles=2, shuffle_seed=0, n_checked_against_package=0,
                                           twin_statistics={"rho_s_null": "typo"}))

    def test_undefined_inputs(self):
        for x in [self.x.ravel(), self.x[:-1], self.x*0, np.full_like(self.x, np.nan)]:
            with self.assertRaises(ValueError):
                bootstrap_rho_s(x, self.y, 5)
        with self.assertRaises(ValueError):
            bootstrap_rho_s(self.x, self.y, 1)


if __name__ == "__main__":
    unittest.main()
