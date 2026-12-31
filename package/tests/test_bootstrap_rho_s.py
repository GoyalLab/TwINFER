"""Tests of the bootstrap of rho_s without a shared state, and of the numerical nulls in the paper's figure code."""
import sys
import unittest

import numpy as np

from twinfer.inference.analytical_z_scores import clone_twin_stats_matrix, twin_stats, weighted_ranks
from twinfer.inference.numerical_z_scores import _search_fraction, bootstrap_rho_s

from .common import PAPER_ANALYSIS

sys.path.insert(0, str(PAPER_ANALYSIS / "extended_figures" / "null_distribution_plots" / "analysis_code"))
from shuffle_nulls import twin_draws


def bootstrap_twins(x, y, *args):
    """bootstrap_rho_s for twin pairs in arrays of shape (N, 2)."""
    return bootstrap_rho_s(x.ravel(), y.ravel(), np.repeat(np.arange(len(x)), 2), *args)


class TestSharedNull(unittest.TestCase):
    def setUp(self):
        # Tied values and appreciable within-cell and sister correlations.
        rng = np.random.default_rng(387)
        state = rng.normal(size=(400, 1))
        self.x = np.round(state + rng.normal(size=(400, 2)))
        self.y = np.round(0.25*self.x + rng.normal(size=(400, 2)))

    def check_moments(self, x, y, p, fraction):
        def ranks(values, p):
            weights = np.repeat(p / 2, 2)
            centered = weighted_ranks(values.ravel(), weights) - 0.5
            return (centered / np.sqrt(weights @ centered**2)).reshape(values.shape)

        a, b = ranks(x, p), ranks(y, p)
        # Measured sister correlations, which can be negative (twin_stats returns 0 for those).
        equal = np.full(len(x), 1 / len(x))
        h_x, h_y = (equal @ (r[:, 0] * r[:, 1]) for r in (ranks(x, equal), ranks(y, equal)))
        obs = twin_stats(x, y, variance="normal_approximation")
        self.assertGreater(abs(obs["rho_s"]), 0.02)
        actual = [p @ (a*b[:, ::-1]).mean(1), p @ (a*b).mean(1),
                  p @ (a[:, 0]*a[:, 1]), p @ (b[:, 0]*b[:, 1])]
        # rho = rho_s + rho_Delta sqrt((1 - h_x)(1 - h_y)) on the fitted distribution, with the measured sister correlations.
        dx, dy = a[:, 0] - a[:, 1], b[:, 0] - b[:, 1]
        delta = (p @ (dx * dy)) / np.sqrt((p @ dx**2) * (p @ dy**2))
        self.assertAlmostEqual(actual[1] - actual[0], delta * np.sqrt((1-actual[2]) * (1-actual[3])))
        np.testing.assert_allclose(actual, [0, fraction * obs["rho"], h_x, h_y],
                                   atol=1e-8, rtol=0)

    def test_constraints_and_reranking(self):
        x, y = self.x, self.y
        draws, p, fit = bootstrap_twins(x, y, 12, 21)
        self.assertLessEqual(fit["constraint_error"], 1e-8)
        self.assertAlmostEqual(p.sum(), 1.)
        self.assertTrue((p >= 0).all())
        self.check_moments(x, y, p, 1.)
        rng = np.random.default_rng(21)
        for value in draws:
            indices = np.repeat(np.arange(len(p)), rng.multinomial(len(p), p))
            reference = twin_stats(x[indices], y[indices], variance="normal_approximation")
            self.assertAlmostEqual(value, reference["rho_s"], places=12)

    def test_figure_default_and_legacy_random_streams(self):
        options = dict(n_draws=16, seed=42, n_checked_against_package=3, twin_statistics={})
        new, info, error = twin_draws(self.x, self.y, options)
        self.assertEqual(info["null_method"], "constrained_bootstrap")
        self.assertEqual(info["rho_fraction"], 1.)
        self.assertEqual(info["rho_observed"], info["rho_0"])
        self.assertLess(error, 1e-10)
        expected = bootstrap_twins(self.x, self.y, 16, 42)[0]
        np.testing.assert_array_equal(new["rho_s"], expected)
        options["twin_statistics"]["rho_s_null"] = "pair_permutation"
        old, _, _ = twin_draws(self.x, self.y, options)
        rng = np.random.RandomState(42)
        for k in range(16):
            y = self.y[rng.permutation(len(self.x))]
            ref = twin_stats(self.x, y, variance="normal_approximation")
            self.assertAlmostEqual(old["rho_s"][k], ref["rho_s"])
            self.assertAlmostEqual(new["rho"][k], ref["rho"])
            flip = rng.rand(len(self.x)) < 0.5
            swapped = np.where(flip[:, None], self.y[:, ::-1], self.y)
            delta = twin_stats(self.x, swapped, variance="normal_approximation")["rho_Delta"]
            self.assertAlmostEqual(new["rho_Delta"][k], delta)
        for key in ["rho", "rho_Delta"]:
            np.testing.assert_array_equal(old[key], new[key])

    def test_eight_steps_keep_last_passing_fit(self):
        calls = []

        def trial(f):
            calls.append(f)
            return ("weights", f) if f <= 0.71 else None

        fraction, best = _search_fraction(trial, -0.6)
        self.assertEqual(calls[0], 1.)
        self.assertEqual(len(calls), 9)
        self.assertEqual(fraction, 181 / 256)
        self.assertEqual(best, ("weights", fraction))
        self.assertEqual(_search_fraction(lambda f: "ok" if f == 0 else None, 0.5), (0., "ok"))
        with self.assertRaisesRegex(ValueError, "every tested fraction"):
            _search_fraction(lambda f: None, 0.)

    def test_reweighting_can_require_relaxation_inside_covariance_bound(self):
        rng = np.random.default_rng(42)
        group = 0.85 * rng.choice([-1, 1], (400, 1))
        x = group + rng.normal(size=(400, 2))
        base = group + rng.normal(size=(400, 2))
        for y in (base, -base):
            with self.subTest(sign=np.sign(y[0, 0])):
                draws, p, fit = bootstrap_twins(x, y, 12, 42)
                rho, f = fit["rho_observed"], fit["rho_fraction"]
                obs = twin_stats(x, y, variance="normal_approximation")
                z = np.sign(obs["rho"]) * (obs["rho_s"] - draws.mean()) / draws.std(ddof=1)
                self.assertAlmostEqual(fit["z_rho_s_numerical"], z)
                self.assertLess(rho**2, (1 - fit["h_x"]) * (1 - fit["h_y"]))
                self.assertTrue(0 < f < 1)
                self.assertTrue((256 * f).is_integer())
                self.assertEqual(fit["rho_0"], f * rho)
                self.assertAlmostEqual(fit["weight_ess"], 1 / (p @ p))
                self.assertEqual(fit["max_pair_probability"], p.max())
                self.assertLessEqual(fit["constraint_error"], 1e-8)
                self.check_moments(x, y, p, f)

    def test_relaxation_outside_bound_preserves_the_fitted_weights(self):
        rng = np.random.default_rng(42)
        group = 1.05 * rng.choice([-1, 1], (400, 1))
        x = group + rng.normal(size=(400, 2))
        y = group + rng.normal(size=(400, 2))
        options = dict(n_draws=16, seed=42, n_checked_against_package=3, twin_statistics={})
        draws, fit, error = twin_draws(x, y, options)
        self.assertGreater(fit["rho_observed"]**2, (1 - fit["h_x"]) * (1 - fit["h_y"]))
        self.assertTrue(0 < fit["rho_fraction"] < 1)
        self.assertLess(error, 1e-10)
        direct, p, info = bootstrap_twins(x, y, 16, 42)
        np.testing.assert_array_equal(draws["rho_s"], direct)
        self.assertLessEqual(info["constraint_error"], 1e-8)
        self.check_moments(x, y, p, fit["rho_fraction"])

    def test_infeasible_fit_does_not_switch_nulls(self):
        perfect = np.repeat(np.arange(10), 2).reshape(-1, 2)
        with self.assertRaisesRegex(ValueError, "every tested fraction"):
            bootstrap_twins(perfect, perfect)
        with self.assertRaisesRegex(ValueError, "Unknown rho_s_null"):
            twin_draws(self.x, self.y, dict(n_draws=2, seed=0, n_checked_against_package=0,
                                           twin_statistics={"rho_s_null": "typo"}))

    def test_observed_zero_is_not_signed_by_roundoff(self):
        x = np.array([[2, 1], [0, 0], [1, 0], [2, 2], [2, 0], [0, 1], [1, 0], [2, 2], [0, 1], [2, 1]])
        y = np.array([[2, 1], [0, 1], [0, 2], [0, 1], [1, 1], [2, 0], [0, 1], [2, 2], [1, 1], [0, 2]])
        self.assertEqual(twin_stats(x, y, variance="normal_approximation")["rho"], 0.)
        _, _, fit = bootstrap_twins(x, y, 15, 0)
        self.assertEqual(fit["rho_observed"], 0.)
        self.assertEqual(fit["z_rho_s_numerical"], 0.)

    def test_negative_sister_correlations_are_preserved(self):
        rng = np.random.default_rng(651)
        x, y = rng.normal(size=(2, 300, 2))
        x[:, 1] -= 0.3 * x[:, 0]
        y[:, 1] -= 0.2 * y[:, 0]
        y += 0.25 * x
        _, p, fit = bootstrap_twins(x, y, 12, 42)
        self.assertLess(fit["h_x"], 0)
        self.assertLess(fit["h_y"], 0)
        stats = twin_stats(x, y)
        self.assertEqual((stats["h_x"], stats["h_y"]), (0, 0))
        self.check_moments(x, y, p, fit["rho_fraction"])

    def test_undefined_inputs(self):
        y, clone = self.y.ravel(), np.repeat(np.arange(len(self.y)), 2)
        for x in [self.x, self.x.ravel()[:-1], self.x.ravel()*0, np.full(y.shape, np.nan)]:
            with self.assertRaises(ValueError):
                bootstrap_rho_s(x, y, clone, 5)
        with self.assertRaises(ValueError):
            bootstrap_twins(self.x, self.y, 1)
        # Every clone needs at least two cells.
        with self.assertRaisesRegex(ValueError, "at least two cells"):
            bootstrap_rho_s(self.x.ravel()[:-1], y[:-1], clone[:-1], 5)

    def test_clones_of_any_size(self):
        rng = np.random.default_rng(8)
        clone = np.repeat(np.arange(300), rng.integers(2, 7, 300))
        state = rng.normal(size=300)[clone]
        x = np.round(state + rng.normal(size=len(clone)))
        y = np.round(0.25*x + 0.3*state + rng.normal(size=len(clone)))

        def package(x, y, clone):
            result = clone_twin_stats_matrix(x[:, None], y[:, None], clone, variance="normal_approximation")
            return {name: result[name][0, 0] for name in ("rho", "rho_s", "h_x", "h_y")}

        draws, p, fit = bootstrap_rho_s(x, y, clone, 12, 21)
        self.assertEqual((len(draws), len(p)), (12, 300))
        measured = package(x, y, clone)
        for name, key in (("rho", "rho_observed"), ("rho_s", "rho_s_observed"), ("h_x", "h_x"), ("h_y", "h_y")):
            self.assertAlmostEqual(fit[key], measured[name], places=12, msg=name)
        # Build the clones of every draw and score them with the package.
        cells = [np.flatnonzero(clone == c) for c in range(300)]
        rng = np.random.default_rng(21)
        for value in draws:
            drawn = np.repeat(np.arange(300), rng.multinomial(300, p))
            rows = np.concatenate([cells[c] for c in drawn])
            labels = np.repeat(np.arange(300), [len(cells[c]) for c in drawn])
            self.assertAlmostEqual(value, package(x[rows], y[rows], labels)["rho_s"], places=12)
        # The order of the cells does not matter.
        order = rng.permutation(len(clone))
        np.testing.assert_allclose(bootstrap_rho_s(x[order], y[order], clone[order], 12, 21)[0], draws, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
