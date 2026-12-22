"""Run from repository root with TWINFER_PROJECT_ROOT set and package on PYTHONPATH."""
import itertools
import unittest
import numpy as np
from drift_simulation_analysis import fixed_k_sd, standardised_ranks


class TestFixedK(unittest.TestCase):
    def test_all_permutations(self):
        u = standardised_ranks([1, 3, 7, 3, 0, 2])
        v = standardised_ranks([3, 5, 2, 3, 5, 9])
        w = standardised_ranks([5, 0, 4, 6, 3, 1])
        permutations = np.asarray(list(itertools.permutations(w)))
        for k in (0., 0.8, -1.2):
            e = u - k * v
            expected = (permutations @ e / len(e)).std(ddof=0)
            self.assertAlmostEqual(fixed_k_sd(e, w), expected, places=13)
        self.assertAlmostEqual(fixed_k_sd(u, w), 1 / np.sqrt(5))

    def test_zero_variance_and_invalid_sizes(self):
        self.assertEqual(fixed_k_sd([0., 0.], [1., 2.]), 0.)
        with self.assertRaises(ValueError):
            fixed_k_sd([1.], [2.])
        with self.assertRaises(ValueError):
            fixed_k_sd([1., 2.], [1., 2., 3.])


if __name__ == "__main__":
    unittest.main()
