"""Tests of the direction jackknife: every score is compared with leaving out each clone and ranking again."""
import runpy
import unittest

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from twinfer.inference.coexpression_decomposition_z_scores import infer_with_twinfer
from twinfer.inference.numerical_z_scores import twin_cross_correlation_jackknife_twin_pairs, benchmark_twin_cross_correlation_scores, twin_cross_correlation_jackknife
from twinfer.simulation.sample_cells import sample_cells_once, split_clones

from .common import PAPER_ANALYSIS


def direct(c, a, b, t, twins, *, singleton=False, cp=None, tp=None):
    """Rebuild both estimates after removing each distinct original clone."""
    def spearman(x, y):
        return np.corrcoef(rankdata(x), rankdata(y))[0, 1]

    def statistic(missing):
        ci, ti = c != missing, t != missing
        if cp is not None:
            ci &= c[cp] != missing
        if tp is not None:
            ti &= t[tp] != missing
        rho_dag = [spearman(a[ci, i], b[ci, 1-i]) for i in range(2)]
        x, y = twins[ti, :, 0].ravel(), twins[ti, ::-1, 1].ravel()
        if singleton:
            # Replicating every singleton twice gives the 2:1 rank weight ratio.
            x = rankdata(np.r_[x, np.repeat(b[ci, 0], 2)])[:len(x)]
            y = rankdata(np.r_[y, np.repeat(b[ci, 1], 2)])[:len(y)]
            rho_s = np.corrcoef(x, y)[0, 1]
        else:
            rho_s = spearman(x, y)
        return np.abs(rho_dag) - abs(rho_s)

    leave = np.array([statistic(idx) for idx in np.union1d(c, t)])
    n = len(leave)
    sd = np.sqrt((n-1)/n * ((leave - leave.mean(axis=0))**2).sum(axis=0))
    return sd, statistic(None) / sd


class TestDirectionJackknife(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.c = np.arange(23)
        self.t = np.arange(41, 58)
        self.a, self.b = rng.integers(0, 6, size=(2, 23, 2))
        self.tw = rng.integers(0, 4, size=(17, 2, 2))

    def verify(self, output, expected):
        for j, d in enumerate(("xy", "yx")):
            np.testing.assert_allclose([output["sigma_rho_dag_minus_rho_s_"+d], output["z_rho_dag_minus_rho_s_"+d]],
                                       [expected[0][j], expected[1][j]], atol=1e-11, rtol=1e-11)

    def test_disjoint_tied_ranks_and_benchmarks(self):
        args = self.c, self.a, self.b, self.t, self.tw
        ref = direct(*args)
        self.verify(twin_cross_correlation_jackknife_twin_pairs(*args), ref)
        row = benchmark_twin_cross_correlation_scores(self.a, self.b, self.tw, [{}], [(0, 1)], self.c, self.t)
        for j, d in enumerate(("xy", "yx")):
            self.assertAlmostEqual(row["z_rho_dag_minus_rho_s_"+d][0], ref[1][j])

    def test_any_size_matches_pairs(self):
        for singleton in (False, True):
            late = np.vstack((self.tw.reshape(-1, 2), self.b))
            output = twin_cross_correlation_jackknife(self.a, self.c, late, np.append(np.repeat(self.t, 2), self.c), singleton)
            self.verify(output, direct(self.c, self.a, self.b, self.t, self.tw, singleton=singleton))

    def test_joint_deletion_partial_overlap_and_permutation(self):
        for offset in (0, 10):
            args = self.c, self.a, self.b, self.t[::-1] - 41 + offset, self.tw
            self.verify(twin_cross_correlation_jackknife_twin_pairs(*args), direct(*args))

    def test_continuous_and_singleton_rank_pool(self):
        rng = np.random.default_rng(8)
        args = self.c, rng.normal(size=self.a.shape), rng.normal(size=self.b.shape), self.t, rng.normal(size=self.tw.shape)
        self.verify(twin_cross_correlation_jackknife_twin_pairs(*args, include_singletons=True), direct(*args, singleton=True))

    def test_scan_with_and_without_broken_pairs(self):
        file = PAPER_ANALYSIS/"parameter_scan/analysis_code/twin_coexpression_decomposition_z_scores.py"
        scan = runpy.run_path(str(file))["direction_stats"]
        g = scan.__globals__
        rng = np.random.default_rng(36)
        data = {k: rng.integers(0, 6, (23, 2)) for gene in g["GENES"] for k in (gene, (gene, "t1"))}
        g["N_TWINS"] = 17
        keep = g["twin_keep"](23)
        first = np.random.RandomState(g["SEED_DIRECTION"]).randint(0, 2, 23)
        a = np.stack([data[gene, "t1"][self.c, first] for gene in g["GENES"]], axis=1)
        b = np.stack([data[gene][self.c, 1-first] for gene in g["GENES"]], axis=1)
        for broken in (False, True):
            g["BREAK_TWINS"] = broken
            tw = np.stack([data[gene][keep] for gene in g["GENES"]], axis=2)
            cp = tp = None
            if broken:
                cp = g["derangement"](len(self.c), g["SEED_BREAK"])
                tp = g["derangement"](len(keep), g["SEED_BREAK"])
                tw[:, 1] = tw[tp, 1]
            late = b[cp] if broken else b
            self.verify(scan(data), direct(self.c, a, late, keep, tw, cp=cp, tp=tp))

    def test_package_matches_direct_and_preserves_s12(self):
        rng = np.random.default_rng(82)
        m = 96
        ids = np.arange(m)
        x = rng.integers(0, 6, (2, m, 2, 3))
        genes = ["X", "Y", "Z"]
        table = pd.DataFrame(x.reshape(-1, 3), columns=genes)
        table["clone_id"] = np.tile(np.repeat(ids, 2), 2)
        table["replicate"] = np.tile([1, 2], 2*m)
        table["time_step"] = np.repeat([1, 20], 2*m)
        split_rng = np.random.RandomState(101010)
        _, t, c = split_clones(ids, (1, 1, 2), split_rng)
        first = split_rng.randint(1, 3, len(c)) - 1
        for singleton in (False, True):
            rows = infer_with_twinfer(sample_cells_once(table, [1, 20]), genes, [1, 20], include_singletons=singleton)
            for row in rows.to_dict("records"):
                take = [genes.index(row[k]) for k in ("gene_x", "gene_y")]
                a, b, tw = x[0, c, first][:, take], x[1, c, 1-first][:, take], x[1, t][:, :, take]
                self.verify(row, direct(c, a, b, t, tw, singleton=singleton))
                for d in ("xy", "yx"):
                    self.assertAlmostEqual(row["z_rho_dag_"+d], row["rho_dag_"+d]*np.sqrt(len(c)-1))
                    self.assertAlmostEqual(row["z_rho_dag_minus_rho_s_"+d]*row["sigma_rho_dag_minus_rho_s_"+d],
                                           abs(row["rho_dag_"+d]) - abs(row["rho_s_t2"]))

    def test_absolute_values_are_recomputed_when_a_deletion_flips_sign(self):
        # Full xy is zero. Its five leave-one-out values are -1 and four +0.2s.
        c = np.arange(5)
        a = np.column_stack((c, c))
        b = np.column_stack((c, [0, 4, 3, 2, 1]))
        args = c, a, b, self.t, self.tw
        self.verify(twin_cross_correlation_jackknife_twin_pairs(*args), direct(*args))

    def test_invalid_and_undefined_deletions(self):
        with self.assertRaises(ValueError):
            twin_cross_correlation_jackknife_twin_pairs(self.c*0, self.a, self.b, self.t, self.tw)
        a = self.a.copy()
        a[:, 0] = 0
        a[0, 0] = 1
        row = twin_cross_correlation_jackknife_twin_pairs(self.c, a, self.b, self.t, self.tw)
        self.assertTrue(np.isnan(row["z_rho_dag_minus_rho_s_xy"]))
        self.assertTrue(np.isfinite(row["z_rho_dag_minus_rho_s_yx"]))
        perfect = np.stack([self.c, self.c], axis=1)
        twins = np.broadcast_to(self.t[:, None, None], self.tw.shape)
        row = twin_cross_correlation_jackknife_twin_pairs(self.c, perfect, perfect, self.t, twins)
        self.assertEqual(row["sigma_rho_dag_minus_rho_s_xy"], 0.)
        self.assertTrue(np.isnan(row["z_rho_dag_minus_rho_s_xy"]))


if __name__ == "__main__":
    unittest.main()
