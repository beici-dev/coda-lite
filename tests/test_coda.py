"""coda 的行为测试。"""
from __future__ import annotations

import unittest

import numpy as np

from coda import (
    aitchison_distance, alr, alr_inv, clr, clr_inv, closure, ilr, ilr_inv,
    multiplicative_replacement, variation_matrix,
)


class ClosureTest(unittest.TestCase):
    def test_sums_to_one(self):
        x = closure([2, 6, 2])
        self.assertAlmostEqual(x.sum(), 1.0)
        np.testing.assert_allclose(x, [0.2, 0.6, 0.2])

    def test_negative_raises(self):
        with self.assertRaises(ValueError):
            closure([1, -1])

    def test_zero_sum_raises(self):
        with self.assertRaises(ValueError):
            closure([0, 0])

    def test_non_finite_raises(self):
        with self.assertRaises(ValueError):
            closure([1.0, float("nan")])
        with self.assertRaises(ValueError):
            closure([1.0])


class TransformTest(unittest.TestCase):
    X = np.array([0.5, 0.3, 0.2])

    def test_clr_round_trip(self):
        np.testing.assert_allclose(clr_inv(clr(self.X)), self.X, rtol=1e-12)

    def test_clr_sums_to_zero(self):
        self.assertAlmostEqual(float(clr(self.X).sum()), 0.0)

    def test_alr_round_trip(self):
        np.testing.assert_allclose(alr_inv(alr(self.X)), self.X, rtol=1e-12)
        np.testing.assert_allclose(alr_inv(alr(self.X, ref=0), ref=0), self.X, rtol=1e-12)

    def test_ilr_round_trip(self):
        np.testing.assert_allclose(ilr_inv(ilr(self.X)), self.X, rtol=1e-12)

    def test_ilr_preserves_aitchison_distance(self):
        y = np.array([0.1, 0.2, 0.7])
        self.assertAlmostEqual(float(np.linalg.norm(ilr(self.X) - ilr(y))),
                               aitchison_distance(self.X, y), places=12)

    def test_requires_positive(self):
        with self.assertRaises(ValueError):
            clr([1.0, 0.0])

    def test_ref_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            alr(self.X, ref=7)
        with self.assertRaises(ValueError):
            alr_inv([0.1, 0.2], ref=9)
        with self.assertRaises(ValueError):
            ilr([0.5])


class DistanceTest(unittest.TestCase):
    def test_scale_invariance(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([2.0, 1.0, 3.0])
        self.assertAlmostEqual(aitchison_distance(x, y),
                               aitchison_distance(10 * x, y), places=12)

    def test_identity(self):
        self.assertAlmostEqual(aitchison_distance([1, 1, 1], [1, 1, 1]), 0.0)


class ZeroReplacementTest(unittest.TestCase):
    def test_no_zeros_and_sum_one(self):
        x = multiplicative_replacement([0.5, 0.0, 0.5], delta=1e-3)
        self.assertTrue((x > 0).all())
        self.assertAlmostEqual(float(x.sum()), 1.0)
        self.assertAlmostEqual(x[0] / x[2], 1.0)  # 正值之间的比例保持不变

    def test_no_zero_is_closure(self):
        np.testing.assert_allclose(multiplicative_replacement([2, 2]), [0.5, 0.5])

    def test_delta_too_big(self):
        with self.assertRaises(ValueError):
            multiplicative_replacement([0, 0, 1], delta=0.6)


class VariationTest(unittest.TestCase):
    def test_shape_and_symmetry(self):
        rng = np.random.default_rng(0)
        X = rng.uniform(0.1, 1, (50, 4))
        V = variation_matrix(X)
        self.assertEqual(V.shape, (4, 4))
        np.testing.assert_allclose(V, V.T)
        np.testing.assert_allclose(np.diag(V), 0, atol=1e-12)

    def test_zeros_raise(self):
        with self.assertRaises(ValueError):
            variation_matrix([[1.0, 0.0], [2.0, 3.0]])


if __name__ == "__main__":
    unittest.main()
