"""裸矩阵元拟合契约（AIC/anchor/两态模型）与 Blending BI 筛选的数值契约。"""
from __future__ import annotations

import math
import unittest

import numpy as np

from pyqcd.analysis._bare_fit import (
    adjacent_anchor_factors, aic_weights, anchor_index,
    complex_fallback_score, contiguous_t_windows, gap_gev_from_lattice,
    gap_lattice_from_gev, joint_c2_rational_models,
    joint_c2_rational_parameter_count, omission_count,
    omission_penalized_aic, physical_t_separation_interval,
    reconstruct_adjacent_amplitudes, select_aic_candidates,
    symmetric_two_state_parameter_count, symmetric_two_state_ratio,
)
from pyqcd.vertex._eigcompress import (
    bi_anomaly_indices, bi_kept_indices, create_omega_accelerate,
    filter_bi_modes,
)


class PhysicalIntervalWindowContract(unittest.TestCase):
    def test_physical_interval_strict_bounds(self):
        self.assertEqual(
            physical_t_separation_interval(0.105, 0.65, 0.90), (7, 8))
        self.assertEqual(
            physical_t_separation_interval(0.0897, 0.65, 0.90), (8, 10))
        self.assertEqual(
            physical_t_separation_interval(0.0775, 0.65, 0.90), (9, 11))
        self.assertEqual(
            physical_t_separation_interval(0.105, 0.65), (7, None))
        # exact integer boundary belongs to the excluded side
        self.assertEqual(
            physical_t_separation_interval(0.1, 0.5, 0.9), (6, 8))
        self.assertEqual(
            physical_t_separation_interval(0.1, 0.0, 0.3), (1, 2))
        with self.assertRaises(ValueError):
            physical_t_separation_interval(0.105, 0.90, 0.65)
        with self.assertRaises(ValueError):
            physical_t_separation_interval(0.105, 0.62, 0.63)
        with self.assertRaises(ValueError):
            physical_t_separation_interval(0.0, 0.65, 0.90)
        with self.assertRaises(ValueError):
            physical_t_separation_interval(0.105, -0.1, 0.90)

    def test_contiguous_windows_and_omission(self):
        windows = contiguous_t_windows([7, 8, 10])
        self.assertEqual(len(windows), 6)
        self.assertEqual(windows[0], (7, 7))
        self.assertIn((7, 10), windows)
        self.assertIn((8, 10), windows)
        self.assertIn((10, 10), windows)
        self.assertEqual(len(set(windows)), 6)
        self.assertEqual(contiguous_t_windows([5]), [(5, 5)])
        self.assertEqual(omission_count(12, 7), 5)
        with self.assertRaises(ValueError):
            contiguous_t_windows([8, 7])
        with self.assertRaises(ValueError):
            contiguous_t_windows([7, 7])
        with self.assertRaises(ValueError):
            contiguous_t_windows([7.5, 8.0])
        with self.assertRaises(ValueError):
            contiguous_t_windows([])
        with self.assertRaises(ValueError):
            omission_count(5, 7)

    def test_omission_aic_and_weights(self):
        self.assertAlmostEqual(
            omission_penalized_aic(10.0, 2, 3), 10.0 + 4.0 + 6.0, places=15)
        scores = np.array([[10.0, 12.0, 13.0], [2.0, np.nan, np.inf],
                           [np.nan, np.nan, np.nan]])
        weights = aic_weights(scores)
        self.assertAlmostEqual(float(np.sum(weights[0])), 1.0, places=14)
        expected = np.exp(-np.array([0.0, 2.0, 3.0]) / 2.0)
        expected /= expected.sum()
        np.testing.assert_allclose(weights[0], expected, rtol=0, atol=1e-15)
        self.assertAlmostEqual(weights[1, 0], 1.0, places=15)
        self.assertTrue(np.all(np.isnan(weights[2])))
        stable = aic_weights(np.array([-1e6, -1e6 + 2.0]))
        self.assertAlmostEqual(float(stable[1] / stable[0]),
                               math.exp(-1.0), places=12)
        scalar = aic_weights(np.array([3.0]))
        self.assertAlmostEqual(scalar, 1.0, places=15)

    def test_select_aic_candidates_quality_and_fallbacks(self):
        values = np.array([
            [1.0, 3.0, 100.0],    # quality accepted (first two)
            [10.0, 20.0, 30.0],   # fallback by min precomputed SD
            [10.0, 20.0, 30.0],   # min chi2 among positive dof
            [10.0, 20.0, 30.0],   # single-point diagnostic
            [np.nan, np.nan, np.nan],
        ])
        scores = np.array([
            [10.0, 12.0, np.nan],
            [np.nan, np.nan, np.nan],
            [np.nan, np.nan, np.nan],
            [np.nan, np.nan, np.nan],
            [np.nan, np.nan, np.nan],
        ])
        passing = np.array([
            [True, True, False],
            [False, False, False],
            [False, False, False],
            [False, False, False],
            [False, False, False],
        ])
        fallback = np.array([
            [np.nan, np.nan, np.nan],
            [0.5, 0.2, 0.2],
            [np.nan, np.nan, np.nan],
            [np.nan, np.nan, np.nan],
            [np.nan, np.nan, np.nan],
        ])
        raw_chi2 = np.array([
            [1.0, 1.0, 1.0],
            [1.0, 5.0, 3.0],
            [4.0, 2.0, np.nan],
            [np.nan, np.nan, np.nan],
            [np.nan, np.nan, np.nan],
        ])
        positive_dof = np.array([
            [True, True, True],
            [True, True, True],
            [False, True, True],
            [False, False, False],
            [False, False, False],
        ])
        out = select_aic_candidates(
            values, scores, passing, fallback_score=fallback,
            raw_chi2=raw_chi2, positive_dof=positive_dof,
            single_point_index=2)
        # row 0: weighted average
        w = np.exp(-np.array([0.0, 2.0]) / 2.0)
        w /= w.sum()
        expected0 = w[0] * 1.0 + w[1] * 3.0
        self.assertAlmostEqual(float(out["value_quality"][0]),
                               expected0, places=14)
        self.assertAlmostEqual(float(out["value_selected"][0]),
                               expected0, places=14)
        self.assertTrue(out["quality_accepted"][0])
        self.assertFalse(out["fallback_used"][0])
        self.assertAlmostEqual(float(out["weights"][0].sum()), 1.0,
                               places=14)
        # row 1: tie 0.2 broken by smaller raw chi2 (idx2)
        self.assertTrue(np.isnan(out["value_quality"][1]))
        self.assertEqual(float(out["value_selected"][1]), 30.0)
        self.assertTrue(out["fallback_used"][1])
        self.assertEqual(int(out["fallback_index"][1]), 2)
        self.assertEqual(str(out["status"][1]), "fallback_statistical_error")
        # row 2: only idx1 is positive-dof with finite chi2
        self.assertEqual(float(out["value_selected"][2]), 20.0)
        self.assertEqual(int(out["fallback_index"][2]), 1)
        self.assertEqual(str(out["status"][2]), "fallback_min_chi2")
        # row 3: no positive-dof finite candidate -> single-point slot
        self.assertEqual(float(out["value_selected"][3]), 30.0)
        self.assertEqual(str(out["status"][3]), "fallback_single_point")
        # row 4: unavailable
        self.assertFalse(out["selected_available"][4])
        self.assertTrue(np.isnan(out["value_selected"][4]))
        self.assertEqual(str(out["status"][4]), "no_finite_candidate")
        # complex fallback score
        self.assertAlmostEqual(
            complex_fallback_score(3.0, 4.0), 5.0, places=15)

    def test_anchor_index_and_adjacent_reconstruction(self):
        z = np.arange(5) * 0.1
        anchor = anchor_index(z, 0.3)
        self.assertEqual(anchor, 2)  # z=0.3 point belongs to fixed branch
        self.assertEqual(anchor_index(z, 0.25), 2)
        self.assertEqual(anchor_index(z, 0.1), 0)
        with self.assertRaises(ValueError):
            anchor_index(np.array([0.1, 0.2]), 0.05)
        ratio = np.array([1.0 + 0.0j, 2.0 + 1.0j, 4.0 + 2.0j,
                          6.0 + 3.0j, 8.0 + 4.0j])
        factors = adjacent_anchor_factors(ratio, anchor)
        self.assertTrue(np.isnan(factors[0]))
        self.assertAlmostEqual(factors[1], ratio[1] / ratio[0], places=15)
        self.assertAlmostEqual(factors[2], ratio[2] / ratio[1], places=15)
        self.assertAlmostEqual(factors[3], ratio[3] / ratio[2], places=15)
        self.assertAlmostEqual(factors[4], ratio[4] / ratio[2], places=15)
        reconstructed = reconstruct_adjacent_amplitudes(
            ratio[0], factors, anchor)
        np.testing.assert_allclose(
            reconstructed, ratio, rtol=0, atol=1e-14)
        # reconstruct with a different local normalization tracks M_0
        local = 2.5 - 0.5j
        scaled = reconstruct_adjacent_amplitudes(local, factors, anchor)
        np.testing.assert_allclose(
            scaled, local * ratio, rtol=0, atol=1e-14)
        with self.assertRaises(ValueError):
            adjacent_anchor_factors(ratio, 5)
        with self.assertRaises(ValueError):
            reconstruct_adjacent_amplitudes(ratio[0], factors, 5)

    def test_two_state_models_counts_and_gap_conversion(self):
        T, tau = 7.0, 3.0
        args = (0.5, 0.2, -0.05, 0.4)
        expected = (0.5 + 0.2 * (math.exp(-0.4 * 4.0)
                                 + math.exp(-0.4 * 3.0))
                    - 0.05 * math.exp(-0.4 * 7.0))
        self.assertAlmostEqual(
            symmetric_two_state_ratio(T, tau, *args), expected, places=14)
        T_arr = np.array([6.0, 7.0, 8.0])
        vals = symmetric_two_state_ratio(T_arr, 3.0, *args)
        self.assertEqual(vals.shape, (3,))
        self.assertEqual(
            symmetric_two_state_parameter_count(1, 1, False), 4)
        self.assertEqual(
            symmetric_two_state_parameter_count(1, 2, False), 7)
        self.assertEqual(
            symmetric_two_state_parameter_count(3, 1, True), 10)
        self.assertEqual(
            symmetric_two_state_parameter_count(2, 2, True), 13)
        # joint C2 + rational ratio
        out = joint_c2_rational_models(
            7.0, 3.0, A0=2.0, E0=0.5, r_overlap=0.1, M=0.7,
            B=0.15, D=-0.03, delta_e=0.4)
        exp_dt = math.exp(-0.4 * 7.0)
        c2 = 2.0 * math.exp(-0.5 * 7.0) * (1.0 + 0.1 * exp_dt)
        ratio = (0.7 + 0.15 * (math.exp(-0.4 * 3.0)
                               + math.exp(-0.4 * 4.0))
                 - 0.03 * exp_dt) / (1.0 + 0.1 * exp_dt)
        self.assertAlmostEqual(out["C2"], c2, places=14)
        self.assertAlmostEqual(out["ratio"], ratio, places=14)
        with self.assertRaises(ValueError):
            joint_c2_rational_models(
                0.0, 0.0, A0=2.0, E0=0.5, r_overlap=-1.0,
                M=0.7, B=0.1, D=0.0, delta_e=0.4)
        self.assertEqual(
            joint_c2_rational_parameter_count(1, 1, False), 7)
        self.assertEqual(
            joint_c2_rational_parameter_count(2, 1, False), 10)
        self.assertEqual(
            joint_c2_rational_parameter_count(1, 2, True), 10)
        # gap conversion
        delta = gap_lattice_from_gev(0.2, 0.105)
        self.assertAlmostEqual(delta, 0.105 * 0.2 / 0.1973269804,
                               places=15)
        self.assertAlmostEqual(
            gap_gev_from_lattice(delta, 0.105), 0.2, places=15)
        with self.assertRaises(ValueError):
            gap_lattice_from_gev(0.2, 0.0)
        with self.assertRaises(ValueError):
            symmetric_two_state_ratio(7.0, 3.0, 1.0, 0.0, 0.0, 0.0)


class BlendingBiFilterContract(unittest.TestCase):
    def test_bi_anomaly_and_kept_indices(self):
        self.assertEqual(
            bi_anomaly_indices(50).tolist(),
            [50, 60, 70, 80, 90, 100, 110, 120, 130, 140])
        self.assertEqual(
            bi_anomaly_indices(100).tolist(),
            [100, 110, 120, 130, 140, 150, 160, 170, 180, 190])
        self.assertEqual(bi_kept_indices(650, 50).size, 640)
        self.assertEqual(bi_kept_indices(400, 100).size, 390)
        self.assertEqual(bi_kept_indices(150, 50).size, 140)
        self.assertEqual(bi_kept_indices(200, 100).size, 190)
        kept = bi_kept_indices(400, 100)
        np.testing.assert_array_equal(
            kept, np.setdiff1d(np.arange(400), bi_anomaly_indices(100)))
        with self.assertRaises(ValueError):
            bi_kept_indices(199, 100)
        with self.assertRaises(ValueError):
            bi_anomaly_indices(50, block_size=20, subblock_size=7)
        with self.assertRaises(ValueError):
            bi_anomaly_indices(-1)

    def test_filter_bi_modes_axis_rules(self):
        vector = np.arange(400 * 2 * 2 * 2 * 3).reshape(400, 2, 2, 2, 3)
        filtered = filter_bi_modes(vector, "vector", 100)
        self.assertEqual(filtered.shape, (390, 2, 2, 2, 3))
        kept = bi_kept_indices(400, 100)
        np.testing.assert_array_equal(filtered[:, 0, 0, 0, 0],
                                      vector[kept, 0, 0, 0, 0])
        # 4D vector uses axis 0 as well
        vector4 = np.arange(400 * 4).reshape(400, 2, 2, 1)
        filtered4 = filter_bi_modes(vector4, "vector", 100)
        self.assertEqual(filtered4.shape, (390, 2, 2, 1))
        peram = np.arange(400 * 200).reshape(400, 200)
        filtered_p = filter_bi_modes(peram, "peram", 100)
        self.assertEqual(filtered_p.shape, (390, 190))
        kept_src = bi_kept_indices(200, 100)
        for i in (0, 99, 100, 189):
            for j in (0, 50, 189):
                self.assertEqual(filtered_p[i, j],
                                 peram[kept[i], kept_src[j]])
        gen = np.arange(400)
        filtered_g = filter_bi_modes(gen, "gen", 100)
        self.assertEqual(filtered_g.shape, (390,))
        np.testing.assert_array_equal(filtered_g, kept)
        with self.assertRaises(ValueError):
            filter_bi_modes(vector, "bogus", 100)

    def test_omega_accelerate_supports_bi_anomaly_parameters(self):
        omega_c24 = np.asarray(create_omega_accelerate(
            24 ** 3 * 3, exact=50,
            N_eigen=[100, 200, 300, 500, 800],
            N_sum=[18] * 5, N_extract=[9] * 5,
            noise=500, dim=2))
        self.assertEqual(omega_c24.shape, (640, 640))
        # exact region weight 1
        self.assertAlmostEqual(omega_c24[0, 0], 1.0, places=15)
        # first compressed subblock D=50, n=9
        self.assertAlmostEqual(omega_c24[50, 50], 50.0 / 9.0, places=12)
        self.assertAlmostEqual(
            omega_c24[50, 51], 50.0 * 49.0 / (9.0 * 8.0), places=12)
        # same block has two D=50 subblocks: indices 50..58 and 59..67;
        # next block starts at 68 with D=100
        self.assertAlmostEqual(
            omega_c24[0, 59], 50.0 / 9.0, places=12)
        self.assertAlmostEqual(
            omega_c24[0, 68], 100.0 / 9.0, places=12)
        self.assertAlmostEqual(
            omega_c24[50, 68], (50.0 / 9.0) * (100.0 / 9.0), places=12)
        # noise region: D=39522, n=500
        self.assertAlmostEqual(
            omega_c24[140, 140], 39522.0 / 500.0, places=10)
        self.assertAlmostEqual(
            omega_c24[140, 141],
            39522.0 * 39521.0 / (500.0 * 499.0), places=10)
        omega_f32 = np.asarray(create_omega_accelerate(
            32 ** 3 * 3, exact=100,
            N_eigen=[100, 200, 400, 600, 800],
            N_sum=[18] * 5, N_extract=[9] * 5,
            noise=200, dim=2))
        self.assertEqual(omega_f32.shape, (390, 390))
        self.assertAlmostEqual(omega_f32[100, 100], 50.0 / 9.0, places=12)
        self.assertAlmostEqual(
            omega_f32[190, 190], 96104.0 / 200.0, places=10)


def test_bare_fit_and_blending_contracts():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for case in (PhysicalIntervalWindowContract, BlendingBiFilterContract):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    if not result.wasSuccessful():
        raise AssertionError("bare-fit / blending contracts failed")


if __name__ == "__main__":
    test_bare_fit_and_blending_contracts()
