"""胶子一圈匹配核、OPE 矩、RGR/LRR 与局域短距 OPE 的数值契约。"""
from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.linalg import expm
from scipy.special import sici

from pyqcd.renorm._gluon_matching import (
    APV_B_R, APV_D1, APV_N_A, APV_R_A0,
    gluon_apv_renormalon_sum, gluon_coordinate_kernel_gg,
    gluon_coordinate_kernel_gq, gluon_direct_kernel_delta,
    gluon_hybrid_kernel_addition, gluon_momentum_kernel_gg,
    gluon_momentum_kernel_gq, gluon_ope_moment_coefficients,
    gluon_ratio_kernel, gluon_ratio_kernel_coordinate,
    gluon_ratio_moment_coefficients, gluon_ratio_moment_shift,
    lo_splitting_delta, lo_splitting_function, lo_splitting_moment,
    momentum_scale_log, rgr_natural_scale, singlet_rgr_evolution,
)
from pyqcd.renorm._gluon_short_distance import (
    gluon_local_mixing_from_projection, gluon_local_scalar_coefficients,
    gluon_local_short_distance_ope, gluon_local_spin2_coefficients,
    gluon_local_tensor_projections, gluon_local_zms_reference,
    gluon_normalized_endpoint_factor,
    gluon_short_distance_c0, gluon_t_minus_s_rgr_reference,
    gluon_unpolarized_endpoint_inverse, short_distance_log,
)
from pyqcd.renorm._matching import C_gluon_ratio
from pyqcd.renorm._nnlo import gluon_endpoint_factor


class GluonMatchingKernelContract(unittest.TestCase):
    def test_unpolar_momentum_kernel_matches_literal_formula(self):
        alpha = 0.296
        prefix = alpha * 3.0 / (2.0 * math.pi)
        log_scale = 1.37
        # ξ>1 branch
        xi = 2.4
        q2 = (xi * xi - xi + 1.0) ** 2
        r = 12.0 * xi ** 3 - 18.0 * xi ** 2 + 28.0 * xi - 11.0
        expected = (2.0 * q2 / (xi - 1.0) * math.log((xi - 1.0) / xi)
                    + r / (6.0 * (xi - 1.0)))
        got = gluon_momentum_kernel_gg("unpolar", xi, log_scale, alpha)
        self.assertAlmostEqual(got, prefix * expected, places=14)
        # 0<ξ<1 branch
        xi = 0.32
        q2 = (xi * xi - xi + 1.0) ** 2
        poly = (13.0 - 8.0 * xi - 30.0 * xi ** 2
                + 32.0 * xi ** 3 - 20.0 * xi ** 4)
        expected = (2.0 * q2 / (1.0 - xi)
                    * (log_scale + math.log((1.0 - xi) / xi))
                    + poly / (6.0 * (1.0 - xi)))
        got = gluon_momentum_kernel_gg("unpolar", xi, log_scale, alpha)
        self.assertAlmostEqual(got, prefix * expected, places=14)
        # ξ<0 branch
        xi = -1.7
        q2 = (xi * xi - xi + 1.0) ** 2
        r = 12.0 * xi ** 3 - 18.0 * xi ** 2 + 28.0 * xi - 11.0
        expected = (2.0 * q2 / (1.0 - xi)
                    * math.log((1.0 - xi) / (-xi))
                    + r / (6.0 * (1.0 - xi)))
        got = gluon_momentum_kernel_gg("unpolar", xi, log_scale, alpha)
        self.assertAlmostEqual(got, prefix * expected, places=14)
        with self.assertRaises(ValueError):
            gluon_momentum_kernel_gg("unpolar", 1.0, log_scale, alpha)
        with self.assertRaises(ValueError):
            gluon_momentum_kernel_gg("nope", 0.3, log_scale, alpha)
        with self.assertRaises(ValueError):
            gluon_momentum_kernel_gg("unpolar", 0.3, log_scale, -1.0)

    def test_unpolar_c_kernel_is_twice_paper_and_matches_note(self):
        q_gev = 1.7
        mu_gev = 2.0
        xi = np.array([-2.3, -0.4, 0.35, 2.7])
        note = gluon_ratio_kernel(xi, q_gev, mu_gev)
        log_scale = momentum_scale_log(xi, q_gev, mu_gev)
        paper = gluon_momentum_kernel_gg(
            "unpolar_c", xi, log_scale, 0.296) / (0.296 * 3.0
                                                 / (2.0 * math.pi))
        np.testing.assert_allclose(note, 2.0 * paper, rtol=0, atol=2e-15)
        # coordinate note kernel equals paper unpolar_c raw function
        u = np.array([0.11, 0.43, 0.79])
        L_z = 1.23
        raw = gluon_coordinate_kernel_gg(
            "unpolar_c", u, L_z, 0.296) / (0.296 * 3.0 / (2.0 * math.pi))
        np.testing.assert_allclose(
            gluon_ratio_kernel_coordinate(u, L_z), raw, rtol=0, atol=1e-15)
        # note coordinate is also literally the md expression
        q2 = (u * u - u + 1.0) ** 2
        literal = (-2.0 * q2 / (1.0 - u) * L_z
                   - 4.0 * (1.0 + np.log(1.0 - u)) / (1.0 - u)
                   - 4.0 / 3.0 * u ** 3 + 2.0 * u ** 2 - 2.0 * u
                   + 16.0 / 3.0)
        np.testing.assert_allclose(
            gluon_ratio_kernel_coordinate(u, L_z), literal,
            rtol=0, atol=1e-15)

    def test_additional_projection_branch_relations(self):
        log_scale = -0.8
        alpha = 0.3
        xi_mid = np.array([0.2, 0.55, 0.9])
        # unpolar_tijz / zijz share outer branches with unpolar_c
        for ch in ("unpolar_tijz", "unpolar_zijz"):
            outer = np.array([-2.4, 1.8])
            self.assertTrue(np.allclose(
                gluon_momentum_kernel_gg(ch, outer, log_scale, alpha),
                gluon_momentum_kernel_gg("unpolar_c", outer, log_scale,
                                         alpha),
                rtol=0, atol=1e-15))
            self.assertFalse(np.allclose(
                gluon_momentum_kernel_gg(ch, xi_mid, log_scale, alpha),
                gluon_momentum_kernel_gg("unpolar_c", xi_mid, log_scale,
                                         alpha)))
        # trans2 shares outer branches with trans1, middle differs
        outer = np.array([-2.4, 1.8])
        self.assertTrue(np.allclose(
            gluon_momentum_kernel_gg("trans2", outer, log_scale, alpha),
            gluon_momentum_kernel_gg("trans1", outer, log_scale, alpha),
            rtol=0, atol=1e-15))
        self.assertFalse(np.allclose(
            gluon_momentum_kernel_gg("trans2", xi_mid, log_scale, alpha),
            gluon_momentum_kernel_gg("trans1", xi_mid, log_scale, alpha)))
        # helicity alias and projection variants agree in outer regions
        for key in ("helicity_tijz", "helicity_tijz_minus_ijtz",
                    "helicity_zijt_plus_ijtz", "helicity_zijz",
                    "helicity_tijt"):
            self.assertTrue(np.allclose(
                gluon_momentum_kernel_gg(key, outer, log_scale, alpha),
                gluon_momentum_kernel_gg("helicity", outer, log_scale, alpha),
                rtol=0, atol=1e-15))
            self.assertTrue(np.allclose(
                gluon_coordinate_kernel_gg(key, np.array([0.2, 0.8]), 1.0,
                                           alpha),
                gluon_coordinate_kernel_gg(key, np.array([0.2, 0.8]), 1.0,
                                           alpha)))

    def test_coordinate_kernel_literals_and_validation(self):
        u = 0.37
        L_z = 1.4
        alpha = 0.31
        pref_gg = alpha * 3.0 / (2.0 * math.pi)
        pref_gq = alpha * (4.0 / 3.0) / (2.0 * math.pi)
        q2 = (u * u - u + 1.0) ** 2
        log1 = math.log(1.0 - u)
        literal_unpolar = (-2.0 * q2 / (1.0 - u) * L_z
                           - 4.0 * (1.0 + log1) / (1.0 - u)
                           - 4.0 * u ** 3 + 6.0 * u ** 2 - 6.0 * u + 8.0)
        self.assertAlmostEqual(
            gluon_coordinate_kernel_gg("unpolar", u, L_z, alpha),
            pref_gg * literal_unpolar, places=14)
        literal_trans1 = (-2.0 * u ** 2 / (1.0 - u) * L_z
                          - 4.0 * (1.0 + log1) / (1.0 - u)
                          + 14.0 / 3.0 - 2.0 / 3.0 * u ** 3)
        self.assertAlmostEqual(
            gluon_coordinate_kernel_gg("trans1", u, L_z, alpha),
            pref_gg * literal_trans1, places=14)
        r_hel = 5.0 * u - 2.0 * u ** 2
        literal_hel = (1.0 / u * (
            -2.0 * u ** 2 * (2.0 * u ** 2 - 3.0 * u + 2.0)
            / (1.0 - u) * L_z
            - 4.0 * u * log1 / (1.0 - u)
            - u ** 2 * r_hel / (1.0 - u)))
        self.assertAlmostEqual(
            gluon_coordinate_kernel_gg("helicity", u, L_z, alpha),
            pref_gg * literal_hel, places=14)
        literal_gq = (-(u * u - 2.0 * u + 2.0) * L_z
                      + 3.0 * u ** 2 - 6.0 * u + 4.0)
        self.assertAlmostEqual(
            gluon_coordinate_kernel_gq("unpolar", u, L_z, alpha),
            pref_gq * literal_gq, places=14)
        self.assertEqual(
            gluon_coordinate_kernel_gq("trans1", u, L_z, alpha), 0.0)
        with self.assertRaises(ValueError):
            gluon_coordinate_kernel_gg("unpolar", 1.0, L_z, alpha)
        with self.assertRaises(ValueError):
            gluon_coordinate_kernel_gg("unpolar", 0.0, L_z, alpha)

    def test_gq_symmetry_and_literal_momentum_values(self):
        xs = np.array([0.31, 2.3, -0.41, 3.7])
        log_scale = 0.9
        alpha = 0.29
        for ch in ("unpolar", "unpolar_c", "unpolar_tijz",
                   "unpolar_zijz"):
            plus = gluon_momentum_kernel_gq(ch, xs, log_scale, alpha)
            minus = gluon_momentum_kernel_gq(ch, -xs, log_scale, alpha)
            np.testing.assert_allclose(plus, minus, rtol=0, atol=1e-15)
        for ch in ("helicity", "helicity_tijz_minus_ijtz",
                   "helicity_zijt_plus_ijtz", "helicity_zijz",
                   "helicity_tijt"):
            plus = gluon_momentum_kernel_gq(ch, xs, log_scale, alpha)
            minus = gluon_momentum_kernel_gq(ch, -xs, log_scale, alpha)
            np.testing.assert_allclose(plus, -minus, rtol=0, atol=1e-15)
        for ch in ("trans1", "trans2", "trans_zijz"):
            self.assertTrue(np.all(
                gluon_momentum_kernel_gq(ch, xs, log_scale, alpha) == 0.0))
        # unpolar literal at one ξ>1 point and one middle point
        xi = 2.2
        expected = 0.29 * (4.0 / 3.0) / (8.0 * math.pi) * (
            (-2.0 * (xi * xi - 2.0 * xi + 2.0)
             * math.log((xi - 1.0) / xi) - 2.0 * xi + 1.0)
            + (2.0 * (xi * xi + 2.0 * xi + 2.0)
               * math.log((xi + 1.0) / xi) - 2.0 * xi - 1.0))
        self.assertAlmostEqual(
            gluon_momentum_kernel_gq("unpolar", xi, log_scale, alpha),
            expected, places=14)
        with self.assertRaises(ValueError):
            gluon_momentum_kernel_gq("unpolar", 0.0, log_scale, alpha)
        with self.assertRaises(ValueError):
            gluon_momentum_kernel_gq("unpolar", -1.0, log_scale, alpha)

    def test_hybrid_and_direct_additions_and_relation_to_old_kernel(self):
        # hybrid addition literal
        xi = np.array([-1.7, 0.42, 2.3])
        q_gev = 1.6
        zs_fm = 0.25
        k = 1.0 - xi
        s_y = q_gev * zs_fm / 0.1973269804
        literal = (5.0 / 6.0) * (
            -1.0 / np.abs(k)
            + 2.0 * sici(k * s_y)[0] / (math.pi * k))
        np.testing.assert_allclose(
            gluon_hybrid_kernel_addition(xi, q_gev, zs_fm), literal,
            rtol=0, atol=1e-15)
        # direct delta coefficient literal
        mu_gev = 2.0
        self.assertAlmostEqual(
            gluon_direct_kernel_delta(q_gev, mu_gev),
            5.0 / 6.0 * math.log(mu_gev ** 2 / (4.0 * q_gev ** 2)) + 8.0 / 3.0,
            places=15)
        # Old `_matching.C_gluon_ratio` = (α_s C_A/2π) * [K_new
        #  - 2(1−ξ)(1+ξ²) θ(0<ξ<1) + hybrid_addition]
        alpha = 0.296
        for xi_v in (-1.7, 0.42, 2.3):
            old = C_gluon_ratio(
                xi_v, q_gev * zs_fm / 0.1973269804,
                mu_gev / q_gev, alpha)
            new = (alpha * 3.0 / (2.0 * math.pi)) * (
                gluon_ratio_kernel(xi_v, q_gev, mu_gev)
                - (2.0 * (1.0 - xi_v) * (1.0 + xi_v ** 2)
                   if 0.0 < xi_v < 1.0 else 0.0)
                + gluon_hybrid_kernel_addition(xi_v, q_gev, zs_fm))
            self.assertAlmostEqual(old, new, places=13)

    def test_ope_moments_and_ratio_scheme_shift(self):
        alpha = 0.296
        L_z = 1.2
        # unpolar n=0: H_0=0 -> C_gg = 1 + a_s[(-1+4/2-2/3+2/4)L
        #   -2 + 8 - 6/2 + 6/3 - 4/4]
        a_s = alpha / (4.0 * math.pi)
        n = 0
        coef = gluon_ope_moment_coefficients("unpolar", n, alpha, L_z)
        expected = 1.0 + alpha * 3.0 / (2.0 * math.pi) * (
            (-1.0 + 4.0 / 2.0 - 2.0 / 3.0 + 2.0 / 4.0) * L_z
            - 2.0 + 8.0 - 6.0 / 2.0 + 6.0 / 3.0 - 4.0 / 4.0)
        self.assertAlmostEqual(coef["C_gg"], expected, places=14)
        expected_gq = (alpha * (4.0 / 3.0) / (2.0 * math.pi)
                       * ((8.0 * (1.0 - L_z) + 4.0) / 6.0))
        self.assertAlmostEqual(coef["C_gq"], expected_gq, places=14)
        # Ratio shift equals −C_{0,g/q} * moment_ratio (unpolar)
        ratio = 0.35
        shift = gluon_ratio_moment_shift("unpolar", alpha, L_z, ratio)
        self.assertAlmostEqual(
            shift, -coef["C_gq"] * ratio, places=14)
        ratio_coef = gluon_ratio_moment_coefficients(
            "unpolar", n, alpha, L_z, ratio)
        self.assertAlmostEqual(
            ratio_coef["C_gg"], 1.0 + shift, places=14)
        self.assertAlmostEqual(
            ratio_coef["C_gq"], coef["C_gq"], places=14)
        # Helicity shift equals −C_{1,g/q} * moment ratio
        ref = gluon_ope_moment_coefficients("helicity", 1, alpha, L_z)
        shift_h = gluon_ratio_moment_shift("helicity", alpha, L_z, ratio)
        self.assertAlmostEqual(shift_h, -ref["C_gq"] * ratio, places=14)
        self.assertAlmostEqual(
            shift_h,
            alpha * (4.0 / 3.0) / (2.0 * math.pi) * ratio / 12.0
            * (5.0 * L_z + 4.0), places=14)
        with self.assertRaises(ValueError):
            gluon_ope_moment_coefficients("unpolar", -1, alpha, L_z)
        with self.assertRaises(ValueError):
            gluon_ratio_moment_shift("other", alpha, L_z, ratio)

    def test_lo_splitting_moments_and_sum_rules(self):
        self.assertAlmostEqual(lo_splitting_moment("P_qq", 0), 0.0,
                               places=15)
        self.assertAlmostEqual(
            lo_splitting_moment("P_qq", 1), -16.0 / 9.0, places=14)
        self.assertAlmostEqual(
            lo_splitting_moment("P_gq", 1), 16.0 / 9.0, places=14)
        self.assertAlmostEqual(
            lo_splitting_moment("P_qg", 1), 1.0 / 6.0, places=14)
        nf = 3.0
        self.assertAlmostEqual(
            lo_splitting_moment("P_gg", 1)
            + 2.0 * nf * lo_splitting_moment("P_qg", 1),
            0.0, places=14)
        self.assertAlmostEqual(
            lo_splitting_moment("P_gq", 1)
            + lo_splitting_moment("P_qq", 1),
            0.0, places=14)
        with self.assertRaises(ValueError):
            lo_splitting_moment("P_gg", 0)
        with self.assertRaises(ValueError):
            lo_splitting_moment("P_gq", 0)
        x = 0.37
        self.assertAlmostEqual(
            lo_splitting_function("P_gq", x),
            (4.0 / 3.0) * (1.0 + (1.0 - x) ** 2) / x, places=15)
        self.assertAlmostEqual(lo_splitting_delta("P_qq"), 2.0, places=15)
        self.assertAlmostEqual(
            lo_splitting_delta("P_gg", nf),
            (11.0 * 3.0 - 4.0 * 0.5 * nf) / 6.0, places=15)
        with self.assertRaises(ValueError):
            lo_splitting_function("P_qq", 1.0)

    def test_apv_renormalon_sum_matches_independent_values(self):
        reference = {
            0.296: 0.42695745183955475,
            0.29812517844614284: 0.4272951022972447,
            0.5: 0.30233784822064474,
        }
        for alpha, expected in reference.items():
            self.assertAlmostEqual(
                gluon_apv_renormalon_sum(alpha), expected, places=12)
        self.assertAlmostEqual(APV_N_A, 1.224, places=15)
        self.assertAlmostEqual(APV_B_R, 32.0 / 81.0, places=15)
        self.assertAlmostEqual(APV_D1, -3397.0 / 20736.0, places=15)
        self.assertAlmostEqual(APV_R_A0, APV_N_A * (1.0 + APV_D1),
                               places=15)
        with self.assertRaises(ValueError):
            gluon_apv_renormalon_sum(0.3, nf=4)
        with self.assertRaises(ValueError):
            gluon_apv_renormalon_sum(-0.1)

    def test_rgr_evolution_and_t_minus_s_reference(self):
        alpha_mu, alpha_i = 0.296, 0.35
        evo = singlet_rgr_evolution(alpha_mu, alpha_i)
        beta0 = 9.0
        J = 2.0 / beta0 * math.log(alpha_i / alpha_mu)
        self.assertAlmostEqual(evo["J"], J, places=14)
        P = np.array([[-1.0, 16.0 / 9.0], [1.0, -16.0 / 9.0]])
        A_U = 1.5 * np.eye(2) - P
        np.testing.assert_allclose(evo["A_U"], A_U, rtol=0, atol=1e-15)
        np.testing.assert_allclose(
            evo["expm"], expm(A_U * J), rtol=1e-15, atol=1e-15)
        # natural scale: L_z(μ_i) = 0 and value 2 e^{-γ}/|z| ħc
        z_fm = 0.15
        mu_i = rgr_natural_scale(z_fm)
        self.assertAlmostEqual(
            mu_i, 2.0 * math.exp(-0.5772156649015329)
            * 0.1973269804 / z_fm, places=14)
        self.assertAlmostEqual(
            short_distance_log(z_fm, mu_i), 0.0, places=14)
        # Reference value computed from the literal formula
        alpha_mu = 0.296
        alpha_i = 0.35
        z_gev = z_fm / 0.1973269804
        L_z_i = math.log((mu_i * z_gev) ** 2 / 4.0) + 2.0 * 0.5772156649015329
        a_i = alpha_i / (4.0 * math.pi)
        c = np.array([1.0 + a_i * (5.0 * L_z_i + 16.0),
                      a_i * (32.0 - 32.0 * L_z_i) / 9.0])
        w = np.array([1.0, 0.1])
        expected = float(c @ expm(A_U * J) @ w)
        got = gluon_t_minus_s_rgr_reference(
            z_fm, 2.0, alpha_mu, mu_init_gev=mu_i,
            alpha_s_mu_i=alpha_i, X_sigma_over_X_g=0.1)
        self.assertAlmostEqual(got, expected, places=13)
        lrr_term = (mu_i * z_gev
                    * (gluon_apv_renormalon_sum(alpha_i)
                       - APV_R_A0 * alpha_i))
        c_lrr = c + np.array([lrr_term, 0.0])
        expected_lrr = float(c_lrr @ expm(A_U * J) @ w)
        got_lrr = gluon_t_minus_s_rgr_reference(
            z_fm, 2.0, alpha_mu, mu_init_gev=mu_i,
            alpha_s_mu_i=alpha_i, X_sigma_over_X_g=0.1,
            include_lrr=True)
        self.assertAlmostEqual(got_lrr, expected_lrr, places=13)
        # Array input matches scalar
        z_arr = np.array([0.10, 0.15, 0.22])
        mu_arr = rgr_natural_scale(z_arr)
        alpha_arr = np.array([0.38, 0.35, 0.32])
        out = gluon_t_minus_s_rgr_reference(
            z_arr, 2.0, alpha_mu, alpha_s_mu_i=alpha_arr,
            X_sigma_over_X_g=0.1)
        for idx in range(z_arr.size):
            single = gluon_t_minus_s_rgr_reference(
                z_arr[idx], 2.0, alpha_mu, mu_init_gev=mu_arr[idx],
                alpha_s_mu_i=alpha_arr[idx], X_sigma_over_X_g=0.1)
            self.assertAlmostEqual(out[idx], single, places=14)
        with self.assertRaises(ValueError):
            singlet_rgr_evolution(0.3, 0.35, nf=4)
        with self.assertRaises(ValueError):
            gluon_t_minus_s_rgr_reference(
                z_fm, 2.0, alpha_mu, mu_init_gev=mu_i)


class GluonShortDistanceContract(unittest.TestCase):
    def test_local_spin2_coefficients_and_average_relation(self):
        alpha = 0.296
        L_z = 0.83
        a_s = alpha / (4.0 * math.pi)
        t = gluon_local_spin2_coefficients("T", alpha, L_z)
        s = gluon_local_spin2_coefficients("S", alpha, L_z)
        ts = gluon_local_spin2_coefficients("T-S", alpha, L_z)
        self.assertAlmostEqual(t["C_g"], 1.0 + a_s * (5.0 * L_z + 20.0),
                               places=14)
        self.assertAlmostEqual(s["C_g"], 1.0 + a_s * (5.0 * L_z + 12.0),
                               places=14)
        self.assertAlmostEqual(ts["C_g"], 1.0 + a_s * (5.0 * L_z + 16.0),
                               places=14)
        self.assertAlmostEqual(
            0.5 * (t["C_g"] + s["C_g"]), ts["C_g"], places=15)
        self.assertAlmostEqual(
            t["C_sigma"], a_s * (40.0 - 32.0 * L_z) / 9.0, places=15)
        self.assertAlmostEqual(
            s["C_sigma"], a_s * (24.0 - 32.0 * L_z) / 9.0, places=15)
        self.assertAlmostEqual(
            ts["C_sigma"], a_s * (32.0 - 32.0 * L_z) / 9.0, places=15)
        self.assertAlmostEqual(
            0.5 * (t["C_sigma"] + s["C_sigma"]), ts["C_sigma"], places=15)
        self.assertAlmostEqual(
            gluon_local_spin2_coefficients("T_U", alpha, L_z)["C_g"],
            t["C_g"], places=15)
        with self.assertRaises(ValueError):
            gluon_local_spin2_coefficients("boom", alpha, L_z)

    def test_local_scalar_projections_and_zms(self):
        alpha = 0.296
        L_z = 1.1
        a_s = alpha / (4.0 * math.pi)
        scalar = gluon_local_scalar_coefficients(alpha, L_z)
        self.assertAlmostEqual(
            scalar["C_g"], 1.0 + a_s * 3.0 * (4.5 - 2.0 * L_z), places=14)
        self.assertAlmostEqual(
            scalar["C_m"], a_s * (4.0 / 3.0) * (L_z - 2.0 / 3.0), places=14)
        proj = gluon_local_tensor_projections(0.5, 0.2)
        self.assertAlmostEqual(proj["D_T"], 2.0 / 3.0 * 0.5 + 1.0 / 6.0 * 0.2,
                               places=15)
        self.assertAlmostEqual(proj["D_S"], -2.0 / 3.0 * 0.5 + 1.0 / 6.0 * 0.2,
                               places=15)
        self.assertAlmostEqual(proj["D_T_minus_S"], 4.0 / 3.0 * 0.5,
                               places=15)
        self.assertAlmostEqual(proj["D_T_plus_S"], 1.0 / 3.0 * 0.2,
                               places=15)
        self.assertAlmostEqual(
            proj["D_T"] + proj["D_S"], proj["D_T_plus_S"], places=15)
        self.assertAlmostEqual(
            proj["D_T"] - proj["D_S"], proj["D_T_minus_S"], places=15)
        # Short-distance OPE literal values
        X_g, X_sigma, Y_g, Y_m = 0.5, 0.02, 0.3, 0.04
        ts = gluon_local_spin2_coefficients("T-S", alpha, L_z)
        h_ts = gluon_local_short_distance_ope(
            "T-S", alpha, L_z, X_g, X_sigma, Y_g, Y_m)
        self.assertAlmostEqual(
            h_ts, 4.0 / 3.0 * (ts["C_g"] * X_g + ts["C_sigma"] * X_sigma),
            places=14)
        t = gluon_local_spin2_coefficients("T", alpha, L_z)
        h_t = gluon_local_short_distance_ope(
            "T", alpha, L_z, X_g, X_sigma, Y_g, Y_m)
        expected_t = (2.0 / 3.0 * (t["C_g"] * X_g + t["C_sigma"] * X_sigma)
                      + 1.0 / 6.0 * scalar["C_g"] * Y_g
                      + 2.0 * scalar["C_m"] * Y_m)
        self.assertAlmostEqual(h_t, expected_t, places=14)
        # Z_MS norm/abs for T-S
        z_norm = gluon_local_zms_reference(
            "T-S", alpha, L_z, X_g=X_g, X_sigma=X_sigma, normalized=True)
        self.assertAlmostEqual(
            z_norm, ts["C_g"] + ts["C_sigma"] * (X_sigma / X_g), places=14)
        z_abs = gluon_local_zms_reference(
            "T-S", alpha, L_z, X_g=X_g, X_sigma=X_sigma, normalized=False)
        self.assertAlmostEqual(z_abs, h_ts, places=14)
        self.assertAlmostEqual(
            z_norm, z_abs / proj_ts(X_g, Y_g), places=14)
        z_t = gluon_local_zms_reference(
            "T", alpha, L_z, X_g=X_g, X_sigma=X_sigma, Y_g=Y_g, Y_m=Y_m)
        self.assertAlmostEqual(
            z_t, h_t / (2.0 / 3.0 * X_g + 1.0 / 6.0 * Y_g), places=14)
        with self.assertRaises(ZeroDivisionError):
            gluon_local_zms_reference("T-S", alpha, L_z, X_g=0.0)

    def test_local_mixing_factors(self):
        out = gluon_local_mixing_from_projection(0.4, 0.2, 0.5, 0.2)
        self.assertAlmostEqual(out["zeta_eff_T"], (4 * 0.4 + 0.2)
                               / (4 * 0.5 + 0.2), places=15)
        self.assertAlmostEqual(out["zeta_eff_S"], (-4 * 0.4 + 0.2)
                               / (-4 * 0.5 + 0.2), places=15)
        self.assertAlmostEqual(out["zeta_eff_T_minus_S"], 0.4 / 0.5,
                               places=15)
        same = gluon_local_mixing_from_projection(0.5, 0.2, 0.5, 0.2)
        self.assertAlmostEqual(same["zeta_eff_T"], 1.0, places=15)
        self.assertAlmostEqual(same["zeta_eff_S"], 1.0, places=15)
        self.assertAlmostEqual(same["zeta_eff_T_minus_S"], 1.0, places=15)
        with self.assertRaises(ZeroDivisionError):
            gluon_local_mixing_from_projection(0.4, 0.2, 0.0, 0.2)

    def test_normalized_endpoint_factor_matches_literal_and_inverse(self):
        alpha = 0.31
        L_f = 1.27
        a_s = alpha / (4.0 * math.pi)
        CA = 3.0
        TR = 0.5
        nf = 3.0
        b1 = CA * L_f
        cl2 = 1.0149416064096536  # Cl_2(pi/3)
        li2_quarter = 0.2676526390827326
        b2 = ((7.0 / 3.0 * CA ** 2 - 2.0 / 3.0 * CA * TR * nf) * L_f ** 2
              + (CA ** 2 * (34.0 / 9.0 - 2.0 * math.pi ** 2 / 3.0)
                 - 26.0 / 9.0 * CA * TR * nf) * L_f
              + CA ** 2 * (
                  196.0 / 27.0 + math.pi - math.pi ** 2 / 6.0
                  - 4.0 * math.pi / 3.0 * cl2
                  + (72.0 + 2.0 * math.pi ** 2 / 3.0) * math.log(2.0)
                  - 10.0 / 3.0 * math.log(2.0) ** 2
                  - 123.0 / 2.0 * math.log(3.0)
                  + 4.0 * li2_quarter)
              - CA * TR * nf / 27.0 * (89.0 + 3.0 * math.pi ** 2))
        kg = 1.0 - 2.0 * a_s * b1 + a_s ** 2 * (3.0 * b1 ** 2 - 2.0 * b2)
        self.assertAlmostEqual(
            gluon_normalized_endpoint_factor(alpha, L_f, 0.0, 0.0),
            kg, places=12)
        self.assertAlmostEqual(
            gluon_unpolarized_endpoint_inverse(alpha, L_f), kg, places=12)
        self.assertAlmostEqual(
            gluon_endpoint_factor("U", alpha, L_f), kg, places=12)
        j1, j2 = 0.4, -0.7
        expected = (1.0 + a_s * (j1 - 2.0 * b1)
                    + a_s ** 2 * (j2 + 3.0 * b1 ** 2 - 2.0 * b2
                                  - 2.0 * b1 * j1))
        self.assertAlmostEqual(
            gluon_normalized_endpoint_factor(alpha, L_f, j1, j2), expected,
            places=13)
        arr = gluon_normalized_endpoint_factor(
            alpha, np.array([0.5, 1.27]), 0.4, -0.7)
        self.assertEqual(arr.shape, (2,))
        with self.assertRaises(ValueError):
            gluon_normalized_endpoint_factor(alpha, L_f, order=3)

    def test_gluon_short_distance_c0_and_hybrid_zeta(self):
        # quoted in matching_formulas.md: gg diagonal at 0.15 fm, mu=2,
        # alpha_s=0.296 gives 1.44825
        value = gluon_short_distance_c0(0.15, 2.0, 0.296)
        self.assertAlmostEqual(value, 1.4482477114698424, places=13)
        self.assertAlmostEqual(value, 1.44825, places=4)
        # literal formula
        L_z = short_distance_log(0.15, 2.0)
        a_bar = 0.296 * 3.0 / (2.0 * math.pi)
        self.assertAlmostEqual(
            value, 1.0 + a_bar * (5.0 / 6.0 * L_z + 8.0 / 3.0), places=14)
        # hybrid freezes at z_s
        z = np.array([0.0, 0.15, 0.25, 0.4])
        c = gluon_short_distance_c0(z, 2.0, 0.296, zs_fm=0.25)
        self.assertEqual(c[0], 1.0)
        self.assertAlmostEqual(c[1], value, places=14)
        self.assertAlmostEqual(c[2], gluon_short_distance_c0(0.25, 2.0, 0.296),
                               places=14)
        self.assertAlmostEqual(c[3], c[2], places=14)
        self.assertAlmostEqual(
            gluon_short_distance_c0(-0.15, 2.0, 0.296), value, places=14)
        with self.assertRaises(ValueError):
            gluon_short_distance_c0(0.15, 2.0, 0.296, zs_fm=0.0)
        with self.assertRaises(ValueError):
            gluon_short_distance_c0(0.15, -2.0, 0.296)


def proj_ts(X_g, Y_g):
    return 4.0 / 3.0 * X_g


def test_gluon_matching_short_distance_contracts():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for case in (GluonMatchingKernelContract, GluonShortDistanceContract):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    if not result.wasSuccessful():
        raise AssertionError("gluon matching / short-distance contracts failed")


if __name__ == "__main__":
    test_gluon_matching_short_distance_contracts()
