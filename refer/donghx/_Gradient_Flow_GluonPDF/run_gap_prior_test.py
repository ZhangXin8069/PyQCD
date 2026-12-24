"""Test C2-informed gap priors in a C24P29 two-state C3/C2 fit."""

import csv
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/donghx_C24_C2gap_prior_mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/donghx_C24_C2gap_prior_cache")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from scipy.optimize import minimize_scalar
from scipy.special import gammaincc


ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
PRODUCTION = WORK / "gluon_gf_TU_TS_five_ensembles_joint_C2_two_state_20261220"
CODE = PRODUCTION / "code"
RESULTS = PRODUCTION / "results" / "C24P29"
FLOW_INDEX = 8
FLOW_LABEL = "0.30019361752042634 fm"
HBARC = 0.1973269804
OPERATORS = ("TU_minus_SU", "TU")
OP_LABELS = (r"$T_U-S_U$", r"$T_U$")
MODES = (0, 3, 4, 5, 6)
METHODS = ("free_C3_gap", "C2_Gaussian_prior", "C2_68pct_interval", "C2_95pct_interval")
METHOD_LABELS = {
    "free_C3_gap": "C3 gap free",
    "C2_Gaussian_prior": "C2 Gaussian prior",
    "C2_68pct_interval": "C2 $\\pm1\\sigma$ range",
    "C2_95pct_interval": "C2 $\\pm2\\sigma$ range",
}
COLORS = {
    "shared_C2_C3": "#252525",
    "free_C3_gap": "#82705b",
    "C2_Gaussian_prior": "#246a8a",
    "C2_68pct_interval": "#aa4e40",
    "C2_95pct_interval": "#718246",
}
MATRIX_X_OFFSETS_FM = (0.0, 0.012, 0.024, 0.036, 0.048)
GAP_X_OFFSETS_FM = (0.0, 0.012, 0.024, 0.036)
METHOD_LINESTYLES = ("-", "--", ":", "-.")
GAP_GLOBAL_BOUNDS = (0.10, 3.00)
FLOW_FOLDER = RESULTS / f"flow{FLOW_INDEX:02d}"

sys.path.insert(0, str(CODE))
import correlators
import fit_flow
import registered_inputs
import spectrum

sys.path.pop(0)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_registered_inputs():
    plan_path = RESULTS / "input_manifest.json"
    plan = registered_inputs.read(plan_path)
    if plan["ensemble"] != "C24P29":
        raise ValueError("This pilot is registered for C24P29 only")
    if not (FLOW_FOLDER / "complete.json").is_file():
        raise FileNotFoundError(FLOW_FOLDER / "complete.json")

    c2_data, seeds = fit_flow.load_c2(RESULTS, plan)
    c2_receipt_path = RESULTS / "spectrum_complete.json"
    c2_receipt = registered_inputs.read(c2_receipt_path)
    c2_spectra = {}
    for mode in MODES:
        name = f"spectrum_n{mode}.npz"
        path = registered_inputs.checked(RESULTS / name, c2_receipt["outputs"][name])
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key].copy() for key in archive.files}
        c2_spectra[mode] = data
        den, times, _ = seeds[mode]
        np.testing.assert_array_equal(den, data["den"])
        np.testing.assert_array_equal(times * HBARC / plan["a_fm"], data["t_a"])
        seeds[mode] = den, times, data["parameters"][:, 2:4]

    fit_receipt_path = FLOW_FOLDER / "complete.json"
    fit_receipt = registered_inputs.read(fit_receipt_path)
    production_receipt = registered_inputs.read(PRODUCTION / "complete.json")
    expected_flow_sha = production_receipt["fit_receipts"]["C24P29"][f"flow{FLOW_INDEX:02d}"]
    registered_inputs.checked(fit_receipt_path, expected_flow_sha)
    matrix_path = registered_inputs.checked(
        FLOW_FOLDER / "matrix.npz", fit_receipt["outputs"]["matrix.npz"]
    )
    with np.load(matrix_path, allow_pickle=False) as archive:
        old = {
            "center": archive["M_selected"].copy(),
            "bootstrap": archive["M_boot_selected"].copy(),
            "accepted": archive["quality_accepted"].copy(),
            "z_fm": archive["z_fm"].copy(),
            "modes": archive["modes"].copy(),
            "operators": archive["operators"].copy(),
            "gap_identified": archive["gap_locally_identified"].copy(),
        }
    np.testing.assert_array_equal(old["modes"], MODES)
    np.testing.assert_array_equal(old["operators"], OPERATORS)
    return plan, c2_data, seeds, c2_spectra, old, plan_path, c2_receipt_path


def build_ratio_bootstrap(plan, c2_data):
    point = plan["points"][FLOW_INDEX]
    positions, ope = correlators.load_operators(plan, point)
    gauge_cache = {}
    with np.load(FLOW_FOLDER / "signals.npz", allow_pickle=False) as old_signals:
        signals = {key: old_signals[key].copy() for key in old_signals.files}
    ratios = {}
    coordinates = {}

    for mode_index, mode in enumerate(MODES):
        sample = plan["mode_inputs"][mode_index]
        data = c2_data[mode]
        root, edge = correlators.contract(ope, positions, sample, data, gauge_cache)
        mode_ratios = {}
        mode_coordinates = {}
        c2_times = sample["den_times"]
        unit = plan["a_fm"] / HBARC

        for operator in range(2):
            for z_index, z_site in enumerate(plan["z_a"]):
                if z_site == 0:
                    c3 = root[:, operator]
                    coord = data["q0"]
                else:
                    c3 = edge[:, operator, z_index - 1]
                    coord = data["q"]
                c2_positions = np.searchsorted(c2_times, coord[:, 0])
                denominator = data["den"][:, c2_positions]
                if not np.isfinite(denominator).all() or np.any(denominator <= 0):
                    raise ValueError(f"Nonpositive C2 denominator at n={mode}, z={z_site}")
                ratio = c3 / denominator
                if not np.isfinite(ratio).all():
                    raise ValueError(f"Nonfinite C3/C2 at n={mode}, z={z_site}")
                key = operator, int(z_site)
                registered_ratio = signals[f"o{operator}_n{mode}_z{z_site}_ratio"]
                np.testing.assert_allclose(
                    ratio[0], registered_ratio, rtol=5e-7, atol=1e-9,
                    err_msg=f"C3/C2 reconstruction differs at n={mode}, z={z_site}, op={operator}",
                )
                mode_ratios[key] = ratio
                mode_coordinates[key] = coord * unit

        ratios[mode] = mode_ratios
        coordinates[mode] = mode_coordinates
        print(f"Built paired C3/C2 replicas for n={mode}", flush=True)

    return ratios, coordinates


def denominator_parameters(c2_parameters):
    a0 = c2_parameters[:, 0]
    a1 = c2_parameters[:, 1]
    if not np.isfinite(c2_parameters[:, :4]).all() or np.any(a0 <= 0):
        raise ValueError("C2-only gap prior has nonfinite or nonpositive ground overlap")
    overlap = a1 / a0
    gap = c2_parameters[:, 3]
    if np.any(gap <= 0) or not np.isfinite(overlap).all():
        raise ValueError("C2-only gap prior has invalid gap or overlap values")
    return overlap, gap


def finite_sample_sd(samples):
    samples = np.asarray(samples)
    result = np.full(samples.shape[0], np.nan)
    for index, values in enumerate(samples):
        finite = values[np.isfinite(values)]
        if len(finite) > 1:
            result[index] = finite.std(ddof=1)
    return result


def prior_window(c2_gap, sigma, method):
    if method == "free_C3_gap":
        return GAP_GLOBAL_BOUNDS
    if method == "C2_Gaussian_prior":
        return GAP_GLOBAL_BOUNDS
    multiplier = 1.0 if method == "C2_68pct_interval" else 2.0
    return max(GAP_GLOBAL_BOUNDS[0], c2_gap - multiplier * sigma), min(
        GAP_GLOBAL_BOUNDS[1], c2_gap + multiplier * sigma
    )


def fit_at_gap(gap, yw, W, T, U, tref, overlap, c2_gap):
    exp_t = np.exp(-gap * T)
    exp_u = np.exp(-gap * U) + np.exp(-gap * (T - U))
    denominator = 1.0 + overlap * np.exp(-c2_gap * (T - tref))
    if not np.isfinite(denominator).all() or np.any(denominator <= 0):
        return np.inf, np.full(3, np.nan), np.inf
    basis = np.column_stack((np.ones(len(T)), exp_u, exp_t)) / denominator[:, None]
    design = W @ basis
    coefficients, _, rank, _ = np.linalg.lstsq(design, yw, rcond=1e-12)
    if rank != 3:
        return np.inf, coefficients, np.inf
    residual = design @ coefficients - yw
    chi2_data = float(residual @ residual)
    return chi2_data, coefficients, chi2_data


def optimize_gap(yw, W, T, U, tref, overlap, c2_gap, prior_center, prior_sigma, method):
    lower, upper = prior_window(prior_center, prior_sigma, method)
    if not lower < upper:
        return None

    def objective(gap):
        chi2_data, _, _ = fit_at_gap(gap, yw, W, T, U, tref, overlap, c2_gap)
        if not np.isfinite(chi2_data):
            return np.inf
        if method == "C2_Gaussian_prior":
            return chi2_data + ((gap - prior_center) / prior_sigma) ** 2
        return chi2_data

    if method == "C2_Gaussian_prior":
        grid = np.unique(
            np.clip(
                np.r_[
                    np.linspace(GAP_GLOBAL_BOUNDS[0], GAP_GLOBAL_BOUNDS[1], 13),
                    prior_center + np.linspace(-4.0, 4.0, 17) * prior_sigma,
                    prior_center,
                ],
                lower,
                upper,
            )
        )
    else:
        grid = np.linspace(lower, upper, 17)
    values = np.array([objective(float(gap)) for gap in grid])
    finite = np.isfinite(values)
    if not finite.any():
        return None
    best_index = int(np.nanargmin(values))
    best_gap, best_value = float(grid[best_index]), float(values[best_index])
    converged = True
    if 0 < best_index < len(grid) - 1:
        result = minimize_scalar(
            objective,
            bounds=(float(grid[best_index - 1]), float(grid[best_index + 1])),
            method="bounded",
            options={"xatol": 2e-6, "maxiter": 50},
        )
        if result.success and np.isfinite(result.fun) and result.fun <= best_value:
            best_gap, best_value = float(result.x), float(result.fun)
        else:
            converged = bool(result.success)
    chi2_data, coefficients, _ = fit_at_gap(
        best_gap, yw, W, T, U, tref, overlap, c2_gap
    )
    prior_penalty = ((best_gap - prior_center) / prior_sigma) ** 2
    if method != "C2_Gaussian_prior":
        prior_penalty = 0.0
    return dict(
        gap=best_gap,
        coefficients=coefficients,
        chi2_data=chi2_data,
        prior_penalty=float(prior_penalty),
        objective=float(best_value),
        converged=converged,
        lower_hit=best_gap <= lower + 1e-4,
        upper_hit=best_gap >= upper - 1e-4,
        prior_lower=lower,
        prior_upper=upper,
    )


def fit_ratio_bootstrap(ratio, coords, c2_parameters, tref, method):
    W_info = spectrum.whiten(ratio[1:])
    W = W_info["W"]
    whitened = ratio @ W.T
    overlap, c2_gap_draws = denominator_parameters(c2_parameters)
    prior_center = float(c2_parameters[0, 3])
    prior_sigma = float(c2_parameters[1:, 3].std(ddof=1))
    if not np.isfinite(prior_sigma) or prior_sigma <= 0:
        raise ValueError("C2-only bootstrap gap uncertainty is invalid")

    T, U = coords[:, 0], coords[:, 1]
    tref = float(tref)
    n_samples = len(ratio)
    parameters = np.full((n_samples, 4), np.nan)
    chi2_data = np.full(n_samples, np.nan)
    prior_penalty = np.full(n_samples, np.nan)
    converged = np.zeros(n_samples, dtype=bool)
    lower_hit = np.zeros(n_samples, dtype=bool)
    upper_hit = np.zeros(n_samples, dtype=bool)
    prior_lower = np.full(n_samples, np.nan)
    prior_upper = np.full(n_samples, np.nan)
    for iboot in range(n_samples):
        replica_prior_center = float(c2_gap_draws[iboot])
        result = optimize_gap(
            whitened[iboot],
            W,
            T,
            U,
            tref,
            float(overlap[iboot]),
            float(c2_gap_draws[iboot]),
            replica_prior_center,
            prior_sigma,
            method,
        )
        if result is None or not np.isfinite(result["coefficients"]).all():
            continue
        parameters[iboot, :3] = result["coefficients"]
        parameters[iboot, 3] = result["gap"]
        chi2_data[iboot] = result["chi2_data"]
        prior_penalty[iboot] = result["prior_penalty"]
        converged[iboot] = result["converged"]
        lower_hit[iboot] = result["lower_hit"]
        upper_hit[iboot] = result["upper_hit"]
        prior_lower[iboot] = result["prior_lower"]
        prior_upper[iboot] = result["prior_upper"]

    covariance_rank = int(W_info["cov_rank"])
    dof = covariance_rank - 4
    data_chi2 = chi2_data[0]
    quality = np.zeros(n_samples, dtype=bool)
    if dof > 0:
        q_values = gammaincc(dof / 2.0, chi2_data / 2.0)
        quality = np.isfinite(parameters).all(axis=1) & converged & (q_values > 1e-6)
        quality &= (chi2_data / dof < 1000.0)
    else:
        q_values = np.full(n_samples, np.nan)
    centre = parameters[0]
    design_rank = 0
    full_rank = 0
    if np.isfinite(centre).all():
        overlap0, gap0 = overlap[0], c2_gap_draws[0]
        gap = centre[3]
        _, _, _, = (), (), ()
        exp_t = np.exp(-gap * T)
        exp_u = np.exp(-gap * U) + np.exp(-gap * (T - U))
        denominator = 1.0 + overlap0 * np.exp(-gap0 * (T - tref))
        raw_basis = np.column_stack((np.ones(len(T)), exp_u, exp_t)) / denominator[:, None]
        design_rank = int(np.linalg.matrix_rank(W @ raw_basis, tol=1e-10))
        step = max(1e-5, gap * 1e-4)
        plus = np.column_stack((
            np.ones(len(T)),
            np.exp(-(gap + step) * U) + np.exp(-(gap + step) * (T - U)),
            np.exp(-(gap + step) * T),
        )) / denominator[:, None]
        minus = np.column_stack((
            np.ones(len(T)),
            np.exp(-(gap - step) * U) + np.exp(-(gap - step) * (T - U)),
            np.exp(-(gap - step) * T),
        )) / denominator[:, None]
        derivative = W @ ((plus - minus) @ centre[:3] / (2 * step))
        full_rank = int(np.linalg.matrix_rank(np.column_stack((W @ raw_basis, derivative)), tol=1e-10))
    return dict(
        parameters=parameters,
        chi2_data=chi2_data,
        prior_penalty=prior_penalty,
        converged=converged,
        quality=quality,
        q_values=q_values,
        lower_hit=lower_hit,
        upper_hit=upper_hit,
        prior_lower=prior_lower,
        prior_upper=prior_upper,
        W_info=W_info,
        dof=dof,
        design_rank=design_rank,
        full_rank=full_rank,
        prior_center=prior_center,
        prior_sigma=prior_sigma,
        tref=tref,
    )


def calculate_fit_products(plan, seeds, c2_spectra, ratios, coordinates):
    nrep = plan["nboot"] + 1
    z_sites = np.asarray(plan["z_a"], dtype=int)
    shape = (len(METHODS), len(OPERATORS), len(MODES), len(z_sites), nrep, 4)
    params = np.full(shape, np.nan)
    chi2 = np.full(shape[:-1], np.nan)
    prior_penalty = np.full(shape[:-1], np.nan)
    q_values = np.full(shape[:-1], np.nan)
    converged = np.zeros(shape[:-1], dtype=bool)
    quality = np.zeros(shape[:-1], dtype=bool)
    lower_hit = np.zeros(shape[:-1], dtype=bool)
    upper_hit = np.zeros(shape[:-1], dtype=bool)
    priors = {}
    summary_rows = []
    previous = np.load(FLOW_FOLDER / "matrix.npz", allow_pickle=False)
    old_center = previous["M_selected"].copy()
    old_boot = previous["M_boot_selected"].copy()
    old_quality = previous["quality_accepted"].copy()
    old_boot = np.concatenate((old_center[None], old_boot), axis=0)
    old_index = {int(mode): i for i, mode in enumerate(previous["modes"])}

    for mode_index, mode in enumerate(MODES):
        c2_params = c2_spectra[mode]["parameters"]
        c2_q = float(c2_spectra[mode]["Q"][0])
        c2_dof = int(c2_spectra[mode]["dof"])
        c2_quality = float(c2_spectra[mode]["residual_accepted"][1:].mean())
        mu = float(c2_params[0, 3])
        sigma = float(c2_params[1:, 3].std(ddof=1))
        priors[mode] = dict(
            central=mu,
            bootstrap_sd=sigma,
            p16=float(np.quantile(c2_params[1:, 3], 0.16)),
            p84=float(np.quantile(c2_params[1:, 3], 0.84)),
            profile_interval=c2_spectra[mode]["profile_interval"].tolist(),
            Q=c2_q,
            dof=c2_dof,
            quality_fraction=c2_quality,
            gap_quality=bool(c2_spectra[mode]["gap_quality"]),
        )
        print(
            f"C2 prior n={mode}: {mu:.6f} +/- {sigma:.6f} GeV, "
            f"C2 Q={c2_q:.4g}, accepted replicas={c2_quality:.3f}",
            flush=True,
        )
        for operator in range(2):
            for z_index, z_site in enumerate(z_sites):
                if z_site == 0 and mode == 0:
                    use = True
                elif z_site == 0:
                    use = True
                else:
                    use = mode > 0
                if not use:
                    continue
                key = operator, int(z_site)
                ratio = ratios[mode][key]
                coord = coordinates[mode][key]
                for method_index, method in enumerate(METHODS):
                    result = fit_ratio_bootstrap(
                        ratio, coord, c2_params,
                        float(c2_spectra[mode]["t_a"][0]) * plan["a_fm"] / HBARC,
                        method,
                    )
                    params[method_index, operator, mode_index, z_index] = result["parameters"]
                    chi2[method_index, operator, mode_index, z_index] = result["chi2_data"]
                    prior_penalty[method_index, operator, mode_index, z_index] = result["prior_penalty"]
                    q_values[method_index, operator, mode_index, z_index] = result["q_values"]
                    converged[method_index, operator, mode_index, z_index] = result["converged"]
                    quality[method_index, operator, mode_index, z_index] = result["quality"]
                    lower_hit[method_index, operator, mode_index, z_index] = result["lower_hit"]
                    upper_hit[method_index, operator, mode_index, z_index] = result["upper_hit"]

                    m_samples = result["parameters"][:, 0]
                    gap_samples = result["parameters"][:, 3]
                    finite = np.isfinite(m_samples) & np.isfinite(gap_samples)
                    paired = m_samples[finite] - old_boot[:, operator, old_index[mode], z_index][finite]
                    paired_error = float(paired[1:].std(ddof=1)) if len(paired) > 2 else np.nan
                    corr = float(np.corrcoef(
                        m_samples[1:][finite[1:]],
                        old_boot[1:, operator, old_index[mode], z_index][finite[1:]],
                    )[0, 1]) if finite[1:].sum() > 2 else np.nan
                    dof = result["dof"]
                    summary_rows.append(
                        dict(
                            flow_index=FLOW_INDEX,
                            rf_fm=FLOW_LABEL,
                            operator=OPERATORS[operator],
                            n=mode,
                            Pz_GeV=float(2 * np.pi * HBARC * mode / (plan["a_fm"] * plan["ls"])),
                            z_a=int(z_site),
                            z_fm=float(z_site * plan["a_fm"]),
                            method=method,
                            C2_DeltaE_GeV=mu,
                            C2_DeltaE_bootstrap_sd_GeV=sigma,
                            C2_DeltaE_p16_GeV=priors[mode]["p16"],
                            C2_DeltaE_p84_GeV=priors[mode]["p84"],
                            C2_Q=c2_q,
                            C2_quality_fraction=c2_quality,
                            M=result["parameters"][0, 0],
                            M_bootstrap_sd=float(m_samples[1:][finite[1:]].std(ddof=1))
                            if finite[1:].sum() > 1 else np.nan,
                            M_finite_replicas=int(finite[1:].sum()),
                            M_quality_fraction=float(result["quality"][1:].mean()),
                            current_shared_gap_M=old_center[operator, old_index[mode], z_index],
                            current_shared_gap_sd=float(old_boot[1:, operator, old_index[mode], z_index].std(ddof=1)),
                            paired_M_difference=result["parameters"][0, 0]
                            - old_center[operator, old_index[mode], z_index],
                            paired_difference_sd=paired_error,
                            paired_correlation=corr,
                            paired_pull=(result["parameters"][0, 0]
                                         - old_center[operator, old_index[mode], z_index]) / paired_error
                            if np.isfinite(paired_error) and paired_error > 0 else np.nan,
                            DeltaE_C3_GeV=result["parameters"][0, 3],
                            DeltaE_C3_bootstrap_sd_GeV=float(gap_samples[1:][finite[1:]].std(ddof=1))
                            if finite[1:].sum() > 1 else np.nan,
                            M_center_quality=bool(result["quality"][0]),
                            free_C3C2_control_M=float(
                                params[METHODS.index("free_C3_gap"), operator, mode_index,
                                       z_index, 0, 0]
                            ),
                            free_C3C2_control_sd=float(
                                params[METHODS.index("free_C3_gap"), operator, mode_index,
                                       z_index, 1:, 0].std(ddof=1)
                            ),
                            delta_M_vs_free_C3C2=float(
                                result["parameters"][0, 0]
                                - params[METHODS.index("free_C3_gap"), operator, mode_index,
                                         z_index, 0, 0]
                            ),
                            delta_M_vs_free_C3C2_sd=float(
                                (result["parameters"][1:, 0]
                                 - params[METHODS.index("free_C3_gap"), operator, mode_index,
                                          z_index, 1:, 0]).std(ddof=1)
                            ),
                            pull_M_vs_free_C3C2=float(
                                (result["parameters"][0, 0]
                                 - params[METHODS.index("free_C3_gap"), operator, mode_index,
                                          z_index, 0, 0])
                                / (result["parameters"][1:, 0]
                                   - params[METHODS.index("free_C3_gap"), operator, mode_index,
                                            z_index, 1:, 0]).std(ddof=1)
                            ) if method != "free_C3_gap" else np.nan,
                            DeltaE_lower_hit_fraction=float(result["lower_hit"][1:].mean()),
                            DeltaE_upper_hit_fraction=float(result["upper_hit"][1:].mean()),
                            data_chi2=result["chi2_data"][0],
                            prior_penalty=result["prior_penalty"][0],
                            data_dof=dof,
                            data_chi2_dof=result["chi2_data"][0] / dof if dof > 0 else np.nan,
                            data_Q=result["q_values"][0],
                            covariance_rank=int(result["W_info"]["cov_rank"]),
                            data_jacobian_rank=result["full_rank"],
                            amplitude_design_rank=result["design_rank"],
                            prior_lower_GeV=result["prior_lower"][0],
                            prior_upper_GeV=result["prior_upper"][0],
                            current_fit_quality=bool(old_quality[operator, old_index[mode], z_index]),
                        )
                    )
                print(
                    f"fit n={mode} {OPERATORS[operator]} z/a={z_site} "
                    f"M(shared)={old_center[operator, old_index[mode], z_index]:.5g} "
                    f"M(C2 Gaussian)={params[1, operator, mode_index, z_index, 0, 0]:.5g}",
                    flush=True,
                )

    output = ROOT / "results" / "fit_results.npz"
    np.savez_compressed(
        output,
        methods=np.array(METHODS),
        operators=np.array(OPERATORS),
        modes=np.array(MODES),
        z_a=z_sites,
        parameters=params,
        chi2_data=chi2,
        prior_penalty=prior_penalty,
        Q=q_values,
        converged=converged,
        quality_accepted=quality,
        lower_hit=lower_hit,
        upper_hit=upper_hit,
        current_shared_gap_M=old_center,
        current_shared_gap_M_bootstrap=old_boot[1:],
        current_shared_gap_quality=old_quality,
        prior_c2_gap=np.array([priors[mode]["central"] for mode in MODES]),
        prior_c2_gap_sd=np.array([priors[mode]["bootstrap_sd"] for mode in MODES]),
        prior_c2_gap_p16=np.array([priors[mode]["p16"] for mode in MODES]),
        prior_c2_gap_p84=np.array([priors[mode]["p84"] for mode in MODES]),
        prior_summary=json.dumps(priors, sort_keys=True),
        parameter_names=np.array(("M_bare", "B_transition", "D_expT", "DeltaE_C3_GeV")),
        flow_index=FLOW_INDEX,
        rf_fm=plan["points"][FLOW_INDEX]["rf_fm"],
        prior_note="C2-only posterior center and bootstrap SD; C2 overlap/gap denominator nuisance is propagated row-paired",
    )
    write_csv(ROOT / "results" / "fit_summary.csv", summary_rows)
    return params, chi2, prior_penalty, q_values, converged, quality, lower_hit, upper_hit, priors, summary_rows


def matrix_plot(params, old_center, old_boot, old_index, plan):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.grid": True, "grid.alpha": 0.16, "pdf.fonttype": 42,
                         "legend.frameon": False})
    z = np.asarray(plan["z_a"]) * plan["a_fm"]
    handles = [
        Line2D([], [], color=COLORS["shared_C2_C3"], marker="o", ls="none", label="Existing joint C2+C3 fit"),
        *[Line2D([], [], color=COLORS[name], marker=marker, ls="none", label=METHOD_LABELS[name])
          for name, marker in zip(METHODS, ("s", "^", "D", "v"))],
    ]
    for operator in range(2):
        with PdfPages(ROOT / "plots" / f"{OPERATORS[operator]}_bare_matrix_gap_prior_comparison.pdf") as pdf:
            for mode_index, mode in enumerate(MODES):
                fig, ax = plt.subplots(figsize=(8.2, 5.1))
                current = old_center[operator, old_index[mode]]
                current_error = old_boot[1:, operator, old_index[mode]].std(axis=0, ddof=1)
                ax.errorbar(z + MATRIX_X_OFFSETS_FM[0], current, yerr=current_error,
                            fmt="o", color=COLORS["shared_C2_C3"],
                            ms=4, capsize=2, zorder=4)
                for method_index, method in enumerate(METHODS):
                    samples = params[method_index, operator, mode_index, :, :, 0]
                    center = samples[:, 0]
                    error = finite_sample_sd(samples[:, 1:])
                    ax.errorbar(z + MATRIX_X_OFFSETS_FM[method_index + 1], center, yerr=error,
                                fmt=("s", "^", "D", "v")[method_index],
                                color=COLORS[method], ms=3.5, capsize=1.6, alpha=0.9)
                ax.axhline(0, color=".55", lw=0.6)
                ax.set(xlabel=r"$|z|$ [fm]", ylabel=r"Bare matrix element $M(z)$",
                       xlim=(-0.025, 1.25))
                pz = 2 * np.pi * HBARC * mode / (plan["a_fm"] * plan["ls"])
                ax.set_title(f"C24P29 | $n={mode}$, $P_z={pz:.3f}$ GeV | $r_f={FLOW_LABEL}$")
                fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.52, 0.97))
                fig.text(0.5, 0.025,
                         "Small horizontal offsets separate schemes. Error bars are paired-bootstrap SDs.",
                         ha="center", fontsize=8)
                fig.tight_layout(rect=(0.04, 0.08, 0.99, 0.90))
                pdf.savefig(fig)
                plt.close(fig)


def gap_plot(params, priors, plan):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.grid": True, "grid.alpha": 0.16, "pdf.fonttype": 42,
                         "legend.frameon": False})
    for operator in range(2):
        with PdfPages(ROOT / "plots" / f"{OPERATORS[operator]}_C2_prior_and_C3_gap_diagnostics.pdf") as pdf:
            fig, axes = plt.subplots(3, 2, figsize=(11.5, 10.0), sharex=True)
            axes = axes.ravel()
            for mode_index, mode in enumerate(MODES):
                ax = axes[mode_index]
                prior = priors[mode]
                centre, sigma = prior["central"], prior["bootstrap_sd"]
                ax.axhspan(centre - sigma, centre + sigma, color=COLORS["C2_Gaussian_prior"], alpha=0.14)
                ax.axhline(centre, color=COLORS["C2_Gaussian_prior"], lw=1.1, label="C2-only mean and $1\\sigma$")
                z = np.asarray(plan["z_a"]) * plan["a_fm"]
                for method_index, method in enumerate(METHODS):
                    gaps = params[method_index, operator, mode_index, :, :, 3]
                    c = gaps[:, 0]
                    e = finite_sample_sd(gaps[:, 1:])
                    valid = np.isfinite(c) & np.isfinite(e)
                    ax.errorbar(z[valid] + GAP_X_OFFSETS_FM[method_index], c[valid],
                                yerr=e[valid], fmt="o", ms=2.8, capsize=1.2,
                                color=COLORS[method], label=METHOD_LABELS[method])
                mode_p = 2 * np.pi * HBARC * mode / (plan["a_fm"] * plan["ls"])
                ax.set(title=f"n={mode}, $P_z={mode_p:.3f}$ GeV", ylabel=r"$\Delta E$ [GeV]")
                ax.set_ylim(max(0.05, centre - 5 * sigma), centre + 5 * sigma)
            axes[-1].axis("off")
            axes[-2].set_xlabel(r"$|z|$ [fm]")
            fig.suptitle(f"C24P29 {OP_LABELS[operator]} | C2 prior and C3/C2 gap | $r_f={FLOW_LABEL}$", y=0.99)
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.52, 0.955), fontsize=7.5)
            fig.text(0.5, 0.012, "Small horizontal offsets separate the C3 gap prescriptions.",
                     ha="center", fontsize=7.2)
            fig.tight_layout(rect=(0.03, 0.03, 0.99, 0.91))
            pdf.savefig(fig)
            plt.close(fig)


def fit_signal_plot(plan, c2_spectra, params, priors, ratios, coordinates):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.grid": True, "grid.alpha": 0.16, "pdf.fonttype": 42,
                         "legend.frameon": False})
    examples = ((0, 0, 0), (3, 0, 2), (3, 1, 2))
    with PdfPages(ROOT / "plots" / "C3C2_fit_signal_examples.pdf") as pdf:
        for mode, operator, z_site in examples:
            mode_index = MODES.index(mode)
            z_index = int(z_site)
            ratio = ratios[mode][operator, z_site]
            coord = coordinates[mode][operator, z_site]
            c2_parameters = c2_spectra[mode]["parameters"]
            c2_tref = float(c2_spectra[mode]["t_a"][0]) * plan["a_fm"] / HBARC
            t_values = np.unique(coord[:, 0])
            target_t = float(t_values[-1])
            use = np.isclose(coord[:, 0], target_t, rtol=0, atol=1e-12)
            u = coord[use, 1]
            data = ratio[:, use]
            fig, ax = plt.subplots(figsize=(8.0, 5.0))
            data_center = data[0]
            data_error = data[1:].std(axis=0, ddof=1)
            x = u / target_t
            ax.errorbar(x, data_center, yerr=data_error, fmt="o", color=".2",
                        capsize=2, ms=4, label="C3/C2 data")
            gap_c2 = priors[mode]["central"]
            overlap_c2 = c2_parameters[0, 1] / c2_parameters[0, 0]
            c2_gap_draws = c2_parameters[:, 3]
            overlap_draws = c2_parameters[:, 1] / c2_parameters[:, 0]
            dense_u = np.linspace(float(u.min()), float(u.max()), 120)
            dense_x = dense_u / target_t
            for method_index, method in enumerate(METHODS):
                draws = params[method_index, operator, mode_index, z_index]
                center = draws[0]
                models = []
                for sample_index, fit_parameters in enumerate(draws):
                    if not np.isfinite(fit_parameters).all():
                        continue
                    m, b, d, gap_c3 = fit_parameters
                    c2_gap = c2_gap_draws[sample_index]
                    overlap = overlap_draws[sample_index]
                    denominator = 1.0 + overlap * np.exp(-c2_gap * (target_t - c2_tref))
                    numerator = (
                        m
                        + b * (np.exp(-gap_c3 * dense_u)
                               + np.exp(-gap_c3 * (target_t - dense_u)))
                        + d * np.exp(-gap_c3 * target_t)
                    )
                    models.append(numerator / denominator)
                models = np.asarray(models)
                if len(models) < 10:
                    continue
                color = COLORS[method]
                mean = models[0]
                sd = models[1:].std(axis=0, ddof=1)
                ax.plot(dense_x, mean, color=color, lw=1.35,
                        linestyle=METHOD_LINESTYLES[method_index],
                        label=(f"{METHOD_LABELS[method]}, "
                               f"$\\Delta E_{{C3}}={center[3]:.3f}$ GeV"))
                ax.fill_between(dense_x, mean - sd, mean + sd, color=color, alpha=0.10)
            mode_p = 2 * np.pi * HBARC * mode / (plan["a_fm"] * plan["ls"])
            ax.set(
                xlabel=r"$u/T$",
                ylabel=r"$C_3(T,u)/C_2(T)$",
                title=(f"C24P29 {OP_LABELS[operator]} | $n={mode}$, $P_z={mode_p:.3f}$ GeV | "
                       f"$z/a={z_site}$, $T={target_t * HBARC:.3f}$ fm"),
            )
            ax.legend(loc="lower right", fontsize=6.8, framealpha=0.92)
            ax.text(
                0.02, 0.98,
                (f"C2-only $\\Delta E={gap_c2:.4f}\\pm{priors[mode]['bootstrap_sd']:.4f}$ GeV, "
                 f"C2 $Q={priors[mode]['Q']:.2g}$"),
                transform=ax.transAxes, va="top", fontsize=8,
            )
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def write_method_summary(summary_rows):
    rows = []
    for method in METHODS:
        selected = [row for row in summary_rows if row["method"] == method]
        accepted = [row for row in selected
                    if str(row.get("M_center_quality")) in ("True", "1")
                    and str(row.get("current_fit_quality")) in ("True", "1")]
        gap_identified = [row for row in accepted
                          if str(row.get("prior_fit_gap_nonboundary")) in ("True", "1")
                          and str(row.get("current_fit_gap_identified")) in ("True", "1")]
        delta = np.array([float(row["paired_M_difference"]) for row in accepted])
        paired_sd = np.array([float(row["paired_difference_sd"]) for row in accepted])
        pulls = np.divide(delta, paired_sd, out=np.full_like(delta, np.nan), where=paired_sd > 0)
        gap_delta = np.array([float(row["paired_M_difference"]) for row in gap_identified])
        gap_paired_sd = np.array([float(row["paired_difference_sd"]) for row in gap_identified])
        gap_pulls = np.divide(gap_delta, gap_paired_sd, out=np.full_like(gap_delta, np.nan),
                              where=gap_paired_sd > 0)
        if not accepted:
            raise ValueError(f"No common accepted points for {method}")
        rows.append(dict(
            method=method,
            point_count_all=len(selected),
            point_count_common_quality_accepted=len(accepted),
            median_abs_paired_M_shift=float(np.median(np.abs(delta))),
            max_abs_paired_M_shift=float(np.max(np.abs(delta))),
            median_abs_paired_pull=float(np.nanmedian(np.abs(pulls))),
            max_abs_paired_pull=float(np.nanmax(np.abs(pulls))),
            point_count_gap_identified=len(gap_identified),
            median_abs_shift_gap_identified=float(np.median(np.abs(gap_delta)))
            if len(gap_identified) else np.nan,
            max_abs_pull_gap_identified=float(np.nanmax(np.abs(gap_pulls)))
            if len(gap_identified) else np.nan,
            C3C2_M_center_quality_fraction=float(np.mean([str(row["M_center_quality"]) in ("True", "1") for row in selected])),
            current_joint_M_quality_fraction=float(np.mean([str(row["current_fit_quality"]) in ("True", "1") for row in selected])),
            common_quality_acceptance_fraction=len(accepted) / len(selected),
            mean_replica_M_quality_fraction=float(np.mean([float(row["M_quality_fraction"]) for row in selected])),
            mean_lower_gap_boundary_fraction=float(np.mean([float(row["DeltaE_lower_hit_fraction"]) for row in selected])),
            mean_upper_gap_boundary_fraction=float(np.mean([float(row["DeltaE_upper_hit_fraction"]) for row in selected])),
        ))
    write_csv(ROOT / "results" / "method_comparison_summary.csv", rows)


def attach_quality_to_summary(summary, params, quality, lower_hit, upper_hit,
                              old_quality, old_gap_identified):
    mode_index = {mode: index for index, mode in enumerate(MODES)}
    for row in summary:
        operator = OPERATORS.index(row["operator"])
        mode = int(row["n"])
        z_index = int(row["z_a"])
        row["M_center_quality"] = bool(
            quality[METHODS.index(row["method"]), operator, mode_index[mode], z_index, 0]
        )
        row["current_fit_quality"] = bool(old_quality[operator, mode_index[mode], z_index])
        row["prior_fit_gap_nonboundary"] = bool(
            not lower_hit[METHODS.index(row["method"]), operator, mode_index[mode], z_index, 0]
            and not upper_hit[METHODS.index(row["method"]), operator, mode_index[mode], z_index, 0]
        )
        row["current_fit_gap_identified"] = bool(
            old_gap_identified[operator, mode_index[mode], z_index]
        )
        draws = params[METHODS.index(row["method"]), operator, mode_index[mode], z_index, :, 0]
        free_draws = params[METHODS.index("free_C3_gap"), operator, mode_index[mode], z_index, :, 0]
        difference = draws - free_draws
        difference_sd = float(difference[1:].std(ddof=1))
        row["free_C3C2_control_M"] = float(free_draws[0])
        row["free_C3C2_control_sd"] = float(free_draws[1:].std(ddof=1))
        row["delta_M_vs_free_C3C2"] = float(difference[0])
        row["delta_M_vs_free_C3C2_sd"] = difference_sd
        row["pull_M_vs_free_C3C2"] = (
            float(difference[0] / difference_sd)
            if difference_sd > 0 and row["method"] != "free_C3_gap" else np.nan
        )


def write_prior_table(priors):
    rows = []
    for mode in MODES:
        item = priors[mode]
        for method in METHODS:
            lower, upper = prior_window(item["central"], item["bootstrap_sd"], method)
            rows.append(dict(
                ensemble="C24P29",
                n=mode,
                method=method,
                DeltaE_C2_GeV=item["central"],
                DeltaE_C2_bootstrap_sd_GeV=item["bootstrap_sd"],
                DeltaE_C2_p16_GeV=item["p16"],
                DeltaE_C2_p84_GeV=item["p84"],
                DeltaE_C2_profile_lo_GeV=item["profile_interval"][0],
                DeltaE_C2_profile_hi_GeV=item["profile_interval"][1],
                C2_Q=item["Q"],
                C2_dof=item["dof"],
                C2_quality_fraction=item["quality_fraction"],
                C2_gap_quality=item["gap_quality"],
                C3_gap_lower_GeV=lower,
                C3_gap_upper_GeV=upper,
            ))
    write_csv(ROOT / "results" / "C2_gap_prior_definitions.csv", rows)


def main(refit=False):
    plan, c2_data, seeds, c2_spectra, old, plan_path, c2_receipt_path = load_registered_inputs()
    ratio_path = ROOT / "results" / "ratio_bootstrap_rf030019.npz"
    if ratio_path.exists():
        ratio_sha = json.loads((ROOT / "results" / "ratio_bootstrap_complete.json").read_text())["output_sha256"]
        if sha256(ratio_path) != ratio_sha:
            raise ValueError("Saved paired C3/C2 bootstrap ratio archive failed its hash")
        with np.load(ratio_path, allow_pickle=False) as archive:
            ratios = {}
            coordinates = {}
            for mode in MODES:
                ratios[mode] = {}
                coordinates[mode] = {}
                for operator in range(2):
                    for z_site in plan["z_a"]:
                        key = f"n{mode}_o{operator}_z{z_site}"
                        ratios[mode][operator, int(z_site)] = archive[key]
                        coordinates[mode][operator, int(z_site)] = archive[key + "_coords"]
    else:
        ratios, coordinates = build_ratio_bootstrap(plan, c2_data)
        arrays = {}
        for mode, values in ratios.items():
            for (operator, z_site), ratio in values.items():
                key = f"n{mode}_o{operator}_z{z_site}"
                arrays[key] = ratio
                arrays[key + "_coords"] = coordinates[mode][operator, z_site]
        np.savez_compressed(ratio_path, **arrays)
        (ROOT / "results" / "ratio_bootstrap_complete.json").write_text(
            json.dumps({"flow_index": FLOW_INDEX, "rf_fm": plan["points"][FLOW_INDEX]["rf_fm"],
                        "nboot": plan["nboot"], "input_manifest_sha256": sha256(plan_path),
                        "C2_spectrum_receipt_sha256": sha256(c2_receipt_path),
                        "output_sha256": sha256(ratio_path)}, indent=2) + "\n"
        )

    fit_archive = ROOT / "results" / "fit_results.npz"
    summary_path = ROOT / "results" / "fit_summary.csv"
    if fit_archive.is_file() and summary_path.is_file() and not refit:
        with np.load(fit_archive, allow_pickle=False) as archive:
            params = archive["parameters"].copy()
            chi2 = archive["chi2_data"].copy()
            prior_penalty = archive["prior_penalty"].copy()
            q_values = archive["Q"].copy()
            converged = archive["converged"].copy()
            quality = archive["quality_accepted"].copy()
            lower_hit = archive["lower_hit"].copy()
            upper_hit = archive["upper_hit"].copy()
            priors = {int(key): value for key, value in json.loads(
                str(archive["prior_summary"])
            ).items()}
        summary = list(csv.DictReader(summary_path.open()))
    else:
        params, chi2, prior_penalty, q_values, converged, quality, lower_hit, upper_hit, priors, summary = (
            calculate_fit_products(plan, seeds, c2_spectra, ratios, coordinates)
        )
    attach_quality_to_summary(summary, params, quality, lower_hit, upper_hit,
                              old["accepted"], old["gap_identified"][0])
    write_csv(ROOT / "results" / "fit_summary.csv", summary)
    write_prior_table(priors)
    matrix_plot(params, old["center"], np.concatenate((old["center"][None], old["bootstrap"])),
                {int(mode): i for i, mode in enumerate(old["modes"])}, plan)
    gap_plot(params, priors, plan)
    fit_signal_plot(plan, c2_spectra, params, priors, ratios, coordinates)
    write_method_summary(summary)
    input_hashes = {
        str(plan_path): sha256(plan_path),
        str(c2_receipt_path): sha256(c2_receipt_path),
        str(ratio_path): sha256(ratio_path),
        str(FLOW_FOLDER / "matrix.npz"): sha256(FLOW_FOLDER / "matrix.npz"),
        str(FLOW_FOLDER / "signals.npz"): sha256(FLOW_FOLDER / "signals.npz"),
    }
    receipt = dict(
        status="complete_C24P29_C2_informed_C3_over_C2_gap_prior_pilot",
        flow_index=FLOW_INDEX,
        rf_fm=plan["points"][FLOW_INDEX]["rf_fm"],
        modes=list(MODES),
        operators=list(OPERATORS),
        nboot=plan["nboot"],
        gap_prior="C2-only two-state fit DeltaE central value and paired bootstrap standard deviation; each bootstrap C3/C2 fit uses the paired C2-only DeltaE replica as its Gaussian-prior center or interval center",
        C3_C2_model="[M+B*(exp(-DeltaE_C3*u)+exp(-DeltaE_C3*(T-u)))+D*exp(-DeltaE_C3*T)]/[1+r_C2*exp(-DeltaE_C2*(T-tref))]",
        methods=list(METHODS),
        caveat="C2 hyperparameters and C3/C2 share configurations, so this paired empirical-Bayes comparison is diagnostic and not an independent prior likelihood. The paired C2 gap center is propagated across replicas. The prior width is the central C2-only bootstrap SD. C2-only Q and gap-identification status are recorded per momentum.",
        input_sha256=input_hashes,
        output_sha256={
            str(path.relative_to(ROOT)): sha256(path)
            for path in sorted([*list((ROOT / "results").glob("*.npz")),
                                *list((ROOT / "results").glob("*.csv")),
                                *list((ROOT / "plots").glob("*.pdf")),
                                ROOT / "README.md",
                                ROOT / "run_gap_prior_test.py"])
        },
    )
    (ROOT / "complete.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Completed C24P29 C2-informed C3/C2 gap-prior pilot", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", action="store_true", help="recompute the stored C3/C2 gap-prior fits")
    main(refit=parser.parse_args().refit)
