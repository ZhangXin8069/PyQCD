"""C2-informed prior-width scan for paired C24P29 C3/C2 bootstrap fits.

The existing pilot supplies the free-gap, Gaussian-1-sigma, and hard-1-sigma
controls. This script adds Gaussian widths of 5 and 10 C2 bootstrap SDs and
hard intervals of +/-5 and +/-10 SDs, retaining the original paired replicas.
"""

import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/donghx_C24_gap_width_mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/donghx_C24_gap_width_cache")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "gluon_gf_C24P29_C2_gap_prior_C3C2_20261222"
PILOT_SCRIPT = PILOT / "run_gap_prior_test.py"
PILOT_RESULTS = PILOT / "results"
PILOT_PLOTS = PILOT / "plots"
OUT = ROOT / "results"
PLOTS = ROOT / "plots"

spec = importlib.util.spec_from_file_location("c24_gap_prior_pilot", PILOT_SCRIPT)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)

MODES = tuple(pilot.MODES)
OPERATORS = tuple(pilot.OPERATORS)
METHODS = (
    "free_C3_gap",
    "Gaussian_1sigma",
    "Gaussian_5sigma",
    "Gaussian_10sigma",
    "hard_interval_1sigma",
    "hard_interval_5sigma",
    "hard_interval_10sigma",
)
LABELS = {
    "joint_C2_C3": "Existing joint C2+C3",
    "free_C3_gap": "C3 gap free",
    "Gaussian_1sigma": "Gaussian width 1$\\sigma_{C2}$",
    "Gaussian_5sigma": "Gaussian width 5$\\sigma_{C2}$",
    "Gaussian_10sigma": "Gaussian width 10$\\sigma_{C2}$",
    "hard_interval_1sigma": "Hard interval $\\pm1\\sigma_{C2}$",
    "hard_interval_5sigma": "Hard interval $\\pm5\\sigma_{C2}$",
    "hard_interval_10sigma": "Hard interval $\\pm10\\sigma_{C2}$",
}
COLORS = {
    "joint_C2_C3": "#222222",
    "free_C3_gap": "#777777",
    "Gaussian_1sigma": "#2b6f9c",
    "Gaussian_5sigma": "#63a6bd",
    "Gaussian_10sigma": "#9bc9d6",
    "hard_interval_1sigma": "#b13f43",
    "hard_interval_5sigma": "#d47c55",
    "hard_interval_10sigma": "#e8b98a",
}
MARKERS = {
    "joint_C2_C3": "o",
    "free_C3_gap": "x",
    "Gaussian_1sigma": "s",
    "Gaussian_5sigma": "^",
    "Gaussian_10sigma": "v",
    "hard_interval_1sigma": "D",
    "hard_interval_5sigma": "P",
    "hard_interval_10sigma": "X",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_inputs():
    loaded = pilot.load_registered_inputs()
    plan, _, _, c2_spectra, old, plan_path, c2_receipt_path = loaded
    ratio_path = PILOT_RESULTS / "ratio_bootstrap_rf030019.npz"
    ratio_receipt = json.loads((PILOT_RESULTS / "ratio_bootstrap_complete.json").read_text())
    if sha256(ratio_path) != ratio_receipt["output_sha256"]:
        raise ValueError("Paired ratio bootstrap hash does not match its receipt")
    ratios, coords = {}, {}
    with np.load(ratio_path, allow_pickle=False) as archive:
        for mode in MODES:
            ratios[mode], coords[mode] = {}, {}
            for operator in range(len(OPERATORS)):
                for z_site in plan["z_a"]:
                    key = f"n{mode}_o{operator}_z{int(z_site)}"
                    ratios[mode][operator, int(z_site)] = archive[key].copy()
                    coords[mode][operator, int(z_site)] = archive[key + "_coords"].copy()

    old_archive_path = PILOT_RESULTS / "fit_results.npz"
    with np.load(old_archive_path, allow_pickle=False) as archive:
        old_fit = {key: archive[key].copy() for key in archive.files}
    old_summary = list(csv.DictReader((PILOT_RESULTS / "fit_summary.csv").open()))
    old_lookup = {
        (row["method"], row["operator"], int(row["n"]), int(row["z_a"])): row
        for row in old_summary
    }
    return (plan, c2_spectra, old, ratios, coords, old_fit, old_lookup,
            plan_path, c2_receipt_path, ratio_path, old_archive_path)


def fit_new_widths(plan, c2_spectra, ratios, coords):
    shape = (4, len(OPERATORS), len(MODES), len(plan["z_a"]), plan["nboot"] + 1)
    parameters = np.full(shape + (4,), np.nan)
    chi2 = np.full(shape, np.nan)
    prior_penalty = np.full(shape, np.nan)
    q_values = np.full(shape, np.nan)
    converged = np.zeros(shape, dtype=bool)
    quality = np.zeros(shape, dtype=bool)
    lower_hit = np.zeros(shape, dtype=bool)
    upper_hit = np.zeros(shape, dtype=bool)
    prior_lower = np.full(shape, np.nan)
    prior_upper = np.full(shape, np.nan)
    completed = np.zeros(4, dtype=bool)

    checkpoint = OUT / "new_widths_partial.npz"
    if checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as archive:
            parameters = archive["parameters"].copy()
            chi2 = archive["chi2_data"].copy()
            prior_penalty = archive["prior_penalty"].copy()
            q_values = archive["Q"].copy()
            converged = archive["converged"].copy()
            quality = archive["quality_accepted"].copy()
            lower_hit = archive["lower_hit"].copy()
            upper_hit = archive["upper_hit"].copy()
            prior_lower = archive["prior_lower"].copy()
            prior_upper = archive["prior_upper"].copy()
            completed = archive["completed"].copy()

    original_optimizer = pilot.optimize_gap
    scan_specs = (
        ("Gaussian_5sigma", "C2_Gaussian_prior", 5.0),
        ("Gaussian_10sigma", "C2_Gaussian_prior", 10.0),
        ("hard_interval_5sigma", "C2_68pct_interval", 5.0),
        ("hard_interval_10sigma", "C2_68pct_interval", 10.0),
    )
    try:
        for spec_index, (label, internal_method, width) in enumerate(scan_specs):
            if completed[spec_index]:
                print(f"Skipping completed checkpoint {label}", flush=True)
                continue
            def scaled_optimizer(yw, W, T, U, tref, overlap, c2_gap,
                                 prior_center, prior_sigma, method, _width=width):
                return original_optimizer(
                    yw, W, T, U, tref, overlap, c2_gap,
                    prior_center, prior_sigma * _width, method,
                )

            pilot.optimize_gap = scaled_optimizer
            print(f"Starting {label}", flush=True)
            for mode_index, mode in enumerate(MODES):
                c2_parameters = c2_spectra[mode]["parameters"]
                tref = float(c2_spectra[mode]["t_a"][0]) * plan["a_fm"] / pilot.HBARC
                for operator in range(len(OPERATORS)):
                    for z_index, z_site in enumerate(plan["z_a"]):
                        if int(z_site) != 0 and mode == 0:
                            continue
                        result = pilot.fit_ratio_bootstrap(
                            ratios[mode][operator, int(z_site)],
                            coords[mode][operator, int(z_site)],
                            c2_parameters,
                            tref,
                            internal_method,
                        )
                        index = (spec_index, operator, mode_index, z_index)
                        parameters[index] = result["parameters"]
                        chi2[index] = result["chi2_data"]
                        prior_penalty[index] = result["prior_penalty"]
                        q_values[index] = result["q_values"]
                        converged[index] = result["converged"]
                        quality[index] = result["quality"]
                        lower_hit[index] = result["lower_hit"]
                        upper_hit[index] = result["upper_hit"]
                        prior_lower[index] = result["prior_lower"]
                        prior_upper[index] = result["prior_upper"]
                        print(
                            f"  {label}: n={mode} {OPERATORS[operator]} z/a={int(z_site)} "
                            f"M={parameters[index][0, 0]:.6g}, "
                            f"gap={parameters[index][0, 3]:.6g}, "
                            f"Q={q_values[index][0]:.3g}",
                            flush=True,
                        )
            completed[spec_index] = True
            np.savez_compressed(
                checkpoint,
                parameters=parameters, chi2_data=chi2, prior_penalty=prior_penalty,
                Q=q_values, converged=converged, quality_accepted=quality,
                lower_hit=lower_hit, upper_hit=upper_hit,
                prior_lower=prior_lower, prior_upper=prior_upper,
                completed=completed,
            )
    finally:
        pilot.optimize_gap = original_optimizer

    return dict(parameters=parameters, chi2_data=chi2, prior_penalty=prior_penalty,
                Q=q_values, converged=converged, quality_accepted=quality,
                lower_hit=lower_hit, upper_hit=upper_hit,
                prior_lower=prior_lower, prior_upper=prior_upper)


def combine_method_arrays(old_fit, new_fit):
    old_methods = {str(name): i for i, name in enumerate(old_fit["methods"])}
    old_index = {
        "free_C3_gap": old_methods["free_C3_gap"],
        "Gaussian_1sigma": old_methods["C2_Gaussian_prior"],
        "hard_interval_1sigma": old_methods["C2_68pct_interval"],
    }
    base_shape = old_fit["parameters"].shape[1:]
    all_params = np.full((len(METHODS),) + base_shape, np.nan)
    all_chi2 = np.full((len(METHODS),) + old_fit["chi2_data"].shape[1:], np.nan)
    all_q = np.full_like(all_chi2, np.nan)
    all_quality = np.zeros_like(all_chi2, dtype=bool)
    all_lower = np.zeros_like(all_chi2, dtype=bool)
    all_upper = np.zeros_like(all_chi2, dtype=bool)
    all_penalty = np.full_like(all_chi2, np.nan)
    for label, old_i in old_index.items():
        i = METHODS.index(label)
        all_params[i] = old_fit["parameters"][old_i]
        all_chi2[i] = old_fit["chi2_data"][old_i]
        all_q[i] = old_fit["Q"][old_i]
        all_quality[i] = old_fit["quality_accepted"][old_i]
        all_lower[i] = old_fit["lower_hit"][old_i]
        all_upper[i] = old_fit["upper_hit"][old_i]
        all_penalty[i] = old_fit["prior_penalty"][old_i]
    for new_i, label in enumerate(("Gaussian_5sigma", "Gaussian_10sigma",
                                   "hard_interval_5sigma", "hard_interval_10sigma")):
        i = METHODS.index(label)
        all_params[i] = new_fit["parameters"][new_i]
        all_chi2[i] = new_fit["chi2_data"][new_i]
        all_q[i] = new_fit["Q"][new_i]
        all_quality[i] = new_fit["quality_accepted"][new_i]
        all_lower[i] = new_fit["lower_hit"][new_i]
        all_upper[i] = new_fit["upper_hit"][new_i]
        all_penalty[i] = new_fit["prior_penalty"][new_i]
    return dict(parameters=all_params, chi2_data=all_chi2, Q=all_q,
                quality_accepted=all_quality, lower_hit=all_lower,
                upper_hit=all_upper, prior_penalty=all_penalty)


def c2_prior_info(c2_spectra, mode):
    spec = c2_spectra[mode]
    samples = spec["parameters"][:, 3]
    return float(samples[0]), float(samples[1:].std(ddof=1)), spec


def pointwise_rows(plan, c2_spectra, all_fit, old, old_fit):
    rows = []
    mode_to_i = {mode: i for i, mode in enumerate(MODES)}
    joint_center = old["center"]
    joint_boot = np.concatenate((joint_center[None], old["bootstrap"]), axis=0)
    joint_quality = old["accepted"]
    free_i = METHODS.index("free_C3_gap")
    for method_i, method in enumerate(METHODS):
        for operator_i, operator in enumerate(OPERATORS):
            for mode in MODES:
                mode_i = mode_to_i[mode]
                c2_mu, c2_sd, c2_spec = c2_prior_info(c2_spectra, mode)
                c2_q = float(c2_spec["Q"][0])
                c2_quality_fraction = float(c2_spec["residual_accepted"][1:].mean())
                for z_i, z_site in enumerate(plan["z_a"]):
                    if int(z_site) != 0 and mode == 0:
                        continue
                    draws = all_fit["parameters"][method_i, operator_i, mode_i, z_i]
                    finite = np.isfinite(draws[:, 0]) & np.isfinite(draws[:, 3])
                    boot_finite = finite[1:]
                    m = draws[0, 0]
                    gap = draws[0, 3]
                    m_sd = float(draws[1:, 0][boot_finite].std(ddof=1)) if boot_finite.sum() > 1 else np.nan
                    gap_sd = float(draws[1:, 3][boot_finite].std(ddof=1)) if boot_finite.sum() > 1 else np.nan
                    free_draws = all_fit["parameters"][free_i, operator_i, mode_i, z_i]
                    d_free = draws[1:, 0] - free_draws[1:, 0]
                    valid_free = np.isfinite(d_free)
                    d_free_sd = float(d_free[valid_free].std(ddof=1)) if valid_free.sum() > 1 else np.nan
                    delta_free = float(m - free_draws[0, 0]) if np.isfinite(m + free_draws[0, 0]) else np.nan
                    joint_draws = joint_boot[:, operator_i, mode_i, z_i]
                    d_joint = draws[1:, 0] - joint_draws[1:]
                    valid_joint = np.isfinite(d_joint)
                    d_joint_sd = float(d_joint[valid_joint].std(ddof=1)) if valid_joint.sum() > 1 else np.nan
                    d_joint_center = float(m - joint_center[operator_i, mode_i, z_i]) if np.isfinite(m) else np.nan
                    chi = all_fit["chi2_data"][method_i, operator_i, mode_i, z_i]
                    q = all_fit["Q"][method_i, operator_i, mode_i, z_i]
                    summary = next((r for r in pointwise_rows._old_summary
                                    if r["method"] == {
                                        "Gaussian_1sigma": "C2_Gaussian_prior",
                                        "hard_interval_1sigma": "C2_68pct_interval",
                                        "free_C3_gap": "free_C3_gap",
                                    }.get(method, "__new__")
                                    and r["operator"] == operator and int(r["n"]) == mode
                                    and int(r["z_a"]) == int(z_site)), None)
                    if summary is not None:
                        dof = int(summary["data_dof"])
                        lower = float(summary["prior_lower_GeV"])
                        upper = float(summary["prior_upper_GeV"])
                    else:
                        k = int(method.rsplit("_", 1)[-1].replace("sigma", ""))
                        if method.startswith("Gaussian"):
                            lower, upper = 0.1, 3.0
                        else:
                            lower = max(0.1, c2_mu - k * c2_sd)
                            upper = min(3.0, c2_mu + k * c2_sd)
                        dof = int(np.count_nonzero(np.isfinite(q)) and
                                  np.nanmedian(np.asarray([r["data_dof"] for r in pointwise_rows._old_summary
                                                          if r["operator"] == operator and int(r["n"]) == mode
                                                          and int(r["z_a"]) == int(z_site)], dtype=float)))
                    center_quality = bool(all_fit["quality_accepted"][method_i, operator_i, mode_i, z_i, 0])
                    row = dict(
                        method=method,
                        operator=operator,
                        n=mode,
                        Pz_GeV=2 * np.pi * pilot.HBARC * mode / (plan["a_fm"] * plan["ls"]),
                        z_a=int(z_site),
                        z_fm=float(z_site * plan["a_fm"]),
                        C2_DeltaE_GeV=c2_mu,
                        C2_bootstrap_sd_GeV=c2_sd,
                        C2_Q=c2_q,
                        C2_quality_fraction=c2_quality_fraction,
                        M=m,
                        M_bootstrap_sd=m_sd,
                        M_finite_replica_fraction=float(boot_finite.mean()),
                        M_center_quality=center_quality,
                        M_quality_fraction=float(all_fit["quality_accepted"][method_i, operator_i, mode_i, z_i, 1:].mean()),
                        DeltaE_C3_GeV=gap,
                        DeltaE_C3_bootstrap_sd_GeV=gap_sd,
                        prior_lower_GeV=lower,
                        prior_upper_GeV=upper,
                        lower_boundary_fraction=float(all_fit["lower_hit"][method_i, operator_i, mode_i, z_i, 1:].mean()),
                        upper_boundary_fraction=float(all_fit["upper_hit"][method_i, operator_i, mode_i, z_i, 1:].mean()),
                        data_chi2=float(chi[0]),
                        data_dof=dof,
                        data_chi2_dof=float(chi[0] / dof) if dof > 0 and np.isfinite(chi[0]) else np.nan,
                        data_Q=float(q[0]),
                        delta_M_vs_free_gap=delta_free,
                        paired_sd_delta_M_vs_free_gap=d_free_sd,
                        paired_pull_vs_free_gap=delta_free / d_free_sd if d_free_sd > 0 else np.nan,
                        delta_M_vs_joint_C2_C3=d_joint_center,
                        paired_sd_delta_M_vs_joint_C2_C3=d_joint_sd,
                        paired_pull_vs_joint_C2_C3=d_joint_center / d_joint_sd if d_joint_sd > 0 else np.nan,
                        joint_quality=bool(joint_quality[operator_i, mode_i, z_i]),
                    )
                    rows.append(row)
    return rows, joint_boot


def load_old_summary():
    return list(csv.DictReader((PILOT_RESULTS / "fit_summary.csv").open()))


def plot_matrix(plan, all_fit, old, joint_boot):
    z = np.asarray(plan["z_a"], dtype=float) * plan["a_fm"]
    methods = ("joint_C2_C3",) + METHODS
    offsets = np.linspace(-0.023, 0.023, len(methods))
    with PdfPages(PLOTS / "matrix_element_prior_width_comparison.pdf") as pdf:
        for op_i, op in enumerate(OPERATORS):
            for mode_i, mode in enumerate(MODES):
                fig, ax = plt.subplots(figsize=(9.0, 5.6))
                series = [("joint_C2_C3", joint_boot[:, op_i, mode_i].T,
                           old["accepted"][op_i, mode_i])]
                for method_i, method in enumerate(METHODS):
                    series.append((method, all_fit["parameters"][method_i, op_i, mode_i, :, :, 0],
                                   all_fit["quality_accepted"][method_i, op_i, mode_i, :, 0]))
                for offset, (method, draws, accepted) in zip(offsets, series):
                    center = draws[:, 0]
                    boot = draws[:, 1:]
                    error = np.asarray([
                        row[np.isfinite(row)].std(ddof=1)
                        if np.isfinite(row).sum() > 1 else np.nan
                        for row in boot
                    ])
                    valid = np.isfinite(center) & np.isfinite(error)
                    ax.errorbar(z[valid] + offset, center[valid], yerr=error[valid],
                                fmt=MARKERS[method], color=COLORS[method], ms=4.0,
                                capsize=1.8, lw=0.9, alpha=0.92, label=LABELS[method])
                    rejected = valid & ~np.asarray(accepted, dtype=bool)
                    ax.scatter(z[rejected] + offset, center[rejected], marker="x",
                               s=23, color=COLORS[method], linewidths=1.0, zorder=5)
                pz = 2 * np.pi * pilot.HBARC * mode / (plan["a_fm"] * plan["ls"])
                ax.axhline(0, color=".55", lw=0.65)
                ax.set(xlabel=r"$|z|$ [fm]", ylabel=r"Bare matrix element $M(z)$",
                       title=f"C24P29 {op} | n={mode}, $P_z={pz:.3f}$ GeV | $r_f={pilot.FLOW_LABEL}$",
                       xlim=(-0.05, max(z) + 0.07))
                ax.legend(loc="best", fontsize=7.2, ncol=2)
                ax.text(0.015, 0.02, "Crosses mark central fits failing the registered data-quality gate.",
                        transform=ax.transAxes, fontsize=7.5)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)


def plot_gap_and_boundary(plan, c2_spectra, all_fit):
    z = np.asarray(plan["z_a"], dtype=float) * plan["a_fm"]
    offsets = np.linspace(-0.018, 0.018, len(METHODS))
    with PdfPages(PLOTS / "gap_and_boundary_prior_width_diagnostics.pdf") as pdf:
        for op_i, op in enumerate(OPERATORS):
            for mode_i, mode in enumerate(MODES):
                c2_mu, c2_sd, _ = c2_prior_info(c2_spectra, mode)
                fig, (ax, bx) = plt.subplots(2, 1, figsize=(9.0, 7.0), sharex=True,
                                             gridspec_kw={"height_ratios": [3, 1]})
                ax.axhspan(c2_mu - c2_sd, c2_mu + c2_sd, color="#777777", alpha=0.12,
                           label="C2 central $\\pm1\\sigma_{C2}$")
                ax.axhline(c2_mu, color="#444444", lw=1.0, label="C2 central value")
                for method_i, method in enumerate(METHODS):
                    draws = all_fit["parameters"][method_i, op_i, mode_i, :, :, 3]
                    center = draws[:, 0]
                    error = np.asarray([
                        row[np.isfinite(row)].std(ddof=1)
                        if np.isfinite(row).sum() > 1 else np.nan
                        for row in draws[:, 1:]
                    ])
                    valid = np.isfinite(center) & np.isfinite(error)
                    ax.errorbar(z[valid] + offsets[method_i], center[valid], yerr=error[valid],
                                fmt=MARKERS[method], color=COLORS[method], ms=3.4,
                                capsize=1.4, lw=0.8, label=LABELS[method])
                    hit = (all_fit["lower_hit"][method_i, op_i, mode_i, :, 1:].mean(axis=1)
                           + all_fit["upper_hit"][method_i, op_i, mode_i, :, 1:].mean(axis=1))
                    bx.plot(z, hit, marker=MARKERS[method], ms=3.2, lw=1.0,
                            color=COLORS[method], label=LABELS[method])
                pz = 2 * np.pi * pilot.HBARC * mode / (plan["a_fm"] * plan["ls"])
                ax.set(ylabel=r"$\Delta E_{C3}$ [GeV]",
                       title=f"C24P29 {op} | n={mode}, $P_z={pz:.3f}$ GeV | gap posterior")
                ax.legend(loc="best", fontsize=6.8, ncol=2)
                bx.set(xlabel=r"$|z|$ [fm]", ylabel="Boundary-hit\nfraction", ylim=(-0.03, 1.03),
                       xlim=(-0.05, max(z) + 0.05))
                bx.grid(alpha=0.18)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)


def plot_paired_shifts(rows):
    with PdfPages(PLOTS / "paired_matrix_shift_vs_free_gap.pdf") as pdf:
        for op in OPERATORS:
            for mode in MODES:
                fig, ax = plt.subplots(figsize=(8.5, 4.8))
                selected = [r for r in rows if r["operator"] == op and r["n"] == mode
                            and r["method"] != "free_C3_gap"]
                methods = [m for m in METHODS if m != "free_C3_gap"]
                offsets = np.linspace(-0.017, 0.017, len(methods))
                for offset, method in zip(offsets, methods):
                    rr = [r for r in selected if r["method"] == method]
                    x = np.asarray([r["z_fm"] for r in rr]) + offset
                    y = np.asarray([r["delta_M_vs_free_gap"] for r in rr])
                    e = np.asarray([r["paired_sd_delta_M_vs_free_gap"] for r in rr])
                    ax.errorbar(x, y, yerr=e, fmt=MARKERS[method], color=COLORS[method],
                                ms=3.8, capsize=1.6, lw=0.8, label=LABELS[method])
                ax.axhline(0, color=".25", lw=0.8)
                ax.set(xlabel=r"$|z|$ [fm]", ylabel=r"Paired shift $M_{prior}-M_{free}$",
                       title=f"C24P29 {op} | n={mode} | same-bootstrap comparison")
                ax.legend(loc="best", fontsize=7, ncol=2)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)


def method_summary(rows):
    out = []
    def finite_median(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        return float(np.median(values)) if len(values) else np.nan

    def finite_max(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        return float(np.max(values)) if len(values) else np.nan

    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        shifts = np.asarray([r["delta_M_vs_free_gap"] for r in selected], dtype=float)
        pulls = np.asarray([r["paired_pull_vs_free_gap"] for r in selected], dtype=float)
        out.append(dict(
            method=method,
            points=len(selected),
            center_quality_fraction=float(np.mean([r["M_center_quality"] for r in selected])),
            mean_replica_quality_fraction=float(np.mean([r["M_quality_fraction"] for r in selected])),
            finite_replica_fraction=float(np.mean([r["M_finite_replica_fraction"] for r in selected])),
            mean_lower_boundary_hit_fraction=float(np.mean([r["lower_boundary_fraction"] for r in selected])),
            mean_upper_boundary_hit_fraction=float(np.mean([r["upper_boundary_fraction"] for r in selected])),
            median_abs_paired_M_shift_vs_free=float(np.nanmedian(np.abs(shifts))),
            max_abs_paired_M_shift_vs_free=float(np.nanmax(np.abs(shifts))),
            median_abs_paired_pull_vs_free=finite_median(np.abs(pulls)),
            max_abs_paired_pull_vs_free=finite_max(np.abs(pulls)),
            median_abs_paired_M_shift_vs_joint=finite_median(
                np.abs([r["delta_M_vs_joint_C2_C3"] for r in selected])),
        ))
    return out


def main():
    plan, c2_spectra, old, ratios, coords, old_fit, _, plan_path, c2_receipt_path, ratio_path, old_archive_path = load_inputs()
    new_fit = fit_new_widths(plan, c2_spectra, ratios, coords)
    all_fit = combine_method_arrays(old_fit, new_fit)
    pointwise_rows._old_summary = load_old_summary()
    rows, joint_boot = pointwise_rows(plan, c2_spectra, all_fit, old, old_fit)
    write_csv(OUT / "prior_width_pointwise.csv", rows)
    write_csv(OUT / "prior_width_method_summary.csv", method_summary(rows))
    np.savez_compressed(
        OUT / "prior_width_scan.npz",
        methods=np.asarray(METHODS), operators=np.asarray(OPERATORS), modes=np.asarray(MODES),
        z_a=np.asarray(plan["z_a"]), parameters=all_fit["parameters"],
        chi2_data=all_fit["chi2_data"], Q=all_fit["Q"],
        quality_accepted=all_fit["quality_accepted"], lower_hit=all_fit["lower_hit"],
        upper_hit=all_fit["upper_hit"], prior_penalty=all_fit["prior_penalty"],
        joint_C2_C3_M=old["center"], joint_C2_C3_M_bootstrap=old["bootstrap"],
        joint_C2_C3_quality=old["accepted"],
        C2_gap=np.asarray([c2_prior_info(c2_spectra, mode)[0] for mode in MODES]),
        C2_gap_bootstrap_sd=np.asarray([c2_prior_info(c2_spectra, mode)[1] for mode in MODES]),
    )
    plot_matrix(plan, all_fit, old, joint_boot)
    plot_gap_and_boundary(plan, c2_spectra, all_fit)
    plot_paired_shifts(rows)

    inputs = [plan_path, c2_receipt_path, ratio_path, old_archive_path,
              PILOT_RESULTS / "fit_summary.csv", PILOT / "complete.json"]
    output_files = sorted([*OUT.glob("*.npz"), *OUT.glob("*.csv"), *PLOTS.glob("*.pdf")])
    receipt = dict(
        status="complete_C24P29_C2_gap_prior_width_scan",
        ensemble="C24P29",
        rf_fm=pilot.FLOW_LABEL,
        nboot=int(plan["nboot"]),
        operators=list(OPERATORS),
        modes=list(MODES),
        methods=list(METHODS),
        definition=(
            "C2 central gap and paired C2 bootstrap gap per replica are used as prior centers. "
            "Gaussian methods use k times the central C2 bootstrap SD as prior width. "
            "Hard-interval methods restrict each C3 gap to paired C2 replica gap +/- k times "
            "the central C2 bootstrap SD, clipped to [0.1, 3.0] GeV."
        ),
        caveat=(
            "Sequential paired C2-informed C3/C2 fits, not a joint C2+C3 likelihood. "
            "The previous pilot's free, Gaussian-1sigma, and hard-interval-1sigma outputs "
            "are reused unchanged. C2 and C3 share configurations, so the prior scan is "
            "a paired empirical-Bayes sensitivity diagnostic."
        ),
        input_sha256={str(p): sha256(p) for p in inputs},
        output_sha256={str(p.relative_to(ROOT)): sha256(p) for p in output_files},
    )
    (ROOT / "complete.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Completed prior-width scan", flush=True)


if __name__ == "__main__":
    main()
