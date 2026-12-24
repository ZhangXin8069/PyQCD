"""Extract and plot the existing GF-local-anchor relative gluon PDFs."""

import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/donghx_gluon_relative_mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/donghx_gluon_relative_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
STAGE = (
    WORK
    / "gluon_gf_joint_two_state_long_window_GF_matching_three_ensembles_20261220"
    / "single_m0_lambda_fourier_lightcone_CT18NLO_20261221"
    / "baseline_grouped_m0_lightcone_RGR_LRR_20261221"
    / "same_momentum_local_norm_m0_z005_015"
    / "numerical_inverse_CT18NLO_20261222"
    / "momentum_extrapolation"
)
SOURCE = STAGE / "momentum_extrapolation.npz"
RECEIPT = STAGE / "complete.json"
SOURCE_CSV = STAGE / "momentum_extrapolation.csv"
OPERATORS = ("TU_minus_SU", "TU")
OP_LABELS = {
    "TU_minus_SU": r"$T_U-S_U$",
    "TU": r"$T_U$ (uses the $T_U-S_U$ $gg$ kernel)",
}
PZ_LABELS = ("1.500 GeV", "2.000 GeV", "2.453 GeV", r"$P_z\to\infty$ fit")
PZ_COLORS = ("#276b8a", "#b05d3d", "#637b45", "#704472")
PZ_WIDTHS = (1.15, 1.15, 1.15, 2.0)
RF_LABELS = ("0.25-0.30 fm", "0.30-0.35 fm", "0.35-0.40 fm")
M0_METHODS = ("NLO", "RGR", "RGR+LRR")
X_RANGE = (0.02, 0.98)
X_SPLIT = 0.10
Y_LOW_X = (0.0, 9.5)
Y_HIGH_X = (-0.5, 4.8)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inputs():
    receipt = json.loads(RECEIPT.read_text())
    if sha256(SOURCE) != receipt["artifacts_sha256"][SOURCE.name]:
        raise ValueError("Momentum-extrapolation input checksum does not match its receipt")
    if sha256(SOURCE_CSV) != receipt["artifacts_sha256"][SOURCE_CSV.name]:
        raise ValueError("Momentum-extrapolation table checksum does not match its receipt")
    if sha256(STAGE.parent / "lightcone_results.npz") != json.loads(
        (STAGE.parent / "complete.json").read_text()
    )["output_hashes"]["lightcone_results.npz"]:
        raise ValueError("Numerical-inverse input checksum does not match its receipt")

    with np.load(SOURCE, allow_pickle=False) as archive:
        expected_normalizations = archive["normalizations"].tolist()
        if expected_normalizations != ["absolute", "gf_local_anchor"]:
            raise ValueError(f"Unexpected normalization labels {expected_normalizations}")
        data = {key: archive[key].copy() for key in archive.files}

    if data["operators"].tolist() != list(OPERATORS):
        raise ValueError("Unexpected operator order in the source archive")
    if data["m0_methods"].tolist() != list(M0_METHODS):
        raise ValueError("Unexpected m0-reference order in the source archive")
    if data["spectra"].shape != (3, 2, 3, 2, 4, 4, 99):
        raise ValueError(f"Unexpected spectrum shape {data['spectra'].shape}")
    if data["ct18_summaries"].shape != (2, 3, 179):
        raise ValueError("Unexpected CT18NLO summary shape")
    return data, receipt


def write_point_table(data):
    fields = [
        "baseline_rf_fm",
        "operator",
        "m0_reference",
        "x",
        "momentum_fit_chi2",
        "momentum_fit_dof",
        "momentum_fit_Q",
        "CT18NLO_over_xmomentum_central",
        "CT18NLO_over_xmomentum_lower68",
        "CT18NLO_over_xmomentum_upper68",
    ]
    for label in PZ_LABELS:
        stem = label.replace("$", "").replace(" ", "_").replace(".", "p").replace("\\", "")
        fields.extend((f"{stem}_central", f"{stem}_bootstrap_sd", f"{stem}_p16", f"{stem}_p84"))

    rows = []
    for flow, operator, method in np.ndindex(3, 2, 3):
        ct18_at_x = np.stack(
            [np.interp(data["x"], data["ct18_x"], data["ct18_summaries"][1, stat])
             for stat in range(3)]
        )
        for ix, x in enumerate(data["x"]):
            row = {
                "baseline_rf_fm": RF_LABELS[flow],
                "operator": OPERATORS[operator],
                "m0_reference": M0_METHODS[method],
                "x": float(x),
                "momentum_fit_chi2": float(data["chi_square"][flow, operator, method, 1, ix]),
                "momentum_fit_dof": int(data["dof"]),
                "momentum_fit_Q": float(data["fit_Q"][flow, operator, method, 1, ix]),
                "CT18NLO_over_xmomentum_central": float(ct18_at_x[0, ix]),
                "CT18NLO_over_xmomentum_lower68": float(ct18_at_x[1, ix]),
                "CT18NLO_over_xmomentum_upper68": float(ct18_at_x[2, ix]),
            }
            for ip, label in enumerate(PZ_LABELS):
                stem = label.replace("$", "").replace(" ", "_").replace(".", "p").replace("\\", "")
                row[f"{stem}_central"] = float(data["spectra"][flow, operator, method, 1, ip, 0, ix])
                row[f"{stem}_bootstrap_sd"] = float(data["spectra"][flow, operator, method, 1, ip, 1, ix])
                row[f"{stem}_p16"] = float(data["spectra"][flow, operator, method, 1, ip, 2, ix])
                row[f"{stem}_p84"] = float(data["spectra"][flow, operator, method, 1, ip, 3, ix])
            rows.append(row)

    path = ROOT / "results" / "relative_lightcone_points.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_table(data):
    use_x = (data["x"] >= 0.10) & (data["x"] <= 0.90)
    rows = []
    for flow, operator, method, momentum in np.ndindex(3, 2, 3, 4):
        result = data["spectra"][flow, operator, method, 1, momentum, 0]
        reference = np.interp(data["x"], data["ct18_x"], data["ct18_summaries"][1, 0])
        difference = result[use_x] - reference[use_x]
        rows.append(
            {
                "baseline_rf_fm": RF_LABELS[flow],
                "operator": OPERATORS[operator],
                "m0_reference": M0_METHODS[method],
                "momentum": PZ_LABELS[momentum],
                "RMS_difference_x_0p1_to_0p9": float(np.sqrt(np.mean(difference**2))),
                "mean_difference_x_0p1_to_0p9": float(np.mean(difference)),
                "max_abs_difference_x_0p1_to_0p9": float(np.max(np.abs(difference))),
            }
        )

    path = ROOT / "results" / "relative_lightcone_CT18_comparison_summary.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_operator(data, operator):
    operator_name = OPERATORS[operator]
    output = ROOT / "plots" / f"{operator_name}_relative_lightcone_vs_CT18NLO.pdf"
    x = data["x"]
    reference_mask = (data["ct18_x"] >= X_RANGE[0]) & (data["ct18_x"] <= X_RANGE[1])
    ct_x = data["ct18_x"][reference_mask]
    ct_center, ct_lower, ct_upper = data["ct18_summaries"][1][:, reference_mask]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.16,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )
    legend = [
        Line2D([], [], color=color, lw=width, label=label)
        for color, width, label in zip(PZ_COLORS, PZ_WIDTHS, PZ_LABELS)
    ]
    legend.append(Line2D([], [], color="#444444", ls="--", lw=1.2,
                         label=r"CT18NLO $/\langle x\rangle_g$"))

    with PdfPages(output) as pdf:
        for flow, baseline in enumerate(RF_LABELS):
            for method, m0_reference in enumerate(M0_METHODS):
                fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7))
                fig.subplots_adjust(left=0.075, right=0.99, top=0.76, bottom=0.17, wspace=0.15)
                for ax, xlim, ylim in zip(
                    axes,
                    ((X_RANGE[0], X_SPLIT), (X_SPLIT, X_RANGE[1])),
                    (Y_LOW_X, Y_HIGH_X),
                ):
                    ax.fill_between(ct_x, ct_lower, ct_upper, color="#777777", alpha=0.20)
                    ax.plot(ct_x, ct_center, color="#444444", ls="--", lw=1.2)
                    for momentum, (color, width) in enumerate(zip(PZ_COLORS, PZ_WIDTHS)):
                        summary = data["spectra"][flow, operator, method, 1, momentum]
                        center, error = summary[0], summary[1]
                        ax.fill_between(x, center - error, center + error, color=color,
                                        alpha=0.10 if momentum < 3 else 0.14, lw=0)
                        ax.plot(x, center, color=color, lw=width)
                    ax.axhline(0.0, color=".5", lw=0.6, zorder=0)
                    ax.set(xlabel="$x$", xlim=xlim, ylim=ylim)
                    ax.grid(True, alpha=0.16)
                axes[0].set_ylabel(r"$xg(x,\mu)/\langle x\rangle_g$")
                fig.legend(handles=legend, ncol=5, loc="upper center",
                           bbox_to_anchor=(0.51, 0.91), fontsize=8)
                fig.suptitle(
                    f"{OP_LABELS[operator_name]} | baseline {baseline} | "
                    f"{m0_reference} single-parameter $m_0$ reference | $\\mu=2$ GeV",
                    y=0.985,
                )
                fig.text(
                    0.5,
                    0.045,
                    "Local denominator is the zero-flow GF local anchor. "
                    "Bands show paired-bootstrap 1-sigma and CT18NLO 68% CL.",
                    ha="center",
                    fontsize=8,
                )
                pdf.savefig(fig)
                plt.close(fig)
    return output


def main():
    data, source_receipt = load_inputs()
    write_point_table(data)
    write_summary_table(data)
    plots = [draw_operator(data, operator) for operator in range(2)]

    input_hashes = {
        str(SOURCE): sha256(SOURCE),
        str(SOURCE_CSV): sha256(SOURCE_CSV),
        str(RECEIPT): sha256(RECEIPT),
    }
    complete = {
        "status": "complete_relative_lightcone_GF_local_anchor_comparison",
        "normalization": "2*h_MS_nonlocal_after_NNLO_endpoint_and_m0 / H_GF_local_zero_flow_anchor",
        "operators": list(OPERATORS),
        "m0_references": list(M0_METHODS),
        "m0_fit_window_fm": [0.05, 0.15],
        "flow_baselines_fm": list(RF_LABELS),
        "finite_momenta_GeV": [1.5, 2.0, 2.4529953782039295],
        "large_momentum_model": "F_infinity(x)+d(x)/Pz^2 with full paired-bootstrap covariance",
        "matching": "NNLO GF endpoint coefficient followed by the stored numerical inverse of the direct-MS NLO gg kernel",
        "reference": "CT18NLO at Q=2 GeV; each LHAPDF member divided by its own integral of xg over x in [0,1] before the 68% Hessian band is formed",
        "limitation": "The z=0 denominator has not received local GF-to-MS spin-2/scalar mixing. These are GF-local-anchor relative-distribution diagnostics, not fully MS-local-normalized xg/<x> determinations.",
        "operator_scope": "TU_MINUS_SU uses the documented gg kernel. TU uses that kernel as a proxy and lacks its scalar and dedicated fraction-dependent kernel.",
        "bootstrap_replicas": 2000,
        "x_range": list(X_RANGE),
        "x_split": X_SPLIT,
        "y_ranges": {"x_below_split": list(Y_LOW_X), "x_above_split": list(Y_HIGH_X)},
        "upstream_status": source_receipt["status"],
        "input_sha256": input_hashes,
        "output_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in sorted(
                [*plots, *list((ROOT / "results").glob("*.csv")), ROOT / "README.md", Path(__file__)]
            )
        },
    }
    (ROOT / "complete.json").write_text(json.dumps(complete, indent=2) + "\n")
    print(f"Saved {len(plots)} operator PDFs and the relative-distribution tables")


if __name__ == "__main__":
    main()
