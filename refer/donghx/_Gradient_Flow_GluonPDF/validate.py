"""Validate the four pure-m0 branches and write a completion receipt."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
HBARC = 0.1973269804
CASES = (
    "single_m0_z05_to_030", "single_m0_z10_to_030",
    "double_m0_only_z05_to_030", "double_m0_only_z10_to_030",
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pdf_pages(path):
    info = subprocess.check_output(["pdfinfo", str(path)], text=True)
    match = re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)
    assert match, path
    return int(match.group(1))


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    assert digest(ROOT / "run.py") == manifest["script_sha256"]
    for path, expected in manifest["inputs_sha256"].items():
        assert digest(path) == expected, path

    source_receipts = (
        (ROOT.parent / "gluon_gf_T_TS_zero_flow_m0_20261213/complete.json",
         ROOT.parent / "gluon_gf_T_TS_zero_flow_m0_20261213/zero_flow_T_TS.npz"),
        (ROOT.parent / "gluon_gf_T_TS_zero_flow_m0_20261213/window_stability/four_windows/complete.json",
         ROOT.parent / "gluon_gf_T_TS_zero_flow_m0_20261213/window_stability/four_windows/four_window_results.npz"),
        (ROOT.parent / "gluon_gf_T_TS_zero_flow_m0_20261213/window_stability/four_windows/single_parameter_m0/complete.json",
         ROOT.parent / "gluon_gf_T_TS_zero_flow_m0_20261213/window_stability/four_windows/single_parameter_m0/single_parameter_m0_corrected_matrices.npz"),
    )
    for receipt_path, artifact in source_receipts:
        receipt = json.loads(receipt_path.read_text())
        assert digest(artifact) == receipt["output_sha256"][artifact.name], artifact

    factor_errors = {}
    reflection_checks = {}
    for case in CASES:
        base = ROOT / case
        with np.load(base / "01_mass_corrected.npz", allow_pickle=False) as d:
            z = d["z_fm"]
            mass = np.concatenate((d["m0_GeV"][:, :, None], d["m0_bootstrap"]), axis=2)
            pure = np.exp(-mass[..., None, None] * z[None, None, None, None, :] / HBARC)
            np.testing.assert_allclose(d["correction_factor"], pure, rtol=0, atol=0)
            np.testing.assert_allclose(d["after"], d["before"] * pure, rtol=0, atol=0)
            assert d["after"].shape == (2, 2, 2001, 3, len(z))
            assert np.isfinite(d["after"]).all()
            factor_errors[case] = float(np.max(np.abs(d["correction_factor"] - pure)))

        with np.load(base / "05_fourier_and_matching.npz", allow_pickle=False) as d:
            values = d["spectra"]
            mask = d["matching_mask"]
            assert values.shape == (3, 2, 2, 3, 3, 2001, 201)
            assert np.isfinite(values[..., :2, :, :]).all()
            assert np.isfinite(values[..., 2, :, mask]).all()
            assert np.isnan(values[..., 2, :, ~mask]).all()
            np.testing.assert_allclose(values, values[..., ::-1], atol=2e-6, equal_nan=True)
            reflection_checks[case] = float(np.nanmax(np.abs(values - values[..., ::-1])))

        with np.load(base / "06_pdf_summary.npz", allow_pickle=False) as d:
            assert d["mean"].shape == (2, 2, 3, 3, 201)
            assert d["sd"].shape == (2, 2, 3, 3, 201)
            assert not np.isinf(d["sd"]).any()

    import csv
    with (ROOT / "01_m0_fit_quality.csv").open() as stream:
        fit_rows = list(csv.DictReader(stream))
    assert len(fit_rows) == 16
    q_fail = sum(float(row["Q"]) < .01 for row in fit_rows)
    assert q_fail == 14

    page_counts = {}
    for path in sorted(ROOT.rglob("*.pdf")):
        page_counts[str(path.relative_to(ROOT))] = pdf_pages(path)
    for case in CASES:
        assert page_counts[f"{case}/02_mass_corrected_matrix_vs_lambda.pdf"] == 2
        assert page_counts[f"{case}/04_lambda_extrapolation_fits.pdf"] == 2
    for name in ("07_quasi_pdf_comparison.pdf", "08_hybrid_proxy_comparison.pdf",
                 "09_lightcone_matching_comparison.pdf"):
        assert page_counts[name] == 4

    outputs = {}
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and path.name != "complete.json" and "__pycache__" not in path.parts:
            outputs[str(path.relative_to(ROOT))] = digest(path)
    receipt = dict(
        status="COMPLETE_EXPLORATORY_DIAGNOSTIC",
        input_sha256=manifest["inputs_sha256"],
        output_sha256=outputs,
        validation=dict(
            cases=list(CASES),
            pure_m0_factor_max_abs_error=factor_errors,
            Fourier_reflection_max_abs_error=reflection_checks,
            paired_bootstrap_count=2000,
            m0_fit_rows=len(fit_rows),
            m0_Q_fail_count=q_fail,
            pdf_pages=page_counts,
        ),
        matching_scope=manifest["matching_local_normalization_status"],
    )
    (ROOT / "complete.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(receipt["validation"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
