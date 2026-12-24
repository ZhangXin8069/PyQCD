"""Fit the large-r_f samples for five ensembles and compare with the document."""

from datetime import datetime
from importlib.util import module_from_spec, spec_from_file_location
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
ENSEMBLES = ("C24P29", "C48P14", "E32P29", "F32P30", "H48P32")
REPS = ("fundamental", "adjoint")
RADII = np.array([0.24, 0.26, 0.28, 0.30])
ZLOW = 0.78
ZHIGH = 1.17
CUT = 1e-8
FIT_MODULE = WORK / "wilson_line_gfrr_2stage_20261127/run_analysis.py"
FOUR_CAMPAIGN = WORK / "landau_wilson_four_ensembles_rf024030_top100_20261222"
H48_CAMPAIGN = WORK / "landau_wilson_H48P32_rf024030_top100_20261218"
DOCUMENT = WORK / "wilson_line_Fig4_reference_scan_five_ensembles_20261218"


def load_module(name, path):
    h3_code = str(WORK / "wilson_line_H3_three_ensemble_20261120/code")
    if h3_code not in sys.path:
        sys.path.insert(0, h3_code)
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fit = load_module("large_rf_fit_backend", FIT_MODULE)
stat = fit.stat


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def line_arrays(root, record):
    rows = []
    for measurement in record["measurements"]:
        with np.load(root / measurement["path"], allow_pickle=False) as data:
            rows.append([data[rep].real.mean(axis=(0, 1)) for rep in REPS])
    return np.asarray(rows)


def collect_four():
    worker = load_module("four_large_worker", FOUR_CAMPAIGN / "worker.py")
    request, digest = worker.load_request()
    data = {}
    for ensemble in ENSEMBLES[:4]:
        config = request["ensembles"][ensemble]
        markers = sorted((FOUR_CAMPAIGN / "done" / ensemble).glob("conf*.json"),
                         key=lambda path: int(path.stem[4:]))
        values = []
        confs = []
        for marker in markers:
            record = json.loads(marker.read_bytes())
            item = next(item for item in config["items"] if item["conf_id"] == record["conf_id"])
            worker.validate(record, request, digest, ensemble, item)
            values.append(line_arrays(FOUR_CAMPAIGN, record))
            confs.append(int(record["conf_id"]))
        assert len(values) == 100, (ensemble, len(values))
        z = config["spacing_fm"] * np.arange(config["line_nmax"] + 1)
        raw = np.asarray(values)
        assert raw.shape == (100, 4, 2, len(z))
        data[ensemble] = dict(confs=np.asarray(confs), raw=raw, z=z, nconf=100,
                              source_lock_sha256=digest, campaign=str(FOUR_CAMPAIGN))
    return data


def collect_h48():
    worker = load_module("h48_large_worker", H48_CAMPAIGN / "worker.py")
    request, digest = worker.load_request()
    config = request["config"]
    markers = sorted((H48_CAMPAIGN / "done/H48P32").glob("conf*.json"),
                     key=lambda path: int(path.stem[4:]))
    values, confs = [], []
    for marker in markers:
        record = json.loads(marker.read_bytes())
        item = next(item for item in config["items"] if item["conf_id"] == record["conf_id"])
        worker.validate(record, request, digest, item)
        values.append(line_arrays(H48_CAMPAIGN, record))
        confs.append(int(record["conf_id"]))
    z = config["spacing_fm"] * np.arange(config["line_nmax"] + 1)
    raw = np.asarray(values)
    assert raw.shape[1:] == (4, 2, len(z))
    return dict(confs=np.asarray(confs), raw=raw, z=z, nconf=len(confs),
                requested_nconf=100, source_lock_sha256=digest, campaign=str(H48_CAMPAIGN))


def fit_one(dataset, rep_index):
    raw = dataset["raw"]
    confs = dataset["confs"]
    logs = stat.log_statistics(raw, confs, 1)
    keep = (dataset["z"] > ZLOW + 1e-12) & (dataset["z"] <= ZHIGH + 1e-12)
    z = dataset["z"][keep]
    assert len(z) >= 4
    assert logs["valid"][..., keep].all()
    ref = 3
    targets = [0, 1, 2]
    means = logs["mean"][:, rep_index, :][:, keep]
    replicas = logs["replicas"][:, :, rep_index, :][:, :, keep]
    values = means[targets] - means[ref]
    draws = replicas[:, targets] - replicas[:, ref:ref+1]
    result, detail = fit.two_stage(
        values, draws, z, RADII, targets, ref,
        stat.jackknife_covariance, CUT, compare_h3=False)
    assert result["status"] == "identifiable"
    result.update(
        ensemble=dataset["ensemble"], representation=REPS[rep_index],
        nconf=dataset["nconf"], requested_nconf=dataset.get("requested_nconf", dataset["nconf"]),
        z_lower_exclusive_fm=ZLOW, z_upper_inclusive_fm=ZHIGH,
        z_min_fm=float(z[0]), z_max_fm=float(z[-1]), nlengths=len(z),
        rf_min_fm=float(RADII[0]), rf_max_fm=float(RADII[-1]),
        reference_rf_fm=float(RADII[ref]),
        delta_m=result["A"]/np.sqrt(8), delta_m_sd=result["A_sd"]/np.sqrt(8),
        both_stages_pass=min(result["stage1_Q_min"], result["flow_Q"]) >= .01)
    return result, detail


def main():
    data = collect_four()
    data["H48P32"] = collect_h48()
    for ensemble, dataset in data.items():
        dataset["ensemble"] = ensemble

    rows = []
    details = {}
    for ensemble in ENSEMBLES:
        for rep_index, rep in enumerate(REPS):
            row, detail = fit_one(data[ensemble], rep_index)
            rows.append(row)
            details[ensemble, rep] = (row, detail)

    old_rows = read_csv(DOCUMENT / "coefficients.csv")
    comparisons = []
    for row in rows:
        old = next(item for item in old_rows
                   if item["ensemble"] == row["ensemble"]
                   and item["representation"] == row["representation"]
                   and item["window"] == "long"
                   and item["ref_fm"] == "0.2")
        old_A = float(old["A"])
        old_sd = float(old["A_sd"])
        new_A = float(row["A"])
        new_sd = float(row["A_sd"])
        comparisons.append(dict(
            ensemble=row["ensemble"], representation=row["representation"],
            old_source="Document section 12.1",
            old_nconf=int(old["nconf"]), old_rf_min_fm=.12, old_rf_max_fm=.20,
            old_ref_fm=.20, old_z_min_fm=float(old["z_min_fm"]),
            old_z_max_fm=float(old["z_max_fm"]), old_A=old_A, old_A_sd=old_sd,
            old_flow_chi2_dof=float(old["flow_chi2_dof"]), old_flow_Q=float(old["flow_Q"]),
            new_source="Large-r_f 100-conf batch",
            new_nconf=int(row["nconf"]), requested_nconf=int(row["requested_nconf"]),
            new_rf_min_fm=.24, new_rf_max_fm=.30, new_ref_fm=.30,
            new_z_min_fm=row["z_min_fm"], new_z_max_fm=row["z_max_fm"],
            new_A=new_A, new_A_sd=new_sd,
            new_stage1_chi2_dof=row["stage1_chi2_dof_max"],
            new_stage1_Q=row["stage1_Q_min"],
            new_flow_chi2_dof=row["flow_chi2_dof"], new_flow_Q=row["flow_Q"],
            percent_change=100*(new_A/old_A-1),
            ratio_new_old=new_A/old_A,
            both_new_stages_pass=row["both_stages_pass"]))

    stat.write_csv(ROOT / "large_rf_coefficients.csv", rows)
    stat.write_csv(ROOT / "comparison_with_document.csv", comparisons)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    positions = np.arange(len(ENSEMBLES))
    colors = {"old": "#24577a", "new": "#bb5d25"}
    for column, rep in enumerate(REPS):
        for source, xkey, ekey, color, marker, label in (
            ("old", "old_A", "old_A_sd", colors["old"], "o", "Document §12.1, 0.12–0.20 fm"),
            ("new", "new_A", "new_A_sd", colors["new"], "s", "Large r_f, 0.24–0.30 fm"),
        ):
            selected = [r for r in comparisons if r["representation"] == rep]
            axes[0, column].errorbar(
                [r[xkey] for r in selected], positions, xerr=[r[ekey] for r in selected],
                fmt=marker, color=color, capsize=3, ms=5, label=label)
        axes[0, column].set(
            yticks=positions, yticklabels=ENSEMBLES, xlabel=fr"$A_{'F' if column == 0 else 'A'}$",
            title=rep.capitalize())
        axes[0, column].grid(axis="x", alpha=.25)
        axes[0, column].legend(fontsize=8)
        selected = [r for r in comparisons if r["representation"] == rep]
        axes[1, column].axhline(0, color=".35", linewidth=.8)
        axes[1, column].bar(
            positions, [r["percent_change"] for r in selected],
            color=colors["new"], alpha=.8)
        axes[1, column].set(
            xticks=positions, xticklabels=ENSEMBLES, ylabel="Change [%]",
            title=f"{rep.capitalize()} large-r_f minus document")
        axes[1, column].grid(axis="y", alpha=.25)
    fig.suptitle(
        r"Linear-divergence coefficients from the five 100-conf large-$r_f$ samples")
    fig.savefig(ROOT / "large_rf_vs_document.pdf")
    fig.savefig(ROOT / "large_rf_vs_document.png", dpi=160)
    plt.close(fig)

    stat.write_json(ROOT / "manifest.json", dict(
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        radii_fm=RADII, reference_rf_fm=.30, z_window=(ZLOW, ZHIGH),
        covariance_cut=CUT, sample_sizes={e: data[e]["nconf"] for e in ENSEMBLES},
        requested_sample_sizes={e: data[e].get("requested_nconf", data[e]["nconf"])
                                for e in ENSEMBLES},
        source_campaigns={e: data[e]["campaign"] for e in ENSEMBLES},
        output_sha256={name: stat.checksum(ROOT / name)
                       for name in ("large_rf_coefficients.csv",
                                    "comparison_with_document.csv",
                                    "large_rf_vs_document.pdf",
                                    "large_rf_vs_document.png")}))
    print("Wrote", len(rows), "new fits and", len(comparisons), "document comparisons.")
    for row in comparisons:
        print(row["ensemble"], row["representation"],
              "n=", row["new_nconf"], "A=", row["new_A"],
              "old=", row["old_A"], "change_%=", row["percent_change"],
              "Q=", row["new_flow_Q"])


if __name__ == "__main__":
    main()
