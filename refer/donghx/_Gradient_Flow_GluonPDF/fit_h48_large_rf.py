"""Paired comparison of H48P32 flow ranges and reference radii."""

from datetime import datetime
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
ENSEMBLE = "H48P32"
REPS = ("fundamental", "adjoint")
RADII = np.round(np.arange(0.12, 0.301, 0.02), 2)
UPPER = 1.17
LOWERS = (0.60, 0.70, 0.78, 0.85, 0.90, 0.94)
PRIMARY = 0.78
H3_LOWER = 0.90
CUT = 1e-8
QMIN = 0.01
LARGE = WORK / "landau_wilson_H48P32_rf024030_top100_20261218"
REFERENCE = WORK / "landau_wilson_paper_rf022_na100_20261210"
STRICT = WORK / "landau_wilson_paper_ovr_H48P32_na800_20261203"
OTHER = WORK / "landau_wilson_H48P32_theta12_20261206"
FIT_SCRIPT = WORK / "wilson_line_gfrr_2stage_20261127/run_analysis.py"
FLOW_SETS = {
    "0.12-0.20": (tuple(RADII[:5]), (0.20,)),
    "0.12-0.22": (tuple(RADII[:6]), (0.22,)),
    "0.14-0.22": (tuple(RADII[1:6]), (0.22,)),
    "0.22-0.30": (tuple(RADII[5:]), tuple(RADII[5:])),
    "0.24-0.30": (tuple(RADII[6:]), (0.30,)),
    "0.26-0.30": (tuple(RADII[7:]), (0.30,)),
}


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fit = load_module("existing_two_stage", FIT_SCRIPT)
stat = fit.stat


def line_arrays(root, record):
    rows = []
    for measurement in record["measurements"]:
        with np.load(root / measurement["path"], allow_pickle=False) as data:
            rows.append([data[rep].real.mean(axis=(0, 1)) for rep in REPS])
    return np.asarray(rows)


def marker_paths(root):
    return {p.stem[4:]: p for p in (root / "done" / ENSEMBLE).glob("conf*.json")}


def freeze_input():
    snapshot = ROOT / "input.npz"
    source_manifest = ROOT / "input_manifest.json"
    if source_manifest.exists():
        source = json.loads(source_manifest.read_bytes())
        assert source["input_sha256"] == stat.checksum(snapshot)
        assert source["sample_csv_sha256"] == stat.checksum(ROOT / "sample.csv")
        return source

    big_worker = load_module("large_radius_worker", LARGE / "worker.py")
    rf22 = load_module("ref022_worker", REFERENCE / "worker.py")
    strict = load_module("small_radius_strict_worker", STRICT / "measure_ovr.py")
    other = big_worker.production
    jobs = json.loads((LARGE / "jobs/submission.json").read_bytes())
    request, digest = big_worker.load_request()
    baseline, baseline_digest = rf22.load_request()
    strict_request, strict_digest = strict.load_request()
    other_request, other_digest = other.load_request()
    assert digest == jobs["source_lock_sha256"]
    assert stat.checksum(LARGE / "jobs/tasks.tsv") == jobs["task_table_sha256"]
    assert baseline_digest == request["baseline_source_lock_sha256"]
    config = request["config"]
    config22 = baseline["ensembles"][ENSEMBLE]
    assert config["preflow_schedule"] == config22["schedule"]
    assert config22["schedule"][:-1] == strict_request["ensembles"][ENSEMBLE]["schedule"]
    assert config22["schedule"][:-1] == other_request["config"]["schedule"]
    assert config["spacing_fm"] == config22["spacing_fm"] == 0.0519
    assert config["line_nmax"] == config22["line_nmax"] == 23
    assert request["theta_target"] == baseline["theta_target"] == 1e-12
    assert request["precision"] == baseline["precision"] == "double"
    assert request["method"] == baseline["method"] == "OVR"
    np.testing.assert_array_equal(
        [s["rf_fm"] for s in config["preflow_schedule"] + config["schedule"]], RADII)

    items = {item["conf_id"]: item for item in config["items"]}
    at = datetime.now().astimezone().isoformat(timespec="seconds")
    new_paths = marker_paths(LARGE)
    strict_paths, other_paths = marker_paths(STRICT), marker_paths(OTHER)
    confs = sorted(new_paths, key=int)
    assert new_paths.keys() <= items.keys()
    assert not strict_paths.keys() & other_paths.keys()
    z = config["spacing_fm"] * np.arange(config["line_nmax"] + 1)
    values = np.full((len(confs), len(RADII), len(REPS), len(z)), np.nan)
    rows = []
    for i, conf in enumerate(confs):
        path, item = new_paths[conf], items[conf]
        new_record = json.loads(path.read_bytes())
        big_worker.validate(new_record, request, digest, item)
        values[i, 6:] = line_arrays(LARGE, new_record)
        ref_path = Path(item["baseline_receipt"])
        ref_hash = stat.checksum(ref_path)
        assert ref_hash == item["baseline_receipt_sha256"]
        ref_record = json.loads(ref_path.read_bytes())
        rf22.verify_022(ref_record, ENSEMBLE, item, config22, baseline, baseline_digest)
        values[i, 5:6] = line_arrays(REFERENCE, ref_record)
        old_path, theta = None, None
        if conf in strict_paths:
            old_path = strict_paths[conf]
            assert json.loads(old_path.read_bytes())["input_identity"] == item["identity"]
            values[i, :5] = strict.validate(old_path, strict_request, ENSEMBLE, conf, strict_digest)
            theta = strict_request["theta_target"]
        elif conf in other_paths:
            old_path = other_paths[conf]
            other.validate(old_path, other_request, other_digest, item)
            values[i, :5] = line_arrays(OTHER, json.loads(old_path.read_bytes()))
            theta = other_request["theta_target"]
        rows.append(dict(conf_id=int(conf), new_receipt=str(path), new_receipt_sha256=stat.checksum(path),
                         rf022_receipt=str(ref_path), rf022_receipt_sha256=ref_hash,
                         small_rf_receipt=str(old_path) if old_path else None,
                         small_rf_receipt_sha256=stat.checksum(old_path) if old_path else None,
                         small_rf_theta_target=theta))

    ids = np.array([row["conf_id"] for row in rows])
    paired = np.array([row["small_rf_receipt"] is not None for row in rows])
    assert paired.sum() >= 8 and np.all(np.diff(ids) > 0)
    assert np.isfinite(values[:, 5:]).all() and np.isfinite(values[paired]).all()
    assert np.all(values[:, 5:, :, 0] == 1) and np.all(values[paired, :, :, 0] == 1)
    np.savez_compressed(snapshot, conf_ids=ids, matched_small_radii=paired, z_fm=z, radii_fm=RADII,
                        representations=REPS, L=values)
    stat.write_csv(ROOT / "sample.csv", rows)
    source = dict(snapshot_at=at, source_job_id=jobs["job_id"], source_task_count=len(items),
                  n_large_sample=len(ids), n_matched_small_large=int(paired.sum()),
                  small_rf_theta_counts={str(t): sum(r["small_rf_theta_target"] == t for r in rows)
                                         for t in (1e-14, 1e-12)},
                  source_locks_sha256={"large": digest, "ref022": baseline_digest,
                                       "small_theta14": strict_digest, "small_theta12": other_digest},
                  input_sha256=stat.checksum(snapshot), sample_csv_sha256=stat.checksum(ROOT / "sample.csv"))
    stat.write_json(source_manifest, source)
    return source


def fit_at_window(logs, distances, indices, ref, rep, lower, cut):
    keep = (distances > lower + 1e-12) & (distances <= UPPER + 1e-12)
    z = distances[keep]
    assert len(z) >= 4 and z[0] > 2 * RADII[list(indices)].max()
    assert logs["valid"][np.ix_(indices, [rep], np.flatnonzero(keep))].all()
    others = [idx for idx in indices if idx != ref]
    center = logs["mean"][:, rep][:, keep]
    replicas = logs["replicas"][:, :, rep][:, :, keep]
    values = center[others] - center[ref]
    draws = replicas[:, others] - replicas[:, ref:ref+1]
    result, detail = fit.two_stage(values, draws, z, RADII, others, ref,
                                    stat.jackknife_covariance, cut,
                                    compare_h3=lower in (PRIMARY, H3_LOWER))
    result.update(z_min_fm=z[0], z_max_fm=z[-1], nlengths=len(z),
                  nconf=logs["Ncfg_used"], nblocks=logs["Nblocks"])
    if result["status"] == "identifiable":
        result.update(delta_m=result["A"]/np.sqrt(8), delta_m_sd=result["A_sd"]/np.sqrt(8),
                      both_stages_pass=min(result["stage1_Q_min"], result["flow_Q"]) >= QMIN)
        detail.update(z=z, values=values, draws=draws, radii=RADII[others],
                      errors=np.sqrt(np.diag(stat.jackknife_covariance(
                          draws.reshape(len(draws), -1)))).reshape(values.shape))
    return result, detail


def fit_all(ids, z, raw, paired):
    rows, panels, arrays, slopes = [], {}, {}, []
    for sample, mask in (("large", np.ones(len(ids), dtype=bool)), ("matched", paired)):
        for block, cut in ((1, CUT), (1, 1e-6), (2, CUT)):
            logs = stat.log_statistics(raw[mask], ids[mask], block)
            nominal = (block, cut) == (1, CUT)
            for band, (radii, references) in FLOW_SETS.items():
                if sample == "large" and radii[0] < 0.22:
                    continue
                indices = tuple(np.searchsorted(RADII, radii))
                for lower in (LOWERS if nominal else (PRIMARY, H3_LOWER)):
                    for reference in references:
                        ref = int(np.searchsorted(RADII, reference))
                        for j, rep in enumerate(REPS):
                            result, detail = fit_at_window(logs, z, indices, ref, j, lower, cut)
                            key = f"{sample}_{rep}_{band}_{reference:.2f}_{lower:.2f}_b{block}_c{cut:g}"
                            row = dict(sample=sample, representation=rep, flow_set_fm=band, radii_fm=radii,
                                       ref_fm=reference, z_lower_exclusive_fm=lower, z_upper_inclusive_fm=UPPER,
                                       block_size=block, relative_cut=cut, fit_key=key, **result)
                            rows.append(row)
                            if result["status"] != "identifiable":
                                continue
                            arrays[key] = detail["coeff_draws"]
                            if "H3_draws" in detail:
                                arrays[key + "_H3"] = detail["H3_draws"]
                            if nominal:
                                panels[sample, rep, band, reference, lower] = (row, detail)
                                for i, stage in enumerate(detail["stage1"]):
                                    slopes.append(dict(fit_key=key, rf_fm=detail["radii"][i],
                                                       delta_inverse_rf_per_fm=detail["x"][i],
                                                       slope_per_fm=stage["d"], slope_sd=stage["d_error"],
                                                       intercept=stage["parameters"][1], chi2_dof=stage["chi2_dof"],
                                                       Q=stage["Q"], dof=stage["dof"], pair_A=stage["d"]/detail["x"][i],
                                                       pair_A_sd=stage["d_error"]/abs(detail["x"][i])))
    return rows, panels, arrays, slopes


def paired_shifts(rows, arrays):
    comparisons = (
        ("large", "0.22-0.30", 0.22, "0.22-0.30", 0.30),
        ("large", "0.22-0.30", 0.30, "0.24-0.30", 0.30),
        ("large", "0.22-0.30", 0.30, "0.26-0.30", 0.30),
        ("matched", "0.12-0.22", 0.22, "0.22-0.30", 0.22),
        ("matched", "0.14-0.22", 0.22, "0.22-0.30", 0.22),
        ("matched", "0.22-0.30", 0.22, "0.22-0.30", 0.30),
    )
    index = {(r["sample"], r["representation"], r["flow_set_fm"], r["ref_fm"],
              r["z_lower_exclusive_fm"], r["block_size"], r["relative_cut"]): r
             for r in rows if r["status"] == "identifiable"}
    shifts = []
    for sample, from_set, from_ref, to_set, to_ref in comparisons:
        for rep in REPS:
            for lower in LOWERS:
                for block, cut in ((1, CUT), (1, 1e-6), (2, CUT)):
                    before = index.get((sample, rep, from_set, from_ref, lower, block, cut))
                    after = index.get((sample, rep, to_set, to_ref, lower, block, cut))
                    if before is None or after is None:
                        continue
                    base = arrays[before["fit_key"]]
                    draw = arrays[after["fit_key"]] - base
                    shift = after["A"] - before["A"]
                    shifts.append(dict(
                        sample=sample, representation=rep, from_flow_set_fm=from_set, from_ref_fm=from_ref,
                        to_flow_set_fm=to_set, to_ref_fm=to_ref, z_lower_exclusive_fm=lower,
                        block_size=block, relative_cut=cut, nconf=before["nconf"], nblocks=before["nblocks"],
                        from_A=before["A"], to_A=after["A"], percent_change=100*shift/before["A"],
                        percent_paired_sd=fit.error(100*draw/base, stat.jackknife_covariance),
                        **fit.paired_delta(shift, draw, stat.jackknife_covariance)))
    return shifts


def main():
    from figures import draw

    fit.check_implementation()
    source = freeze_input()
    print("Snapshot:", source["snapshot_at"], "large =", source["n_large_sample"],
          "matched =", source["n_matched_small_large"], flush=True)
    with np.load(ROOT / "input.npz", allow_pickle=False) as saved:
        ids, z, raw, paired = (saved[k] for k in ("conf_ids", "z_fm", "L", "matched_small_radii"))
        np.testing.assert_array_equal(saved["radii_fm"], RADII)
    rows, panels, arrays, slopes = fit_all(ids, z, raw, paired)
    shifts = paired_shifts(rows, arrays)
    assert rows and slopes and shifts
    stat.write_csv(ROOT / "coefficients.csv", rows)
    stat.write_csv(ROOT / "paired_shifts.csv", shifts)
    stat.write_csv(ROOT / "length_slopes.csv", slopes)
    np.savez_compressed(ROOT / "fit_samples.npz", **arrays)
    draw(panels, source, ROOT/"fit_diagnostics.pdf", LOWERS, PRIMARY, H3_LOWER, UPPER)
    outputs = ("coefficients.csv", "paired_shifts.csv", "length_slopes.csv",
               "fit_samples.npz", "fit_diagnostics.pdf")
    stat.write_json(ROOT / "manifest.json", dict(
        fit_completed_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        input_manifest_sha256=stat.checksum(ROOT/"input_manifest.json"),
        flow_sets=FLOW_SETS, z_lower_exclusive_fm=LOWERS, upper_fm=UPPER,
        primary_lower_fm=PRIMARY, h3_comparison_lower_fm=H3_LOWER,
        covariance_cut=CUT, block_size=1, fit_quality_min=QMIN,
        source_sha256={str(path): stat.checksum(path)
                       for path in (Path(__file__), ROOT/"figures.py", FIT_SCRIPT, Path(stat.__file__))},
        output_sha256={name: stat.checksum(ROOT/name) for name in outputs}))
    print(f"Wrote {len(rows)} fit rows and {len(shifts)} paired comparisons.", flush=True)


if __name__ == "__main__":
    main()
