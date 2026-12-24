"""Compare the frozen large-radius H48P32 fits with linear_devergence.md."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
SMALL = WORK / "wilson_line_Fig4_reference_scan_five_ensembles_20261218"
SHORT = WORK / "documentation_updates/linear_devergence_20261217"
H3 = WORK / "wilson_line_H3_common_flow_20261217"
ENSEMBLES = ("C24P29", "C48P14", "E32P29", "F32P30", "H48P32")
REPS = ("fundamental", "adjoint")


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def one(rows, **criteria):
    selected = [row for row in rows if all(row.get(key) == str(value) for key, value in criteria.items())]
    assert len(selected) == 1, criteria
    return selected[0]


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    source = json.loads((ROOT / "input_manifest.json").read_bytes())
    for name, expected in manifest["output_sha256"].items():
        assert checksum(ROOT / name) == expected, name
    assert checksum(ROOT / "input_manifest.json") == manifest["input_manifest_sha256"]
    assert source["n_large_sample"] == 37 and source["n_matched_small_large"] == 15
    for path in (SMALL, SHORT):
        name = "manifest.json" if path == SMALL else "ref020_manifest.json"
        record = json.loads((path / name).read_bytes())
        file = "coefficients.csv" if path == SMALL else "ref020_coefficients.csv"
        assert checksum(path / file) == record["output_sha256"][file]

    old = table(SMALL / "coefficients.csv")
    large = table(ROOT / "coefficients.csv")
    short = table(SHORT / "ref020_coefficients.csv")
    h3 = table(H3 / "coefficients.csv")

    def new(rep, lower, sample="large", band="0.24-0.30", ref="0.3"):
        return one(large, sample=sample, representation=rep, z_lower_exclusive_fm=lower,
                   flow_set_fm=band, ref_fm=ref, block_size="1", relative_cut="1e-08")

    data, export, paired = {}, [], []
    for rep in REPS:
        for ensemble in ENSEMBLES:
            row = one(old, ensemble=ensemble, representation=rep, ref_fm="0.2", window="long")
            data[ensemble, rep] = row
            export.append(dict(source="Document section 12.1", ensemble=ensemble, representation=rep,
                               model="two-stage", nconf=int(row["nconf"]), rf_min_fm=.12, rf_max_fm=.20,
                               reference_rf_fm=.20, z_lower_exclusive_fm=.78,
                               z_min_fm=float(row["z_min_fm"]), z_max_fm=float(row["z_max_fm"]),
                               A=float(row["A"]), A_sd=float(row["A_sd"]),
                               max_length_chi2_dof=float(row["length_chi2_dof_max"]),
                               flow_chi2_dof=float(row["flow_chi2_dof"]), flow_Q=float(row["flow_Q"])))
        row = one(short, ensemble="H48P32", representation=rep)
        export.append(dict(source="Document section 6.3", ensemble="H48P32", representation=rep,
                           model="two-stage", nconf=int(row["nconf"]), rf_min_fm=.12, rf_max_fm=.20,
                           reference_rf_fm=.20, z_lower_exclusive_fm=.40,
                           z_min_fm=float(row["z_min_fm"]), z_max_fm=float(row["z_max_fm"]),
                           A=float(row["A"]), A_sd=float(row["A_sd"]),
                           max_length_chi2_dof=float(row["stage1_chi2_dof_max"]),
                           flow_chi2_dof=float(row["flow_chi2_dof"]), flow_Q=float(row["flow_Q"])))
        row = one(h3, ensemble="H48P32", representation=rep, model="H3", flow_start="3", flow_end="5",
                  z_lower_exclusive_fm="0.78",
                  block_size="1", relative_cut="1e-08")
        export.append(dict(source="Document section 18", ensemble="H48P32", representation=rep,
                           model="H3", nconf=int(row["nconf"]), rf_min_fm=.18, rf_max_fm=.22,
                           reference_rf_fm=.22, z_lower_exclusive_fm=.78,
                           z_min_fm=float(row["z_min_fm"]), z_max_fm=float(row["z_max_fm"]),
                           A=float(row["d"]), A_sd=float(row["d_error"]),
                           joint_chi2_dof=float(row["chi2_dof"]), joint_Q=float(row["Q"])))
        baseline = float(data["H48P32", rep]["A"])
        for lower in ("0.78", "0.9"):
            row = new(rep, lower)
            export.append(dict(source="Large-rf snapshot 2026-12-21", ensemble="H48P32", representation=rep,
                               model="two-stage", nconf=int(row["nconf"]), rf_min_fm=.24, rf_max_fm=.30,
                               reference_rf_fm=.30, z_lower_exclusive_fm=float(lower),
                               z_min_fm=float(row["z_min_fm"]), z_max_fm=float(row["z_max_fm"]),
                               A=float(row["A"]), A_sd=float(row["A_sd"]),
                               max_length_chi2_dof=float(row["stage1_chi2_dof_max"]),
                               flow_chi2_dof=float(row["flow_chi2_dof"]), flow_Q=float(row["flow_Q"]),
                               percent_shift_from_document_H48_long=100*(float(row["A"])/baseline-1)))
        before = new(rep, "0.78", "matched", "0.12-0.20", "0.2")
        after = new(rep, "0.78", "matched")
        with np.load(ROOT / "fit_samples.npz", allow_pickle=False) as replicas:
            x, y = (replicas[row["fit_key"]] for row in (before, after))
            difference = y-x
            sigma = lambda values: float(np.std(values)*np.sqrt(len(values)-1))
            paired.append(dict(representation=rep, nconf=len(x), z_min_fm=float(before["z_min_fm"]),
                               z_max_fm=float(before["z_max_fm"]), old_radii_fm="0.12-0.20",
                               old_ref_fm=.20, old_A=float(before["A"]), old_A_sd=float(before["A_sd"]),
                               new_radii_fm="0.24-0.30", new_ref_fm=.30,
                               new_A=float(after["A"]), new_A_sd=float(after["A_sd"]),
                               paired_A_shift=float(after["A"])-float(before["A"]),
                               paired_shift_sd=sigma(difference),
                               paired_percent_shift=100*(float(after["A"])/float(before["A"])-1),
                               paired_percent_sd=sigma(100*difference/x)))
    write_table(ROOT / "comparison_with_document.csv", export)
    write_table(ROOT / "comparison_paired_15conf.csv", paired)

    plt.rcParams.update({"font.size": 10.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 5.9), sharey=True)
    y = np.arange(len(ENSEMBLES))[::-1]
    colors = ("#24577a", "#b65d25", "#31724e")
    for axis, rep, symbol in zip(axes, REPS, ("F", "A")):
        means = [float(data[ensemble, rep]["A"]) for ensemble in ENSEMBLES]
        errors = [float(data[ensemble, rep]["A_sd"]) for ensemble in ENSEMBLES]
        axis.errorbar(means, y, xerr=errors, fmt="o", color=colors[0], capsize=4, ms=5)
        for lower, offset, marker, color in (("0.78", -.15, "s", colors[1]),
                                              ("0.9", -.32, "D", colors[2])):
            row = new(rep, lower)
            axis.errorbar(float(row["A"]), offset, xerr=float(row["A_sd"]),
                           fmt=marker, color=color, capsize=4, ms=5)
        axis.axhspan(-.55, .45, color=".94", zorder=-1)
        axis.set(yticks=y, yticklabels=ENSEMBLES, ylim=(-.65, 4.5),
                 xlabel=fr"$A_{symbol}$", title=rep.capitalize())
        axis.grid(axis="x", alpha=.25)
        axis.set_axisbelow(True)
    handles = [
        Line2D([], [], color=colors[0], marker="o", linestyle="None",
               label=r"Document §12.1, $r_f=0.12$–$0.20$ fm, $z_{\min}=0.78$ fm"),
        Line2D([], [], color=colors[1], marker="s", linestyle="None",
               label=r"H48P32, $r_f=0.24$–$0.30$ fm, $z_{\min}=0.78$ fm"),
        Line2D([], [], color=colors[2], marker="D", linestyle="None",
               label=r"H48P32, $r_f=0.24$–$0.30$ fm, $z_{\min}=0.90$ fm"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.12), ncol=1, frameon=False, fontsize=9.7)
    fig.suptitle("Wilson-line coefficients from the document and larger flow radii", y=.98)
    fig.text(.5,.018,
             "Document sample sizes 347–1700; H48P32 larger-radius sample 37. Statistical errors only.\n"
             r"All fits use $|z|\leq1.17$ fm. Document two-stage fits have $Q<0.01$; larger-radius fits pass in these windows.",
             ha="center", va="bottom", fontsize=9, linespacing=1.6)
    fig.subplots_adjust(left=.12, right=.98, top=.88, bottom=.34, wspace=.16)
    fig.savefig(ROOT / "comparison_with_document.pdf")
    plt.close(fig)
    print("Saved document comparison figure and the two numerical comparison tables.")
    for row in paired:
        print(row)


if __name__ == "__main__":
    main()
