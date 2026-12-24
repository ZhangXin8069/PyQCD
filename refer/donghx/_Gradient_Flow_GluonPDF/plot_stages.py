"""Plot the shared T and T-S stages using the saved NNLO endpoint branch."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MPLCONFIGDIR", "/tmp/donghx_ts_stage_mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/donghx_ts_stage_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

OUT = Path(__file__).resolve().parent
WORK = OUT.parent
LIMITS = WORK / "gluon_gf_T_TS_zero_flow_m0_20261213"
NATIVE_T = WORK / "gluon_gf_TU_z0_normalized_C24adjoint_continuum_20261207"
RELATIVE = WORK / "gluon_gf_TU_common_Pz_lambda_20261208/relative_T_TS_20261211"
MASS = WORK / "gluon_gf_T_TS_m0_windows_20261213"
LRR = RELATIVE / "RGR_LRR_20261213"
ENSEMBLES = ("C24P29", "F32P30", "H48P32")
OPERATORS = ("T", "T−S")
COLOR = ("#2166ac", "#b2182b")
MARKER = ("o", "s")
DX = 0.004
HBARC = 0.1973269804
NNLO = "NNLO_endpoint"
STAGES = (
    "01_normalized_bare.pdf", "02_line_subtracted.pdf", "03_continuum.pdf",
    "04_NNLO_GF_matching.pdf", "05_zero_flow.pdf", "06_mass_corrections.pdf",
)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(path, root, key, inputs):
    receipt = root / "complete.json"
    recorded = json.loads(receipt.read_text())[key]
    checksum = sha(path)
    assert checksum == recorded[str(path.relative_to(root))], path
    inputs[str(path.relative_to(WORK))] = checksum
    return np.load(path, allow_pickle=False)


def points(ax, z, y, sd, *, color, marker, label, offset, filled=True, failed=None):
    x = z + offset
    ax.errorbar(x, y, yerr=sd, fmt=marker, ms=3.6, linestyle="none",
                mfc=color if filled else "white", mec=color, color=color,
                elinewidth=.8, capsize=1.9, alpha=.94, label=label)
    if failed is not None and np.any(failed):
        ax.plot(x[failed], y[failed], marker="x", ls="none", color="#181818",
                ms=3.6, mew=.8, label=r"$Q<0.01$")


def finish(pdf, fig, axes, title, note):
    handles = {}
    for ax in axes:
        labels = ax.get_legend_handles_labels()
        handles.update(zip(labels[1], labels[0]))
    fig.suptitle(title, fontsize=14)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center",
               ncols=min(5, len(handles)), frameon=False, fontsize=9,
               title=note, title_fontsize=8)
    pdf.savefig(fig)
    plt.close(fig)


def panel(ax, title, ylabel):
    ax.axhline(0, color=".55", lw=.7, zorder=0)
    ax.set(title=title, xlabel=r"$|z|$ [fm]", ylabel=ylabel)
    ax.grid(alpha=.20)
    ax.set_axisbelow(True)


def overlay(ax, z, centers, errors, quality=None):
    for op, label in enumerate(OPERATORS):
        failed = None if quality is None else quality[op] < .01
        points(ax, z, centers[op], errors[op], color=COLOR[op], marker=MARKER[op],
               offset=(2 * op - 1) * DX, label=label, failed=failed)


def native_stages(radii, inputs, line_coeff):
    ts_hashes = json.loads((RELATIVE / "provenance.json").read_text())["sha256"]
    native_path = NATIVE_T / "finite_flow.npz"
    with verified(native_path, NATIVE_T, "artifact_sha256", inputs) as native, \
            PdfPages(OUT / STAGES[0]) as bare_pdf, PdfPages(OUT / STAGES[1]) as line_pdf:
        modes = native["momenta"]
        np.testing.assert_allclose(native["A_A"], line_coeff)
        for ensemble in ENSEMBLES:
            t_bare, t_line, z, momentum = (
                native[f"{ensemble}_{key}"] for key in ("bare", "line", "z", "actual")
            )
            for radius in radii:
                idx, = np.flatnonzero(np.isclose(native["rf_fm"], radius, rtol=0, atol=1e-13))
                path = RELATIVE / ensemble / f"flow{idx:02}.npz"
                checksum = sha(path)
                assert checksum == ts_hashes[str(path)], path
                inputs[str(path.relative_to(WORK))] = checksum
                with np.load(path, allow_pickle=False) as d:
                    np.testing.assert_array_equal(d["modes"], modes)
                    np.testing.assert_allclose(d["z_fm"], z, rtol=0, atol=1e-13)
                    np.testing.assert_allclose(d["rf_fm"], radius, rtol=0, atol=1e-13)
                    ts = d["H"]
                line_factor = np.exp(line_coeff * z / radius)
                np.testing.assert_allclose(t_line[:, idx], t_bare[:, idx] * line_factor,
                                           rtol=2e-14, atol=2e-14)
                for pdf, samples, stage in (
                    (bare_pdf, np.stack((t_bare[:, idx], ts)), "01  Locally normalized bare"),
                    (line_pdf, np.stack((t_line[:, idx], ts * line_factor)), "02  Adjoint line subtraction"),
                ):
                    np.testing.assert_array_equal(samples[..., 0], 1.)
                    sd = samples[:, 1:].std(axis=1, ddof=1)
                    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.4), layout="constrained")
                    axes.flat[-1].set_visible(False)
                    for i, ax in enumerate(axes.flat[:-1]):
                        overlay(ax, z[1:], samples[:, 0, i, 1:], sd[:, i, 1:])
                        ax.plot(0., 1., "D", color=".27", ms=3.3, label=r"Local point $H(0)=1$")
                        panel(ax, fr"$n_z={modes[i]}$, $P_z={momentum[i]:.3f}$ GeV", r"$H(z)$")
                    title = fr"{stage}   |   {ensemble}   |   $r_f={radius:.5f}$ fm"
                    finish(pdf, fig, axes.flat[:-1], title, "Native z and momentum   ·   Horizontal offsets are for display")


def limit_stages(inputs):
    path = LIMITS / "zero_flow_T_TS.npz"
    receipt = json.loads((LIMITS / "complete.json").read_text())
    with verified(path, LIMITS, "output_sha256", inputs) as d:
        np.testing.assert_array_equal(d["operators"], ["T", "T-S"])
        nnlo = list(d["schemes"]).index(NNLO)
        z, pz, radii = (d[key] for key in ("z_fm", "Pz_GeV", "rf_fm"))
        cont, cont_q = (d[key] for key in ("continuum", "continuum_Q"))
        error = np.sqrt(d["continuum_bootstrap_blocks"].var(axis=2, ddof=1).sum(axis=1))
        endpoint = d["gf_factor"][nnlo, None, :, None, None]
        center = d["parameters"][:, nnlo, ..., 0]
        sd = d["stat_sd"][:, nnlo, ..., 0]
        quality = d["Q"][:, nnlo]
        boot = d["paired_replicas"][:, nnlo]
        np.testing.assert_allclose(boot.mean(axis=1), center, atol=2e-12, rtol=2e-12)
    for filename, values, errors, stage, note in (
        (STAGES[2], cont, error, r"03  Continuum limit at finite flow", r"Crosses mark $a^2$ fits with $Q<0.01$"),
        (STAGES[3], cont * endpoint, error * abs(endpoint), "04  NNLO GF matching",
         r"Nonlocal numerator endpoint conversion   ·   Crosses mark $a^2$ fits with $Q<0.01$"),
    ):
        with PdfPages(OUT / filename) as pdf:
            for f, radius in enumerate(radii):
                fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), layout="constrained")
                for i, ax in enumerate(axes.flat):
                    overlay(ax, z, values[:, f, i], errors[:, f, i], cont_q[:, f, i])
                    panel(ax, fr"$P_z={pz[i]:g}$ GeV", r"$H(z)$")
                title = fr"{stage}   |   $r_f={radius:.5f}$ fm"
                finish(pdf, fig, axes.flat, title, note)
    with PdfPages(OUT / STAGES[4]) as pdf:
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), layout="constrained")
        for i, ax in enumerate(axes.flat):
            overlay(ax, z, center[:, i], sd[:, i], quality[:, i])
            panel(ax, fr"$P_z={pz[i]:g}$ GeV", r"$H_0(z)$")
        finish(pdf, fig, axes.flat, "05  Zero flow after NNLO GF matching",
               r"Correlated linear fit in $t_f$ with five radii   ·   Crosses mark zero-flow fits with $Q<0.01$")
    return z, pz, radii, center, boot, receipt["A_A"]


def mass_axes(pz):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 5.1), layout="constrained")
    for ax, p in zip(axes, pz):
        panel(ax, fr"$P_z={p:g}$ GeV", r"$H(z)$")
        scale = p / HBARC
        top = ax.secondary_xaxis("top", functions=(lambda z, s=scale: z*s,
                                                   lambda lam, s=scale: lam/s))
        top.set_xlabel(r"$\lambda$")
    return fig, axes


def mass_label(label, mass, error, quality):
    q = f"={quality:.2g}" if quality else r"<10^{-300}"
    return fr"{label}  $m_0={mass:+.3f}\pm{error:.3f}$ GeV, $Q{q}$"


def fixed_order_mass(pdf, z, pz, before, inputs):
    for model, model_title in (("single_m0", "m₀ fit, b=0"),
                               ("double_m0_only", "m₀ and b fit, mass factor only")):
        for suffix, window in (("z05_to_030", "0.05–0.30"), ("z10_to_030", "0.10–0.30")):
            path = MASS / f"{model}_{suffix}/01_mass_corrected.npz"
            with verified(path, MASS, "output_sha256", inputs) as d:
                nnlo = list(d["gf_orders"]).index(NNLO)
                np.testing.assert_array_equal(d["operators"], ["T", "T-S"])
                np.testing.assert_allclose(d["z_fm"], z)
                np.testing.assert_allclose(d["Pz_GeV"], pz)
                np.testing.assert_allclose(d["before"][:, nnlo], before, atol=3e-13, rtol=1e-12)
                after = d["after"][:, nnlo]
                m0 = d["m0_GeV"][:, nnlo]
                m_sd = d["m0_bootstrap"][:, nnlo].std(axis=1, ddof=1)
                q = d["m0_fit_Q"][:, nnlo]
                np.testing.assert_allclose(after, before * d["correction_factor"][:, nnlo],
                                           rtol=2e-14, atol=2e-14)
            err = before[:, 1:].std(axis=1, ddof=1)
            after_err = after[:, 1:].std(axis=1, ddof=1)
            fig, axes = mass_axes(pz)
            for i, ax in enumerate(axes):
                for op, label in enumerate(OPERATORS):
                    points(ax, z, before[op, 0, i], err[op, i], color=COLOR[op],
                           marker=MARKER[op], offset=DX * (-2 + op), filled=False,
                           label=f"{label} before")
                    points(ax, z, after[op, 0, i], after_err[op, i], color=COLOR[op],
                           marker=MARKER[op], offset=DX * (1 + op),
                           label=mass_label(label, m0[op], m_sd[op], q[op]))
            finish(pdf, fig, axes, f"06  {model_title}   |   {window} fm   |   NNLO GF",
                   r"One-loop short-distance reference   ·   Mass fit at $P_z=0$")


def resummed_mass(pdf, z, pz, before, inputs):
    path = LRR / "rgr_lrr_ts.npz"
    with verified(path, LRR, "output_sha256", inputs) as d:
        np.testing.assert_allclose(d["z_fm"], z)
        np.testing.assert_allclose(d["Pz_GeV"][1:], pz)
        nnlo = list(d["GF_orders"]).index(NNLO)
        np.testing.assert_allclose(d["zero_flow_samples"][nnlo, :, 1:], before,
                                   atol=3e-13, rtol=1e-12)
        ci, = np.flatnonzero(np.isclose(d["scale_c"], 1.))
        target_grid = d["coefficient_grid"][ci, 1:]
        p0 = d["zero_flow_samples"][nnlo, :, 0]
        saved_windows = d["primary_windows"]
        saved_mass = d["primary_m0_samples"][:, :, nnlo]
    spec = importlib.util.spec_from_file_location("ts_rgr_lrr", LRR / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    inputs[str(Path(module.__file__).relative_to(WORK))] = sha(Path(module.__file__))
    for window in ((.05, .15), (.15, .30), (.05, .30), (.10, .30)):
        fig, axes = mass_axes(pz)
        for i, ax in enumerate(axes):
            points(ax, z, before[0, i], before[1:, i].std(axis=0, ddof=1),
                   color=COLOR[1], marker="s", label="T−S before", filled=False, offset=-2*DX)
        for j, (label, color, marker) in enumerate(
            (("RGR", "#187e81", "^"), ("RGR+LRR", "#773a92", "o"))
        ):
            result = module.fit_window(p0, target_grid[j], window)
            mass = np.r_[result["beta"][1], result["bootstrap_beta"][:, 1]]
            match = np.flatnonzero(np.all(np.isclose(saved_windows, window), axis=1))
            if match.size:
                np.testing.assert_allclose(mass, saved_mass[j, match.item()], atol=2e-13, rtol=2e-12)
            after = before * np.exp(-mass[:, None, None] * z / HBARC)
            for i, ax in enumerate(axes):
                points(ax, z, after[0, i], after[1:, i].std(axis=0, ddof=1),
                       color=color, marker=marker, offset=j*DX,
                       label=mass_label(label, mass[0], mass[1:].std(ddof=1), result["Q"]))
        title = f"06  T−S RGR and RGR+LRR   |   {window[0]:.2f}–{window[1]:.2f} fm   |   NNLO GF"
        finish(pdf, fig, axes, title, r"Central matching scale $c=1$   ·   Mass factor only")


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    inputs = {}
    z, pz, radii, center, boot, line_coeff = limit_stages(inputs)
    native_stages(radii, inputs, line_coeff)
    before = np.concatenate((center[:, None, 1:], boot[:, :, 1:]), axis=1)
    with PdfPages(OUT / STAGES[5]) as pdf:
        fixed_order_mass(pdf, z, pz[1:], before, inputs)
        resummed_mass(pdf, z, pz[1:], before[1], inputs)
    combined = "all_stages_T_TS_NNLO.pdf"
    subprocess.run(["pdfunite", *STAGES, combined], cwd=OUT, check=True)
    pages = {}
    expected_pages = (15, 15, 5, 5, 1, 8, 49)
    for name, expected in zip((*STAGES, combined), expected_pages):
        info = subprocess.check_output(["pdfinfo", str(OUT / name)], text=True)
        pages[name] = int(next(line.split()[-1] for line in info.splitlines()
                               if line.startswith("Pages:")))
        assert pages[name] == expected, (name, pages[name])
    (OUT / "complete.json").write_text(json.dumps({
        "GF_order": NNLO, "two_series_offset_fm": [-DX, DX],
        "rf_fm": radii.tolist(), "inputs_sha256": inputs, "pdf_pages": pages,
        "pdf_sha256": {name: sha(OUT / name) for name in pages},
    }, indent=2) + "\n")
    print("Verified PDF pages", pages, flush=True)


if __name__ == "__main__":
    main()
