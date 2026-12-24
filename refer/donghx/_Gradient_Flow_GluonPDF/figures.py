"""Plots of the H48P32 fits, saved together for comparison."""

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

REPS = (("fundamental", "F"), ("adjoint", "A"))


def save(pdf, fig, axes, title):
    for axis in axes.flat:
        axis.grid(alpha=0.22)
        axis.set_axisbelow(True)
    fig.suptitle(title)
    pdf.savefig(fig)
    plt.close(fig)


def trend(axes, x, rows, symbol, label, color, style="o-"):
    axes[0].errorbar(x, [r["A"] for r in rows], [r["A_sd"] for r in rows],
                     fmt=style, color=color, capsize=2.6, label=label)
    axes[0].set_ylabel(fr"$A_{symbol}$")
    for ax, field, title in zip(axes[1:],
                                ("stage1_chi2_dof_max", "flow_chi2_dof"),
                                ("Max length-fit", "Flow-fit")):
        ax.plot(x, [r[field] for r in rows], style, color=color)
        ax.set(yscale="log", ylabel=title + r" $\chi^2/\mathrm{dof}$")


def reference_figure(pdf, panels, count, primary, later, upper):
    fig, axes = plt.subplots(3, 2, figsize=(10.8, 8.6), sharex=True, layout="constrained")
    refs = (0.22, 0.24, 0.26, 0.28, 0.30)
    for col, (rep, symbol) in enumerate(REPS):
        for lower, style, color in ((primary, "o-", "#205789"), (later, "s--", "#bb5b24")):
            rows = [panels["large", rep, "0.22-0.30", ref, lower][0] for ref in refs]
            trend(axes[:, col], refs, rows, symbol,
                  fr"$ {lower:.2f}<|z|\leq{upper:.2f}$ fm", color, style)
        axes[0, col].set_title(rep.capitalize())
        axes[0, col].legend(fontsize=9)
        axes[2, col].set(xlabel=r"$r_{f,\mathrm{ref}}$ [fm]", xticks=refs)
    save(pdf, fig, axes, f"H48P32 · {count} configurations · five flow radii from 0.22 to 0.30 fm")


def window_figure(pdf, panels, sample, count, lowers, cases):
    fig, axes = plt.subplots(3, 2, figsize=(11.2, 8.8), sharex=True, layout="constrained")
    for col, (rep, symbol) in enumerate(REPS):
        for band, reference, color, style in cases:
            rows = [panels[sample, rep, band, reference, lower][0] for lower in lowers]
            label = fr"{band} fm, $r_{{f,\mathrm{{ref}}}}={reference:.2f}$ fm"
            trend(axes[:, col], [r["z_min_fm"] for r in rows], rows, symbol, label, color, style)
        axes[0, col].set_title(rep.capitalize())
        axes[0, col].legend(fontsize=9)
        axes[2, col].set_xlabel(r"First fitted $|z|$ [fm]")
    z_max = rows[0]["z_max_fm"]
    save(pdf, fig, axes, fr"H48P32 · {count} configurations · last fitted $|z|={z_max:.4f}$ fm")


def two_stage_figure(pdf, panels, sample, band, reference, lower):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), layout="constrained")
    for i, (rep, symbol) in enumerate(REPS):
        row, detail = panels[sample, rep, band, reference, lower]
        ax_z, ax_rf = axes[i]
        z = detail["z"]
        for j, (radius, stage) in enumerate(zip(detail["radii"], detail["stage1"])):
            color = f"C{j}"
            ax_z.errorbar(z, detail["values"][j], detail["errors"][j], fmt="o", ms=3.4, capsize=2,
                          color=color, label=f"{radius:.2f} fm")
            ax_z.plot(z, stage["parameters"][1] - z*stage["d"], color=color)
            ax_rf.errorbar(detail["x"][j], detail["slope"][j], np.sqrt(detail["slope_cov"][j, j]),
                           fmt="o", color=color, capsize=3)
        x = np.linspace(min(0., min(detail["x"])), max(0., max(detail["x"])), 120)
        ax_rf.plot(x, row["A"]*x, color=".2", label=fr"$A_{symbol}={row['A']:.5f}\pm{row['A_sd']:.5f}$")
        ax_rf.legend(fontsize=9)
        ax_z.legend(ncol=2, fontsize=8)
        ax_z.set(xlabel=r"$|z|$ [fm]", ylabel=fr"$D_{symbol}$",
                 title=fr"{rep.capitalize()} · Max $\chi^2/\mathrm{{dof}}={row['stage1_chi2_dof_max']:.2g}$")
        ax_rf.set(xlabel=r"$1/r_f-1/r_{f,\rm ref}$ [fm$^{-1}$]", ylabel=r"$\Delta m$ [fm$^{-1}$]",
                  title=fr"Flow fit · $\chi^2/\mathrm{{dof}}={row['flow_chi2_dof']:.2g}$")
    save(pdf, fig, axes,
         fr"H48P32 · {row['nconf']} configurations · $r_f$ {band} fm, ref {reference:.2f} fm"
         + "\n" + fr"$ {lower:.2f}<|z|\leq{row['z_upper_inclusive_fm']:.2f}$ fm")


def local_slopes_figure(pdf, panels, lower, primary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharex=True, layout="constrained")
    for axis, (rep, symbol) in zip(axes, REPS):
        row, detail = panels["large", rep, "0.22-0.30", 0.30, lower]
        z = detail["z"]
        midpoint = (z[1:] + z[:-1])/2
        for j, radius in enumerate(detail["radii"]):
            denominator = np.diff(z) * detail["x"][j]
            values = -np.diff(detail["values"][j])/denominator
            draws = -np.diff(detail["draws"][:, j], axis=1)/denominator
            sigma = np.std(draws, axis=0)*np.sqrt(len(draws)-1)
            offset = (j - (len(detail["radii"])-1)/2)*0.0025
            axis.errorbar(midpoint + offset, values, sigma, marker="o", linestyle="None",
                          ms=4, capsize=2.5, label=f"{radius:.2f} fm")
        central = panels["large", rep, "0.22-0.30", 0.30, primary][0]["A"]
        axis.axhline(central, color=".3", linestyle="--", linewidth=1, label="Two-stage fit")
        axis.set(title=rep.capitalize(), xlabel=r"Segment midpoint $|z|$ [fm]",
                 ylabel=fr"Local $A_{symbol}$")
        axis.legend(fontsize=8)
    save(pdf, fig, axes,
         fr"H48P32 · {row['nconf']} configurations · $r_{{f,\rm ref}}=0.30$ fm")


def draw(panels, source, output, lowers, primary, later, upper):
    plt.rcParams.update({"font.size": 10.5, "pdf.fonttype": 42})
    with PdfPages(output) as pdf:
        reference_figure(pdf, panels, source["n_large_sample"], primary, later, upper)
        window_figure(pdf, panels, "matched", source["n_matched_small_large"], lowers, (
            ("0.12-0.22", 0.22, "#8b2e44", "o--"),
            ("0.22-0.30", 0.22, "#26734d", "s-"),
            ("0.22-0.30", 0.30, "#205789", "d-."),
        ))
        window_figure(pdf, panels, "large", source["n_large_sample"], lowers, (
            ("0.22-0.30", 0.30, "#205789", "o-"),
            ("0.24-0.30", 0.30, "#26734d", "s--"),
            ("0.26-0.30", 0.30, "#bb5b24", "d-."),
        ))
        two_stage_figure(pdf, panels, "large", "0.24-0.30", 0.30, later)
        for sample, band, ref in (("matched", "0.12-0.22", 0.22),
                                  ("matched", "0.22-0.30", 0.22),
                                  ("large", "0.22-0.30", 0.30)):
            two_stage_figure(pdf, panels, sample, band, ref, primary)
        local_slopes_figure(pdf, panels, lowers[0], primary)
