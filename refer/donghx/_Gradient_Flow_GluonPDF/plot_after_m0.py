"""Compare the paired, single-spacing NNLO zero-flow matrix elements."""

import importlib.util
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
P3 = WORK/'quark_gf_ref70_P3_rf017_m0_20261130'
ALIGN = WORK/'quark_gf_ref70_P45_two_spacing_20261130'/'analyze.py'
FLOW = WORK/'quark_gf_cut2_adjacent_P25_continuum_NNLO_20261126'/'analyze.py'
MOMENTA = (3, 4, 5)
TAUS = (.50, .60, .70, .80)
STEM = 'F32P30_P345_NNLO_after_m0_vs_lambda'


def load_inputs(prior, receipt):
    entries = []
    for tau, radius in zip(TAUS, receipt['radii']['F32P30']):
        folder = prior.F32/'F32P30'/f'tau64_{tau:.2f}'
        marker = prior.load_json(folder/'complete.json')
        assert marker['status'] == 'PASS_NUMERICAL_EXECUTION' and marker['nconf'] == 100
        path = folder/'bare.npz'
        archive = prior.load_archive(path, receipt['inputs_sha256'][str(path)])
        assert marker['output_sha256']['bare.npz'] == prior.INPUTS[str(path)]
        assert float(archive['rf_fm']) == radius and int(archive['nconf']) == 100
        if not entries:
            confs, indices = archive['confs'], archive['boot_indices']
        np.testing.assert_array_equal(archive['confs'], confs)
        np.testing.assert_array_equal(archive['boot_indices'], indices)
        entries.append(prior.selected(archive, [list(archive['pz_n']).index(momentum) for momentum in MOMENTA]))
        for field in (0, 1):
            np.testing.assert_array_equal(entries[-1][field], entries[0][field])
    distance, pz = entries[0][:2]
    bare, replicas, quality, _ = (np.stack([entry[index] for entry in entries]) for index in range(2, 6))
    return distance, pz, bare, replicas, quality, confs, indices


def draw(prior, coordinate, after, errors, eligible, pz, mass):
    plt = prior.plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True)
    colors, markers = ('#0072b2', '#d55e00', '#008464'), ('o', 's', '^')
    for part, (axis, component) in enumerate(zip(axes, (np.real, np.imag))):
        axis.axhline(0, color='.68', lw=.65, zorder=0)
        axis.plot(0, 1-part, marker='D', linestyle='none', color='.23', ms=4)
        for index, (color, marker) in enumerate(zip(colors, markers)):
            values, sigma = component(after[index]), errors[index, :, part]
            valid = np.isfinite(values) & np.isfinite(sigma) & (prior.GRID > 0)
            for filled in (True, False):
                mask = valid & (eligible[index] == filled)
                axis.errorbar(coordinate[index, mask], values[mask], sigma[mask], fmt=marker,
                              linestyle='none', color=color, mfc=color if filled else 'none',
                              ms=4.5, lw=.8, capsize=1.7)
        axis.set(xlabel=r'$\lambda=zP_z/(\hbar c)$', ylabel=('Re', 'Im')[part]+r' $H_{m_0}$',
                 ylim=prior.YLIMS[part], xlim=(-.3, coordinate.max()+.3))
        axis.grid(alpha=.15)
        axis.set_axisbelow(True)
    handles = [plt.Line2D([], [], color=color, marker=marker, mfc='none', linestyle='none',
                          label=fr'$n_z={momentum}$ ($P_z={value:.3f}$ GeV)')
               for color, marker, momentum, value in zip(colors, markers, MOMENTA, pz)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .865), ncol=3, frameon=False)
    fig.suptitle(r'F32P30 | NNLO GF, zero-flow extrapolation | '+fr'$m_0={mass:.4f}$ GeV', y=.98)
    fig.text(.5, .897, r'100 configurations, four $r_f\geq 0.17$ fm | Open: diagnostic only', ha='center')
    fig.tight_layout(rect=(0, 0, 1, .79))
    fig.savefig(ROOT/f'{STEM}.pdf')
    fig.savefig(ROOT/f'{STEM}.png', dpi=220)
    plt.close(fig)


def main():
    spec = importlib.util.spec_from_file_location('ref70_alignment', ALIGN)
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    prior.MOMENTA = MOMENTA
    receipt = prior.load_json(P3/'run_receipt.json')
    flow_fit = prior.imported('ref70_flow_fit', FLOW, receipt['inputs_sha256'][str(FLOW)]).linear_flow_fit
    finite, reference = [prior.load_archive(P3/name, receipt['outputs_sha256'][name])
                         for name in ('F32P30_finite_GF.npz', 'F32P30_NNLO_m0.npz')]
    radius = np.asarray(receipt['radii']['F32P30'])
    np.testing.assert_array_equal(finite['radius_fm'], radius)
    assert tuple(finite['orders']) == ('NLO', 'NNLO') and str(reference['windows'][0]) == 'rfge017'
    distance, pz, bare, replicas, quality, confs, indices = load_inputs(prior, receipt)
    np.testing.assert_allclose(pz[0], reference['pz_GeV'], rtol=0., atol=1.e-13)
    coefficient = receipt['coefficients']['F32P30'][0]
    line_factor = np.exp(coefficient*distance[None, :]/radius[:, None])
    gf_factor = np.broadcast_to(finite['factors'][-1, :, None], (len(radius), len(prior.GRID))).copy()
    gf_factor[:, 0] = 1.
    center = prior.interpolate(distance, bare*line_factor[:, None, :])*gf_factor[:, None, :]
    samples = prior.interpolate(distance, replicas*line_factor[:, None, None, :])
    draws = (samples-samples.mean(axis=1, keepdims=True))*gf_factor[:, None, None, :]
    input_pass = prior.interpolate(distance, quality).all(axis=0)
    time = radius**2/8
    scales = ((prior.SPACING[1]/radius[:, None, None] <= .5) &
              (3*radius[:, None, None] <= prior.GRID[None, None, :]) &
              (np.sqrt(time)[:, None, None]*pz[None, :, None]/prior.HBARC <= .5) &
              (time[:, None, None]*(.341/prior.HBARC)**2 <= .1))
    scale_pass = scales.all(axis=0)

    mass, mass_sd = receipt['m0_GeV'], receipt['m0_sd_GeV']
    assert (mass, mass_sd) == (-.1806, .0015)
    mass_factor = np.exp(mass*prior.GRID/prior.HBARC)
    endpoints = np.exp((mass+mass_sd*np.array([-1., 1.]))[:, None]*prior.GRID/prior.HBARC)
    coordinate = pz[:, None]*prior.GRID[None, :]/prior.HBARC
    shape = (*center.shape[1:], 2)
    before, errors, numerical_pass = np.full(shape, np.nan), np.full(shape, np.nan), np.zeros(shape, bool)
    after_draws = np.full((*shape, indices.shape[0]), np.nan)
    rows = []
    for pindex, momentum in enumerate(MOMENTA):
        for zindex, z_fm in enumerate(prior.GRID):
            for part, component in enumerate((np.real, np.imag)):
                key = (pindex, zindex, part)
                status, fit = 'local_normalization', {}
                if zindex == 0:
                    before[key], errors[key], after_draws[key] = 1.-part, 0., 0.
                else:
                    values = component(center[:, pindex, zindex])
                    deviations = component(draws[:, :, pindex, zindex])[:, None, :]
                    status = 'nonfinite_input'
                    if np.isfinite(values).all() and np.isfinite(deviations).all():
                        try:
                            fit = flow_fit(time, values, deviations)
                        except (AssertionError, np.linalg.LinAlgError):
                            status = 'singular_covariance_or_design'
                        else:
                            status = 'fit_available'
                            before[key] = fit['beta'][0]
                            errors[key] = np.sqrt(fit['covariance'][0, 0])*mass_factor[zindex]
                            after_draws[key] = fit['draws'][0, 0]*mass_factor[zindex]
                            numerical_pass[key] = fit['passed']
                rows.append(dict(n_z=momentum, pz_GeV=pz[pindex], z_fm=z_fm, lambda_value=coordinate[pindex, zindex],
                                 component=('Re', 'Im')[part], before=before[key], after=before[key]*mass_factor[zindex],
                                 sd_after_fixed_m0=errors[key], m0_minus_1sd=before[key]*endpoints[0, zindex],
                                 m0_plus_1sd=before[key]*endpoints[1, zindex], fit_status=status, Q=fit.get('q', np.nan),
                                 rank=fit.get('rank', 0), dof=fit.get('dof', 0), numerical_pass=numerical_pass[key],
                                 input_pass_all=input_pass[pindex, zindex], scale_pass_all=scale_pass[pindex, zindex]))

    eligible = input_pass & scale_pass & numerical_pass.all(axis=-1)
    before_complex = before[..., 0]+1j*before[..., 1]
    after = before_complex*mass_factor
    np.testing.assert_array_equal(after[:, 0], 1.+0j)
    np.testing.assert_allclose(errors, after_draws.std(axis=-1, ddof=1), rtol=0., atol=1.e-12)
    np.testing.assert_array_equal(prior.GRID, reference['z_fm'])
    for result, key in ((before_complex, 'before'), (after, 'after'), (errors, 'after_sd'), (coordinate, 'lambda_value')):
        expected = reference[key] if key == 'lambda_value' else reference[key][0]
        np.testing.assert_allclose(result[0], expected, rtol=0., atol=1.e-12)
    np.testing.assert_array_equal(eligible[0], reference['eligible'][0])

    for row, index in zip(rows, np.ndindex(shape)):
        row['eligible'] = eligible[index[:2]]
    prior.table(ROOT/f'{STEM}.csv', rows)
    np.savez_compressed(ROOT/f'{STEM}.npz', n_z=MOMENTA, pz_GeV=pz, z_fm=prior.GRID, lambda_value=coordinate,
                        rf_fm=radius, before=before_complex, after=after, sd_after_fixed_m0=errors,
                        m0_GeV=mass, m0_sd_GeV=mass_sd, response=endpoints[:, None, :]*before_complex,
                        after_bootstrap_deviations=after_draws, confs=confs, boot_indices=indices,
                        eligible=eligible, numerical_pass=numerical_pass, scale_pass=scale_pass, input_pass=input_pass)
    draw(prior, coordinate, after, errors, eligible, pz, mass)
    report = dict(ensemble='F32P30', a_fm=prior.SPACING[1], nconf=len(confs), nboot=len(indices), rf_fm=radius.tolist(),
                  n_z=MOMENTA, pz_GeV=pz.tolist(), m0_GeV=mass, m0_sd_GeV=mass_sd, m0_source_accepted=False,
                  order='NNLO', alpha_s=receipt['alpha_s'], mu_GeV=receipt['mu_GeV'], line_coefficient=coefficient,
                  svd_relative_cut=1.e-8, p3_reference_agrees=True, continuum_done=False, LaMET_done=False,
                  both_components_numerical_pass=numerical_pass[:, 1:].all(axis=-1).sum(axis=1).tolist(),
                  full_pass=eligible[:, 1:].sum(axis=1).tolist(), inputs_sha256=prior.INPUTS)
    (ROOT/'run_receipt.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Both components pass zero-flow fit:', report['both_components_numerical_pass'], 'out of', len(prior.GRID)-1)
    print('Pass all gates:', report['full_pass'])


if __name__ == '__main__':
    main()
