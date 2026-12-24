"""Ref70 P45: large-flow paired window comparison and two-spacing cross-check."""

from datetime import datetime
import importlib.util
import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
OLD = WORK/'quark_gf_ref70_P45_two_spacing_20261130'
MIN_RF = .17
LARGE_TAU = .90
SEED = 2026113017
NBOOT = 500


def import_prior(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prior = import_prior('previous_two_spacing', OLD/'analyze.py')
fit = prior.imported('bare_ref70', prior.F32/'analyze.py')
fit.PZ = prior.MOMENTA
fit.SIGNED = (4, -4, 5, -5)


def load_reference(ensemble, source, indices):
    entries, radius_list, confs, boot_indices = [], [], None, None
    for tau in prior.TAUS:
        directory = source/ensemble/f'tau64_{tau:.2f}'
        checksum = (prior.load_json(directory/'complete.json')['output_sha256']['bare.npz']
                    if ensemble == 'F32P30' else None)
        data = prior.load_archive(directory/'bare.npz', checksum)
        radius = float(data['rf_fm'])
        if radius < MIN_RF:
            continue
        if confs is None:
            confs, boot_indices = data['confs'], data['boot_indices']
        np.testing.assert_array_equal(confs, data['confs'])
        np.testing.assert_array_equal(boot_indices, data['boot_indices'])
        entries.append(prior.selected(data, indices))
        radius_list.append((float(tau), radius))
    return native(entries, radius_list, confs, boot_indices)


def native(entries, radius_list, confs, indices):
    distance, pz = entries[0][:2]
    for entry in entries:
        np.testing.assert_array_equal(entry[0], distance)
        np.testing.assert_allclose(entry[1], pz, rtol=0., atol=1.e-13)
    tau, radii = np.asarray(radius_list).T
    assert np.all(radii >= MIN_RF) and np.all(np.diff(radii) > 0)
    return dict(distance=distance, pz=pz, tau=tau, radii=radii, confs=confs, boot_indices=indices,
                **{key: np.stack([entry[index] for entry in entries])
                   for index, key in enumerate(('center', 'boot', 'quality', 'boot_quality'), 2)})


def c24_pair_data(full, inventory):
    confs = np.asarray([conf for conf in full['confs'] if conf in inventory[LARGE_TAU]])
    assert len(confs) >= 4
    indices = np.random.default_rng(SEED).integers(0, len(confs), size=(NBOOT, len(confs)))
    sources = {fit.read_json(path)['tau64']: path for path in
               (fit.BASE/'L24x72').glob('tau*/status/bootstrap.json')}
    setting = fit.CFG['ensembles']['L24x72']
    grid = setting['a_fm']*np.arange(setting['nz'])
    anchor = int(np.flatnonzero(grid < .70-1.e-12)[-1])
    valid = fit.time_mask(setting)
    entries, radii = [], []
    for tau in (*full['tau'], LARGE_TAU):
        ledger = []
        if tau == LARGE_TAU:
            rows = [inventory[tau][conf] for conf in confs]
            for row in rows:
                status = Path(row['root'])/'status'/f"task{row['task']}.json"
                marker = prior.load_json(status)
                assert (marker['status'], marker['conf'], marker['manifest_sha256']) == (
                    'PASS', row['conf'], row['manifest_sha256'])
            task = dict(ensemble='C24P29', tau64=tau, rows=rows, confs=confs)
            c3, c2, valid, ledger = fit.load_conf_data(task, setting)
            radius = setting['a_fm']*np.sqrt(8*rows[0]['flow_time_a2'])
        else:
            receipt = prior.load_json(sources[tau])
            assert receipt['status'] == 'PASS'
            source = Path(receipt['projected'])
            assert fit.sha(source) == receipt['projected_sha256']
            prior.INPUTS[str(source)] = receipt['projected_sha256']
            with np.load(source, allow_pickle=False) as pack:
                assert str(pack['axes_c3']) == 'conf,channel,flavor_u_d,sign,signed_momentum,z,tsep,insertion'
                assert str(pack['weight_scheme']) == fit.SCHEME and int(pack['weight_applied_count']) == 1
                np.testing.assert_array_equal(pack['confs'], full['confs'])
                np.testing.assert_array_equal(pack['current_anchors'], setting['currents'])
                np.testing.assert_array_equal(pack['tseps'], fit.TSEPS)
                rows = [list(pack['confs']).index(conf) for conf in confs]
                pick = [list(pack['signed_pz_values']).index(momentum) for momentum in fit.SIGNED]
                c3 = np.take(pack['c3_source_mean'][rows, :1], pick, axis=4)
                c2 = np.take(pack['c2_source_mean'][rows], pick, axis=1)
            c3[..., ~valid] = c2[..., ~valid] = np.nan+1j*np.nan
            radius = setting['a_fm']*np.sqrt(8*receipt['tau'])
            np.testing.assert_allclose(radius, full['radii'][full['tau'] == tau][0], atol=1.e-12, rtol=0.)
        signals, registry = fit.build_signals(c3, c2, indices, fit.SIGNED, fit.PZ, anchor, valid, setting)
        _, normalized, edges, candidates = fit.fit_edges(signals, registry, len(confs), len(grid), anchor)
        out = ROOT/'C24_paired_bare'/f'tau64_{tau:.2f}'
        out.mkdir(parents=True, exist_ok=True)
        for name, records in (('edges', edges), ('candidates', candidates), ('raw_hashes', ledger)):
            if records:
                prior.table(out/f'{name}.csv', records)
        entry = (grid, full['pz'], *(normalized[key] for key in ('M_selected', 'M_boot_selected',
                                                                'quality_accepted', 'replica_quality')))
        entries.append(entry)
        radii.append((tau, radius))
        print('C24 paired bare', tau, radius, len(confs), flush=True)
    return native(entries, radii, confs, indices)


def subtract(label, data, coefficient):
    factor = np.exp(coefficient*data['distance'][None, :]/data['radii'][:, None])
    data['sub'] = data['center']*factor[:, None, :]
    data['sub_boot'] = data['boot']*factor[:, None, None, :]
    prior.matrix_book(ROOT/f'01_{label}_bare_subtraction.pdf', ('Locally normalized bare', 'Line subtracted'),
                      data['radii'], data['distance'], np.stack((data['center'], data['sub'])),
                      np.stack([prior.component_sd(data[key]) for key in ('boot', 'sub_boot')]),
                      np.stack((data['quality'], data['quality'])), f"{label} ({len(data['confs'])} conf)",
                      'filled: bare input passes')
    np.savez_compressed(ROOT/f'{label}_native.npz', **data, coefficient=coefficient)


def sd(blocks):
    return np.sqrt(np.sum([prior.component_sd(block)**2 for block in blocks], axis=0))


def fit_book(path, scans, title, x_label):
    colors = prior.plt.get_cmap('tab10').colors
    with prior.PdfPages(path) as pdf:
        for pindex, momentum in enumerate(prior.MOMENTA):
            figure, axes = prior.plt.subplots(2, 4, figsize=(12, 5.5))
            for index, distance in enumerate((.15, .30, .45, .65)):
                zindex = int(round(distance/.05))
                for part, component in enumerate((np.real, np.imag)):
                    axis = axes[part, index]
                    axis.axhline(0, color='.75', lw=.6)
                    for series_index, (label, x, centers, errors, good, bounds, curves) in enumerate(scans):
                        color = colors[series_index]
                        prior.series(axis, x, component(centers[:, pindex, zindex]),
                                     errors[:, pindex, zindex, part], good[:, pindex, zindex], color)
                        axis.plot(bounds, curves[:, pindex, zindex, part], color=color, ls='--', lw=.9)
                    axis.set_title(f'$z={distance:.2f}$ fm' if part == 0 else '')
                    axis.set(xlabel=x_label, ylabel=('Re','Im')[part])
            handles = [prior.plt.Line2D([], [], color=colors[i], ls='--', label=scan[0])
                       for i, scan in enumerate(scans)]
            figure.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .92), ncol=len(scans), frameon=False)
            figure.suptitle(f'$n_z={momentum}$ | {title}')
            figure.tight_layout(rect=(0, 0, 1, .86))
            pdf.savefig(figure)
            prior.plt.close(figure)


def run_flow(label, radii, center, blocks, quality, scales, factors, flow_fit, windows):
    times = radii**2/8
    conversion = np.broadcast_to(factors[:, :, None, None], (2, len(times), 1, len(prior.GRID))).copy()
    conversion[..., 0] = 1.
    matched = center*conversion
    matched_sd = sd(blocks)[None]*np.abs(conversion[..., None])
    prior.matrix_book(ROOT/f'03_{label}_GF.pdf', ('Line subtracted', 'NLO GF conversion', 'NNLO GF conversion'),
                      radii, prior.GRID, np.concatenate((center[None], matched)),
                      np.concatenate((sd(blocks)[None], matched_sd)), np.broadcast_to(quality, (3,*quality.shape)),
                      label, 'filled: bare input passes')
    shape = (2, len(windows), len(prior.MOMENTA), len(prior.GRID), 2)
    zeros = np.full(shape, np.nan)
    zeros[..., 0, :] = (1., 0.)
    errors = np.full(shape, np.nan)
    errors[..., 0, :] = 0.
    increments = np.full((*shape, len(blocks), NBOOT), np.nan)
    curves = np.full((2, *shape), np.nan)
    accepted = np.zeros(shape[:-1], bool)
    records = []
    for order_index, order in enumerate(prior.ORDERS):
        for window_index, (window, mask) in enumerate(windows.items()):
            assert np.count_nonzero(mask) >= 3
            for pindex, momentum in enumerate(prior.MOMENTA):
                for zindex, distance in enumerate(prior.GRID[1:], 1):
                    numerical_pass = []
                    good = bool(quality[mask, pindex, zindex].all())
                    scale_pass = bool(scales[mask, pindex, zindex].all())
                    for part, component in enumerate((np.real, np.imag)):
                        index = (order_index, window_index, pindex, zindex, part)
                        draws = component(blocks[..., pindex, zindex][:, mask]).transpose(1,0,2)
                        assert draws.shape == (int(mask.sum()), len(blocks), NBOOT)
                        draws = draws*factors[order_index,mask,None,None]
                        values = component(matched[order_index, mask, pindex, zindex])
                        result = dict(rank=0, raw_rank=0, dof=0, q=np.nan, passed=False, chi2=np.nan)
                        fit_status = 'nonfinite_input'
                        if np.isfinite(values).all() and np.isfinite(draws).all():
                            try:
                                result = flow_fit(times[mask], values, draws)
                            except (AssertionError, np.linalg.LinAlgError):
                                fit_status = 'singular_covariance_or_design'
                            else:
                                fit_status = 'fit_available'
                                zeros[index] = result['beta'][0]
                                errors[index] = np.sqrt(result['covariance'][0,0])
                                increments[index] = result['draws'][0]
                                curves[(slice(None), *index)] = (result['beta'][0], result['beta'].sum())
                        numerical_pass.append(result['passed'])
                        records.append(dict(order=order, window=window, n_z=momentum, z_fm=distance,
                                            component=('Re','Im')[part], count=int(mask.sum()), input_pass_all=good,
                                            scale_pass_all=scale_pass, intercept=zeros[index], error=errors[index],
                                            fit_status=fit_status, rank=result['rank'], raw_rank=result['raw_rank'],
                                            dof=result['dof'], Q=result['q'], numerical_pass=result['passed'],
                                            chi2_dof=result['chi2']/result['dof'] if result['dof'] else np.nan,
                                            eligible=good and scale_pass and result['passed']))
                    accepted[order_index,window_index,pindex,zindex] = good and scale_pass and all(numerical_pass)
    prior.table(ROOT/f'{label}_zero_flow.csv', records)
    zero_m = zeros[...,0] + 1j*zeros[...,1]
    prior.matrix_book(ROOT/f'05_{label}_zero_flow.pdf', prior.ORDERS, np.arange(len(windows)), prior.GRID,
                      zero_m, errors, accepted, label, 'zero-flow diagnostic', labels=tuple(windows))
    scans = [(f'{order}, {window}', times[mask], matched[index,mask], matched_sd[index,mask], quality[mask],
              [0., times[mask][-1]], curves[:,index,windex])
             for index, order in enumerate(prior.ORDERS) for windex, (window, mask) in enumerate(windows.items())]
    fit_book(ROOT/f'04_{label}_flow_fits.pdf', scans, f'{label}: zero-flow GLS', '$t_f$ [fm$^2$]')
    np.savez_compressed(ROOT/f'{label}_results.npz', radii=radii, z_fm=prior.GRID, center=center,
                        block_deviations=blocks, quality=quality, scales=scales, matched=matched, matched_sd=matched_sd,
                        zero_m=zero_m, zero_sd=errors, zero_eligible=accepted, windows=list(windows), orders=prior.ORDERS,
                        zero_block_deviations=increments, zero_block_axes='order,window,p,z,component,ensemble,bootstrap')
    return zeros, errors, increments, records


def main():
    fit.allocation()
    prior_record = prior.load_json(OLD/'run_receipt.json')
    coefficients = prior_record['coefficients']
    coupling = prior.load_json(prior.GF/'coupling.json')
    provider = prior.load_json(prior.GF/'config.json')['providers']['coefficients']
    sfte = prior.imported('sfte', WORK/provider['campaign']/provider['path'], provider['sha256'])
    flow_fit = prior.imported('flow_fit', WORK/'quark_gf_cut2_adjacent_P25_continuum_NNLO_20261126/analyze.py').linear_flow_fit
    folders = (fit.DATA['C24P29'][1], fit.F32_LARGE)
    inventory = {ensemble: fit.inventory(folder, fit.CFG['ensembles'][lattice]) for ensemble, folder, lattice in
                 zip(prior.ENSEMBLES, folders, ('L24x72','L32x96'))}
    snapshot = {name: {str(tau): sorted(rows, key=int) for tau, rows in summary.items()}
                for name, summary in inventory.items()}
    fit.dump(ROOT/'inventory.json', dict(as_of=datetime.now().astimezone().isoformat(), fit_window_complete=snapshot))
    print('Supplemental usable configurations', {name:{tau:len(rows) for tau,rows in values.items()}
                                                 for name,values in snapshot.items()}, flush=True)
    c24 = load_reference('C24P29', prior.C24, [0,1])
    f32 = load_reference('F32P30', prior.F32, [1,2])
    paired = c24_pair_data(c24, inventory['C24P29'])
    for label, ensemble, data in (('C24_full','C24P29',c24), ('F32_full','F32P30',f32), ('C24_paired','C24P29',paired)):
        subtract(label, data, coefficients[ensemble][0])

    def aligned(data):
        return [prior.interpolate(data['distance'], data[key]) for key in ('sub', 'sub_boot', 'quality')]

    def scale(data, spacing):
        radii = data['radii'][:,None,None]
        return ((spacing/radii<=.5)&(radii<=prior.GRID[None,None,:]/3) &
                (radii*data['pz'][None,:,None]/(np.sqrt(8)*prior.HBARC)<=.5)&
                (radii**2/8*(.341/prior.HBARC)**2<=.1))

    def factors(radii):
        return np.array([[sfte.matching_factors(radius**2/8, mu_GeV=coupling['mu_GeV'], alpha_s=coupling['central'],
                                               flavors=coupling['nf'])[order] for radius in radii] for order in prior.ORDERS])

    np.testing.assert_allclose(c24['radii'], f32['radii'], atol=1.e-12, rtol=0.)
    radii = c24['radii']
    centers, draws, masks = map(np.stack, zip(aligned(c24), aligned(f32)))
    weight = np.array([-prior.SPACING[1]**2, prior.SPACING[0]**2])/(prior.SPACING[0]**2-prior.SPACING[1]**2)
    continuum = np.einsum('e,efpz->fpz', weight, centers)
    blocks = (draws-draws.mean(axis=2,keepdims=True))*weight[:,None,None,None,None]
    std = sd(blocks)
    np.testing.assert_allclose(continuum[...,0], 1.)
    baseline = prior.load_archive(OLD/'results.npz', prior_record['outputs_sha256']['results.npz'])
    selection = baseline['radii'] >= MIN_RF
    np.testing.assert_allclose(continuum, baseline['continuum'][selection], rtol=0., atol=1.e-12)
    np.testing.assert_allclose(std, baseline['continuum_sd'][selection], rtol=0., atol=1.e-12)
    np.savez_compressed(ROOT/'two_spacing_alignment.npz', z_fm=prior.GRID, radii=radii, a_fm=prior.SPACING,
                        pz_GeV=[c24['pz'],f32['pz']], weights=weight, aligned=centers, quality=masks,
                        aligned_sd=[prior.component_sd(draw) for draw in draws])
    scans = [(f'$r_f={radius:.5f}$ fm', np.r_[prior.SPACING**2,0.],
              np.concatenate((centers[:,index],continuum[index,None])),
              np.concatenate((np.stack([prior.component_sd(draw)[index] for draw in draws]),std[index,None])),
              np.concatenate((masks[:,index],masks[:,index].all(axis=0,keepdims=True))),
              [0.,prior.SPACING[0]**2],
              np.stack((continuum[index],centers[0,index]))[...,None]*np.array([1.,-1.j]).reshape(1,1,1,2))
             for index, radius in enumerate(radii)]
    scans = [(*scan[:-1], scan[-1].real) for scan in scans]
    fit_book(ROOT/'02_two_spacing_a2.pdf', scans, 'two-spacing $a^2$ fit (dof=0)', '$a^2$ [fm$^2$]')
    scales = scale(c24, prior.SPACING[0]) & scale(f32, prior.SPACING[1])
    _, _, _, continuum_rows = run_flow('two_spacing', radii, continuum, blocks, masks.all(axis=0), scales,
                                       factors(radii), flow_fit, {'4 shared flows': radii >= MIN_RF})

    center, boot, quality = aligned(paired)
    draws = (boot-boot.mean(axis=1,keepdims=True))[None]
    radii_paired = paired['radii']
    zeros, errors, intercept_draws, paired_rows = run_flow('C24_paired', radii_paired, center, draws, quality,
          scale(paired, prior.SPACING[0]), factors(radii_paired), flow_fit,
          {'4 flows': paired['tau'] < LARGE_TAU, '5 flows (+0.24069)': paired['tau'] <= LARGE_TAU})
    differences = zeros[:,1]-zeros[:,0]
    uncertainty = np.sqrt(np.sum(np.var(intercept_draws[:,1]-intercept_draws[:,0], axis=-1, ddof=1),axis=-1))
    paired_lookup = {(row['order'],row['n_z'],round(row['z_fm'],8),row['component'],row['window']): row for row in paired_rows}
    comparison = []
    for order_index, order in enumerate(prior.ORDERS):
        for pindex, momentum in enumerate(prior.MOMENTA):
            for zindex, distance in enumerate(prior.GRID[1:],1):
                for part, component in enumerate(('Re','Im')):
                    pair_key = (order,momentum,round(distance,8),component)
                    old, new = (paired_lookup[(*pair_key,win)] for win in ('4 flows','5 flows (+0.24069)'))
                    index = (order_index,pindex,zindex,part)
                    delta, delta_sd = differences[index], uncertainty[index]
                    comparison.append(dict(order=order, n_z=momentum, z_fm=distance, component=component,
                        before=old['intercept'], after=new['intercept'], sd_before=old['error'], sd_after=new['error'],
                        delta=delta, delta_sd_paired=delta_sd, delta_over_sd=delta/delta_sd if delta_sd>0 else np.nan,
                        before_Q=old['Q'], after_Q=new['Q'], before_numerical_pass=old['numerical_pass'],
                        after_numerical_pass=new['numerical_pass'], input_pass_both=old['input_pass_all'] and new['input_pass_all'],
                        scale_pass_both=old['scale_pass_all'] and new['scale_pass_all']))
    prior.table(ROOT/'C24_paired_window_delta.csv', comparison)
    fit.dump(ROOT/'run_receipt.json', dict(status='COMPLETE_DIAGNOSTIC', job=os.environ['SLURM_JOB_ID'],
        final_physics_product=False, m0_applied=False, LaMET_applied=False, minimum_rf_fm=MIN_RF,
        common_rf_fm=c24['radii'].tolist(), C24_paired_rf_fm=paired['radii'].tolist(),
        nconf=dict(C24_full=len(c24['confs']), F32_full=len(f32['confs']), C24_paired=len(paired['confs'])),
        bootstrap=NBOOT, seed_C24_paired=SEED, coefficients=coefficients, alpha_s=coupling['central'],
        a_fm=prior.SPACING.tolist(), pz_GeV=[c24['pz'].tolist(),f32['pz'].tolist()],
        continuum_dof=0, continuum_weights=weight.tolist(), fixed_physical_momentum=False,
        eligible_components=dict(two_spacing=sum(row['eligible'] for row in continuum_rows),
                                 C24_paired=sum(row['eligible'] for row in paired_rows)),
        inputs_sha256=prior.INPUTS, outputs_sha256={str(path.relative_to(ROOT)):fit.sha(path) for path in ROOT.rglob('*')
                                                   if path.suffix in ('.pdf','.npz','.csv') or path.name=='inventory.json'}))


if __name__ == '__main__':
    main()
