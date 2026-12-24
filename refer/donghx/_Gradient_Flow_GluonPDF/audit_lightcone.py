"""Check the NLO gg convolution directly in y for the baseline Fourier reconstruction."""

from scipy.integrate import quad
from scipy.special import sici

from audit_fourier import JOIN, OUT, analysis, leggauss, np, pipeline, previous


def published_kernel(xi, y, pz, hybrid=True):
    """Regular parts of Eqs. (14) and (15) of arXiv:2510.26425v2."""
    xi = np.asarray(xi, dtype=np.longdouble)
    y = np.broadcast_to(np.abs(y), xi.shape)
    d = 1 - xi
    splitting = 2 * (xi**2 + d)**2 / d
    rational = (11 - xi*(28 - xi*(18 - 12*xi))) / (6*d)
    result = np.empty_like(xi)
    outside = (xi < 0) | (xi > 1)
    result[outside] = np.sign(xi[outside]) * (
        -splitting[outside] * np.log1p(-1/xi[outside]) + rational[outside])
    u = xi[~outside]
    poly = 15 - u*(56 - u*(102 - u*(96 - 48*u)))
    log_arg = 4 * (y[~outside]*pz/previous.MU)**2 * u * (1-u)
    result[~outside] = splitting[~outside]*np.log(log_arg) - poly/(6*(1-u))
    if hybrid:
        phase = np.asarray(d * y * pz * previous.ZS / analysis.fixed.HBARC, dtype=float)
        result += (5/6) * (2*sici(phase)[0]/np.pi - np.sign(d))/d
    return np.asarray(result, dtype=float)


def nodes_and_weights(breaks, order):
    roots, weights = leggauss(order)
    widths = np.diff(breaks)[:, None]/2
    midpoints = (breaks[:-1]+breaks[1:])[:, None]/2
    return (midpoints+widths*roots).ravel(), (widths*weights).ravel()


def x_to_y_convolution(pz, x, y, spectra, cutoff=200.):
    """Integrate the full plus subtraction after y=x/xi, split at y=x and table knots."""
    inner = x/cutoff
    small_y = inner * 2.**np.arange(1, 8)
    near_pole = x * (1 + np.r_[-10.**np.arange(-6., 0.), 10.**np.arange(-6., 0.)])
    positive_knots = y[(y > inner+1e-12) & (np.abs(y-x) > 1e-12)]
    positive = np.unique(np.round(np.r_[inner, x, positive_knots, small_y, near_pole], 13))
    negative = np.unique(np.round(np.r_[y[y < -inner], -inner, -small_y], 13))
    pos_nodes, pos_weights = nodes_and_weights(positive, 24)
    neg_nodes, neg_weights = nodes_and_weights(negative, 24)
    points = np.r_[neg_nodes, pos_nodes]
    weights = np.r_[neg_weights, pos_weights]
    xi = x/points
    at_nodes = np.array([np.interp(points, y, spectrum) for spectrum in spectra])
    at_x = np.array([np.interp(x, y, spectrum) for spectrum in spectra])
    reference = published_kernel(xi, x, pz)
    difference = published_kernel(xi, points, pz) - reference
    integrand = (at_nodes - np.abs(xi)*at_x[:, None])*reference + at_nodes*difference
    result = integrand @ (weights/np.abs(points))
    # The test convolution input has finite tabulated support in y. The plus term still covers all xi.
    sub = sum(quad(lambda xi: published_kernel(xi, x, pz), a, b, epsabs=1e-10)[0]
              for a, b in ((x/y[0], 0.), (0., x/y[-1])))
    return result - sub*at_x


def check_hybrid_term():
    """Recover the extra hybrid term from the Fourier transform of the coordinate log."""
    scale = previous.ZS * 2.0 / analysis.fixed.HBARC
    errors = []
    for k in (-1.1, -.26, -.05, .08, .55, 1.8):
        # Integration by parts with Abel regularization reduces the transform to sin(k*lambda)/lambda.
        integral = quad(lambda lam: 1/lam, scale, np.inf, weight='sin', wvar=k, epsabs=1e-11)[0]
        analytic = -(5/3)*integral/(np.pi*k)
        xi = np.array([1-k])
        z_space = previous.ZS * 2.0 / analysis.fixed.HBARC
        printed = (5/6)*(-1/abs(k) + 2*sici(k*z_space)[0]/(np.pi*k))
        kernel = published_kernel(xi, 1., 2.)[0] - published_kernel(xi, 1., 2., hybrid=False)[0]
        errors.append(max(abs(analytic-printed), abs(printed-kernel)))
    return max(errors)


def main():
    with np.load(OUT/'results.npz') as data:
        x, lam, pz_values, windows = (data[key] for key in (
            'x', 'lambda_points', 'Pz_GeV', 'windows_fm'))
        coefficients = data['tail_parameters'][..., 0, :]
        spectra = data['spectra'][..., 0, :]
    y = np.linspace(-12, 12, 2401)
    test_x = (.02, .03, .04, .06, .08, .12, .17, .25, .40, .52, .65, .80, .90)
    hybrid_error = check_hybrid_term()
    assert hybrid_error < 1e-8, hybrid_error
    print(f'Hybrid term from coordinate-space log max error {hybrid_error:.3g}', flush=True)
    rows = []
    for ip, pz in enumerate(pz_values):
        knots = np.unique(np.r_[np.arange(0., 240., .5), 240., lam[ip], JOIN])
        nodes, weights = nodes_and_weights(knots, 16)
        basis = pipeline.bases(lam[ip], nodes, JOIN)
        fourier = previous.cosine_integral(nodes, weights, y, basis)
        coeff = coefficients[:, :, ip].reshape(-1, coefficients.shape[-1])
        f0 = coeff @ fourier.T
        legacy_matrix, _ = previous.build_kernel(y, np.array(test_x), pz, previous.MU,
                                                 previous.ZS, 200, 48, .02)
        legacy_corrections = -2*previous.G*(f0 @ legacy_matrix.T)
        for j, xval in enumerate(test_x):
            ix, = np.flatnonzero(np.isclose(x, xval, atol=1e-12))
            direct = -2*previous.G*x_to_y_convolution(pz, x[ix], y, f0)
            quasi, bridge, matched = (2*spectra[:, :, ip, i, ix].ravel() for i in range(3))
            for k, (ic, iw) in enumerate(np.ndindex(len(analysis.LABELS), len(windows))):
                delta = matched[k]-bridge[k]
                rows.append(dict(scheme=analysis.LABELS[ic], zmin_fm=windows[iw, 0],
                                 zmax_fm=windows[iw, 1], Pz_GeV=pz, x=xval, quasi=quasi[k],
                                 hybrid_proxy=bridge[k], lightcone_NLO_gg=matched[k],
                                 nlo_gg_delta=delta, direct_y_nlo_gg_delta=direct[k],
                                 direct_minus_saved=direct[k]-delta,
                                 legacy_nlo_gg_delta=legacy_corrections[k, j],
                                 updated_minus_legacy=delta-legacy_corrections[k, j]))
    errors = np.abs([row['direct_minus_saved'] for row in rows])
    print(f'{len(rows)} tests. Median error {np.median(errors):.4g}. Max error {errors.max():.4g}.')
    assert errors.max() < .003, errors.max()
    analysis.write_table(OUT/'07_lightcone_convolution_check.csv', rows)


if __name__ == '__main__':
    main()
