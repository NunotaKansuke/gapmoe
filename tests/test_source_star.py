import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.stats import multivariate_normal

from gapmoe.source_star import StellarModel, log_radius_density


def test_radius_grid_matches_normalized_forward_likelihood():
    mags = np.array([[4., 3.], [4.3, 3.1]])
    radii = np.array([1., 2.])
    weights = np.array([.3, .7])
    cov = np.array([[.04, .01], [.01, .02]])
    observed = np.array([18., 17.])
    relation = StellarModel.isochrone(lambda flux: flux['mag'], absolute_magnitudes=mags,
                                      radius_rsun=radii, weights=weights, magnitude_covariance=cov)
    x = np.linspace(-9., -5., 1001)
    got = np.exp(log_radius_density(relation, x, {'mag': observed}))
    expected = np.zeros_like(x)
    for mag, r, w in zip(mags, radii, weights):
        predicted = mag + 5*np.log10(.465046726*r) - 5/np.log(10)*x[:, None]
        expected += w*multivariate_normal.pdf(observed-predicted, cov=cov)
    np.testing.assert_allclose(got, expected/trapezoid(expected, x), atol=2e-5, rtol=5e-5)
    grad = jax.jit(jax.grad(lambda m: relation.log_density_at_magnitudes(-7., m)))(jnp.array(observed))
    assert np.isfinite(grad).all()


def test_empirical_density():
    relation = StellarModel.surface_brightness(lambda flux: (1., flux['I']))
    centre, sigma = relation({'I': 15.})
    assert float(log_radius_density(relation, centre, {'I': 15.})) == pytest.approx(
        -np.log(float(sigma)*np.sqrt(2*np.pi)))


def test_photometry_draws_average_probabilities_at_paired_colours():
    from gapmoe.source_star import marginal_log_radius_density
    relation = StellarModel.surface_brightness(lambda f: (f['V']-f['I'], f['I']))
    draws = {'V': [16., 17.], 'I': [15., 15.5]}
    x = jnp.linspace(-9., -4., 21)
    expected = np.logaddexp(*[log_radius_density(relation, x, {k: vals[i] for k, vals in draws.items()})
                              for i in range(2)]) - np.log(2.)
    np.testing.assert_allclose(marginal_log_radius_density(relation, x, draws), expected, rtol=1e-5)


def test_cmd_empirical_summary_propagates_correlated_errors():
    from gapmoe import theta_star_from_cmd
    from scipy.stats import lognorm

    covariance = np.array([[.05, -.01], [-.01, .01]])
    relation = StellarModel.surface_brightness()
    r = theta_star_from_cmd(1., 15., bands=("V", "I"), relation=relation, cmd_covariance=covariance)
    slope = np.log(10.) * np.array([.41968496, -.2])
    distribution = lognorm(np.sqrt(.051**2 + slope @ covariance @ slope),
                           scale=.5*10**(.5014135 + .41968496 - 3))
    np.testing.assert_allclose(r, [distribution.median(), distribution.std(),
                                   *distribution.ppf([.16, .84])], rtol=2e-6)
    with pytest.raises(ValueError, match="covariance"):
        theta_star_from_cmd(1., 15., bands=("V", "I"), relation=relation, cmd_covariance=[[0, 1], [1, 0]])


def test_cmd_grid_summary_matches_integrated_density():
    from gapmoe import theta_star_from_cmd
    from scipy.integrate import cumulative_trapezoid

    kwargs = dict(bands=("F087", "F146"), absolute_magnitudes=[[4., 3.], [4.3, 3.1]], radius_rsun=[1., 1.3],
                  weights=[.3, .7])
    model_cov = np.eye(2)*.02
    cmd_cov = np.array([[.05, -.01], [-.01, .01]])
    grid = StellarModel.isochrone(magnitude_covariance=model_cov, **kwargs)
    result = theta_star_from_cmd(1., 17., bands=("F087", "F146"), relation=grid, cmd_covariance=cmd_cov)
    reference = StellarModel.isochrone(np.asarray, magnitude_covariance=model_cov+np.diag([.04, .01]),
                                       **kwargs)
    x = np.linspace(-9, -5, 20001)
    pdf = np.exp(reference.log_density_at_magnitudes(x, [18., 17.]))
    cdf = cumulative_trapezoid(pdf, x, initial=0.)
    mean = trapezoid(np.exp(x)*pdf, x)
    std = np.sqrt(trapezoid((np.exp(x)-mean)**2*pdf, x))
    np.testing.assert_allclose([result.p16_mas, result.median_mas, result.p84_mas],
                               np.exp(np.interp([.16, .5, .84], cdf, x)), rtol=1e-5)
    assert result.std_mas == pytest.approx(std, rel=1e-5)

    with pytest.raises(ValueError, match="relation bands"):
        theta_star_from_cmd(1., 17., bands=("F146", "F087"), relation=grid)


def test_cmd_requires_explicit_calibrated_bands():
    from gapmoe import theta_star_from_cmd

    with pytest.raises(TypeError, match="bands"):
        theta_star_from_cmd(1., 15.)
    with pytest.raises(TypeError, match="relation"):
        theta_star_from_cmd(1., 15., bands=("V", "I"))
    empirical = StellarModel.surface_brightness()
    with pytest.raises(ValueError, match="relation bands"):
        theta_star_from_cmd(1., 15., bands=("F087", "F146"), relation=empirical)
    with pytest.raises(ValueError, match="distinct"):
        theta_star_from_cmd(1., 15., bands=("V", "V"), relation=empirical)


def test_same_empirical_calibration_for_flux_and_cmd():
    from gapmoe import theta_star_from_cmd

    relation = StellarModel.surface_brightness(
        lambda flux: (flux["V"] - flux["I"], flux["I"]), a0=.45, a1=.3,
        intrinsic_ln_scatter=.08,
    )
    centre, sigma = relation({"V": 16., "I": 15.})
    r = theta_star_from_cmd(1., 15., bands=("V", "I"), relation=relation)
    assert np.log(r.median_mas) == pytest.approx(float(centre))
    assert np.log(r.p84_mas / r.median_mas) == pytest.approx(.99445788 * float(sigma))

def test_sample_grid_preserves_row_masses_and_band_order():
    from gapmoe.source_selection import IsochroneSampleGrid

    grid = IsochroneSampleGrid({"I": [3., 3.1], "V": [4., 4.3]}, np.array([1., 2.]), np.array([.3, .7]))
    bands = ("V", "I")
    cov = np.eye(2) * .02
    relation = StellarModel.from_sample_grid(grid, bands=bands, magnitude_covariance=cov)
    direct = StellarModel.isochrone(absolute_magnitudes=[[4., 3.], [4.3, 3.1]], radius_rsun=grid.radius_rsun,
                                    weights=grid.weights, magnitude_covariance=cov, bands=bands)
    x = np.linspace(-9., -5., 21)
    np.testing.assert_allclose(relation.log_density_at_magnitudes(x, [18., 17.]),
                               direct.log_density_at_magnitudes(x, [18., 17.]))


def test_galactic_joint_uses_same_row_for_magnitudes_distance_and_radius():
    from pathlib import Path
    from scipy.special import ndtr
    from scipy.stats import norm
    from gapmoe import Isochrone
    from gapmoe.density import HistogramDensity
    from gapmoe.priors.high_level import GalaxyModel
    from gapmoe.source_selection import IsochroneSampleGrid

    mags = {"V": np.array([4., 4.]), "I": np.array([3., 3.])}
    grid = IsochroneSampleGrid(mags, np.array([1., 4.]), np.array([1., 3.]))
    iso = Isochrone.from_sample_grids({0: grid}, reference_band="I", color_bands=("V", "I"),
                                      cmd_sigma=(.1, .2), log_radius_sigma=.05,
                                      magnitude_range=(11., 13.), color_range=(.8, 1.2))
    root = Path(__file__).parent / "fixtures/small_source_default"
    density = HistogramDensity.from_paths(*(root/n for n in ("mass.dat", "rho.dat", "murel.dat")))
    galaxy = GalaxyModel(density, iso, 0., -3., {})
    p = (.3, .26, .6, 5., 2.)
    ratio = .004650467260962157 / p[2]
    for radius in (1., 2., 4.):
        theta = ratio * radius
        dm = 5*np.log10(p[2]*1000.) - 5
        mag = {"I": dm+3, "V": dm+4}
        expected = np.log(np.dot([.25, .75], norm.pdf(np.log(radius), np.log([1., 4.]), .05)))
        # Float32 density underflows at the deep valley. Its probability is negligible.
        value = galaxy.log_theta_star_density(theta_star_mas=theta, ds=p[2], magnitudes=mag)
        if radius == 2.:
            assert float(value) < -85
        else:
            assert float(value) == pytest.approx(expected, abs=2e-5)
            joint = galaxy.log_joint_density(p, magnitudes=mag, theta_star_mas=theta)
            assert float(joint - galaxy.log_joint_density(p, magnitudes=mag)) == pytest.approx(expected, abs=2e-5)
    distances = np.array([600.])
    evidence = iso.row_prior.selection_evidence(distances, lambda i,d: {"V": dm, "I": dm},
                                               iso.magnitude_range, iso.color_range)
    expected_evidence = (ndtr((13-dm-3)/.1)-ndtr((11-dm-3)/.1))*(ndtr(1.)-ndtr(-1.))
    assert evidence.evidence_by_component[0,0] == pytest.approx(expected_evidence)
