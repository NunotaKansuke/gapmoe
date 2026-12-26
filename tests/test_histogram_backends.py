from __future__ import annotations

from math import cos, isfinite, log, sin
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gapmoe.density import HistogramDensity
from gapmoe.density.histogram_tables import HistogramTables
from gapmoe.param_types import ParamType
from gapmoe.priors.cmd import _CmdGalacticModel
from gapmoe.priors.galactic import _ParameterizedNumpyEngine
from gapmoe.priors.high_level import GalaxyModel as SourceAwareGalaxyModel, IsochroneModel
from gapmoe.priors.galactic_jax import _ParameterizedJaxEngine
from gapmoe.priors.parameterized import ParameterizedGalaxyModel
from gapmoe.priors.source import EventPrior5D, SourceCmdPrior
from gapmoe.source_selection import CmdCoordinates, CmdPriorTable


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "small_source_default"
POINT_MU_PHI = (0.3, 0.26, 0.6, 5.385164807134504, 0.3805063771123649)


@pytest.fixture(scope="module")
def histogram_density() -> HistogramDensity:
    return HistogramDensity.from_paths(FIXTURE / "mass.dat", FIXTURE / "rho.dat", FIXTURE / "murel.dat")


def raw_point() -> tuple[float, float, float, float, float]:
    ml, dl, ds, mu, phi = POINT_MU_PHI
    return ml, dl, ds, mu * cos(phi), mu * sin(phi)


def test_histogram_prior_is_finite(histogram_density: HistogramDensity) -> None:
    ml, dl, ds, mu_n, mu_e = raw_point()
    log_density = histogram_density.log_density(ml, dl, ds, mu_n, mu_e)
    log_prior = histogram_density.log_prior(ml, dl, ds, mu_n, mu_e)
    composed = _ParameterizedNumpyEngine(histogram_density).log_prob(ml, dl, ds, mu_n, mu_e)

    assert isfinite(log_density)
    assert isfinite(log_prior)
    assert log_prior == pytest.approx(composed)


def test_raw_component_density_has_expected_mu_jacobian(histogram_density: HistogramDensity) -> None:
    ml, dl, ds, mu, phi = POINT_MU_PHI
    mu_n = mu * cos(phi)
    mu_e = mu * sin(phi)

    raw_log_density = histogram_density.log_density(ml, dl, ds, mu_n, mu_e)
    mu_phi_log_density = histogram_density.log_density_mu_phi(ml, dl, ds, mu, phi)

    assert raw_log_density - mu_phi_log_density == pytest.approx(-log(mu))


def test_direction_marginalized_mu_density_is_finite(histogram_density: HistogramDensity) -> None:
    ml, dl, ds, mu, _ = POINT_MU_PHI
    log_density_mu = histogram_density.log_density_mu(ml, dl, ds, mu)

    assert isfinite(log_density_mu)


def test_distance_marginalized_theta_mu_density_is_finite(histogram_density: HistogramDensity) -> None:
    _, _, _, mu, _ = POINT_MU_PHI
    log_density_theta_mu = histogram_density.log_density_theta_mu(1.0, mu)

    assert isfinite(log_density_theta_mu)


def test_analytic_theta_mu_integral_returns_weighted_physical_draw(
    histogram_density: HistogramDensity,
) -> None:
    event_prior = SimpleNamespace(
        density=histogram_density,
        include_event_rate=False,
    )

    def log_density(physical, *, magnitudes=None, context=None):
        del magnitudes, context
        return histogram_density.log_density(*physical)

    galaxy = SimpleNamespace(
        density=histogram_density,
        _selected_prior=event_prior,
        _conditional_prior=event_prior,
        log_density=log_density,
    )
    prior = ParameterizedGalaxyModel(
        galaxy,
        ParamType(parallax=False),
        direction_samples=64,
    )
    theta = np.asarray((8000.0, 50.0, 0.1, 0.005))
    context = {"thS": 0.005}

    expected = prior.log_density(theta, context=context)
    evaluate = pytest.importorskip("jax").jit(
        lambda current_theta, uniforms: prior.log_density_and_physical(
            current_theta,
            context=context,
            uniforms=uniforms,
        )
    )
    value, draw = evaluate(theta, np.asarray((0.37, 0.73)))

    assert value == pytest.approx(expected)
    assert 0.0 < draw["DL"] < draw["DS"]
    assert draw["ML"] > 0.0
    assert np.hypot(draw["mu_N"], draw["mu_E"]) == pytest.approx(draw["mu"])


def test_analytic_direction_integral_returns_weighted_physical_draw(
    histogram_density: HistogramDensity,
) -> None:
    event_prior = SimpleNamespace(
        density=histogram_density,
        include_event_rate=False,
    )

    def log_density(physical, *, magnitudes=None, context=None):
        del magnitudes, context
        return histogram_density.log_density(*physical)

    galaxy = SimpleNamespace(
        density=histogram_density,
        _selected_prior=event_prior,
        _conditional_prior=event_prior,
        log_density=log_density,
    )
    prior = ParameterizedGalaxyModel(
        galaxy,
        ParamType(parallax=False, distance="sample"),
        direction_samples=64,
    )
    theta = np.asarray((8000.0, 50.0, 0.1, 0.005, 0.26, 0.6))
    context = {"thS": 0.005}

    expected = prior.log_density(theta, context=context)
    value, draw = prior.log_density_and_physical(
        theta,
        context=context,
        uniforms=(0.37, 0.73),
    )

    assert value == pytest.approx(expected)
    assert draw["DL"] == pytest.approx(0.26)
    assert draw["DS"] == pytest.approx(0.6)
    assert np.hypot(draw["mu_N"], draw["mu_E"]) == pytest.approx(draw["mu"])


def test_histogram_direction_inverse_cdf_matches_density(
    histogram_density: HistogramDensity,
) -> None:
    jax = pytest.importorskip("jax")
    dl, ds, mu = 0.26, 0.6, POINT_MU_PHI[3]
    group_weights = histogram_density.distance.source_group_weights(ds)
    phi_grid = np.linspace(-np.pi, np.pi, 4097)
    density = np.asarray(
        jax.vmap(
            lambda phi: histogram_density.murel.densities(
                dl, ds, mu, phi, group_weights
            )[1]
        )(phi_grid)
    )
    norm = np.trapezoid(density, phi_grid)
    expected = np.trapezoid(
        np.exp(1j * phi_grid) * density,
        phi_grid,
    ) / norm

    uniforms = (np.arange(4096) + 0.5) / 4096.0
    draws = np.asarray(
        jax.vmap(
            lambda uniform: histogram_density.murel.sample_phi(
                dl, ds, uniform, group_weights
            )
        )(uniforms)
    )
    measured = np.mean(np.exp(1j * draws))

    assert measured.real == pytest.approx(expected.real, abs=2.0e-3)
    assert measured.imag == pytest.approx(expected.imag, abs=2.0e-3)


def test_histogram_jits(histogram_density: HistogramDensity) -> None:
    jax = pytest.importorskip("jax")
    ml, dl, ds, mu_n, mu_e = raw_point()
    numpy_log_prob = _ParameterizedNumpyEngine(histogram_density).log_prob(ml, dl, ds, mu_n, mu_e)
    jax_prior = _ParameterizedJaxEngine(histogram_density)
    jax_log_prob = float(jax_prior.log_prob(ml, dl, ds, mu_n, mu_e))

    jit_log_density = float(jax.jit(histogram_density.log_density)(ml, dl, ds, mu_n, mu_e))
    jit_log_prob = float(jax.jit(jax_prior.log_prob)(ml, dl, ds, mu_n, mu_e))

    assert np.isfinite(jax_log_prob)
    assert jax_log_prob == pytest.approx(float(numpy_log_prob), rel=1e-5, abs=1e-5)
    assert jit_log_density == pytest.approx(float(histogram_density.log_density(ml, dl, ds, mu_n, mu_e)), rel=1e-5, abs=1e-5)
    assert jit_log_prob == pytest.approx(float(numpy_log_prob), rel=1e-5, abs=1e-5)


def test_histogram_jax_gradients_are_finite(histogram_density: HistogramDensity) -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    jax_prior = _ParameterizedJaxEngine(histogram_density)
    theta = jnp.asarray(raw_point())

    def log_prob(current_theta):
        return jax_prior.log_prob(*current_theta)

    value = log_prob(theta)
    gradient = jax.grad(log_prob)(theta)

    assert jnp.isfinite(value)
    assert jnp.all(jnp.isfinite(gradient))


def test_jax_cmd_joint_density_matches_numpy_and_jits(histogram_density: HistogramDensity) -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from gapmoe.density.histogram_backend import CmdPriorEvaluator

    cmd_prior = CmdPriorTable(
        coordinates=CmdCoordinates(reference_band="Imag", blue_band="Vmag", red_band="Imag"),
        reference_edges=np.asarray([0.0, 1.0]),
        color_edges=np.asarray([0.0, 1.0]),
        density_by_component=np.ones((11, 1, 1)),
    )
    jax_density = histogram_density
    jax_cmd = CmdPriorEvaluator.from_table(cmd_prior)
    values = raw_point()
    def evaluate(theta):
        return jax_density.cmd_joint_density(
            *theta,
            cmd_prior=jax_cmd,
            reference_magnitude=0.5,
            color=0.5,
            magnitude_offsets=jnp.zeros(3),
        )

    value = float(evaluate(jnp.asarray(values)))
    jitted = float(jax.jit(evaluate)(jnp.asarray(values)))
    assert np.isfinite(value)
    assert jitted == pytest.approx(value, rel=1e-5, abs=1e-5)


def test_log_cubic_cmd_interpolation_is_finite_and_differentiable_through_empty_pixels() -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    # A deliberately sparse CMD: this is the case where direct interpolation
    # creates zero-probability pixels and makes HMC's potential non-smooth.
    density = np.zeros((11, 5, 5))
    density[:, 1, 1] = 1.0
    density[:, 3, 3] = 0.3
    table = CmdPriorTable(
        coordinates=CmdCoordinates(reference_band="Imag", blue_band="Vmag", red_band="Imag"),
        reference_edges=np.arange(6.0),
        color_edges=np.arange(6.0),
        density_by_component=density,
    )
    evaluator = table.evaluator(interpolation="log_cubic")

    def log_density(reference, color):
        value = evaluator.density_all_components(reference, color, jnp.zeros(3))[0]
        return jnp.log(value)

    # Includes an empty pixel and points beyond the original histogram support.
    for reference, color in ((2.5, 2.5), (-3.0, 2.0), (7.0, 7.0)):
        value, gradient = jax.value_and_grad(lambda xy: log_density(xy[0], xy[1]))(
            jnp.asarray([reference, color])
        )
        assert jnp.isfinite(value)
        assert jnp.all(jnp.isfinite(gradient))

    # The spline joins adjacent cells with the same derivative at their shared
    # centre.  This is the property NUTS needs, unlike bilinear interpolation.
    left = jax.grad(lambda x: log_density(x, 2.2))(jnp.asarray(2.5 - 1.0e-5))
    right = jax.grad(lambda x: log_density(x, 2.2))(jnp.asarray(2.5 + 1.0e-5))
    assert float(left) == pytest.approx(float(right), abs=2.0e-3)


def test_high_level_model_exposes_log_cubic_cmd_interpolation(histogram_density: HistogramDensity) -> None:
    table = CmdPriorTable(
        coordinates=CmdCoordinates(reference_band="Imag", blue_band="Vmag", red_band="Imag"),
        reference_edges=np.linspace(-12.0, 12.0, 9),
        color_edges=np.linspace(-2.0, 4.0, 9),
        density_by_component=np.ones((11, 8, 8)),
    )
    model = SourceAwareGalaxyModel(
        density=histogram_density,
        isochrone=IsochroneModel(
            "Imag", ("Vmag", "Imag"), table=table, cmd_interpolation="log_cubic"
        ),
        l_deg=1.0,
        b_deg=-3.9,
        extinction_at_rc={},
        include_event_rate=False,
    )
    assert np.isfinite(float(model.log_density(raw_point(), magnitudes={"Imag": 0.5, "Vmag": 1.0})))


def test_cmd_galactic_model_extracts_source_photometry_from_mcmc_state(histogram_density: HistogramDensity) -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    cmd_prior = CmdPriorTable(
        coordinates=CmdCoordinates(reference_band="Imag", blue_band="Vmag", red_band="Imag"),
        reference_edges=np.asarray([0.0, 1.0]),
        color_edges=np.asarray([0.0, 1.0]),
        density_by_component=np.ones((11, 1, 1)),
    ).evaluator()
    source = SourceCmdPrior(
        density=histogram_density,
        cmd_prior=cmd_prior,
        offset_calculator=lambda ds, context: jnp.zeros(3),
    )
    model = _CmdGalacticModel(
        event_prior=EventPrior5D(histogram_density, source, include_event_rate=False),
        cmd_extractor=lambda theta, context: (theta[5], theta[6]),
    )
    theta = jnp.asarray((*raw_point(), 0.5, 0.5))

    value = float(model.log_prob(theta))
    direct = float(
        model.event_prior.log_density(
            *theta[:5],
            reference_magnitude=theta[5],
            color=theta[6],
        )
    )
    assert value == pytest.approx(direct)
    assert float(jax.jit(model.log_prob)(theta)) == pytest.approx(direct)


def test_source_aware_model_uses_named_magnitudes_for_density_and_radius(histogram_density: HistogramDensity) -> None:
    log_radius = np.log(2.0)
    table = CmdPriorTable(
        coordinates=CmdCoordinates(reference_band="Imag", blue_band="Vmag", red_band="Imag"),
        reference_edges=np.asarray([-20.0, 0.0, 20.0]),
        color_edges=np.asarray([0.0, 1.0]),
        density_by_component=np.ones((11, 2, 1)),
        log_radius_moment_by_component=np.full((11, 2, 1), log_radius),
        log_radius_square_moment_by_component=np.full((11, 2, 1), 2.0 * log_radius**2),
    )
    model = SourceAwareGalaxyModel(
        density=histogram_density,
        isochrone=IsochroneModel("Imag", ("Vmag", "Imag"), table=table),
        l_deg=1.0,
        b_deg=-3.9,
        extinction_at_rc={},
        include_event_rate=False,
    )
    magnitudes = {"Imag": 0.5, "Vmag": 1.0}

    assert np.isfinite(float(model.log_source_density(ds=0.6, magnitudes=magnitudes)))
    estimate = model.source_radius(ds=0.6, magnitudes=magnitudes)
    expected_mean = np.exp(log_radius + 0.5 * log_radius**2)
    assert float(estimate.mean_rsun) == pytest.approx(expected_mean)
    assert float(estimate.std_rsun) > 0.0
    assert float(estimate.median_rsun) == pytest.approx(2.0)
    assert float(estimate.p16_rsun) == pytest.approx(1.0)
    assert float(estimate.p84_rsun) == pytest.approx(4.0)
    jax = pytest.importorskip("jax")
    assert float(jax.jit(lambda ds: model.source_radius(ds=ds, magnitudes=magnitudes).mean_rsun)(0.6)) == pytest.approx(expected_mean)


def test_event_prior_5d_conditions_on_cmd_without_applying_cmd_prior(histogram_density: HistogramDensity) -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    cmd = CmdPriorTable(
        coordinates=CmdCoordinates(reference_band="Imag", blue_band="Vmag", red_band="Imag"),
        reference_edges=np.asarray([0.0, 1.0]),
        color_edges=np.asarray([0.0, 1.0]),
        density_by_component=np.ones((11, 1, 1)),
    ).evaluator()
    source = SourceCmdPrior(
        density=histogram_density,
        cmd_prior=cmd,
        offset_calculator=lambda ds, context: jnp.zeros(3),
    )
    event = EventPrior5D(histogram_density, source, include_event_rate=False)
    values = raw_point()
    conditional = event.log_density(*values, reference_magnitude=0.5, color=0.5)
    joint = histogram_density.log_cmd_joint_density(
        *values,
        cmd_prior=cmd,
        reference_magnitude=0.5,
        color=0.5,
        magnitude_offsets=jnp.zeros(3),
    )
    marginal = source.log_marginal_density(0.5, 0.5)

    assert float(conditional + marginal) == pytest.approx(float(joint), rel=1e-5)
    assert float(jax.jit(event.log_density)(*values, reference_magnitude=0.5, color=0.5)) == pytest.approx(
        float(conditional), rel=1e-5
    )


def test_jax_histogram_bilinear_murel_is_finite_and_differentiable(histogram_density: HistogramDensity) -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from gapmoe.density.histogram_tables import HistogramTables

    _, _, _, mu_n, mu_e = raw_point()
    tables = HistogramTables.from_paths(FIXTURE / "mass.dat", FIXTURE / "rho.dat", FIXTURE / "murel.dat")
    jax_density = HistogramDensity.from_tables(tables, murel_interpolation="bilinear")

    def log_prob(theta):
        p_mu, p_phi = jax_density.murel.densities(theta[0], theta[1], theta[2], theta[3])
        return jnp.log(p_mu * p_phi)

    theta = jnp.asarray([0.5, 0.9, jnp.hypot(mu_n, mu_e), jnp.arctan2(mu_e, mu_n)])
    value = jax.jit(log_prob)(theta)
    grad = jax.jit(jax.grad(log_prob))(theta)

    assert jnp.isfinite(value)
    assert jnp.all(jnp.isfinite(grad))


def test_smoothstep_shares_motion_support_and_preserves_knots():
    jax = pytest.importorskip("jax")
    from gapmoe.density.histogram_backend import MurelHistogram

    tables = HistogramTables.from_paths(FIXTURE / "mass.dat", FIXTURE / "rho.dat", FIXTURE / "murel.dat")
    linear = MurelHistogram.from_tables(tables, interpolation="bilinear")
    smooth = MurelHistogram.from_tables(tables, interpolation="smoothstep")
    assert smooth.distance_support_kpc == linear.distance_support_kpc
    for ds in (.75, 1.25):
        np.testing.assert_allclose(smooth.densities(.25, ds, 5., .2), linear.densities(.25, ds, 5., .2))
    assert not bool(smooth.pair_weights(.249, 1.0)[2])
    assert not bool(smooth.pair_weights(.25, 1.251)[2])
    weight_ds = lambda ds: smooth.pair_weights(.25, ds)[1][2]
    assert float(weight_ds(1.)) == pytest.approx(.5)
    assert float(jax.grad(weight_ds)(.7501)) < 3e-6
    assert float(jax.grad(weight_ds)(1.2499)) < 3e-6


def test_histogram_tails_are_positive_normalised_and_match_jax(histogram_density: HistogramDensity) -> None:
    pytest.importorskip("jax")
    tables = HistogramTables.from_paths(FIXTURE / "mass.dat", FIXTURE / "rho.dat", FIXTURE / "murel.dat")
    distance = histogram_density.distance.distance_pc
    mass = histogram_density.mass.log_mass

    for value in (10.0 ** (mass[0] - 0.1), 10.0 ** (mass[-1] + 0.1)):
        numpy_value = tables.mass.density_given_component(value).sum()
        jax_value = histogram_density.mass.density_given_component(value).sum()
        assert numpy_value > 0.0
        assert float(jax_value) == pytest.approx(numpy_value, rel=3e-4)
    for value in ((distance[0] - 1.0) / 1000.0, (distance[-1] + 100.0) / 1000.0):
        assert float(histogram_density.distance.source_pdf(value)) > 0.0

    grid = np.linspace(0.0, distance[-1] / 1000.0 + 50.0, 20_001)
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    import jax
    pdf = jax.jit(jax.vmap(histogram_density.distance.source_pdf))(grid)
    assert integrate(np.asarray(pdf), grid) == pytest.approx(1.0, rel=2e-3)


def test_histogram_physical_boundaries_remain_zero(histogram_density: HistogramDensity) -> None:
    assert float(histogram_density.density_mu_phi(0.0, 0.2, 0.6, 1.0, 0.0)) == 0.0
    assert float(histogram_density.density_mu_phi(0.3, 0.0, 0.6, 1.0, 0.0)) == 0.0
    assert float(histogram_density.density_mu_phi(0.3, 0.6, 0.6, 1.0, 0.0)) == 0.0
    assert float(histogram_density.density_mu_phi(0.3, 0.2, 0.6, 0.0, 0.0)) == 0.0


def test_jax_tail_uses_noncontiguous_positive_bins_like_numpy() -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from gapmoe.density.histogram_backend import _interp_positive_tail as jax_tail
    from gapmoe.density.histogram_tables import _interp_positive_tail as numpy_tail

    x = np.arange(8.0)
    y = np.asarray([0.0, 0.8, 0.0, 0.4, 0.2, 0.0, 0.1, 0.0])
    evaluate = jax.jit(lambda value: jax_tail(value, jnp.asarray(x), jnp.asarray(y)))
    for value in (-0.5, 6.5):
        assert float(evaluate(value)) == pytest.approx(numpy_tail(value, x, y), rel=3e-5)


def test_radius_cmd_default_has_continuous_force_on_nonuniform_grid():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    # Sharp change in radius moments and a genuinely empty CMD cell.
    table_density = np.array([[[1., 2.], [3., 1.], [0., 5.]]])
    mean = np.array([[[0.1, 0.2], [0.5, 0.6], [0., 0.8]]])
    table = CmdPriorTable(
        coordinates=CmdCoordinates(reference_band="Imag", blue_band="Vmag", red_band="Imag"),
        reference_edges=np.array([0., 1., 2., 4.]),
        color_edges=np.array([0., 1., 2.5]),
        density_by_component=table_density,
        log_radius_moment_by_component=table_density * mean,
        log_radius_square_moment_by_component=table_density * (mean**2 + 0.01),
    )
    cmd = table.evaluator()
    legacy = table.evaluator(interpolation="bilinear")
    assert cmd.interpolation == "smooth_linear"
    offsets = jnp.zeros(3)

    def at_point(evaluator, point):
        ref, color = point
        density = evaluator.density_all_components(ref, color, offsets)[0]
        first, second = evaluator.log_radius_moments_all_components(ref, color, offsets)
        return jnp.array([density, first[0], second[0]])

    point = jnp.array([1.5, 0.9])
    displacement = jnp.array([1e-4, 0.])
    jac = jax.jit(jax.jacfwd(lambda p: at_point(cmd, p)))
    assert np.max(np.abs(jac(point - displacement) - jac(point + displacement))) < 0.02
    legacy_jac = jax.jacfwd(lambda p: at_point(legacy, p))
    assert np.max(np.abs(legacy_jac(point - displacement) - legacy_jac(point + displacement))) > 1.
    fd = (at_point(cmd, point + displacement) - at_point(cmd, point - displacement)) / 2e-4
    np.testing.assert_allclose(jac(point)[:, 0], fd, atol=2e-3)
    midcell = jnp.array([1., 1.125])
    np.testing.assert_allclose(at_point(cmd, midcell), at_point(legacy, midcell), atol=1e-6)
    assert float(at_point(cmd, jnp.array([-2., 1.]))[0]) == 0.
    assert float(at_point(cmd, jnp.array([-1e-4, 1.]))[0]) == 0.
    assert float(at_point(cmd, jnp.array([4.0001, 1.]))[0]) == 0.

    refs, colors = jnp.meshgrid(jnp.linspace(-1., 5., 41), jnp.linspace(-1., 3.5, 41))
    probes = jnp.stack((refs.ravel(), colors.ravel()), axis=-1)
    density, first, second = np.asarray(
        jax.jit(jax.vmap(lambda p: at_point(cmd, p)))(probes)
    ).T
    positive = density > 0.
    assert np.all(density >= 0.)
    assert np.min(second[positive]/density[positive] - (first[positive]/density[positive])**2) > 0.00999
