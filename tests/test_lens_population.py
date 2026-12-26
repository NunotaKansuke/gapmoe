from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gapmoe import LensPopulation
from gapmoe.density.histogram_backend import HistogramDensity
from gapmoe.density.joint_motion import NA
from gapmoe.lens_population import _cells, _track


@pytest.fixture(scope="module")
def population():
    return LensPopulation.from_genulens(
        ("F062mag", "F213mag"), covariance=[[0.0025, 0.0005], [0.0005, 0.0025]]
    )


def test_conditioning_and_gradients(population):
    evaluate = jax.jit(
        jax.value_and_grad(
            lambda m: population.log_density(m, jnp.array([10.4, 6.8]))[8]
        )
    )
    x = 0.35031
    y, g = evaluate(x)
    assert np.isfinite(y)
    h = 1.0e-5
    np.testing.assert_allclose(
        g, (evaluate(x + h)[0] - evaluate(x - h)[0]) / (2 * h), rtol=0.003
    )
    p = population.log_density(x, jnp.array([10.4, 6.8]))
    assert np.isfinite(p).all() and not np.isclose(p[0], p[8])
    assert p[7] == pytest.approx(float(p[10]))
    for m in (0.05, 10.0):
        assert np.isneginf(population.log_density(m, jnp.zeros(2))).all()
    with pytest.raises(ValueError):
        population.photometry({"Imag": 1.0})
    light = population.photometry({"F062mag": 26.4, "F213mag": 21.8}, mass_ratio=0.1)
    np.testing.assert_allclose(
        light.component_log_density(1.1 * x, jnp.array([15.0, 16.0, 15.0])),
        p,
        rtol=1e-4,
        atol=1e-4,
    )


def test_metallicity_probability_conserved():
    z = np.array([-1.0, -0.7, 0.1, 0.3])
    for k in range(len(z)):
        for mode in ("continuous", "discrete"):
            cells = _cells(0, z, k, mode)
            assert sum(q[2] for q in cells) == pytest.approx(1.0)
            assert all(
                left == k and abs(right - left) <= 1 and w > 0
                for left, right, w in cells
            )


def test_track_uses_present_mass_and_joint_weights():
    mass = np.exp(np.linspace(-2.5, 0.0, 300))
    grid = np.linspace(-2.3, -0.2, 17)
    values = _track(
        grid,
        mass,
        np.stack([np.log(mass), 2 * np.log(mass)], axis=1),
        np.ones(300),
        0.01,
    )
    np.testing.assert_allclose(values[:, 0], grid)
    np.testing.assert_allclose(values[:, 1], 2 * grid)
    np.testing.assert_allclose(values[:, 2], 1 / np.log(mass[1] / mass[0]))


def test_motion_and_light_share_lens_index():
    # Components 0 and 8 differ in both mass and kinematics.
    frac = jnp.zeros(11).at[0].set(0.6).at[8].set(0.4)
    pdf = jnp.arange(11.0) + 1

    def motion(dl, ds, mu, lens, groups, *, radial_only=False):
        return jnp.ones(NA) * (2 * lens[0] + 3 * lens[8])

    backend = HistogramDensity(
        SimpleNamespace(density_given_component=lambda m: pdf),
        SimpleNamespace(
            component_fractions=lambda dl: frac,
            source_norm=1.0,
            source_component_values=lambda ds: frac,
            lens_pdf_given_source=lambda dl, ds: 1.0,
        ),
        SimpleNamespace(joint=True, joint_weights=motion),
    )
    args = (0.35, 6.0, 8.0, 1.0, 1.0)
    kw = {
        "cmd_prior": SimpleNamespace(density_all_components=lambda *a: jnp.ones(11)),
        "reference_magnitude": 20.0,
        "color": 1.0,
        "magnitude_offsets": jnp.zeros(3),
    }
    base = backend.log_cmd_joint_density(*args, **kw)

    def evaluate(light):
        return backend.log_cmd_joint_density(*args, **kw, lens_log_density=light)

    np.testing.assert_allclose(evaluate(jnp.zeros(11)), base, atol=1e-5)
    light = jnp.zeros(11).at[0].set(np.log(4.0)).at[8].set(np.log(0.1))
    ratio = (0.6 * 2 * 4 + 0.4 * 9 * 3 * 0.1) / (0.6 * 2 + 0.4 * 9 * 3)
    np.testing.assert_allclose(jnp.exp(evaluate(light) - base), ratio, rtol=1.0e-5)
    np.testing.assert_allclose(
        evaluate(light - 1000.0), evaluate(light) - 1000.0, atol=0.001
    )


def test_integrated_metallicity_matches_quadrature():
    from scipy.special import logsumexp

    from gapmoe.lens_population import _log_segment

    u, w = np.polynomial.legendre.leggauss(128)
    for r, v in [
        ([0.0, 2.0], [0.0, 0.0]),
        ([3.0, -4.0], [2.0, 1.0]),
        ([40.0, 0.0], [1.0, 0.0]),
        ([0.0, -30.0], [1.0, 1.0]),
    ]:
        d = np.array(r) - (u[:, None] + 1) / 2 * np.array(v)
        expected = logsumexp(-0.5 * np.sum(d * d, axis=1), b=w / 2)
        y, g = jax.value_and_grad(_log_segment)(jnp.array(r), jnp.array(v))
        assert float(y) == pytest.approx(expected, rel=1e-5)
        assert np.isfinite(g).all()


def test_mass_conditional_integrates_to_one(population):
    # Integrate the two-band magnitude PDF including all tracks and their scatter.
    mass = 0.35
    grid = population._grid
    i = np.searchsorted(grid, np.log(mass)) - 1
    a, b, c, d = population._coefficients[:, i]
    dx = np.log(mass) - grid[i]
    centers = (((a * dx + b) * dx + c) * dx + d)[:, :2]
    x, y = [np.arange(min(m) - 0.4, max(m) + 0.4, 0.03) for m in centers.T]
    points = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    batch = jax.jit(jax.vmap(lambda z: jnp.exp(population.log_density(mass, z))))
    total = sum(np.asarray(batch(p)).sum(axis=0) for p in np.array_split(points, 32))
    np.testing.assert_allclose(total * 0.03**2, np.ones(11), atol=3e-5)


def test_partial_support_and_evolved_gradients(population):
    def joint(x):
        return jax.scipy.special.logsumexp(population.log_density(x[0], x[1:]))

    evaluate = jax.jit(jax.value_and_grad(joint))
    for mass in (0.7501, 0.91, 1.03, 1.4, 3.0, 6.0):
        x = np.array([mass, 1.0, -1.0])
        value, grad = evaluate(x)
        assert np.isfinite(value) and np.isfinite(grad).all()
        if jax.config.x64_enabled:
            h = 1.0e-7
            fd = [
                (evaluate(x + d)[0] - evaluate(x - d)[0]) / (2 * h)
                for d in np.eye(3) * h
            ]
            np.testing.assert_allclose(grad, fd, rtol=3e-4, atol=1e-4)
    p = population.log_density(0.91, jnp.zeros(2))
    assert np.isneginf(p[7]) and np.isneginf(p[10]) and np.isfinite(p[8])


def test_full_evolved_sum(population):
    # Compare windowed JAX evaluation to every evolved row, including
    # repeated and reversed masses. Independent quadrature over metallicity.
    from scipy.special import logsumexp
    from scipy.interpolate import PPoly

    p = population
    evaluate = jax.jit(p.log_density)
    t, v = np.polynomial.legendre.leggauss(96)
    for i, mass in [(7, 0.86), (8, 0.91), (5, 1.14), (0, 3.2)]:
        x = np.log(mass)
        tracks = PPoly(p._coefficients, p._grid)(x)
        left, right = (tracks[p._indices[i, :, k]] for k in (0, 1))
        ms = (
            left[:, None, :2]
            + (right - left)[:, None, :2]
            * right[:, None, 3:]
            * (t[None, :, None] + 1)
            / 4
        )
        w = left[:, 2, None] * p._weights[i, :, None] * v / 2
        data = p._evolved[p._starts[i] : p._starts[i + 1]]
        h = p._bandwidth
        ew = (
            data[:, 1]
            * 35
            / (32 * h)
            * np.maximum(1 - ((data[:, 0] - x) / h) ** 2, 0) ** 3
        )
        mags = np.vstack([ms.reshape(-1, 2), data[:, 2:]])
        weights = np.r_[w.ravel(), ew]
        assert ew.sum() > 0 and w.sum() > 0
        for obs in (data[ew.argmax(), 2:], left[w.sum(axis=1).argmax(), :2]):
            r = (mags - obs) @ p._whitener.T
            expected = (
                logsumexp(-0.5 * (r * r).sum(axis=1), b=weights / weights.sum())
                - p._log_norm
            )
            np.testing.assert_allclose(evaluate(mass, obs)[i], expected, atol=3.0e-4)


def test_turnoff_excludes_terminal_bridge():
    from gapmoe.lens_population import _turnoffs
    from gapmoe.source_star import ROMAN_ISOCHRONE_TABLE

    data = np.loadtxt(ROMAN_ISOCHRONE_TABLE, usecols=(1, 3, 4, 6, 10))
    ends = _turnoffs(ROMAN_ISOCHRONE_TABLE)
    terminal = data[data[:, 4] == 9]
    assert len(terminal)
    for i, t, z, m, _ in terminal:
        assert ends[int(i), round(t, 6), z][2] < m


def test_refinement_conserves_probability_and_does_not_bridge_knots():
    from gapmoe.lens_population import _refine

    data = _refine(
        np.array([1.0, 1.0, 1.0, 1.0]),
        np.array([0.1, 0.1, 0.4, 0.4]),
        np.array([[0.0, 1.0], [2.0, 1.0], [50.0, 3.0], [51.0, 3.0]]),
        2,
        np.eye(2) * 0.1,
        0.01,
    )
    assert len(data) > 4
    for y, prob, mean in [(1.0, 0.2, 1.0), (3.0, 0.8, 50.5)]:
        subset = data[data[:, 3] == y]
        assert subset[:, 1].sum() == pytest.approx(prob)
        assert np.average(subset[:, 2], weights=subset[:, 1]) == pytest.approx(mean)
