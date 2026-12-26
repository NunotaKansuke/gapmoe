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
    light = population.photometry(
        {"F062mag": 26.4, "F213mag": 21.8}, mass_ratio=0.1, modeled_only=True
    )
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
    grid = np.linspace(-2.6, 0.1, 2701)
    values = _track(
        grid,
        mass,
        np.stack([np.log(mass), 2 * np.log(mass)], axis=1),
        np.ones(300),
        0.01,
    )
    np.testing.assert_allclose(values[100:-100, 0], grid[100:-100])
    np.testing.assert_allclose(values[100:-100, 1], 2 * grid[100:-100])

    # Convolve the uniform log-mass interval analytically, including its ends.
    def cdf(u):
        u = np.clip(u, -1.0, 1.0)
        return 0.5 + 35 / 32 * (u - u**3 + 3 * u**5 / 5 - u**7 / 7)

    step = np.log(mass[1] / mass[0])
    lo, hi = np.log(mass[[0, -1]]) + np.array([-0.5, 0.5]) * step
    expected = (cdf((grid - lo) / 0.01) - cdf((grid - hi) / 0.01)) / step
    np.testing.assert_allclose(values[:, 2], expected, atol=0.2)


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


def test_quadrature_probability_and_turnoff_continuity(population):
    from scipy.interpolate import PPoly

    p = population
    # Both branches use normalized photometric kernels. Integrate their
    # mass weights separately, including the entire compact kernel.
    ms = PPoly(p._coefficients, p._grid).integrate(p._grid[0], p._grid[-1])[:, 2]
    total = (ms[p._indices[:, :, 0]] * p._weights).sum(axis=1)
    for i, (start, stop) in enumerate(zip(p._starts[:-1], p._starts[1:])):
        total[i] += p._evolved[start:stop, 1].sum()
    np.testing.assert_allclose(total, 1.0, atol=1e-9)

    for i, m, b in [
        (7, 0.899, [1.79612866, -0.08490205]),
        (8, 1.137, [3.05785952, 1.12808007]),
    ]:
        light = p.photometry(dict(zip(p.bands, b)), modeled_only=True)

        def f(x):
            return light.component_log_density(x, jnp.zeros(3))[i]

        h = 1e-6
        left, g = jax.value_and_grad(f)(m - h)
        right, k = jax.value_and_grad(f)(m + h)
        assert np.isfinite([left, right, g, k]).all()
        assert abs(float(right - left)) < 0.02
        np.testing.assert_allclose(g, k, rtol=0.02, atol=0.1)


def test_coverage_and_explicit_outside_model(population):
    from dataclasses import replace

    p = population
    with pytest.raises(ValueError, match="outside"):
        p.photometry(dict.fromkeys(p.bands, 20.0))

    # Normalized synthetic control, not a proposed brown dwarf prior.
    def outside(mass, mags):
        return jnp.full(11, -jnp.log(2 * jnp.pi) - 0.5 * jnp.sum(mags**2))

    complete = replace(p, _outside=outside)
    np.testing.assert_array_equal(p.unmodeled_probability(0.35), np.zeros(11))
    np.testing.assert_array_equal(p.unmodeled_probability(0.05), np.ones(11))
    np.testing.assert_array_equal(complete.unmodeled_probability(0.05), np.zeros(11))
    b = jnp.array([1.0, 2.0])
    for mass in (0.05, 10.0):
        np.testing.assert_allclose(complete.log_density(mass, b), outside(mass, b))
    evaluate = jax.jit(complete.log_density)
    for mass in (0.09, 0.35, 0.899, 1.137, 2.5):
        missing = p.unmodeled_probability(mass)
        expected = jnp.exp(p.log_density(mass, b)) + missing * jnp.exp(outside(mass, b))
        np.testing.assert_allclose(
            jnp.exp(evaluate(mass, b)), expected, atol=1e-6, rtol=1e-4
        )


def test_marginal_recovery_across_low_mass_edge(population):
    # Integrate the measured photometry branch. With the unmodeled
    # outcome the conditional measure must have unit mass for every component.
    p = population
    mass = 0.09
    from scipy.interpolate import PPoly

    centers = PPoly(p._coefficients, p._grid)(np.log(mass))[:, :2]
    x, y = [np.arange(min(m) - 0.4, max(m) + 0.4, 0.04) for m in centers.T]
    points = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    batch = jax.jit(jax.vmap(lambda b: jnp.exp(p.log_density(mass, b))))
    integral = (
        sum(np.asarray(batch(a)).sum(axis=0) for a in np.array_split(points, 64))
        * 0.04**2
    )
    missing = p.unmodeled_probability(mass)
    assert np.all((missing > 0) & (missing < 1))
    np.testing.assert_allclose(integral + missing, 1.0, atol=5e-5)

    # Fill the uncovered fraction with an independently normalized Gaussian.
    # Integrating over magnitudes alone now recovers the entire prior.
    from dataclasses import replace

    def outside(m, b):
        r = (b - centers.mean(axis=0)) / 0.05
        return jnp.full(11, -np.log(2 * np.pi * 0.05**2) - 0.5 * jnp.dot(r, r))

    full = replace(p, _outside=outside)

    def density(b):
        light = full.photometry(dict(zip(p.bands, b)), mass_ratio=0.2)
        return jnp.exp(light.component_log_density(1.2 * mass, jnp.zeros(3)))

    batch = jax.jit(jax.vmap(density))
    total = sum(np.asarray(batch(a)).sum(axis=0) for a in np.array_split(points, 64))
    np.testing.assert_allclose(total * 0.04**2, 1.0, atol=5e-5)
