import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import PPoly

from gapmoe import LensPopulation
from gapmoe.sonora import _bracket


@pytest.fixture(scope="module")
def population():
    return LensPopulation.from_genulens(
        ("F062mag", "F213mag"), covariance=np.eye(2) * 0.05**2, substellar="sonora"
    )


def test_no_age_or_metallicity_extrapolation():
    assert not _bracket([1.0, 10.0], 12.0)
    assert not _bracket([-0.5, 0.0, 0.5], -0.6)


def test_partial_coverage(population):
    for m, missing in [
        (0.01, [7, 10]),
        (0.05, [0, 1, 7, 10]),
        (0.085, [0, 1, 2, 7, 10]),
        (0.35, []),
    ]:
        expected = np.zeros(11)
        expected[missing] = 1
        np.testing.assert_array_equal(population.unmodeled_probability(m), expected)


def bulge_tracks(p, mass):
    tracks = PPoly(p._coefficients, p._grid)(np.log(mass))
    return tracks[p._indices[8, p._weights[8] > 0, 0], :2]


def test_low_mass_normalization(population):
    centers = bulge_tracks(population, 0.05)
    x, y = [np.arange(m.min() - 0.35, m.max() + 0.35, 0.035) for m in centers.T]
    points = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    pdf = jax.jit(jax.vmap(lambda b: jnp.exp(population.log_density(0.05, b)[8])))
    integral = (
        sum(np.asarray(pdf(a)).sum() for a in np.array_split(points, 32)) * 0.035**2
    )
    assert integral == pytest.approx(1.0, abs=5e-5)


def test_transition_gradients(population):
    with jax.experimental.enable_x64():
        evaluate = jax.jit(
            jax.value_and_grad(lambda m, b: population.log_density(m, b)[8])
        )
        for mass in (0.05, 0.08, 0.085, 0.09, 0.095, 0.10):
            mags = bulge_tracks(population, mass)[0] + 0.02
            v, g = evaluate(mass, mags)
            h = 1.0e-8
            fd = (evaluate(mass + h, mags)[0] - evaluate(mass - h, mags)[0]) / (2 * h)
            assert np.isfinite(v) and np.isfinite(g)
            np.testing.assert_allclose(g, fd, rtol=2e-4, atol=2e-4)
