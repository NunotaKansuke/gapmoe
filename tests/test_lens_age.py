"""Independent integrals for conditional host light on a synthetic age grid."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import ndtr

from gapmoe.lens_age import AgeGrid
from gapmoe.lens_population import _cells


def grid(tmp_path, mode="continuous", omit=None):
    path = tmp_path / "age.dat"
    metals = [-0.5, 0.0]
    ages = [50.0, 75.0, 100.0, 125.0, 150.0]
    with path.open("w") as f:
        print("# Photometric system: Roman pre-launch filters, 2024, Vegamags", file=f)
        print("# Zini MH logAge Mass label F062mag F213mag", file=f)
        for age in ages:
            for z in metals:
                if (age, z) == omit:
                    continue
                for m in [0.1, 0.2, 0.4]:
                    # Independent affine magnitude shifts in age and metallicity.
                    print(0, z, np.log10(age) + 6, m, 0, age / 100.0, z, file=f)
    group = [
        (np.log10(age) + 6, z, i, 1.0, 0.1)
        for i, (age, z) in enumerate((age, z) for age in ages[::2] for z in metals)
    ]
    cells = [_cells(2 * i, metals, k, mode)[0] for i in range(3) for k in range(2)]
    return AgeGrid.build(
        0, path, ("F062mag", "F213mag"), group, cells, np.array([[0.0]]), 0.01
    )


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_cell_probabilities(tmp_path, mode):
    g = grid(tmp_path, mode)

    # Compare the entire normalized conditional against exact Gaussian integrals.
    def uniform(lo, hi, obs):
        return (ndtr((hi - obs) / 0.25) - ndtr((lo - obs) / 0.25)) / (hi - lo)

    obs = np.array([0.9, -0.1])
    ages = np.array([0.5, 0.75, 1.25, 1.5])
    age = uniform(ages[:-1], ages[1:], obs[0])
    if mode == "continuous":
        metal = uniform(np.array([-0.5, -0.25]), np.array([-0.25, 0]), obs[1])
    else:
        metal = np.exp(-0.5 * ((obs[1] - np.array([-0.5, 0])) / 0.25) ** 2) / (
            0.25 * np.sqrt(2 * np.pi)
        )
    w = np.array([[1.0, 2.0], [4.0, 1.0], [1.0, 3.0]])
    expected = age @ w @ metal / w.sum()
    density = jax.jit(
        lambda x: g.average(
            x,
            jnp.asarray(obs),
            jnp.asarray(w.reshape(1, -1)),
            jnp.eye(2) * 4,
            0.01,
            -5.0,
        )
    )
    actual = np.exp(float(density(np.log(0.2)))) / (2 * np.pi * 0.25**2)
    assert actual == pytest.approx(expected, rel=1.0e-5)
    for mass in [0.05, 0.1, 0.4, 0.6]:
        assert float(density(np.log(mass))) == pytest.approx(-5.0, abs=1.0e-5)
    for edge in [g.grid[0], g.grid[0] + 0.02, g.grid[-1] - 0.02, g.grid[-1]]:
        assert np.isfinite(float(jax.grad(density)(edge)))


def test_missing_track(tmp_path):
    with pytest.raises(ValueError, match="track"):
        grid(tmp_path, omit=(75.0, 0.0))
