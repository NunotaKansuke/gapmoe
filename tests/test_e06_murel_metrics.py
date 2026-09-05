"""Independent E06 acceptance checks for smooth source-group murel tables."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gapmoe.density.histogram_backend import MurelHistogram
from gapmoe.density.histogram_tables import HistogramTables
from e06_murel_oracle import RawMurelOracle, distance_quadrature_weights, weighted_quantile


def _raw_density(x: np.ndarray, y: np.ndarray, value: np.ndarray, *, lower: float, upper: float) -> np.ndarray:
    """Independent piecewise-linear/exponential-tail oracle for a raw column."""
    left_rate = np.clip(np.polyfit(x[:3], np.log(y[:3]), 1)[0], 1.0 / (3.0 * np.median(np.diff(x))), 5.0 / np.median(np.diff(x)))
    right_rate = np.clip(-np.polyfit(x[-3:], np.log(y[-3:]), 1)[0], 1.0 / (3.0 * np.median(np.diff(x))), 5.0 / np.median(np.diff(x)))
    middle = np.interp(value, x, y)
    return np.where(value < x[0], y[0] * np.exp(-left_rate * (x[0] - value)), np.where(value > x[-1], y[-1] * np.exp(-right_rate * (value - x[-1])), middle))


def _normalised_column(x: np.ndarray, shape: np.ndarray, *, lower: float, upper: float) -> np.ndarray:
    probe = np.linspace(lower, upper, 100_001)
    return shape / np.trapezoid(_raw_density(x, shape, probe, lower=lower, upper=upper), probe)


def _write_grouped_histogram(path: Path) -> None:
    """Four complete cells, two normalized groups, and three exact zero groups."""
    mu_x = np.array([1.0, 3.0, 5.0])
    # A literal zero is the generator's padding sentinel for phi, not a bin.
    phi_x = np.array([-2.0, -0.5, 2.0])
    lines = [
        "# Grid: DL [0, 1000] step 500 pc (2 bins)",
        "# Grid: DS [500, 2500] step 1000 pc (2 bins)",
    ]
    for ds in (1000.0, 2000.0):
        for dl in (250.0, 750.0):
            shift = (ds + dl) / 10_000.0
            mu_columns = np.stack((
                _normalised_column(mu_x, np.array([0.7 + shift, 1.3, 0.5 + shift]), lower=0.0, upper=80.0),
                _normalised_column(mu_x, np.array([0.5, 1.1 + shift, 0.8]), lower=0.0, upper=80.0),
            ), axis=1)
            phi_columns = np.stack((
                _normalised_column(phi_x, np.array([0.7, 1.0 + shift, 0.6]), lower=-np.pi, upper=np.pi),
                _normalised_column(phi_x, np.array([0.5 + shift, 0.9, 0.8]), lower=-np.pi, upper=np.pi),
            ), axis=1)
            for i in range(3):
                mu_groups = [*mu_columns[i], 0.0, 0.0, 0.0]
                phi_groups = [*phi_columns[i], 0.0, 0.0, 0.0]
                lines.append(" ".join(str(v) for v in (ds, dl, mu_x[i], phi_x[i], sum(mu_groups), sum(phi_groups), *mu_groups, *phi_groups)))
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def grouped_murel(tmp_path: Path):
    path = tmp_path / "source_group_murel.dat"
    _write_grouped_histogram(path)
    # Only the murel member is read by BackendMurelHistogram.from_tables.
    raw = HistogramTables.__new__(HistogramTables)
    from gapmoe.density.histogram_tables import MurelHistogram as RawMurelHistogram
    raw.murel = RawMurelHistogram.from_file(path)
    return raw.murel, MurelHistogram.from_tables(raw, interpolation="bilinear"), MurelHistogram.from_tables(raw, interpolation="nearest")


def _grid_evaluator(evaluator, coordinate: str):
    if coordinate == "mu":
        return jax.jit(lambda dl, ds, weights, grid: jax.vmap(lambda x: evaluator.densities(dl, ds, x, 0.3, weights)[0])(grid))
    return jax.jit(lambda dl, ds, weights, grid: jax.vmap(lambda x: evaluator.densities(dl, ds, 3.0, x, weights)[1])(grid))


def _oracle_grid(oracle, coordinate: str, dl: float, ds: float, weights: np.ndarray, grid: np.ndarray):
    if coordinate == "mu":
        return oracle.nearest(dl, ds, grid, 0.3, weights)[0]
    return oracle.nearest(dl, ds, 3.0, grid, weights)[1]


def _integral(
    evaluate_grid,
    dl: float,
    ds: float,
    weights: np.ndarray,
    *,
    coordinate: str,
    points: int = 16_385,
) -> float:
    grid = np.linspace(1.0e-6, 80.0, points) if coordinate == "mu" else np.linspace(-np.pi, np.pi, points)
    values = evaluate_grid(dl, ds, jnp.asarray(weights), jnp.asarray(grid))
    return float(np.trapezoid(np.asarray(values), grid))


def test_e06_smooth_source_group_quadrature_node_parity_and_change_budget(grouped_murel) -> None:
    raw, smooth, nearest = grouped_murel
    nonzero_groups = (np.eye(5)[0], np.eye(5)[1])
    mixed = np.array([0.35, 0.65, 0.0, 0.0, 0.0])
    queries = [(ds / 1000.0, dl / 1000.0) for ds in raw.ds_values for dl in raw.dl_values]
    queries += [(1.5, 0.5)]
    smooth_grids = {coordinate: _grid_evaluator(smooth, coordinate) for coordinate in ("mu", "phi")}
    oracle = RawMurelOracle(raw)

    for ds, dl in queries:
        for weights in (*nonzero_groups, mixed):
            for coordinate in ("mu", "phi"):
                assert _integral(smooth_grids[coordinate], dl, ds, weights, coordinate=coordinate) == pytest.approx(1.0, abs=5e-3)
        # Positivity is evaluated on the complete quadrature grid, not only at nodes.
        for coordinate in ("mu", "phi"):
            grid = np.linspace(1.0e-6, 80.0, 4097) if coordinate == "mu" else np.linspace(-np.pi, np.pi, 4097)
            values = smooth_grids[coordinate](dl, ds, jnp.asarray(mixed), jnp.asarray(grid))
            assert float(np.min(values)) >= -1.0e-14

    # Reverse AD is checked independently of the JVP below at every original
    # pair centre and every cell midpoint, for every populated source group.
    for ds, dl in queries:
        for weights in nonzero_groups:
            for index in (0, 1):
                reverse = jax.grad(
                    lambda distances: smooth.densities(
                        distances[0], distances[1], 3.0, 0.4,
                        jnp.asarray(weights),
                    )[index]
                )(jnp.asarray([dl, ds]))
                assert np.all(np.isfinite(np.asarray(reverse)))

    for ds, dl in [(ds / 1000.0, dl / 1000.0) for ds in raw.ds_values for dl in raw.dl_values]:
        # The original-node fixture grid covers both interpolated marginals.
        mu_grid = jnp.asarray(np.linspace(0.25, 12.0, 21))
        phi_grid = jnp.asarray(np.linspace(-np.pi, np.pi, 21))
        np.testing.assert_allclose(
            np.asarray(smooth_grids["mu"](dl, ds, jnp.asarray(mixed), mu_grid)),
            _oracle_grid(oracle, "mu", dl, ds, mixed, np.asarray(mu_grid)),
            rtol=3e-6,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(smooth_grids["phi"](dl, ds, jnp.asarray(mixed), phi_grid)),
            _oracle_grid(oracle, "phi", dl, ds, mixed, np.asarray(phi_grid)),
            rtol=3e-6,
            atol=1e-12,
        )

    for coordinate in ("mu", "phi"):
        grid = np.linspace(1.0e-6, 80.0, 8193) if coordinate == "mu" else np.linspace(-np.pi, np.pi, 8193)
        for weights in nonzero_groups:
            changes = []
            distance_weights = []
            quadrature = distance_quadrature_weights(
                np.linspace(1.0, 2.0, 9), np.linspace(0.25, 0.75, 9)
            )
            for ds_index, ds in enumerate(np.linspace(1.0, 2.0, 9)):
                for dl_index, dl in enumerate(np.linspace(0.25, 0.75, 9)):
                    smooth_values = smooth_grids[coordinate](dl, ds, jnp.asarray(weights), jnp.asarray(grid))
                    nearest_values = _oracle_grid(oracle, coordinate, dl, ds, weights, grid)
                    changes.append(0.5 * np.trapezoid(np.abs(np.asarray(smooth_values) - np.asarray(nearest_values)), grid))
                    distance_weights.append(quadrature[ds_index, dl_index])
            assert np.average(changes, weights=distance_weights) <= 0.05
            assert weighted_quantile(changes, distance_weights, 0.95) <= 0.15

    # Independently integrate each normalized conditional marginal before
    # forming its product.  With one ML quadrature node in this deterministic
    # fixture, this is the ML/DL/DS marginal contribution at every sampled
    # (DL, DS) point.  Do not replace this with the algebraic assertion that a
    # normalized interpolation "must" leave the marginal unchanged: the
    # numerical tails and the two independent quadratures are acceptance data.
    marginal_changes = []
    distance_points = [
        (ds, dl)
        for ds in np.linspace(1.0, 2.0, 9)
        for dl in np.linspace(0.25, 0.75, 9)
    ]
    for weights in nonzero_groups:
        for ds, dl in distance_points:
            smooth_product = 1.0
            nearest_product = 1.0
            for coordinate in ("mu", "phi"):
                smooth_product *= _integral(
                    smooth_grids[coordinate], dl, ds, weights,
                    coordinate=coordinate, points=4_097,
                )
                grid = np.linspace(1.0e-6, 80.0, 4_097) if coordinate == "mu" else np.linspace(-np.pi, np.pi, 4_097)
                nearest_product *= np.trapezoid(
                    _oracle_grid(oracle, coordinate, dl, ds, weights, grid), grid
                )
            change = abs(smooth_product - nearest_product)
            marginal_changes.append(change)
            assert change <= 5.0e-3
    assert max(marginal_changes) <= 5.0e-3

    # A declared zero-mass source group is never renormalized or divided by.
    zero = np.eye(5)[2]
    for ds, dl in queries:
        assert _integral(smooth_grids["mu"], dl, ds, zero, coordinate="mu") == pytest.approx(0.0, abs=1e-12)
        assert _integral(smooth_grids["phi"], dl, ds, zero, coordinate="phi") == pytest.approx(0.0, abs=1e-12)

    # Distances are differentiable through a cell, and the two sides of each
    # tabulated boundary agree within the section-11.4 continuity budget.
    # Probe every interior DL and DS boundary, not one representative edge.
    for boundary, fixed, is_dl in ((0.5, 1.5, True), (1.5, 0.5, False)):
        local_spacing = 0.5 if is_dl else 1.0
        eps = 1.0e-8 * local_spacing
        for coordinate, grid in (("mu", np.array([3.0])), ("phi", np.array([0.4]))):
            evaluate = smooth_grids[coordinate]
            if is_dl:
                left = float(evaluate(boundary - eps, fixed, jnp.asarray(mixed), jnp.asarray(grid))[0])
                right = float(evaluate(boundary + eps, fixed, jnp.asarray(mixed), jnp.asarray(grid))[0])
            else:
                left = float(evaluate(fixed, boundary - eps, jnp.asarray(mixed), jnp.asarray(grid))[0])
                right = float(evaluate(fixed, boundary + eps, jnp.asarray(mixed), jnp.asarray(grid))[0])
            assert abs(left - right) <= 1.0e-6 * max(1.0, abs(left), abs(right))
    for index in (0, 1):
        value, tangent = jax.jvp(
            lambda distances: smooth.densities(distances[0], distances[1], 3.0, 0.4, jnp.asarray(mixed))[index],
            (jnp.asarray([0.5, 1.5]),),
            (jnp.asarray([0.1, -0.1]),),
        )
        assert np.isfinite(float(value))
        assert np.isfinite(float(tangent))
