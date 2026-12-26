"""Tests of the density measure independent of a particular event."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from gapmoe._density_interp import interpolate
from gapmoe.density import histogram_backend as backend, histogram_tables as tables
from gapmoe.source_selection import (
    CmdCoordinates,
    CmdPriorTable,
    SourceEvidenceGrid,
    ConditionedSourceDensity,
)

FIXTURE = Path(__file__).parent / "fixtures" / "small_source_default"


def test_nonuniform_cells_conserve_area_and_match_slopes():
    x = np.array([0.0, 0.4, 0.75, 2.0, 6.0, 7.0])
    y = np.array([[0.0, 3.0, 2.0, 1.0, 0.0, 4.0], [2.0, 2.0, 0.0, 0.0, 1.0, 1.0]]).T
    nodes, weights = np.polynomial.legendre.leggauss(5)
    for i, h in enumerate(np.diff(x)):
        pos = x[i] + h * (nodes + 1) / 2
        vals = interpolate(pos, x, y, np)
        np.testing.assert_allclose(weights @ vals, y[i] + y[i + 1], atol=1e-14)
        assert np.all(vals >= np.minimum(y[i], y[i + 1]) - 1e-14)
        assert np.all(vals <= np.maximum(y[i], y[i + 1]) + 1e-14)
    derivative = jax.jit(
        jax.jacfwd(lambda z: interpolate(z, jnp.asarray(x), jnp.asarray(y), jnp))
    )
    for t in x[1:-1]:
        for side in [-1, 1]:
            np.testing.assert_allclose(
                derivative(t + side * 1.0e-7), derivative(t), atol=1.0e-4
            )
    np.testing.assert_allclose(derivative(0.75), [-0.8, 0.0], atol=1.0e-5)


def test_foreground_integral_matches_independent_quadrature():
    rho = tables.DistanceDensityTable.from_file(FIXTURE / "rho.dat")
    cpu = backend.DistanceDensityTable(
        **{
            k: jnp.asarray(v) if isinstance(v, np.ndarray) else v
            for k, v in vars(rho).items()
        }
    )
    x, y = rho.distance_pc, rho.lens_density_total
    ds = np.array([x[0] / 2, x[0], (x[1] + x[2]) / 2, x[-1], x[-1] * 1.2]) / 1000
    calc = jax.jit(cpu._lens_integral_until)
    for distance, cdf in zip(ds, rho._lens_integral_until_array(ds)):
        expected = quad(
            lambda pc: tables._interp_positive_tail(pc, x, y, lower=0.0),
            0.0,
            distance * 1000.0,
            points=x[x < distance * 1000],
        )[0]
        assert cdf == pytest.approx(expected, rel=1.0e-8)
        assert float(calc(distance)) == pytest.approx(expected, rel=2.0e-5)
    assert float(calc(0.0)) == 0.0


def test_normalized_mass_density_in_linear_mass(tmp_path):
    x = np.array([-2.0, -1.4, -1.0, -0.6, -0.2, 0.05, 0.4])
    path = tmp_path / "mass.dat"
    np.savetxt(path, np.column_stack((x, [0.0, 0.1, 0.2, 0.4, 0.1, 0.001, 0.0])))
    m = tables.MassHistogram.from_file(path)
    pdf = jax.jit(
        backend.MassHistogram(
            jnp.asarray(x), jnp.asarray(m.pdf_mass_by_component)
        ).density_given_component
    )
    a = 10.0**x
    nodes, weights = np.polynomial.legendre.leggauss(6)
    pos = a[1:-2, None] + np.diff(a[1:-1])[:, None] * (1 + nodes) / 2
    density = np.asarray(pdf(pos))[..., 0]
    np.testing.assert_allclose(
        density,
        [[m.density_given_component(z)[0] for z in row] for row in pos],
        rtol=5.0e-5,
    )
    area = (density @ weights) @ np.diff(a[1:-1]) / 2
    for lo, hi in [(0.0, a[1]), (a[-2], np.inf)]:
        area += quad(lambda z: m.density_given_component(z)[0], lo, hi)[0]
    assert area == pytest.approx(1.0, abs=2.0e-6)


def test_unit_cmd_preserves_density_per_kpc():
    t = tables.HistogramTables.from_paths(
        *(FIXTURE / f for f in ("mass.dat", "rho.dat", "murel.dat"))
    )
    cmd = CmdPriorTable(
        coordinates=CmdCoordinates(
            reference_band="Imag", blue_band="Vmag", red_band="Imag"
        ),
        reference_edges=np.array([0.0, 1.0]),
        color_edges=np.array([0.0, 1.0]),
        density_by_component=np.ones((11, 1, 1)),
    )
    point = (0.3, 0.26, 0.6, 5.0, 2.0)
    joint = t.cmd_joint_density(
        *point,
        cmd_prior=cmd,
        reference_magnitude=0.5,
        color=0.5,
        offset_provider=lambda *args: {}
    )
    assert joint == pytest.approx(t.density(*point), rel=1.0e-10)
    b = backend.HistogramDensity.from_tables(t)
    actual = b.cmd_joint_density(
        *point,
        cmd_prior=backend.CmdPriorEvaluator.from_table(cmd),
        reference_magnitude=0.5,
        color=0.5,
        magnitude_offsets=jnp.zeros(3)
    )
    assert float(actual) == pytest.approx(joint, rel=3.0e-5, abs=0.0)
    rho = t.distance
    evidence = SourceEvidenceGrid(
        distance_pc=rho.distance_pc,
        evidence_by_component=np.ones_like(rho.base_source_density_by_component),
    )
    selected = ConditionedSourceDensity.from_base_density(
        rho.distance_pc, rho.base_source_density_by_component, evidence
    )
    ds = np.r_[0.0, rho.distance_pc / 1000.0, rho.distance_pc[-1] / 1000.0 + 1.0]
    np.testing.assert_allclose(
        selected.source_pdf_array(ds),
        rho.with_source_evidence(evidence).source_pdf_array(ds),
    )
    assert selected.source_pdf(ds[-1]) == 0.0
    assert np.trapezoid(selected.source_pdf_array(ds[1:-1]), ds[1:-1]) == pytest.approx(
        1.0
    )


def test_zero_padded_foreground():
    from gapmoe._density_interp import foreground_integral

    x = np.array([20.0, 100.0, 130.0, 170.0, 250.0])
    y = np.array([0.0, 3.0, 2.0, 1.0, 0.0])
    rates = tables._tail_rates(x, y)
    cumulative = tables._cumulative_trapezoid(x, y)
    for pc in [10.0, 60.0, 100.0, 125.0, 170.0, 200.0, 300.0]:
        expected = quad(
            lambda t: tables._interp_positive_tail(t, x, y), 0.0, pc, points=x[x < pc]
        )[0]
        actual = foreground_integral(pc, x, y, cumulative, rates, np)
        assert actual == pytest.approx(expected, rel=1e-10)
