"""Tests of the density measure independent of a particular event."""

from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from gapmoe._density_interp import interpolate
from gapmoe.density import histogram_backend as backend
from gapmoe.density import histogram_tables as tables
from gapmoe.source_selection import (
    CmdCoordinates,
    CmdPriorTable,
    ConditionedSourceDensity,
    SourceEvidenceGrid,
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


@pytest.mark.parametrize("explicit", [False, True])
def test_joint_distance_measure_including_legacy_tables(tmp_path, explicit):
    # Uniform space density, with an optional source count column already
    # containing the shell volume. Neither case should acquire a second D^2.
    ds = np.arange(1.0, 7.0)
    raw = np.zeros((len(ds), 37 if explicit else 25))
    raw[:, 0], raw[:, 1], raw[:, 12] = ds * 1000, 1, 1
    header = ""
    if explicit:
        raw[:, 25] = raw[:, 36] = ds**2
        header = "GAPMOE source_base=rhoD_S"
    path = tmp_path / "rho.dat"
    np.savetxt(path, raw, header=header)
    with pytest.warns(UserWarning, match="Legacy distance table"):
        legacy = tables.DistanceDensityTable.from_file(path)
    np.savetxt(path, raw, header="gapmoe foreground=joint\n" + header)
    current = tables.DistanceDensityTable.from_file(path)
    for table in (legacy, current):
        pdf = table.lens_pdf_given_source_array(1.5, ds)
        assert pdf[1] > 0
        np.testing.assert_allclose(pdf, np.where(ds > 1.5, pdf[1], 0))
        np.testing.assert_allclose(table.source_pdf_array(ds) / table.source_pdf(1), ds**2)
        device = backend.DistanceDensityTable.from_tables(SimpleNamespace(distance=table))
        for d in (table, device):
            assert d.lens_pdf_given_source(2.0, 2.0) == 0
            for distance in (2.0, 5.0):
                np.testing.assert_allclose(d.lens_pdf_given_source(1.5, distance), pdf[1], rtol=1e-6)
                np.testing.assert_allclose(d.source_pdf(distance) / d.source_pdf(1.0), distance**2, rtol=1e-6)
        assert jax.grad(device.lens_pdf_given_source, argnums=1)(1.5, 3.0) == 0
    np.savetxt(path, raw, header="gapmoe foreground=conditional")
    with pytest.raises(ValueError, match="Unsupported foreground"):
        tables.DistanceDensityTable.from_file(path)


def test_foreground_event_rate_against_direct_genulens(tmp_path):
    """Compare distance geometry at common mass and speed, without CMD cuts."""
    import genulens

    from gapmoe.pre_runner import PreRunner, _genulens_dirs
    from gapmoe.priors.event_rate import log_event_rate

    l, b = 0.9, -1.5
    path = tmp_path / "rho.dat"
    PreRunner()._run_tool(
        "calc_rho_profile",
        {"l": l, "b": b, "SOURCE": 0, "Dmin": 100, "Dmax": 16000, "Dstep": 25, "ND": 0},
        path,
    )
    with pytest.warns(UserWarning, match="Legacy distance table"):
        table = tables.DistanceDensityTable.from_file(path)

    x = np.arange(0.05, 16, 0.1)
    i, j = np.triu_indices(len(x), 1)
    dl, ds = x[i], x[j]
    rate = np.exp([log_event_rate(1, a, b_, 1) for a, b_ in zip(dl, ds)])
    weight = table.source_pdf_array(ds) * table.lens_pdf_given_source_array(dl, ds) * rate
    expected = np.average(ds > 9, weights=weight)

    cfg = genulens.Config(l=l, b=b, n_simu=20000, seed=12741)
    cfg.input_dir = str(_genulens_dirs()[1])
    cfg.model.nsd.enabled = 0
    cfg.sampling.small_gamma = 1
    cfg.sampling.gamma_ds = 2
    events = genulens.simulate(cfg)
    a = dict(zip(events.columns, events.to_numpy().T))
    # Classic gamma_ds=2 uses (D_S + 10 pc)^2. Remove the offset and
    # the sqrt(M) * mu factors while retaining the importance weights.
    s = a["D_S"]
    w = a["wtj"] * (s / (s + 10)) ** 2 / (a["mu_rel"] * np.sqrt(a["M_L"]))
    w /= w.sum()
    direct = w @ (s > 9000)
    se = np.linalg.norm(w * ((s > 9000) - direct))
    assert abs(expected - direct) < 5 * se
