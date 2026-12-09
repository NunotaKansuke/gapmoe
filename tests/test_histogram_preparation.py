from types import SimpleNamespace

import numpy as np
import pytest

from gapmoe import Histogram
from gapmoe.density.histogram_backend import DistanceDensityTable as JaxDistance
from gapmoe.density.histogram_tables import HistogramTables
from gapmoe.histogram_preparation import _precision


def test_common_preparation_and_adaptive_counts(tmp_path):
    pytest.importorskip("gapmoe_synthpop")
    from gapmoe import SynthPopEvents

    pd = pytest.importorskip("pandas")
    pytest.importorskip("genulens.pre_gapmoe")
    edges = np.arange(4.0)
    counts = np.diff(edges**3)
    pop = SimpleNamespace(name="bulge", solid_angle_sr=1.0)
    model = SimpleNamespace(
        populations=[pop], parms=SimpleNamespace(model_name="fixture", random_seed=4)
    )
    native = SimpleNamespace(
        model=model,
        profiles=[(edges, counts)],
        counts_on=lambda e: np.diff(e**3)[None, :],
        stars=lambda d, c: pd.DataFrame(
            {
                "Mass": 0.3 + np.random.random(len(d)) * 0.1,
                "mul": np.random.normal(size=len(d)),
                "mub": np.random.normal(size=len(d)),
            }
        ),
    )
    field = object.__new__(SynthPopEvents)
    field._lens = field._source = native
    field.l_deg, field.b_deg, field.edges, field._basis = 1.0, -3.0, edges, np.eye(2)
    options = {
        "l": 1.0,
        "b": -3.0,
        "distance_max_pc": 3000,
        "rho_step_pc": 100,
        "murel_distance_step_pc": 1000,
        "n_simu": 1024,
        "err_check": 512,
        "err_target": 0.5,
        "seed": 89,
    }
    grids = []
    for i, galaxy in enumerate(("koshimoto", field)):
        backend = Histogram.prepare(tmp_path / str(i), galaxy=galaxy, **options)
        assert Histogram.open(tmp_path / str(i)).murel_interpolation == "bilinear"
        result = backend.pre_run
        table = HistogramTables.from_pre_run(result)
        from gapmoe.density.histogram_backend import HistogramDensity
        from jax import jit

        assert table.murel.joint is not None
        jax_density = HistogramDensity.from_tables(
            table, murel_interpolation="bilinear"
        )
        point = (0.35, 0.5, 1.5, 2.0, 0.7)
        polar = float(jit(jax_density.density_mu_phi)(*point))
        assert polar > 0
        np.testing.assert_allclose(polar, table.density_mu_phi(*point), rtol=1e-4)
        np.testing.assert_allclose(
            jax_density.density_mu(*point[:-1]),
            table.density_mu(*point[:-1]),
            rtol=1e-4,
        )
        assert np.isfinite(jit(jax_density.sample_direction_given_mass)(*point))
        dl, ds = 0.5, np.array([1.5, 2.5])
        distance = table.distance
        expected = distance.lens_pdf_given_source(dl, ds[0])
        assert expected > 0
        np.testing.assert_allclose(
            distance.lens_pdf_given_source_array(np.full(2, dl), ds), expected
        )
        for d in (distance, JaxDistance.from_tables(table)):
            np.testing.assert_allclose(
                d.lens_pdf_given_source(dl, ds[1]), expected, rtol=1e-5
            )
            assert d.lens_pdf_given_source(2.0, 1.0) == 0
        rows = np.loadtxt(result.murel_path)
        comments = [
            line
            for line in result.murel_path.read_text().splitlines()
            if line.startswith("# precision ")
        ]
        assert len(comments) == 3
        for line in comments:
            fields = dict(t.split("=") for t in line.split()[2:])
            block = rows[
                (rows[:, 0] == float(fields["DS"]))
                & (rows[:, 1] == float(fields["DL"]))
            ]
            speed, angle = block[:, 16], block[:, 18]
            draws = int(fields["Ndraw"])
            assert draws in (512, 1024)
            assert np.all(block[:, 20] == draws)
            assert int(speed.sum()) + int(fields["mu_overflow"]) == draws
            assert bool(int(fields["converged"])) == (
                _precision(speed, draws, 0.5) and _precision(angle, draws, 0.5)
            )
        grids.append((table.mass.log_mass, distance.distance_pc, rows[:, :4]))
    for a, b in zip(*grids):
        np.testing.assert_allclose(a, b, atol=6e-7)


def test_native_source_cmd_survival_and_radius(tmp_path):
    pytest.importorskip("gapmoe_synthpop")
    pd = pytest.importorskip("pandas")
    from gapmoe_synthpop.histogram import _save_source_cmd
    from gapmoe.source_selection import CmdCoordinates, CmdPriorTable

    rows = pd.DataFrame(
        {
            "component": [8, 8],
            "_absolute_V": [4.0, np.nan],
            "_absolute_I": [3.0, np.nan],
            "_radius_rsun": [2.0, np.nan],
            "number": [1.0, 3.0],
        }
    )
    _save_source_cmd(tmp_path, rows, CmdCoordinates("I", "V", "I"))
    t = CmdPriorTable.load_npz(tmp_path / "cmd_prior.npz")
    a = np.diff(t.reference_edges)[:, None] * np.diff(t.color_edges)
    np.testing.assert_allclose((a * t.density_by_component[8]).sum(), 0.25)
    np.testing.assert_allclose(
        (a * t.log_radius_moment_by_component[8]).sum(), 0.25 * np.log(2.0)
    )
    assert np.all(t.density_by_component[:8] == 0)


def test_component_motion_spline_mass_mixing_and_normalization():
    from numpy.polynomial.legendre import leggauss
    from gapmoe.density.joint_motion import (
        NA,
        NR,
        add_motion,
        angular_weights,
        fit_cell,
        motion_counts,
        polar_density,
    )

    counts = motion_counts()
    lens = np.repeat([0, 1], 100)
    north = np.where(lens == 0, 2.0, -5.0)
    add_motion(counts, lens, np.zeros_like(lens), north, north)
    coeff = fit_cell(counts)
    np.testing.assert_allclose(coeff.sum((-2, -1)), 1)
    source = np.eye(5)[0]
    light = np.eye(11)[0]
    heavy = np.eye(11)[1]
    mu = np.sqrt(8.0)
    angles = angular_weights(coeff, mu, light, source, np)
    assert polar_density(angles, np.pi / 4, np) > 100 * polar_density(
        angles, -3 * np.pi / 4, np
    )
    assert angles.sum() > 100 * angular_weights(coeff, mu, heavy, source, np).sum()

    # Integrate each cubic segment independently, including both reflected edges.
    nodes, weights = leggauss(3)
    edges = np.r_[0, (np.arange(NR) + 0.5) / NR, 1]
    norm = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        for t, w in zip(nodes, weights):
            u = (lo + hi + (hi - lo) * t) / 2
            r = 6 * np.sqrt(u / (1 - u))
            dr_du = r / (2 * u * (1 - u))
            norm += (
                w
                * (hi - lo)
                / 2
                * dr_du
                * angular_weights(coeff, r, light, source, np).sum()
            )
    np.testing.assert_allclose(norm, 1, atol=1e-12)
    phase = np.linspace(-np.pi, np.pi, 16 * NA, endpoint=False)
    integrated = np.mean([polar_density(angles, a, np) for a in phase]) * 2 * np.pi
    np.testing.assert_allclose(integrated, angles.sum(), atol=1e-12)
