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
