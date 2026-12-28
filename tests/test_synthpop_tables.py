from types import SimpleNamespace

import numpy as np
import pytest

from gapmoe import Histogram
from gapmoe.density.histogram_backend import HistogramDensity
from gapmoe.density.histogram_tables import HistogramTables


def test_synthpop_standard_tables_and_separate_source(tmp_path):
    pytest.importorskip("gapmoe_synthpop")
    pd = pytest.importorskip("pandas")

    class Field:
        def __init__(self, name, source):
            pop = SimpleNamespace(name=name, scale_factor=1.0, solid_angle_sr=1.0)
            self.model = SimpleNamespace(
                populations=[pop],
                parms=SimpleNamespace(random_seed=7, model_name="fixture"),
            )
            self.source = source

        def counts_on(self, edges):
            return np.diff((1000 * edges) ** 3)[None, :] / 3

        def stars(self, distances, components):
            rank = np.arange(len(components))
            frame = pd.DataFrame(
                {
                    "Mass": 0.2 + 0.01 * (rank % 20),
                    "mul": distances + (rank % 13) / 14.0,
                    "mub": 0.1 * (rank % 5),
                }
            )
            # A cut on source stars alone changes their density and component mixture.
            return frame.iloc[::2] if self.source else frame

    sampler = SimpleNamespace(
        edges=np.arange(4.0),
        l_deg=1.0,
        b_deg=-3.0,
        _lens=Field("thin_disk_1", False),
        _source=Field("bulge", True),
        _basis=np.eye(2),
    )
    options = {
        "rng": 71,
        "stars_per_component": 80,
        "pairs_per_group": 256,
        "motion_stride": 1,
    }
    backend = Histogram.from_synthpop(sampler, tmp_path / "field", **options)
    result = backend.pre_run
    assert np.loadtxt(result.mass_path).shape == (80, 13)
    assert result.rho_path.read_text().startswith("# gapmoe foreground=joint\n")
    assert np.loadtxt(result.rho_path).shape == (3, 37)
    tables = HistogramTables.from_pre_run(result)
    np.testing.assert_allclose(tables.distance.lens_density_by_component[:, 0], 1.0)
    distances = np.array([0.5, 1.5, 2.5])
    np.testing.assert_allclose(
        tables.distance.base_source_density_by_component[:, 8], 0.5 * distances**2
    )
    assert np.sum(tables.distance.base_source_density_by_component[:, 0]) == 0
    assert tables.murel.has_source_groups
    assert len(tables.murel.pairs) == 3
    block = tables.murel.rows[:72]
    # At the first distance pair north is negative. East can have either sign.
    assert np.sum(block[np.abs(block[:, 3]) < np.pi / 2, 5]) == 0
    assert block[:, 5].sum() * 2 * np.pi / 72 == pytest.approx(1.0)
    np.testing.assert_array_equal(block[:, 5], block[:, 13])  # source group 'bulge'
    density = HistogramDensity.from_pre_run(Histogram.open(result.output_dir).pre_run)
    assert np.isfinite(density.log_density(0.3, 0.5, 1.5, -1.0, 0.2))
    with pytest.raises(FileExistsError):
        Histogram.from_synthpop(sampler, result.output_dir, **options)
