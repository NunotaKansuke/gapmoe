import genulens
import numpy as np

from gapmoe import MagnitudeCalibration
from gapmoe.source_selection import CmdCoordinates, GenulensCmdPriorBuilder


def test_roman_bar_table_recovers_direct_color_bin_and_conditional_radius():
    bands = ("F087mag", "F146mag")
    generator = genulens.ForwardSourceGenerator.load_default_for_bands(bands)
    coords = CmdCoordinates(bands[1], *bands)
    # A bright CMD region with evolved stars. The bin area converts density
    # to probability, retaining all stars outside the bin in the denominator.
    table = GenulensCmdPriorBuilder(generator, genulens).build(
        coords, reference_edges=[-5, 3], color_edges=[0.5, 2.5],
        smoothing_sigma_bins=0, component_indices=[8],
    )
    assert table.metadata["cmd_sampling"] == "genulens_component_quadrature"
    p = float(table.density_by_component[0, 0, 0]) * 16
    expected_log_radius = table.log_radius_moment_by_component[0, 0, 0] * 16 / p
    points = genulens.SourcePopulationPrior.points_for_component(8)
    counts = np.random.default_rng(712).multinomial(80000, [v.weight for v in points])
    selected = []
    for seed, (point, count) in enumerate(zip(points, counts), 741):
        query = genulens.ForwardSourceQuery()
        query.component_index = 8
        query.use_default_log_age = query.use_default_metallicity = False
        query.log_age, query.metallicity_mh = point.log_age, point.metallicity_mh
        sample = generator.sample_many(query, int(count), seed)
        rows = sample.to_numpy()
        mag = rows[:, sample.columns.index("M_F146mag_S")]
        color = rows[:, sample.columns.index("M_F087mag_S")] - mag
        inside = (mag >= -5) & (mag <= 3) & (color >= 0.5) & (color <= 2.5)
        selected.append(np.log(rows[inside, sample.columns.index("R_S")]))
    log_radius = np.concatenate(selected)
    n = counts.sum()
    assert abs(len(log_radius) / n - p) < 5 * np.sqrt(p * (1-p) / n)
    assert abs(log_radius.mean() - expected_log_radius) < 5 * log_radius.std() / np.sqrt(len(log_radius))


def test_roman_microjy_zero_point():
    calibration = MagnitudeCalibration.roman_microjy("F146mag", "Fs_W")
    np.testing.assert_allclose(calibration.zero_point - 2.5 * np.log10(3631e6), -1.03059436)


def test_radius_relation_uses_genulens_table():
    from gapmoe.source_star import ROMAN_ISOCHRONE_TABLE

    assert ROMAN_ISOCHRONE_TABLE.samefile(genulens.resolve_isochrone_table())
