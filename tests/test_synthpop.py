import itertools

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord

from gapmoe import SynthPopEvents


def catalogs():
    lens = dict(Mass=[.5, 1., 2.], Dist=[3., 1., 3.], mul=[-2., 3., 5.],
                mub=[4., -2., 1.], pop=[0, 1, 1])
    source = dict(Dist=[1., 3., 7., .5], mul=[1., -3., 0., 6.],
                  mub=[4., 2., 5., -1.], pop=[2, 3, 2, 3])
    return lens, source


def test_foreground_rank_and_physical_measure_against_all_pairs():
    lens, source = catalogs()
    sampler = SynthPopEvents(lens, source, l_deg=1., b_deg=-3.)
    expected = {(i, j) for i, j in itertools.product(range(3), range(4))
                if lens["Dist"][i] < source["Dist"][j]}
    assert sampler.pair_count == len(expected)
    rows = sampler._pairs(np.arange(len(expected)))
    assert set(zip(rows["lens_index"], rows["source_index"])) == expected
    for row in rows:
        i, j = row["lens_index"], row["source_index"]
        speed = u.mas / u.yr
        relative = SkyCoord(
            l=1*u.deg, b=-3*u.deg, frame="galactic",
            pm_l_cosb=(lens["mul"][i]-source["mul"][j])*speed,
            pm_b=(lens["mub"][i]-source["mub"][j])*speed,
        ).icrs
        north, east = relative.pm_dec.to_value(speed), relative.pm_ra_cosdec.to_value(speed)
        np.testing.assert_allclose([row["mu_N"], row["mu_E"]], [north, east])
        ml, dl, ds = lens["Mass"][i], lens["Dist"][i], source["Dist"][j]
        theta = np.sqrt(8.1439 * ml * (1/dl-1/ds))
        assert row["weight"] == pytest.approx(2*theta*np.hypot(north, east))
        assert row["source_pop"] == source["pop"][j]
    draws = sampler.sample(40000, rng=123)
    for i, j in expected:
        count = np.sum((draws["lens_index"] == i) & (draws["source_index"] == j))
        assert count == pytest.approx(40000/len(expected), rel=.04)


def test_catalog_api_and_empty_support():
    lens, source = catalogs()

    class Model:
        def __init__(self, catalog):
            self.catalog = catalog

        def init_populations(self):
            self.ready = True

        def process_location(self, l, b, area, solid_angle_unit, save_data):
            assert self.ready and (l, b, area, solid_angle_unit, save_data) == (0, -3, .02, "deg^2", False)
            return self.catalog, {}

    sampler = SynthPopEvents.from_models(Model(lens), Model(source), l_deg=0, b_deg=-3, solid_angle_deg2=.02)
    assert sampler.pair_count == 4
    with pytest.raises(ValueError, match="no foreground"):
        SynthPopEvents(lens, dict(source, Dist=[.1]*4), l_deg=0, b_deg=-3)


def test_flow_physical_density_and_roundtrip(tmp_path):
    pytest.importorskip("flowjax")
    import jax
    import jax.numpy as jnp
    from gapmoe import SynthPopFlow

    rng = np.random.default_rng(55)
    def stars():
        return dict(Mass=rng.uniform(.1, 1., 100), Dist=rng.uniform(1., 10., 100),
                    mul=rng.normal(size=100), mub=rng.normal(size=100), pop=np.zeros(100))
    rows = SynthPopEvents(stars(), stars(), l_deg=-1, b_deg=-3).sample(1024, rng=rng)
    model = SynthPopFlow.fit(rows, selection="test", epochs=1, batch_size=64)
    point = jnp.array([.5, 3., 6., .2, -.5])
    def coordinates(v):
        return model.transform.apply(jnp.array([jnp.log(v[0]), jnp.log(v[1]),
                                                jnp.log(v[2]-v[1]), v[3], v[4]]))
    oracle = model.flow.log_prob(coordinates(point)) + jnp.linalg.slogdet(jax.jacfwd(coordinates)(point))[1]
    np.testing.assert_allclose(model.log_density(*point), oracle, atol=1e-5)
    assert jnp.isneginf(model.log_density(.5, 4., 4., 0., 0.))
    assert jnp.isfinite(jax.grad(lambda x: model.log_density(*x))(point)).all()
    path = tmp_path / "field.eqx"
    model.save(path)
    restored = SynthPopFlow.load(path)
    assert restored.field == (-1., -3.) and restored.selection == "test"
    draws = np.asarray(restored.sample(jax.random.key(0), 100))
    np.testing.assert_array_equal(draws, model.sample(jax.random.key(0), 100))
    assert np.all(draws[:, 2] > draws[:, 1]) and np.isfinite(restored.log_density(*draws.T)).all()
