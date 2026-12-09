import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table



def test_shell_and_population_probabilities(monkeypatch):
    pytest.importorskip("gapmoe_synthpop")
    from gapmoe import SynthPopEvents
    from gapmoe.synthpop import _Field

    lens = [(np.array([0, 2]), np.array([8.])), (np.arange(3), np.array([3., 0.]))]
    source = [(np.arange(3), np.array([2., 5.]))]
    monkeypatch.setattr(_Field, "__init__", lambda self, model, *loc: setattr(self, "profiles", model))
    sampler = SynthPopEvents(lens, source, l_deg=1, b_deg=-2, solid_angle_deg2=.01)
    rng = np.random.default_rng(400)
    dl, ds, l, s = sampler._distances(100_000, rng)
    assert np.all((0 < dl) & (dl < ds) & (ds < 2))
    # Foreground shell pair masses: 4*2/2, 4*5, 7*5/2.
    np.testing.assert_allclose(np.bincount(2*s+l) / len(dl),
                               np.array([4, 0, 20, 17.5])/41.5, atol=.004)
    same = (l == 1) & (s == 1)
    np.testing.assert_allclose([(dl[same]**3).mean(), (ds[same]**3).mean()],
                               [1+7/3, 1+14/3], atol=.04)
    pop = sampler._components(sampler._lens_counts, l, rng)
    assert np.mean(pop[l == 0]) == pytest.approx(.75, abs=.008)
    assert np.all(pop[l == 1] == 0)


def test_native_bulge_against_independent_catalogs(tmp_path, monkeypatch):
    pytest.importorskip("gapmoe_synthpop")
    from gapmoe import SynthPopEvents

    synthpop = pytest.importorskip("synthpop")
    from synthpop.constants import DEFAULT_MODEL_DIR
    from synthpop.population import Population

    # Exercise upstream's native below-grid branch without external isochrone data.
    band = "2MASS_Ks"
    monkeypatch.setattr(Population, "get_evolution_class",
                        lambda self: SimpleNamespace(bands=[band], min_mass=.1))
    shutil.copy(Path(DEFAULT_MODEL_DIR)/"Huston2025"/"bulge.popjson", tmp_path)

    def model(seed):
        return synthpop.SynthPop(
            model_name=str(tmp_path), name_for_output="test", output_location=str(tmp_path),
            random_seed=seed, mass_lims=dict(min_mass=.08, max_mass=.099),
            maglim=[band, 30, "keep"], opt_iso_props=[], chosen_bands=[band], lost_mass_option=0,
            max_distance=12, distance_step_size=.25, N_mc_totmass=200, scale_factor=100,
            extinction_map_kwargs={"name": "NoExtinction"}, post_processing_kwargs=None)

    loc = dict(l_deg=-.1, b_deg=-2., solid_angle_deg2=.001)
    lens, source = model(123), model(234)
    lens.post_processing = lambda df: df[df.Mass > .084].iloc[::-1]
    source.post_processing = lambda df: df[df.Dist < 10]
    direct = SynthPopEvents(lens, source, **loc).sample(16000, rng=1234)
    assert direct.meta["proposals"] > len(direct)
    assert np.all((direct["ML"] > .084) & (direct["DS"] < 10))
    assert len(np.unique(direct["ML"])) == len(direct)
    ref_lens, ref_source = model(345), model(678)
    ref_lens.post_processing, ref_source.post_processing = lens.post_processing, source.post_processing
    rng = np.random.default_rng(4321)
    stars = []
    for m in (ref_lens, ref_source):
        m.init_populations()
        frame, _ = m.process_location(-.1, -2., .001, solid_angle_unit="deg^2", save_data=False)
        stars.append(frame.iloc[rng.integers(len(frame), size=50000)].reset_index(drop=True))
    lens, source = stars
    keep = lens.Dist < source.Dist
    lens, source = lens[keep], source[keep]
    speed = u.mas / u.yr
    pm = SkyCoord(l=np.full(len(lens), -.1)*u.deg, b=np.full(len(lens), -2.)*u.deg,
                  pm_l_cosb=(lens["mul"]-source["mul"]).to_numpy()*speed,
                  pm_b=(lens["mub"]-source["mub"]).to_numpy()*speed, frame="galactic").icrs
    north, east = pm.pm_dec.to_value(speed), pm.pm_ra_cosdec.to_value(speed)
    theta = np.sqrt(8.1439 * lens.Mass * (1/lens.Dist - 1/source.Dist))
    catalog = Table(dict(ML=lens.Mass, DL=lens.Dist, DS=source.Dist, mu_N=north, mu_E=east,
                         weight=2*theta*np.hypot(north, east)))
    for name in ("ML", "DL", "DS", "mu_N", "mu_E"):
        x = np.asarray(catalog[name])
        reference = np.average(x, weights=catalog["weight"])
        assert np.average(direct[name], weights=direct["weight"]) == pytest.approx(reference, abs=.08*x.std())
        for threshold in np.quantile(x, [.1, .5, .9]):
            expected = np.average(x <= threshold, weights=catalog["weight"])
            measured = np.average(direct[name] <= threshold, weights=direct["weight"])
            assert measured == pytest.approx(expected, abs=.025)


def test_flow_physical_density_and_roundtrip(tmp_path):
    pytest.importorskip("flowjax")
    import jax
    import jax.numpy as jnp
    from gapmoe import SynthPopFlow

    rng = np.random.default_rng(55)
    dl = rng.uniform(1., 8., 1024)
    rows = Table(dict(ML=rng.uniform(.1, 1., 1024), DL=dl, DS=dl+rng.uniform(.1, 3., 1024),
                      mu_N=rng.normal(size=1024), mu_E=rng.normal(size=1024),
                      weight=rng.uniform(.1, 2., 1024)), meta=dict(l_deg=-1., b_deg=-3.))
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
