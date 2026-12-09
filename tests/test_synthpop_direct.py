import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gapmoe import SynthPopDirectEvents, SynthPopEvents
from gapmoe.synthpop_direct import _Field


def test_shell_and_population_probabilities(monkeypatch):
    lens = [(np.array([0, 2]), np.array([8.])), (np.arange(3), np.array([3., 0.]))]
    source = [(np.arange(3), np.array([2., 5.]))]
    monkeypatch.setattr(_Field, "__init__", lambda self, model, *loc: setattr(self, "profiles", model))
    sampler = SynthPopDirectEvents(lens, source, l_deg=1, b_deg=-2, solid_angle_deg2=.01)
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
    direct = SynthPopDirectEvents(lens, source, **loc).sample(16000, rng=1234)
    assert direct.meta["proposals"] > len(direct)
    assert np.all((direct["ML"] > .084) & (direct["DS"] < 10))
    assert len(np.unique(direct["ML"])) == len(direct)
    ref_lens, ref_source = model(345), model(678)
    ref_lens.post_processing, ref_source.post_processing = lens.post_processing, source.post_processing
    catalog = SynthPopEvents.from_models(ref_lens, ref_source, **loc).sample(16000, rng=4321)
    for name in ("ML", "DL", "DS", "mu_N", "mu_E"):
        x = np.asarray(catalog[name])
        reference = np.average(x, weights=catalog["weight"])
        assert np.average(direct[name], weights=direct["weight"]) == pytest.approx(reference, abs=.08*x.std())
        for threshold in np.quantile(x, [.1, .5, .9]):
            expected = np.average(x <= threshold, weights=catalog["weight"])
            measured = np.average(direct[name] <= threshold, weights=direct["weight"])
            assert measured == pytest.approx(expected, abs=.025)
