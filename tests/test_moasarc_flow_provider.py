import jax
import jax.numpy as jnp
import pytest

pytest.importorskip("equinox")

from gapmoe.moasarc_physical import GapmoeFlowDensityProvider, load_gapmoe_flow_density

@pytest.fixture(scope="module", autouse=True)
def flow_precision():
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


VALUES = dict(ML=0.4, DL=6.0, DS=8.5, mu_N=-2.0, mu_E=-4.0)


def test_bundled_flow_provider_is_finite_and_differentiable():
    provider = load_gapmoe_flow_density(0.0, -3.0)
    assert isinstance(provider, GapmoeFlowDensityProvider)
    assert provider.metadata()["include_event_rate"] is True
    value, gradient = jax.value_and_grad(
        lambda dl: provider.log_density(dict(VALUES, DL=dl))
    )(6.0)
    assert jnp.isfinite(value) and jnp.isfinite(gradient)
    step = 1.e-4
    upper = provider.log_density(dict(VALUES, DL=6.0 + step))
    lower = provider.log_density(dict(VALUES, DL=6.0 - step))
    assert float(gradient) == pytest.approx(float((upper - lower) / (2 * step)), rel=1.e-3, abs=1.e-5)


def test_relu_smoothing_keeps_density_close():
    sharp = load_gapmoe_flow_density(0.0, -3.0)
    smooth = load_gapmoe_flow_density(0.0, -3.0, flow_relu_beta=200.0)
    assert abs(float(sharp.log_density(VALUES)) - float(smooth.log_density(VALUES))) < 0.05


def test_sightline_outside_release_is_rejected():
    with pytest.raises(ValueError, match="outside Flow release"):
        load_gapmoe_flow_density(30.0, -3.0)


def test_source_smoothing_removes_histogram_noise_and_keeps_scale():
    import numpy as np

    def column(provider):
        distance = provider.density.distance
        return np.asarray(distance.distance_pc), np.asarray(distance.source_by_component).sum(axis=1)

    x, raw = column(load_gapmoe_flow_density(0.0, -3.0))
    _, smooth = column(load_gapmoe_flow_density(0.0, -3.0, source_smoothing_pc=200.0))
    inside = (x > 3000.0) & (x < 12000.0)
    rough = lambda c: np.std(np.diff(np.log(c[inside]), 2))
    assert rough(smooth) < 0.5 * rough(raw)
    assert np.all(smooth >= 0.0)
    assert abs(np.trapezoid(smooth, x) / np.trapezoid(raw, x) - 1.0) < 0.05
    smoothed = load_gapmoe_flow_density(0.0, -3.0, source_smoothing_pc=200.0)
    value, gradient = jax.value_and_grad(
        lambda ds: smoothed.log_density(dict(VALUES, DS=ds))
    )(8.5)
    assert jnp.isfinite(value) and jnp.isfinite(gradient)


def test_negative_source_smoothing_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        load_gapmoe_flow_density(0.0, -3.0, source_smoothing_pc=-1.0)

def test_model_flow_backend_agrees_with_rate_included_provider():
    import numpy as np
    from gapmoe import Flow, Isochrone, Model, ParamType
    from gapmoe.source_selection import CmdCoordinates, CmdPriorTable

    table = CmdPriorTable(
        coordinates=CmdCoordinates("Imag", "Vmag", "Imag"),
        reference_edges=np.arange(4.), color_edges=np.arange(4.),
        density_by_component=np.ones((11, 3, 3)),
    )
    model = Model(
        ParamType(parallax=True, distance="sample"), l=0., b=-3.,
        source=Isochrone("Imag", ("Vmag", "Imag"), table=table), backend=Flow(),
    )
    provider = load_gapmoe_flow_density(0., -3.)
    point = tuple(VALUES[name] for name in provider.names)
    assert float(model.physical.log_density(point)) == pytest.approx(float(provider.log_density(VALUES)))
    theta = jnp.array([8000., 30., 0.1, 0.002, 0.08, 0.12, 8.5])
    context = {"thS": 0.001, "vEarth": (0., 0.)}
    assert jnp.isfinite(model.log_density(theta, context=context))

    value, draw = model.log_density_and_physical(theta, context=context, uniforms=(0.37, 0.73))
    assert float(value) == pytest.approx(float(model.log_density(theta, context=context)))
    assert float(draw["DS"]) == pytest.approx(8.5)
    for group in (0, 3, 4):
        sample = model.physical.sample_kernel(jax.random.key(group), ds=8.5, source_group=group)
        assert sample.shape == (5,)
        assert jnp.all(jnp.isfinite(sample))
        assert sample[0] > 0 and 0 < sample[1] < sample[2] == 8.5

    marginalized = Model(
        ParamType(parallax=True, distance="marginalize"), l=0., b=-3.,
        source=model.source, backend=Flow(),
    )
    value, draw = marginalized.log_density_and_physical(
        theta[:-1], context=context, uniforms=(0.37, 0.73),
    )
    assert jnp.isfinite(value)
    assert float(value) == pytest.approx(float(marginalized.log_density(theta[:-1], context=context)))
    assert 0 < draw["DL"] < draw["DS"]


def test_flow_provider_uses_joint_stellar_row_density_and_flux_measure():
    import numpy as np
    from gapmoe import Flow, IsochroneSampleGrid, MagnitudeCalibration, Model, ParamType, StellarModel

    grid = IsochroneSampleGrid({"I": [3., 3.], "V": [4., 4.]}, np.array([1., 4.]), np.array([1., 3.]))
    source = StellarModel.population({0: grid}, bands=("V", "I"),
                                        cmd_sigma=(.1, .2), log_radius_sigma=.05)
    model = Model(ParamType(parallax=True, distance="sample"), l=0., b=-3., source=source, backend=Flow())
    ds = 8.5
    theta_star = .00465046726 / ds
    dm = 5 * np.log10(ds * 1000.) - 5
    magnitudes = {"I": dm + 3., "V": dm + 4.}
    context = {"vEarth": (0., 0.)}
    provider = model.moasarc_prior(
        context=context,
        calibrations={b: MagnitudeCalibration("Fs_" + b, mag) for b, mag in magnitudes.items()},
    )
    assert provider.metadata()["theta_star_owned"]
    assert provider.metadata()["calibration"]["reference_band"] == "I"
    values = dict(t0=0., tE=30., u0=.1, rho=.002, piEN=.08, piEE=.12, DS=ds, Fs_I=1., Fs_V=1.)
    logp, grad = jax.value_and_grad(lambda t: provider.log_density(dict(values, theta_star=t)))(theta_star)
    direct = model.log_joint_density(jnp.asarray([values[k] for k in model.names]),
                                     context=dict(context, thS=theta_star), magnitudes=magnitudes,
                                     theta_star_mas=theta_star)
    assert float(logp) == pytest.approx(float(direct) + 2 * np.log(2.5 / np.log(10.)))
    assert jnp.isfinite(logp) and jnp.isfinite(grad)


def test_stellar_provider_registers_with_moasarc_gaussian_likelihood():
    import numpy as np
    moasarc = pytest.importorskip("moasarc")
    from gapmoe import Flow, IsochroneSampleGrid, MagnitudeCalibration, Model, ParamType, StellarModel

    grid = IsochroneSampleGrid({"V": [4.], "I": [3.]}, np.ones(1), np.ones(1))
    stars = StellarModel.population({0: grid}, bands=("V", "I"), cmd_sigma=(.2, .1),
                                    log_radius_sigma=.1)
    galaxy = Model(ParamType(parallax=True, distance="sample"), l=0., b=-3.,
                   source=stars, backend=Flow())
    calibrations = {band: MagnitudeCalibration("Fs_survey" + band, 20.) for band in ("V", "I")}
    provider = galaxy.moasarc_prior(calibrations=calibrations, context={"vEarth": (0., 0.)})
    event = moasarc.Event("two-band")
    for dataset in ("surveyV", "surveyI"):
        event.add(moasarc.LightCurveData(np.array([0., 1.]), np.ones(2), np.ones(2), name=dataset))
    fit = moasarc.BayesModel(event=event, engine="vbm", microlensing=moasarc.MicrolensModel())
    conflict = moasarc.BayesModel(event=event, engine="vbm", microlensing=moasarc.MicrolensModel())
    conflict.photometry(reference="surveyI")
    conflict.prior("Fs_surveyV", moasarc.LogNormal(1., .2))
    before = tuple(conflict.param_names)
    with pytest.raises(ValueError, match="undeclared source fluxes"):
        conflict.galactic_prior(provider, source_from_provider=True)
    assert tuple(conflict.param_names) == before

    fit.photometry(reference="surveyI")
    fit.galactic_prior(provider, source_from_provider=True)
    for name, value in dict(t0=0., tE=30., u0=.1, rho=.002, s=1., q=.1, alpha=.2,
                            DS=8.5, piEN=.08, piEE=.12).items():
        fit.fixed(name, value)
    for dataset in ("surveyV", "surveyI"):
        fit.prior("Fb_" + dataset, moasarc.Normal(0., 1.))
        fit.fixed("log_k_" + dataset, 0.)
    fit.likelihood("gaussian")
    terms = fit.compile(jit=False).metadata()["terms"]
    assert "galactic_prior" in terms and "theta_star_relation" not in terms
