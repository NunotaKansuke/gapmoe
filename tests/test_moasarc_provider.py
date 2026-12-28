import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from types import SimpleNamespace

from gapmoe.moasarc_provider import MagnitudeCalibration, MoasarcGalaxyProvider
from gapmoe.param_types import ParamType
from gapmoe.priors.parameterized import ParameterizedGalaxyModel


class _ParameterizedStub:
    """Minimal real-API stand-in; no moasarc import is involved."""

    def __init__(self, *, interpolation="bilinear", sampled_distance=True):
        self.calls = []
        self._metadata = {
            "param_names": ("tE", "rho", "DL", "DS"),
            "units": {"tE": "day", "rho": "dimensionless", "DL": "kpc", "DS": "kpc"},
            "include_event_rate": True,
            "murel_interpolation": interpolation,
            "sampled_distance": sampled_distance,
            "required_context": {"thS": "mas", "vEarth": None},
        }

    def provider_metadata(self):
        return dict(self._metadata)

    def log_density(self, theta, *, context=None, magnitudes=None, theta_star_mas=None):
        self.calls.append(("conditional", theta, context, magnitudes, theta_star_mas))
        return jnp.sum(theta) + (0.0 if magnitudes is None else magnitudes["I"])

    def log_joint_density(self, theta, *, context=None, magnitudes, theta_star_mas=None):
        self.calls.append(("joint", theta, context, magnitudes, theta_star_mas))
        return jnp.sum(theta) + magnitudes["I"] - magnitudes["V"]


def _calibrations():
    return {
        "V": MagnitudeCalibration("Fs_V", 25.0, 2.0),
        "I": MagnitudeCalibration("Fs_I", 24.0, 4.0),
    }


def _values():
    return {"tE": 20.0, "rho": 0.01, "DL": 4.0, "DS": 8.0, "theta_star": 0.5, "Fs_V": 3.0, "Fs_I": 5.0}


def test_provider_packs_declared_param_names_and_dynamic_ths_context():
    model = _ParameterizedStub()
    provider = MoasarcGalaxyProvider(
        model, calibrations=_calibrations(), reference_band="I", color_bands=("V", "I")
    )
    result = provider.log_density(_values())
    kind, theta, context, magnitudes, theta_star_mas = model.calls[-1]
    assert kind == "conditional"
    np.testing.assert_allclose(theta, [20.0, 0.01, 4.0, 8.0])
    assert context == {"thS": 0.5}
    assert theta_star_mas is None
    assert float(magnitudes["V"]) == pytest.approx(25.0 - 2.5 * math.log10(3.0 / 2.0))
    assert float(result) == pytest.approx(32.01 + float(magnitudes["I"]))
    assert provider.names == ("tE", "rho", "DL", "DS", "Fs_V", "Fs_I", "theta_star")


def test_joint_cmd_applies_flux_magnitude_jacobian_once_with_finite_difference():
    provider = MoasarcGalaxyProvider(
        _ParameterizedStub(), mode="joint_cmd", calibrations=_calibrations(),
        reference_band="I", color_bands=("V", "I"), theta_star_owned=True,
    )
    values = _values()
    value = provider.log_density(values)
    expected = 32.01 + (24.0 - 2.5 * math.log10(5.0 / 4.0)) - (25.0 - 2.5 * math.log10(3.0 / 2.0))
    expected += 2.0 * math.log(2.5 / math.log(10.0)) - math.log(3.0) - math.log(5.0)
    assert float(value) == pytest.approx(expected)
    analytic = jax.grad(lambda x: provider.log_density({**values, "Fs_I": x}))(5.0)
    h = 1.0e-3
    numeric = (provider.log_density({**values, "Fs_I": 5.0 + h}) - provider.log_density({**values, "Fs_I": 5.0 - h})) / (2.0 * h)
    np.testing.assert_allclose(analytic, numeric, rtol=2e-3, atol=2e-3)
    assert provider.metadata()["theta_star_measure"] == "log"
    assert float(provider.model.calls[-1][-1]) == pytest.approx(0.5)


def test_joint_cmd_rejects_noninvertible_or_invalid_calibration():
    with pytest.raises(ValueError, match="two independent"):
        MoasarcGalaxyProvider(
            _ParameterizedStub(), mode="joint_cmd",
            calibrations={"V": MagnitudeCalibration("Fs_I", 1.0), "I": MagnitudeCalibration("Fs_I", 1.0)},
            reference_band="I", color_bands=("V", "I"),
        )
    with pytest.raises(ValueError, match="reference_band"):
        MoasarcGalaxyProvider(
            _ParameterizedStub(), mode="joint_cmd", calibrations=_calibrations(),
            reference_band="R", color_bands=("V", "I"),
        )


def test_provider_keeps_invalid_flux_out_of_log_arithmetic():
    provider = MoasarcGalaxyProvider(
        _ParameterizedStub(), mode="joint_cmd", calibrations=_calibrations(),
        reference_band="I", color_bands=("V", "I"),
    )
    value, derivative = jax.value_and_grad(
        lambda flux: provider.log_density({**_values(), "Fs_I": flux})
    )(jnp.asarray(-1.0))
    assert np.isneginf(float(value))
    assert np.isfinite(float(derivative))


def test_parameterized_model_metadata_exposes_distance_and_context_without_private_inspection():
    # This is the real ParameterizedGalaxyModel construction used by the
    # adapter.  Evaluation is replaced only because a histogram is outside the
    # boundary test; provider_metadata itself must not reach into private
    # GalaxyModel fields.
    parameterized = ParameterizedGalaxyModel(
        SimpleNamespace(density=SimpleNamespace()),
        ParamType(parallax=False, distance="sample"),
    )
    metadata = parameterized.provider_metadata()
    assert metadata["param_names"] == ("t0", "tE", "u0", "rho", "DL", "DS")
    assert metadata["sampled_distance"] is True
    assert metadata["required_context"]["thS"] == "mas"
    assert metadata["murel_interpolation"] == "none"


class _DirectThsParamType:
    names = ("rho",)

    def to_physical(self, theta, context=None):
        ths = context["thS"]
        return (theta[0], ths, 3.0, 4.0, 5.0)

    def log_abs_det_jacobian(self, theta, context=None):
        return jnp.asarray(0.0)


class _RealApiGalaxy:
    """Minimal GalaxyModel surface used through ParameterizedGalaxyModel."""

    def __init__(self):
        density = SimpleNamespace()
        self._conditional_prior = SimpleNamespace(density=density)
        self._selected_prior = SimpleNamespace(density=density)

    def log_density(self, physical, *, magnitudes=None, context=None):
        # Conditional mode intentionally has no theta-star density argument.
        return jnp.asarray(7.0)

    def log_joint_density(
        self, physical, *, magnitudes, theta_star_mas=None, context=None
    ):
        return jnp.asarray(-9.0) if theta_star_mas is None else theta_star_mas


def test_real_parameterized_api_threads_theta_star_only_for_owned_joint_cmd():
    model = ParameterizedGalaxyModel(_RealApiGalaxy(), _DirectThsParamType())
    calibration = _calibrations()
    joint = MoasarcGalaxyProvider(
        model,
        mode="joint_cmd",
        calibrations=calibration,
        reference_band="I",
        color_bands=("V", "I"),
        theta_star_owned=True,
    )
    conditional = MoasarcGalaxyProvider(
        model,
        calibrations=calibration,
        reference_band="I",
        color_bands=("V", "I"),
    )
    values = {"rho": 0.01, "theta_star": 0.5, "Fs_V": 3.0, "Fs_I": 5.0}
    # All terms other than theta_star_mas are unchanged, so this difference
    # proves the value traversed provider -> Parameterized -> view -> Galaxy.
    changed = joint.log_density({**values, "theta_star": 0.8}) - joint.log_density(values)
    assert float(changed) == pytest.approx(0.3, abs=3e-6)
    # Conditional evaluation still constructs thS context for the coordinate
    # transform, but must not register a second theta-star density.
    assert np.isfinite(float(conditional.log_density(values)))
    assert float(
        model.log_joint_density(
            jnp.asarray([0.01]),
            context={"thS": 0.5},
            magnitudes={"V": 1.0, "I": 1.0},
            theta_star_mas=None,
        )
    ) == pytest.approx(-9.0)


def test_flux_measure_and_radius_ownership_are_independent():
    class Model(_ParameterizedStub):
        def log_joint_density(self, theta, *, magnitudes, context, theta_star_mas):
            return 12.0 + (0 if theta_star_mas is None else 2 * theta_star_mas)

        def log_marginal_cmd_density(self, magnitudes, *, context):
            return 4.0

    options = dict(calibrations=_calibrations(), reference_band="I", color_bands=("V", "I"))
    values = _values()
    model = Model()
    conditional = MoasarcGalaxyProvider(model, mode="conditional", theta_star_owned=True, **options)
    assert float(conditional.log_density(values)) == pytest.approx(9.)
    jac = 2 * math.log(2.5 / math.log(10)) - math.log(values["Fs_I"] * values["Fs_V"])
    for own_radius in (True, False):
        joint = MoasarcGalaxyProvider(model, mode="joint_cmd", theta_star_owned=own_radius, **options)
        assert float(joint.log_density(values)) == pytest.approx(12. + float(own_radius) + jac)


def test_joint_density_reuses_trace_with_dynamic_lens_photometry():
    from gapmoe.lens_population import _LensLight

    traces = []

    class Galaxy(_RealApiGalaxy):
        def log_joint_density(
            self, physical, *, magnitudes, context, theta_star_mas=None, lens=None
        ):
            traces.append(lens is not None)
            value = magnitudes["I"] + physical[1]
            if theta_star_mas is not None:
                value += theta_star_mas
            if lens is not None:
                value += lens.apparent[0] * lens.mass_ratio
            return value

    model = ParameterizedGalaxyModel(Galaxy(), _DirectThsParamType())
    population = object()

    def evaluate(x, use_lens):
        light = _LensLight(population, x[3:5], x[5]) if use_lens else None
        return model.log_joint_density(
            jnp.array([0.01]), context={"thS": x[0]}, magnitudes={"I": x[1]},
            theta_star_mas=x[2] if use_lens else None, lens=light,
        )

    x = jnp.arange(1.0, 7.0)
    assert float(evaluate(x, False)) == 3
    assert float(evaluate(x, True)) == 30
    assert float(evaluate(x + 1, True)) == 44
    assert float(evaluate(x + 1, False)) == 5
    assert traces == [False, True]
    np.testing.assert_allclose(jax.grad(evaluate)(x, True), [1, 1, 1, 6, 0, 4])
