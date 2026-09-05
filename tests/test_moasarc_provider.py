import math

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
from types import SimpleNamespace

from gapmoe.moasarc_provider import MagnitudeCalibration, MoasarcGalaxyProvider
from gapmoe.param_types import ParamType
from gapmoe.priors.parameterized import ParameterizedGalaxyModel


class _ParameterizedStub:
    """Minimal real-API stand-in; no MOASARC import is involved."""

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

    def log_density(self, theta, *, context=None, magnitudes=None):
        self.calls.append(("conditional", theta, context, magnitudes))
        return jnp.sum(theta) + (0.0 if magnitudes is None else magnitudes["I"])

    def log_joint_density(self, theta, *, context=None, magnitudes):
        self.calls.append(("joint", theta, context, magnitudes))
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
    kind, theta, context, magnitudes = model.calls[-1]
    assert kind == "conditional"
    np.testing.assert_allclose(theta, [20.0, 0.01, 4.0, 8.0])
    assert context == {"thS": 0.5}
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
    h = 1.0e-5
    numeric = (provider.log_density({**values, "Fs_I": 5.0 + h}) - provider.log_density({**values, "Fs_I": 5.0 - h})) / (2.0 * h)
    np.testing.assert_allclose(analytic, numeric, rtol=2e-6, atol=2e-6)
    assert provider.metadata()["theta_star_measure"] == "log"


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
