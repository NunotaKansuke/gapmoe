"""moasarc-facing adapter without a dependency on :mod:`moasarc`.

The adapter is deliberately a small protocol object: moasarc only sees
``names``, ``metadata()`` and ``log_density(values)``.  gapmoe remains the
owner of the light-curve-to-Galaxy transformation and its Jacobian.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Mapping

import jax.numpy as jnp


@dataclass(frozen=True)
class MagnitudeCalibration:
    """One named source-flux to apparent-magnitude calibration.

    ``flux_name`` is an inference-variable name, not a dataset label.  This
    distinction prevents an accidental assumption that a light curve's label
    is a photometric band.
    """

    flux_name: str
    zero_point: float
    flux_unit: float = 1.0
    extinction_convention: str = "apparent"

    @classmethod
    def roman_microjy(cls, band: str, flux_name: str):
        """Calibrate Roman WFI flux in microjanskys to apparent Vega magnitude."""
        from .source_star import ROMAN_AB_MINUS_VEGA

        name = band.removesuffix("mag")
        if name not in ROMAN_AB_MINUS_VEGA:
            raise ValueError(f"Unknown Roman WFI band {band!r}")
        return cls(flux_name, 2.5 * math.log10(3631e6) - ROMAN_AB_MINUS_VEGA[name])

    def __post_init__(self):
        if not isinstance(self.flux_name, str) or not self.flux_name:
            raise ValueError("flux_name must be a non-empty string")
        if not math.isfinite(float(self.zero_point)):
            raise ValueError("zero_point must be finite")
        if not math.isfinite(float(self.flux_unit)) or self.flux_unit <= 0.0:
            raise ValueError("flux_unit must be finite and positive")
        if not isinstance(self.extinction_convention, str) or not self.extinction_convention:
            raise ValueError("extinction_convention must be a non-empty string")

    def metadata(self) -> dict[str, Any]:
        return {
            "flux_name": self.flux_name,
            "zero_point": self.zero_point,
            "flux_unit": self.flux_unit,
            "extinction_convention": self.extinction_convention,
        }


class MoasarcGalaxyProvider:
    """Adapt a ``ParameterizedGalaxyModel`` to moasarc's named protocol.

    ``mode='conditional'`` evaluates gapmoe's conditional event density and
    leaves the source-flux prior to moasarc.  ``mode='joint_cmd'`` evaluates
    the joint CMD density and converts its two calibrated magnitudes to the
    sampled physical flux measure exactly once.
    """

    def __init__(
        self,
        model,
        *,
        mode: str = "conditional",
        calibrations: Mapping[str, MagnitudeCalibration] | None = None,
        reference_band: str | None = None,
        color_bands: tuple[str, str] | None = None,
        theta_star_name: str | None = "theta_star",
        theta_star_owned: bool = False,
        context: Mapping[str, Any] | None = None,
    ):
        if mode not in {"conditional", "joint_cmd"}:
            raise ValueError("mode must be 'conditional' or 'joint_cmd'")
        metadata = getattr(model, "provider_metadata", None)
        metadata = metadata() if callable(metadata) else None
        if not isinstance(metadata, Mapping):
            raise TypeError("ParameterizedGalaxyModel must expose provider_metadata()")
        param_names = tuple(metadata.get("param_names", ()))
        if not param_names or len(set(param_names)) != len(param_names):
            raise ValueError("gapmoe provider metadata must declare unique param_names")
        self.model = model
        self.mode = mode
        self._model_metadata = MappingProxyType(dict(metadata))
        self._param_names = param_names
        self._context = MappingProxyType(dict(context or {}))
        required_context = dict(metadata.get("required_context", {}))
        needs_theta = required_context.get("thS") is not None
        if needs_theta and (not isinstance(theta_star_name, str) or not theta_star_name):
            raise ValueError("this gapmoe parameterization requires theta_star_name for thS")
        if theta_star_owned and not needs_theta:
            raise ValueError("theta_star_owned requires a gapmoe thS context")
        self.theta_star_name = theta_star_name if needs_theta else None
        self.theta_star_owned = bool(theta_star_owned)
        for key, unit in required_context.items():
            if unit is not None and key != "thS" and key not in self._context:
                raise ValueError(f"gapmoe parameterization requires immutable context {key!r}")

        raw_calibrations = {} if calibrations is None else dict(calibrations)
        if any(not isinstance(band, str) or not band for band in raw_calibrations):
            raise TypeError("calibrations must map non-empty band names")
        if any(not isinstance(item, MagnitudeCalibration) for item in raw_calibrations.values()):
            raise TypeError("calibrations values must be MagnitudeCalibration instances")
        self._calibrations = MappingProxyType(raw_calibrations)
        self.reference_band = reference_band
        self.color_bands = tuple(color_bands) if color_bands is not None else None
        if mode == "joint_cmd" or theta_star_owned or raw_calibrations:
            if self.color_bands is None or len(self.color_bands) != 2:
                raise ValueError("joint_cmd requires exactly two color_bands")
            if reference_band not in self.color_bands:
                raise ValueError("joint_cmd reference_band must be one of color_bands")
            required_bands = set(self.color_bands) | {reference_band}
            if set(raw_calibrations) != required_bands:
                raise ValueError("joint_cmd calibrations must cover exactly the CMD bands")
            self._calibration_bands = self.color_bands
            flux_names = [raw_calibrations[band].flux_name for band in self._calibration_bands]
            if len(set(flux_names)) != 2:
                raise ValueError("joint_cmd requires two independent calibrated source fluxes")
        else:
            self._calibration_bands = tuple(raw_calibrations)

        extra_names = tuple(
            raw_calibrations[band].flux_name for band in self._calibration_bands
        )
        if self.theta_star_name is not None:
            extra_names = (*extra_names, self.theta_star_name)
        names = (*param_names, *extra_names)
        if len(set(names)) != len(names):
            raise ValueError("gapmoe parameter names and adapter names must not overlap")
        self.names = names

    def _context_values(self, values):
        context = dict(self._context)
        if self.theta_star_name is not None:
            context["thS"] = values[self.theta_star_name]
        return context or None

    def _magnitudes(self, values):
        magnitudes = {}
        valid = jnp.asarray(True)
        for band in self._calibration_bands:
            calibration = self._calibrations[band]
            flux = values[calibration.flux_name]
            current_valid = jnp.isfinite(flux) & (flux > 0.0)
            safe_flux = jnp.where(current_valid, flux, 1.0)
            magnitudes[band] = (
                calibration.zero_point
                - (2.5 / jnp.log(10.0)) * jnp.log(safe_flux / calibration.flux_unit)
            )
            valid = valid & current_valid
        return magnitudes or None, valid

    def log_density(self, values):
        theta = jnp.asarray([values[name] for name in self._param_names])
        context = self._context_values(values)
        magnitudes, valid = self._magnitudes(values)
        if self.mode == "joint_cmd" or self.theta_star_owned:
            result = self.model.log_joint_density(
                theta,
                magnitudes=magnitudes,
                context=context,
                theta_star_mas=(
                    values[self.theta_star_name] if self.theta_star_owned else None
                ),
            )
            if self.mode == "conditional":
                marginal = self.model.log_marginal_cmd_density(magnitudes, context=context)
                return jnp.where(valid & jnp.isfinite(marginal), result - jnp.where(jnp.isfinite(marginal), marginal, 0.0), -jnp.inf)
            # The CMD density is with respect to two named magnitudes.  Its
            # coordinate map to (reference magnitude, colour) has determinant
            # one, and each magnitude-to-flux derivative is added once here.
            for band in self._calibration_bands:
                calibration = self._calibrations[band]
                flux = values[calibration.flux_name]
                safe_flux = jnp.where(flux > 0.0, flux, 1.0)
                result = result + jnp.log(2.5 / jnp.log(10.0)) - jnp.log(safe_flux)
        else:
            result = self.model.log_density(
                theta,
                magnitudes=magnitudes,
                context=context,
                theta_star_mas=None,
            )
        return jnp.where(valid, result, -jnp.inf)

    def metadata(self) -> dict[str, Any]:
        units = dict(self._model_metadata["units"])
        if self.theta_star_name is not None:
            units[self.theta_star_name] = "mas"
        for calibration in self._calibrations.values():
            units[calibration.flux_name] = "flux"
        calibration = {
            "bands": {
                band: self._calibrations[band].metadata()
                for band in self._calibration_bands
            },
            "reference_band": self.reference_band,
            "color_bands": self.color_bands,
        }
        physical = getattr(self.model, "physical", None)
        table = getattr(getattr(physical, "density", None), "murel", None)
        support = getattr(table, "distance_support_kpc", None)
        return {
            **({"distance_support_kpc": support} if support is not None else {}),
            "mode": self.mode,
            "include_event_rate": bool(self._model_metadata["include_event_rate"]),
            "theta_star_owned": self.theta_star_owned,
            "theta_star_measure": "log" if self.theta_star_owned else None,
            "murel_interpolation": self._model_metadata["murel_interpolation"],
            "sampled_distance": bool(self._model_metadata["sampled_distance"]),
            "units": units,
            "calibration": calibration,
            "param_names": self._param_names,
            "context": dict(self._model_metadata["required_context"]),
        }


__all__ = ["MagnitudeCalibration", "MoasarcGalaxyProvider"]
