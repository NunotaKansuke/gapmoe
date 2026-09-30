"""MOASARC provider for GAPMOE's decoded physical density.

MOASARC owns the sampler and light-curve-to-physical transformation (its
``KeplerGalacticPhysicalAdapter``).  This module intentionally does not import
``gapmoe.ParamType`` or ``moasarc``: GAPMOE receives the already decoded
``(ML, DL, DS, mu_N, mu_E)`` values and returns only their source-conditioned
Galactic log density.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import jax.numpy as jnp


@dataclass(frozen=True)
class EventPhotometricCalibration:
    """MOA flux-to-OGLE magnitude calibration from the manuscript analysis."""

    a1: float
    b1: float
    a2: float
    b2: float
    e_vi: float
    a_i: float
    dm_rc: float

    def magnitudes(self, source_flux: Mapping[str, Any], *, red_name="Fs_MOA_R", blue_name="Fs_MOA_V"):
        red_flux = jnp.asarray(source_flux[red_name])
        blue_flux = jnp.asarray(source_flux[blue_name])
        red_safe = jnp.where(red_flux > 0.0, red_flux, 1.0)
        blue_safe = jnp.where(blue_flux > 0.0, blue_flux, 1.0)
        red_mag = -2.5 * jnp.log10(red_safe)
        blue_mag = -2.5 * jnp.log10(blue_safe)
        moa_color = blue_mag - red_mag
        i_mag = red_mag + self.a1 - self.b1 * moa_color
        v_mag = blue_mag + self.a2 - self.b2 * moa_color
        return {
            "Imag": i_mag,
            "Vmag": v_mag,
            "_valid": (
                jnp.isfinite(red_flux)
                & jnp.isfinite(blue_flux)
                & (red_flux > 0.0)
                & (blue_flux > 0.0)
            ),
        }

    def dereddened_source_photometry(self, source_flux: Mapping[str, Any], *, red_name="Fs_MOA_R", blue_name="Fs_MOA_V"):
        magnitudes = self.magnitudes(
            source_flux,
            red_name=red_name,
            blue_name=blue_name,
        )
        return (
            magnitudes["Vmag"] - magnitudes["Imag"] - self.e_vi,
            magnitudes["Imag"] - self.a_i,
        )


class GapmoePhysicalDensityProvider:
    """Expose ``GalaxyModel.log_density`` as a MOASARC prior provider."""

    def __init__(
        self,
        galaxy_model,
        calibration: EventPhotometricCalibration,
        *,
        red_flux_name="Fs_MOA_R",
        blue_flux_name="Fs_MOA_V",
    ):
        if not callable(getattr(galaxy_model, "log_density", None)):
            raise TypeError("galaxy_model must expose log_density(theta, magnitudes=...)")
        if not isinstance(calibration, EventPhotometricCalibration):
            raise TypeError("calibration must be EventPhotometricCalibration")
        self.galaxy_model = galaxy_model
        self.calibration = calibration
        self.red_flux_name = str(red_flux_name)
        self.blue_flux_name = str(blue_flux_name)
        self.names = (
            "ML", "DL", "DS", "mu_N", "mu_E",
            self.red_flux_name, self.blue_flux_name,
        )

    def log_density(self, values):
        physical = tuple(values[name] for name in self.names[:5])
        magnitudes = self.calibration.magnitudes(
            values,
            red_name=self.red_flux_name,
            blue_name=self.blue_flux_name,
        )
        density = self.galaxy_model.log_density(physical, magnitudes=magnitudes)
        return jnp.where(magnitudes["_valid"], density, -jnp.inf)

    def metadata(self):
        gapmoe_meta = self.galaxy_model.provider_metadata()
        units = dict(gapmoe_meta["units"])
        units.update({self.red_flux_name: "flux", self.blue_flux_name: "flux"})
        return {
            "mode": "conditional",
            "include_event_rate": bool(gapmoe_meta["include_event_rate"]),
            "murel_interpolation": gapmoe_meta["murel_interpolation"],
            "sampled_distance": True,
            "theta_star_owned": False,
            "units": units,
            "provider_role": "physical_density_only",
            "gapmoe_api": "GalaxyModel.log_density(physical, magnitudes=...)",
            "calibration": {
                "red_flux_name": self.red_flux_name,
                "blue_flux_name": self.blue_flux_name,
                "a1": self.calibration.a1,
                "b1": self.calibration.b1,
                "a2": self.calibration.a2,
                "b2": self.calibration.b2,
                "e_vi": self.calibration.e_vi,
                "a_i": self.calibration.a_i,
            },
        }


def load_gapmoe_galaxy_model(
    directory: str | Path,
    calibration: EventPhotometricCalibration,
    *,
    include_event_rate: bool = True,
):
    """Resume a prepared GAPMOE directory and attach event CMD metadata.

    The prepared density tables do not carry the microlensing rate
    (DL^2 thetaE mu), so ``include_event_rate`` defaults to True.
    """

    from gapmoe.priors.high_level import Workspace

    workspace = Workspace().resume(Path(directory))
    isochrone = workspace.isochrone(
        reference_band="Imag",
        color_bands=("Vmag", "Imag"),
    )
    galaxy = workspace.galactic_model(
        isochrone,
        include_event_rate=include_event_rate,
        murel_interpolation="bilinear",
    )
    # Older prepared directories may not have persisted dm/extinction settings.
    # Replacing only these event-level fields preserves their prepared density
    # tables while making the CMD comparison explicit and reproducible.
    return replace(
        galaxy,
        dm_rc=calibration.dm_rc,
        extinction_at_rc={
            "Imag": calibration.a_i,
            "Vmag": calibration.a_i + calibration.e_vi,
        },
    )


__all__ = [
    "EventPhotometricCalibration",
    "GapmoePhysicalDensityProvider",
    "load_gapmoe_galaxy_model",
]
