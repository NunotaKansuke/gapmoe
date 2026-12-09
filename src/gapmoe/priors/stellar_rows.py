"""Component-resolved photometry and angular radius from the same stellar rows."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from scipy.special import ndtr

from gapmoe.source_selection import SourceEvidenceGrid


class StellarRowPrior:
    """Gaussian kernels in (reference mag, colour, ln R), conditional on component."""

    def __init__(self, samples, coordinates, *, cmd_sigma, log_radius_sigma):
        from gapmoe.density.histogram_tables import COMPONENT_NAMES

        self.n_components = len(COMPONENT_NAMES)
        self.coordinates = coordinates
        self.cmd_sigma = np.asarray(cmd_sigma, dtype=float)
        self.log_radius_sigma = float(log_radius_sigma)
        widths = np.r_[self.cmd_sigma.ravel(), self.log_radius_sigma]
        if self.cmd_sigma.shape != (2,) or not np.all(np.isfinite(widths) & (widths > 0)):
            raise ValueError("supply two positive finite CMD widths and a positive finite log-radius width")
        if not samples:
            raise ValueError("at least one component grid is required")
        rows = []
        for index, grid in sorted(samples.items()):
            if not isinstance(index, (int, np.integer)) or not 0 <= index < self.n_components:
                raise ValueError("unknown Galactic source component")
            mag, colour = coordinates.absolute_values(grid.absolute_magnitudes)
            weight = np.asarray(grid.weights, dtype=float)
            radius = np.asarray(grid.radius_rsun, dtype=float)
            if not np.all(np.isfinite(weight) & (weight >= 0)) or not np.isfinite(weight.sum()) or weight.sum() <= 0:
                raise ValueError("component row masses must be finite, nonnegative and have positive total")
            keep = weight > 0
            if not np.all(np.isfinite(mag[keep]) & np.isfinite(colour[keep]) & np.isfinite(radius[keep]) & (radius[keep] > 0)):
                raise ValueError("populated rows need finite magnitudes and positive finite radii")
            rows.append(np.column_stack((np.full(keep.sum(), index), mag[keep], colour[keep],
                                         np.log(radius[keep]), weight[keep] / weight.sum())))
        data = np.concatenate(rows)
        self.component = data[:, 0].astype(int)
        self.reference, self.colour, self.log_radius, self.weight = data[:, 1:].T

    def _weights(self, reference, colour, offsets):
        offsets = jnp.broadcast_to(offsets, (self.n_components, 3))[self.component]
        x = (reference - offsets[:, 0] - self.reference) / self.cmd_sigma[0]
        y = (colour - offsets[:, 1] + offsets[:, 2] - self.colour) / self.cmd_sigma[1]
        return self.weight * jnp.exp(-0.5 * (x*x + y*y)) / (2 * np.pi * self.cmd_sigma.prod())

    def _sum(self, values):
        return jnp.zeros(self.n_components, dtype=values.dtype).at[self.component].add(values)

    def density_all_components(self, reference, colour, offsets):
        return self._sum(self._weights(reference, colour, offsets))

    def log_radius_moments_all_components(self, reference, colour, offsets):
        weights = self._weights(reference, colour, offsets)
        return (self._sum(weights * self.log_radius),
                self._sum(weights * (self.log_radius**2 + self.log_radius_sigma**2)))

    def theta_star_log_density_all_components(self, reference, colour, offsets, *, theta_star_mas, ds_kpc):
        weights = self._weights(reference, colour, offsets)
        valid = (theta_star_mas > 0) & (ds_kpc > 0)
        log_r = (jnp.log(jnp.where(valid, theta_star_mas, 1.0))
                 + jnp.log(jnp.where(valid, ds_kpc, 1.0)) - np.log(0.004650467260962157))
        z = (log_r - self.log_radius) / self.log_radius_sigma
        joint = self._sum(weights * jnp.exp(-0.5 * z**2)) / (np.sqrt(2*np.pi) * self.log_radius_sigma)
        marginal = self._sum(weights)
        return jnp.where(valid, joint / jnp.where(marginal > 0, marginal, 1.0), 0.0)

    def selection_evidence(self, distances, dust, magnitude_range, color_range):
        """Analytically integrate each row's CMD kernel over the rectangular cut."""
        ids = np.unique(self.component)
        evidence = np.empty((len(distances), len(ids)))
        ref, blue, red = self.coordinates.reference_band, self.coordinates.blue_band, self.coordinates.red_band
        for j, component in enumerate(ids):
            mask = self.component == component
            for i, distance in enumerate(distances):
                offset = dust(int(component), float(distance))
                prob = self.weight[mask].copy()
                for bounds, centre, sigma in (
                    (magnitude_range, self.reference[mask] + offset[ref], self.cmd_sigma[0]),
                    (color_range, self.colour[mask] + offset[blue] - offset[red], self.cmd_sigma[1]),
                ):
                    if bounds is not None:
                        lo, hi = (bounds[0] - centre) / sigma, (bounds[1] - centre) / sigma
                        prob *= np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))
                evidence[i, j] = prob.sum()
        return SourceEvidenceGrid(distances, evidence, ids)
