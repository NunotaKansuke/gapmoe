"""Source-distance grid used by a trained event-kernel flow release."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


_LOG_TINY = float(np.log(np.finfo(np.float64).tiny))


def _pchip_log_interp(value, x, log_y):
    """Monotone C1 (Fritsch-Carlson) cubic interpolation of ``log_y`` vs ``x``.

    Piecewise-cubic Hermite with shape-preserving tangents: no overshoot, and
    -- unlike ``jnp.interp`` -- a continuous first derivative, so the second
    derivative no longer carries a spike at every grid node.
    """
    h = x[1:] - x[:-1]
    secant = (log_y[1:] - log_y[:-1]) / h
    h0, h1 = h[:-1], h[1:]
    d0, d1 = secant[:-1], secant[1:]
    same_sign = (d0 * d1) > 0.0
    safe_d0 = jnp.where(same_sign, d0, 1.0)
    safe_d1 = jnp.where(same_sign, d1, 1.0)
    w1 = 2.0 * h1 + h0
    w2 = h1 + 2.0 * h0
    m_interior = jnp.where(same_sign, (w1 + w2) / (w1 / safe_d0 + w2 / safe_d1), 0.0)
    m = jnp.concatenate([secant[:1], m_interior, secant[-1:]])

    i = jnp.clip(jnp.searchsorted(x, value, side="right") - 1, 0, x.shape[0] - 2)
    xi = x[i]
    hi = x[i + 1] - xi
    t = (value - xi) / hi
    yi, yi1 = log_y[i], log_y[i + 1]
    mi, mi1 = m[i], m[i + 1]
    t2 = t * t
    return (
        (1.0 + 2.0 * t) * (1.0 - t) ** 2 * yi
        + t * (1.0 - t) ** 2 * hi * mi
        + t2 * (3.0 - 2.0 * t) * yi1
        + t2 * (t - 1.0) * hi * mi1
    )


def _robust_log_slope(x, log_y, mask):
    """Weighted least-squares slope of ``log_y`` against ``x`` over ``mask``."""
    w = mask.astype(log_y.dtype)
    n = jnp.maximum(jnp.sum(w), 1.0)
    x_mean = jnp.sum(w * x) / n
    y_mean = jnp.sum(w * log_y) / n
    cov = jnp.sum(w * (x - x_mean) * (log_y - y_mean))
    var = jnp.sum(w * (x - x_mean) ** 2)
    return cov / jnp.maximum(var, 1e-12)


def smooth_positive_interp(value, x, column):
    """Strictly-positive, kink-reduced interpolation of one grid column.

    Interior samples are interpolated with monotone cubic Hermite polynomials in log space (so a
    near-degenerate column no longer produces the exploding ``d/dx log`` that a
    linear interpolation of the raw counts gives).  Outside the positive
    support the column decays as ``exp(-rate * distance)`` with a robust,
    clipped log-slope taken from the three nearest positive nodes -- the same
    exponential-tail scheme the histogram backend uses.  The result is never
    exactly zero on a column that has any support, which removes the
    ``0 * log(0)`` NaN-gradient wall at the edge of a source group's support.
    A column with no positive entry returns exactly zero.
    """
    column = jnp.asarray(column)
    x = jnp.asarray(x)
    n = column.shape[0]
    positive = column > 0.0
    any_positive = jnp.any(positive)
    ramp = jnp.arange(n)
    first = jnp.argmax(positive)
    last = n - 1 - jnp.argmax(positive[::-1])

    log_col = jnp.log(jnp.maximum(column, jnp.finfo(column.dtype).tiny))
    # Flatten the ``log(tiny)`` cliffs outside the positive support to the edge
    # value so the monotone-cubic tangents at the support boundary are damped
    # rather than fitting a ~700-decade jump.
    log_col_safe = jnp.where(
        ramp < first, log_col[first], jnp.where(ramp > last, log_col[last], log_col)
    )
    x_in = jnp.clip(value, x[first], x[last])
    log_interior = _pchip_log_interp(x_in, x, log_col_safe)

    step = jnp.maximum(jnp.median(jnp.diff(x)), 1e-6)
    left_mask = (ramp >= first) & (ramp < jnp.minimum(first + 3, last + 1))
    right_mask = (ramp <= last) & (ramp > jnp.maximum(last - 3, first - 1))
    left_rate = jnp.clip(_robust_log_slope(x, log_col, left_mask), 1.0 / (3.0 * step), 5.0 / step)
    right_rate = jnp.clip(-_robust_log_slope(x, log_col, right_mask), 1.0 / (3.0 * step), 5.0 / step)

    left_delta = jnp.maximum(x[first] - value, 0.0)
    right_delta = jnp.maximum(value - x[last], 0.0)
    log_value = jnp.where(
        value < x[first],
        log_col[first] - left_rate * left_delta,
        jnp.where(value > x[last], log_col[last] - right_rate * right_delta, log_interior),
    )
    log_value = jnp.where(any_positive, log_value, _LOG_TINY)
    return jnp.where(any_positive, jnp.exp(log_value), 0.0)


@dataclass(frozen=True)
class FlowSourceDistance:
    """One sightline's component-resolved source-distance measure."""

    distance_pc: jnp.ndarray
    source_by_component: jnp.ndarray
    source_norm: float

    def source_component_values(self, ds_kpc):
        distance = jnp.asarray(ds_kpc) * 1000.0
        values = jax.vmap(
            lambda column: smooth_positive_interp(distance, self.distance_pc, column),
            in_axes=1,
        )(self.source_by_component)
        return values


@dataclass(frozen=True)
class FlowSourceDensity:
    """Minimal density facade consumed by ``SourceCmdPrior``."""

    distance: FlowSourceDistance


@dataclass(frozen=True)
class FlowSourceDistanceGrid:
    """Bilinearly interpolated source-distance measures over a sightline grid.

    ``source_by_component`` has shape ``(b, l, distance, component)`` and is
    evaluated before CMD selection. In a published Flow release it is the
    *kernel-compatible event source measure*: genulens's unselected source
    proposal (``nMS * sqrt(DS / 8000) * 1e-3`` for its default
    ``gammaDs=0.5``) multiplied by the DS-dependent ``DL**2``-weighted
    column of total lens number density. This matches the measure left after
    removing ``thetaE * mu_rel`` from the released conditional kernel; that
    kernel retains the genulens lens-area factor ``DL**2``.

    A rate-included release instead stores the direct component-resolved
    ``wtj`` marginal in this same array. Its manifest marks the paired kernel
    as rate-included, so neither density evaluation nor sampling applies an
    additional event-rate factor.
    """

    l_deg: jnp.ndarray
    b_deg: jnp.ndarray
    distance_pc: jnp.ndarray
    source_by_component: jnp.ndarray

    @classmethod
    def from_rho_profiles(
        cls,
        *,
        l_deg: np.ndarray,
        b_deg: np.ndarray,
        distance_pc: np.ndarray,
        nms_by_sightline: np.ndarray,
    ) -> "FlowSourceDistanceGrid":
        """Build the raw (non-event-weighted) source grid from rho profiles.

        ``nms_by_sightline`` has shape ``(b, l, distance, component)`` and
        stores the eleven ``nMS`` columns from rho profiles. This helper is
        appropriate for histogram-style physical source priors; it does not
        construct the sampler-compatible Flow release measure.
        """

        distance_pc = np.asarray(distance_pc, dtype=float)
        nms = np.asarray(nms_by_sightline, dtype=float)
        expected = (len(b_deg), len(l_deg), len(distance_pc), 11)
        if nms.shape != expected:
            raise ValueError(f"nms_by_sightline must have shape {expected}, got {nms.shape}")
        source = nms * 1.0e-6 * distance_pc[None, None, :, None] ** 2
        return cls(
            l_deg=jnp.asarray(l_deg, dtype=float),
            b_deg=jnp.asarray(b_deg, dtype=float),
            distance_pc=jnp.asarray(distance_pc, dtype=float),
            source_by_component=jnp.asarray(source, dtype=float),
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> "FlowSourceDistanceGrid":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                l_deg=jnp.asarray(data["l_deg"], dtype=float),
                b_deg=jnp.asarray(data["b_deg"], dtype=float),
                distance_pc=jnp.asarray(data["distance_pc"], dtype=float),
                source_by_component=jnp.asarray(data["source_by_component"], dtype=float),
            )

    def save_npz(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            l_deg=np.asarray(self.l_deg),
            b_deg=np.asarray(self.b_deg),
            distance_pc=np.asarray(self.distance_pc),
            source_by_component=np.asarray(self.source_by_component),
        )

    def at(self, l_deg: float, b_deg: float, *, smoothing_pc: float = 0.0) -> FlowSourceDensity:
        """Sightline source measure at ``(l, b)``.

        ``smoothing_pc > 0`` convolves every component column with a Gaussian
        of that width in distance (normalised within the tabulated range)
        before interpolation.  The released columns are Monte-Carlo
        histograms whose bin-to-bin noise, passed through the log-space
        interpolant, puts a large high-frequency curvature on ``d log p / d
        DS`` that limits HMC step sizes; a width of a few bins removes it.
        """
        values = self._interpolate_sightline(l_deg, b_deg)
        if not np.isfinite(smoothing_pc) or smoothing_pc < 0.0:
            raise ValueError("smoothing_pc must be non-negative")
        if smoothing_pc > 0.0:
            x = np.asarray(self.distance_pc, dtype=float)
            kernel = np.exp(-0.5 * ((x[:, None] - x[None, :]) / smoothing_pc) ** 2)
            kernel /= kernel.sum(axis=1, keepdims=True)
            values = jnp.asarray(kernel @ np.asarray(values, dtype=float))
        source_norm = float(jnp.trapezoid(jnp.sum(values, axis=1), self.distance_pc / 1000.0))
        return FlowSourceDensity(
            distance=FlowSourceDistance(
                distance_pc=self.distance_pc,
                source_by_component=values,
                source_norm=source_norm,
            )
        )

    def _interpolate_sightline(self, l_deg: float, b_deg: float):
        if not (float(self.l_deg[0]) <= l_deg <= float(self.l_deg[-1])):
            raise ValueError("l is outside the source-distance grid")
        if not (float(self.b_deg[0]) <= b_deg <= float(self.b_deg[-1])):
            raise ValueError("b is outside the source-distance grid")
        il1 = int(np.searchsorted(np.asarray(self.l_deg), l_deg, side="right"))
        ib1 = int(np.searchsorted(np.asarray(self.b_deg), b_deg, side="right"))
        il0, il1 = max(0, il1 - 1), min(len(self.l_deg) - 1, il1)
        ib0, ib1 = max(0, ib1 - 1), min(len(self.b_deg) - 1, ib1)
        tl = 0.0 if il0 == il1 else (l_deg - float(self.l_deg[il0])) / float(self.l_deg[il1] - self.l_deg[il0])
        tb = 0.0 if ib0 == ib1 else (b_deg - float(self.b_deg[ib0])) / float(self.b_deg[ib1] - self.b_deg[ib0])
        return (
            (1.0 - tb) * ((1.0 - tl) * self.source_by_component[ib0, il0] + tl * self.source_by_component[ib0, il1])
            + tb * ((1.0 - tl) * self.source_by_component[ib1, il0] + tl * self.source_by_component[ib1, il1])
        )
