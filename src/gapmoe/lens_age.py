"""Age quadrature for component-conditional Roman lens photometry."""

from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy.interpolate import PchipInterpolator


@dataclass(frozen=True, eq=False)
class AgeGrid:
    component: int
    grid: np.ndarray
    coefficients: np.ndarray
    left: np.ndarray
    right: np.ndarray
    offsets: np.ndarray
    parent: np.ndarray
    fraction: np.ndarray
    log_weight: np.ndarray

    @classmethod
    def build(cls, component, path, bands, group, cells, evolved, width, order=4):
        """Split each age cell at all CMD knots, preserving its total weight."""
        with Path(path).open() as stream:
            header = []
            for line in stream:
                header.append(line)
                if line.startswith("# Zini "):
                    break
            else:
                raise ValueError("expected a PARSEC CMD output")
        if not any(
            "Roman" in line and "2024" in line and "Vegamags" in line for line in header
        ):
            raise ValueError("expected a Roman 2024 Vega table")
        names = header[-1].split()[1:]
        cols = [names.index(b) for b in ("logAge", "MH", "Mass", "label", *bands)]
        d = np.loadtxt(path, usecols=cols, ndmin=2)
        d = d[d[:, 3] <= 1]
        ages = np.unique(d[:, 0])
        old = np.unique([t for t, *_ in group])
        metals = np.unique([z for _, z, *_ in group])
        if len(old) < 2 or len(ages) <= len(old) or not np.isfinite(d).all():
            raise ValueError("need a finer finite age grid")
        if [(t, z) for t, z, *_ in group] != [(t, z) for t in old for z in metals]:
            raise ValueError("age integration requires the same metals at each age")
        # CMD rounds log ages to five decimals. Recover exact anchor ages.
        knots = 10 ** (ages - 9)
        for t in old:
            i = np.argmin(abs(ages - t))
            if abs(ages[i] - t) > 5.1e-6:
                raise ValueError("CMD must include each component age")
            knots[i] = 10 ** (t - 9)
        if np.any(np.diff(knots) <= 0):
            raise ValueError("ambiguous CMD age anchors")
        centers = 10 ** (old - 9)
        edges = np.r_[centers[0], (centers[:-1] + centers[1:]) / 2, centers[-1]]
        intervals = np.unique(
            np.r_[edges, knots[(knots > edges[0]) & (knots < edges[-1])]]
        )
        x, w = np.polynomial.legendre.leggauss(order)
        lo, hi = intervals[:-1, None], intervals[1:, None]
        t = (lo + (hi - lo) * (x + 1) / 2).ravel()
        parent = np.searchsorted(edges, t) - 1
        k = np.searchsorted(knots, t) - 1
        frac = (t - knots[k]) / (knots[k + 1] - knots[k])
        prob = ((hi - lo) * w / 2).ravel() / np.diff(edges)[parent]
        if not np.allclose(np.bincount(parent, weights=prob), 1):
            raise ValueError("age cells did not normalize")
        curves = []
        for age in ages:
            for z in metals:
                rows = d[(d[:, 0] == age) & np.isclose(d[:, 1], z, rtol=0, atol=1.0e-6)]
                if (
                    len(rows) < 2
                    or np.any(rows[:, 2] <= 0)
                    or np.any(np.diff(rows[:, 2]) < 0)
                ):
                    raise ValueError("missing or invalid main-sequence track")
                mass, idx = np.unique(rows[:, 2], return_index=True)
                curves.append(
                    PchipInterpolator(np.log(mass), rows[idx, 4:], extrapolate=False)
                )
        lower = max(c.x[0] for c in curves)
        upper = min(evolved[0, 0] - width, min(c.x[-1] for c in curves))
        if upper - lower <= 4 * width:
            raise ValueError("no common unevolved mass range")
        grid = np.linspace(lower, upper, int(np.ceil((upper - lower) / 0.01)) + 1)
        values = np.stack([c(grid) for c in curves], axis=1).reshape(
            len(grid), len(ages), len(metals), 2
        )
        coeff = PchipInterpolator(grid, values, axis=0).c
        ids = np.asarray(cells, dtype=int)[:, :2] - group[0][2]
        ids = ids.reshape(len(old), -1, 2)
        if np.any(ids != ids[:1] + len(metals) * np.arange(len(old))[:, None, None]):
            raise ValueError("inconsistent metallicity cells")
        return cls(component, grid, coeff, *ids[0].T, k, parent, frac, np.log(prob))

    def average(self, x, magnitudes, weights, whitener, width, original):
        from .lens_population import _log_segment
        from jax.scipy.special import logsumexp

        grid = jnp.asarray(self.grid)
        u = jnp.clip(x, grid[0], grid[-1])
        i = jnp.clip(jnp.searchsorted(grid, u) - 1, 0, len(self.grid) - 2)
        dx = u - grid[i]
        a, b, c, d = jnp.asarray(self.coefficients)[:, i]
        table = ((a * dx + b) * dx + c) * dx + d
        t = (
            table[self.offsets]
            + self.fraction[:, None, None] * jnp.diff(table, axis=0)[self.offsets]
        )
        start = t[:, self.left]
        segment = 0.5 * (t[:, self.right] - start)
        kernel = _log_segment((magnitudes - start) @ whitener.T, segment @ whitener.T)
        n = len(self.left)
        w = weights[self.component, : n * (int(self.parent[-1]) + 1)].reshape(-1, n)[
            self.parent
        ]
        positive = w > 0
        logits = (
            kernel + self.log_weight[:, None] + jnp.log(jnp.where(positive, w, 1.0))
        )
        norm = weights[self.component].sum()
        young = logsumexp(
            jnp.where(norm > 0, jnp.where(positive, logits, -jnp.inf), 0.0)
        ) - jnp.log(jnp.where(norm > 0, norm, 1.0))
        # Match the existing tracks across one kernel diameter at either edge.
        s = jnp.clip(jnp.minimum(x - grid[0], grid[-1] - x) / (2 * width), 0.0, 1.0)
        blend = s * s * (3 - 2 * s)
        blend = jnp.where(norm > 0, blend, 0.0)
        both = jnp.logaddexp(
            young + jnp.log(jnp.where(blend > 0, blend, 1.0)),
            original + jnp.log(jnp.where(blend < 1, 1 - blend, 1.0)),
        )
        return jnp.where(blend <= 0, original, jnp.where(blend >= 1, young, both))
