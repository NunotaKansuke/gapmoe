"""Roman photometry conditional on host mass and Galactic component."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import log_ndtr, logsumexp
from scipy.interpolate import PchipInterpolator

from .source_selection import genulens_population_component


@dataclass(frozen=True, eq=False)
class LensPopulation:
    """Luminous Roman hosts from the genulens population prescription.

    The two bands are ordered blue, red. Covariance is in squared magnitudes.
    The Galactic prior supplies the mass distribution.
    """

    bands: tuple[str, str]
    _grid: np.ndarray
    _coefficients: np.ndarray
    _indices: np.ndarray
    _weights: np.ndarray
    _evolved: np.ndarray
    _starts: np.ndarray
    _windows: np.ndarray
    _width: int
    _bandwidth: float
    _whitener: np.ndarray
    _log_norm: float
    _limits: np.ndarray
    _outside: Callable | None
    _age_grids: tuple = ()

    @classmethod
    def from_genulens(
        cls,
        bands,
        *,
        covariance,
        metallicity="continuous",
        log_mass_width=0.01,
        subdivisions=16,
        outside=None,
        substellar=None,
        age_cmd=None,
    ):
        """Build once outside JIT. Condition on present host mass in solar units.

        log_mass_width is the half-width of the compact kernel in natural
        log mass. subdivisions sets the IMF quadrature per initial-mass
        interval. Post-main-sequence points retain discrete metallicities.

        substellar="sonora" adds the cloud-free Bobcat extension where
        all age and metallicity nodes are covered. The extension includes
        a short interpolated transition to PARSEC for old populations.

        age_cmd maps Galactic component indices to dense Roman 2024 CMD
        tables for integration over age within unevolved tracks.

        outside(mass, absolute_magnitudes) may supply a normalized log
        density per two magnitudes for each of the 11 components where
        the table is incomplete. No extrapolation is assumed.

        'discrete' retains the genulens metallicity nodes. 'continuous'
        spreads each node's probability uniformly over its midpoint cell,
        linearly interpolating magnitudes to the adjacent nodes.
        """
        import genulens

        if isinstance(bands, str) or len(bands) != 2 or len(set(bands)) != 2:
            raise ValueError("supply two distinct bands in blue, red order")
        if metallicity not in ("discrete", "continuous"):
            raise ValueError("metallicity must be discrete or continuous")
        if substellar not in (None, "sonora"):
            raise ValueError("substellar must be None or 'sonora'")
        if outside is not None and not callable(outside):
            raise TypeError("outside must be a conditional log density")
        cov = np.asarray(covariance, dtype=float)
        if (
            cov.shape != (2, 2)
            or not np.isfinite(cov).all()
            or not np.allclose(cov, cov.T)
            or np.linalg.eigvalsh(cov).min() <= 0
        ):
            raise ValueError("expected a positive definite 2 by 2 magnitude covariance")
        chol = np.linalg.cholesky(cov)
        if not np.isfinite(log_mass_width) or log_mass_width <= 0:
            raise ValueError("log_mass_width must be positive and finite")
        if not isinstance(subdivisions, int) or subdivisions < 2:
            raise ValueError("subdivisions must be an integer >= 2")
        # Read the label boundaries from the same table used for quadrature.
        table = genulens.resolve_isochrone_table()
        with open(table) as stream:
            names = stream.readline().lstrip("# ").split()
        if not set(bands).issubset(names[12:]):
            raise ValueError("lens light requires Roman2024 bands")
        boundaries = _turnoffs(table)
        generator = genulens.ForwardSourceGenerator.load_table(str(table))
        grid = np.arange(
            np.log(0.09) - log_mass_width - 0.004,
            np.log(max(v[1] for v in boundaries.values())) + log_mass_width + 0.004,
            0.002,
        )
        tracks, cells, evolved, groups = [], [], [], []
        for component in range(11):
            index = genulens_population_component(component)
            result, weights = generator.component_quadrature(
                index, 0.09, 100.0, subdivisions
            )
            rows = result.to_numpy()
            weights = np.array(weights, copy=True)

            def column(name, rows=rows, result=result):
                return rows[:, result.columns.index(name)]

            mags = np.column_stack([column(f"M_{b}_S") for b in bands])
            mass = column("M_S")
            initial = column("M_S_ini")
            age, metal = column("logage_S"), column("MH_S")
            nodes = []
            groups.append([])
            post = np.zeros(len(rows), dtype=bool)
            for t in np.unique(age):
                zs = np.unique(metal[age == t])
                start = len(tracks)
                for k, z in enumerate(zs):
                    turnoff, _, end = boundaries[index, round(t, 6), z]
                    group = (age == t) & (metal == z)
                    alive = group & (initial <= end)
                    weights[alive] *= weights[group].sum() / weights[alive].sum()
                    post |= alive & (initial > turnoff)
                    use = alive & ~post
                    groups[-1].append(
                        (t, z, len(tracks), weights[alive].sum(), mass[use].min())
                    )
                    tracks.append(
                        _track(grid, mass[use], mags[use], weights[use], log_mass_width)
                    )
                    nodes.extend(_cells(start, zs, k, metallicity))
            cells.append(nodes)
            data = _refine(
                mass[post],
                weights[post],
                mags[post],
                subdivisions,
                chol,
                log_mass_width,
            )
            evolved.append(data[np.argsort(data[:, 0])])

        values = np.stack(tracks, axis=1)
        width = max(map(len, cells))
        padded = np.zeros((11, width, 3))
        for i, nodes in enumerate(cells):
            padded[i, : len(nodes)] = nodes
        # Find the connected interval covered by the actual quadrature,
        # including the kernel wings. Do not bridge holes in a stellar grid.
        limits = []
        for k, data in enumerate(evolved):
            ms = values[:, padded[k, :, 0].astype(int), 2] @ padded[k, :, 2]
            active = np.flatnonzero(ms > 0)
            lower = grid[active[0]]
            upper = data[-1, 0] + log_mass_width
            post = data[data[:, 0] > grid[active[-1]], 0]
            if np.any(np.diff(active) > 1) or np.any(
                np.diff(np.r_[grid[active[-1]] - log_mass_width, post])
                >= 2 * log_mass_width
            ):
                raise ValueError(
                    "stellar grid has mass gaps; increase subdivisions or log_mass_width"
                )
            limits.append((lower, upper))
        limits = np.array(limits)[:, None, :]
        if substellar == "sonora":
            from .sonora import extend_tracks

            grid, values, limits = extend_tracks(
                grid, values, groups, limits[:, 0], bands
            )
        coefficients = PchipInterpolator(grid, values, axis=0).c
        # Precompute the full kernel support of each grid interval once.
        starts = np.cumsum([0] + list(map(len, evolved))).astype(np.int32)
        windows = np.stack(
            [np.searchsorted(a[:, 0], grid[:-1] - log_mass_width) for a in evolved],
            axis=1,
        )
        ends = np.stack(
            [
                np.searchsorted(a[:, 0], grid[1:] + log_mass_width, side="right")
                for a in evolved
            ],
            axis=1,
        )
        window = int((ends - windows).max())
        rows = np.vstack([*evolved, np.zeros((window, 4))])
        age_grids = []
        if age_cmd is not None:
            from .lens_age import AgeGrid

            if not isinstance(age_cmd, Mapping):
                raise TypeError("age_cmd must map component indices to CMD paths")
            for component, path in age_cmd.items():
                if (
                    isinstance(component, bool)
                    or not isinstance(component, (int, np.integer))
                    or component not in range(11)
                ):
                    raise ValueError("invalid age_cmd component")
                age_grids.append(
                    AgeGrid.build(
                        component,
                        path,
                        bands,
                        groups[component],
                        cells[component],
                        evolved[component],
                        log_mass_width,
                    )
                )
        return cls(
            tuple(bands),
            grid,
            coefficients,
            padded[..., :2].astype(np.int32),
            padded[..., 2],
            rows,
            starts,
            (windows + starts[:-1]).astype(np.int32),
            window,
            log_mass_width,
            np.linalg.inv(chol),
            float(np.log(2 * np.pi * np.prod(np.diag(chol)))),
            limits,
            outside,
            tuple(age_grids),
        )

    def photometry(self, magnitudes, *, mass_ratio=0.0, modeled_only=False):
        """Use apparent host magnitudes and dark companion / host mass ratio.

        Without an outside model, explicitly select the table-covered
        branch. It excludes unmodeled hosts from a photometric fit.
        """
        if set(magnitudes) != set(self.bands):
            raise ValueError("lens magnitudes must match the population bands")
        if self._outside is None and not modeled_only:
            raise ValueError("supply outside= or explicitly select modeled_only=True")
        if self._outside is not None and modeled_only:
            raise ValueError("modeled_only conflicts with outside")
        return _LensLight(
            self, jnp.stack([magnitudes[k] for k in self.bands]), mass_ratio
        )

    def _coverage(self, x):
        # Integrate the same triweight kernel over the available interval.
        # Evaluate the short tail directly to avoid cancellation at either end.
        lo, hi = jnp.moveaxis(jnp.asarray(self._limits), -1, 0)
        distance = jnp.max(jnp.minimum(x - lo, hi - x), axis=1)
        u = distance / self._bandwidth - 1
        t = jnp.maximum((1 - jnp.abs(u)) / 2, 0.0)
        tail = t**4 * (35 + t * (-84 + t * (70 - 20 * t)))
        return jnp.where(u < 0, tail, 1 - tail), jnp.where(u < 0, 1 - tail, tail)

    def unmodeled_probability(self, host_mass):
        """Probability without predicted magnitudes, per Galactic component."""
        if self._outside is not None:
            return jnp.zeros(11)
        return self._coverage(jnp.log(host_mass))[1]

    def log_density(self, host_mass, absolute_magnitudes):
        """Log density per two magnitudes. Its integral is 1 - unmodeled_probability."""
        absolute_magnitudes = jnp.asarray(absolute_magnitudes)
        x = jnp.log(jnp.where(host_mass > 0, host_mass, 1.0))
        i = jnp.clip(
            jnp.searchsorted(jnp.asarray(self._grid), x) - 1, 0, len(self._grid) - 2
        )
        dx = jnp.clip(x, self._grid[0], self._grid[-1]) - jnp.asarray(self._grid)[i]
        a, b, c, d = jnp.asarray(self._coefficients)[:, i]
        tracks = ((a * dx + b) * dx + c) * dx + d
        left, right = (tracks[self._indices[..., k]] for k in (0, 1))
        residual = (jnp.asarray(absolute_magnitudes) - left[..., :2]) @ self._whitener.T
        # Shrink interpolation to the original node as its neighbour
        # leaves the main sequence. Never connect a dwarf to a giant.
        extent = jnp.clip(right[..., 3], 0.0, 1.0)
        segment = (
            0.5 * extent[..., None] * (right[..., :2] - left[..., :2])
        ) @ self._whitener.T
        weights = self._weights * jnp.maximum(left[..., 2], 0.0)
        kernel = _log_segment(residual, segment)

        def add_evolved(_):
            data = jnp.asarray(self._evolved)
            h = self._bandwidth

            def gather(start, hi):
                block = jax.lax.dynamic_slice_in_dim(data, start, self._width)
                u = (block[:, 0] - x) / h
                w = block[:, 1] * (35 / (32 * h)) * jnp.maximum(1 - u**2, 0.0) ** 3
                w = jnp.where(start + jnp.arange(self._width) < hi, w, 0.0)
                r = (absolute_magnitudes - block[:, 2:]) @ self._whitener.T
                return w, -0.5 * jnp.sum(r**2, axis=1)

            ew, ek = jax.vmap(gather)(
                jnp.asarray(self._windows)[i], jnp.asarray(self._starts[1:])
            )
            return _mixture(
                jnp.concatenate((weights, ew), axis=1),
                jnp.concatenate((kernel, ek), axis=1),
            )

        logpdf = jax.lax.cond(
            x >= self._evolved[self._starts[:-1], 0].min() - self._bandwidth,
            add_evolved,
            lambda _: _mixture(weights, kernel),
            None,
        )
        for grid in self._age_grids:
            i = grid.component
            avg = grid.average(
                x,
                absolute_magnitudes,
                weights,
                self._whitener,
                self._bandwidth,
                logpdf[i],
            )
            logpdf = logpdf.at[i].set(avg)
        covered, missing = self._coverage(x)
        result = _weighted_log(covered, logpdf - self._log_norm)
        if self._outside is not None:
            extra = self._outside(host_mass, absolute_magnitudes)
            result = jnp.logaddexp(result, _weighted_log(missing, extra))
        return jnp.where(host_mass > 0, result, -jnp.inf)


def _weighted_log(weight, logpdf):
    return jnp.where(
        weight > 0, logpdf + jnp.log(jnp.where(weight > 0, weight, 1.0)), -jnp.inf
    )


def _mixture(weights, kernel):
    # Keep reverse-mode derivatives finite for unsupported components.
    total = weights.sum(axis=1)
    logits = jnp.log(jnp.where(weights > 0, weights, 1.0)) + kernel
    logits = jnp.where(weights > 0, logits, -jnp.inf)
    value = logsumexp(jnp.where(total[:, None] > 0, logits, 0.0), axis=1)
    value -= jnp.log(jnp.where(total > 0, total, 1.0))
    return jnp.where(total > 0, value, -jnp.inf)


def _refine(mass, weights, mags, n, chol, h):
    """Resolve fast evolution within each native genulens IMF interval.

    genulens emits n equal-probability midpoint rows per mass interval.
    Split cells whose local linear extent exceeds one scatter sigma or
    a quarter kernel radius. Never take a difference across a knot.
    """
    if len(weights) % n or np.any(np.ptp(weights.reshape(-1, n), axis=1) > 0):
        raise ValueError("unexpected genulens quadrature ordering")
    values = np.column_stack((np.log(mass), mags))
    slope = np.gradient(values.reshape(-1, n, 3), axis=1).reshape(-1, 3)
    length = np.linalg.norm(slope[:, 1:] @ np.linalg.inv(chol).T, axis=1)
    counts = np.maximum(
        1, np.ceil(np.maximum(length, 4 * abs(slope[:, 0]) / h))
    ).astype(int)
    if counts.sum() > 500000:
        raise ValueError(
            "stellar scatter or mass width requires too many quadrature points"
        )
    idx = np.repeat(np.arange(len(values)), counts)
    offset = (np.arange(len(idx)) + 0.5 - (np.cumsum(counts) - counts)[idx]) / counts[
        idx
    ] - 0.5
    refined = values[idx] + slope[idx] * offset[:, None]
    return np.column_stack((refined[:, 0], weights[idx] / counts[idx], refined[:, 1:]))


def _turnoffs(table):
    data = np.loadtxt(table, usecols=(1, 3, 4, 6, 7, 10))
    # Exclude the terminal label-9 point and the artificial bridge to it.
    data = data[data[:, 5] < 9]
    result = {}
    for i, t, z in np.unique(data[:, :3], axis=0):
        track = data[np.all(data[:, :3] == (i, t, z), axis=1)]
        result[int(i), round(t, 6), z] = (
            track[track[:, 5] <= 1, 3].max(),
            track[:, 4].max(),
            track[:, 3].max(),
        )
    return result


def _track(grid, mass, mags, weights, h):
    """Single-valued pre-MS and MS branch, per unit natural log mass."""
    x, inverse = np.unique(np.log(mass), return_inverse=True)
    if np.any(np.diff(mass) < -1e-10):
        raise ValueError("non-monotone main sequence")
    w = np.bincount(inverse, weights)
    means = np.column_stack([np.bincount(inverse, weights * y) / w for y in mags.T])
    # Smooth the continuous IMF CDF with the same normalized triweight
    # kernel as the evolved rows. Integration by parts avoids differentiating
    # the rounded present-mass knots.
    edges = np.r_[
        x[0] - (x[1] - x[0]) / 2, (x[1:] + x[:-1]) / 2, x[-1] + (x[-1] - x[-2]) / 2
    ]
    cdf = PchipInterpolator(edges, np.r_[0.0, np.cumsum(w)])
    u, v = np.polynomial.legendre.leggauss(32)
    points = grid[:, None] + h * u
    density = (
        cdf(np.clip(points, edges[0], edges[-1]))
        - cdf(np.clip(grid, edges[0], edges[-1]))[:, None]
    ) @ (v * (210 / (32 * h)) * u * (1 - u**2) ** 2)
    # Conserve the original track probability under cubic interpolation.
    density *= w.sum() / PchipInterpolator(grid, density).integrate(grid[0], grid[-1])
    availability = np.clip((edges[-1] - grid) / h, 0.0, 1.0)
    return np.column_stack(
        [PchipInterpolator(x, means)(np.clip(grid, x[0], x[-1])), density, availability]
    )


def _log_segment(r, v):
    """Log integral of exp(-|r-tv|²/2) for t in [0,1], in whitened magnitudes."""
    length2 = jnp.sum(v * v, axis=-1)
    point = length2 < 1.0e-12
    length = jnp.sqrt(jnp.where(point, 1.0, length2))
    along = jnp.sum(r * v, axis=-1) / length
    normal = (r[..., 0] * v[..., 1] - r[..., 1] * v[..., 0]) / length
    # Reflect intervals in the positive tail before taking the CDF difference.
    upper = jnp.minimum(along, length - along)
    high = log_ndtr(upper)
    low = log_ndtr(upper - length)
    log_prob = high + jnp.log(-jnp.expm1(low - high))
    integrated = 0.5 * np.log(2 * np.pi) + log_prob - jnp.log(length) - 0.5 * normal**2
    return jnp.where(point, -0.5 * jnp.sum((r - 0.5 * v) ** 2, axis=-1), integrated)


def _cells(start, zs, k, mode):
    idx = start + k
    if mode == "discrete" or len(zs) == 1:
        return [(idx, idx, 1.0)]
    neighbors = [j for j in (k - 1, k + 1) if 0 <= j < len(zs)]
    span = sum(abs(zs[j] - zs[k]) for j in neighbors)
    return [(idx, start + j, abs(zs[j] - zs[k]) / span) for j in neighbors]


# Only observed magnitudes and the companion mass ratio vary during a fit.
@partial(
    jax.tree_util.register_dataclass,
    data_fields=("apparent", "mass_ratio"),
    meta_fields=("population",),
)
@dataclass(frozen=True)
class _LensLight:
    population: LensPopulation
    apparent: object
    mass_ratio: object

    def component_log_density(self, total_mass, offsets):
        # gapmoe offsets are (reference, blue, red).
        q = jnp.asarray(self.mass_ratio)
        mass = total_mass / (1 + jnp.maximum(q, 0.0))
        # Only the conditional magnitudes depend on host mass. There is
        # no change of integration variable from total mass to host mass.
        values = self.population.log_density(mass, self.apparent - offsets[1:])
        return jnp.where((q >= 0) & (total_mass > 0), values, -jnp.inf)
