"""Normalized polar cubic-spline mixtures for component-conditioned motion."""

from pathlib import Path

import numpy as np


NR = NA = 24
SCALE_SQUARED = 36.0  # (mas/yr)^2


def motion_counts():
    return np.zeros((11, 5, NR, NA), dtype=np.int64)


def add_motion(counts, lens, source_group, north, east):
    squared = north * north + east * east
    radial = np.minimum((NR * squared / (SCALE_SQUARED + squared)).astype(int), NR - 1)
    angle = ((np.arctan2(east, north) + np.pi) * (NA / (2 * np.pi))).astype(int) % NA
    np.add.at(counts, (lens, source_group, radial, angle), 1)


def write_counts(stream, ds, dl, counts):
    for lens, group, radial in zip(*np.nonzero(counts.sum(axis=-1))):
        row = " ".join(map(str, counts[lens, group, radial]))
        stream.write(f"# joint {ds:.10g} {dl:.10g} {lens} {group} {radial} {row}\n")


def read_coefficients(path, pairs):
    indices = {tuple(pair): i for i, pair in enumerate(pairs)}
    coeff = None
    with Path(path).open() as stream:
        for line in stream:
            if line.strip() == "# gapmoe_schema: joint_motion_v1":
                coeff = np.zeros((len(pairs), 11, 5, NR, NA), dtype=np.float32)
            elif line.startswith("# joint "):
                _, _, ds, dl, lens, group, radial, row = line.split(maxsplit=7)
                values = np.asarray(row.split(), dtype=np.int64)
                if (
                    coeff is None
                    or values.shape != (NA,)
                    or np.any(values < 0)
                    or not 0 <= int(lens) < 11
                    or not 0 <= int(group) < 5
                    or not 0 <= int(radial) < NR
                ):
                    raise ValueError("invalid joint_motion_v1 row")
                coeff[
                    indices[float(ds), float(dl)], int(lens), int(group), int(radial)
                ] = values
    if coeff is None:
        return None
    for cell in coeff:
        cell[:] = fit_cell(cell)
    return coeff


def _bin_response(size, periodic):
    # Integrals of the centred cardinal cubic over five unit-width bins.
    offsets = np.arange(-2, 3)
    weights = np.array([1, 76, 230, 76, 1]) / 384
    response = np.zeros((size, size))
    centers = np.arange(size)
    for offset, weight in zip(offsets, weights):
        target = (centers + offset) % (size if periodic else 2 * size)
        if not periodic:
            target = np.minimum(target, 2 * size - 1 - target)
        response[target, centers] += weight
    return response


_RADIAL_RESPONSE = _bin_response(NR, False)
_ANGULAR_RESPONSE = _bin_response(NA, True)


def fit_cell(counts):
    """Fit normalized spline weights to joint bin counts by binned EM."""
    pooled = counts.sum(axis=(0, 1), dtype=np.float64)
    if not pooled.sum():
        raise ValueError("joint motion distance cell has no draws")
    counts = counts + pooled / pooled.sum()
    counts /= counts.sum(axis=(-2, -1), keepdims=True)
    weights = counts.copy()
    for _ in range(10):
        expected = _RADIAL_RESPONSE @ weights @ _ANGULAR_RESPONSE.T
        ratio = np.divide(
            counts, expected, out=np.zeros_like(counts), where=expected > 0
        )
        weights *= _RADIAL_RESPONSE.T @ ratio @ _ANGULAR_RESPONSE
    return weights / weights.sum(axis=(-2, -1), keepdims=True)


def cubic(x, xp):
    t = x - xp.floor(x)
    return (
        xp.stack(
            (
                (1 - t) ** 3,
                4 - 6 * t * t + 3 * t**3,
                1 + 3 * t + 3 * t * t - 3 * t**3,
                t**3,
            )
        )
        / 6
    )


def angular_weights(cell, mu, lens_weights, source_weights, xp):
    """Return mixture weights per angular basis, per unit speed."""
    squared = mu * mu
    phase = NR * squared / (SCALE_SQUARED + squared) - 0.5
    indices = (xp.floor(phase).astype(int) + xp.arange(-1, 3)) % (2 * NR)
    indices = xp.minimum(indices, 2 * NR - 1 - indices)  # reflecting boundaries
    jac = NR * 2 * SCALE_SQUARED * mu / (SCALE_SQUARED + squared) ** 2
    return jac * xp.einsum(
        "l,g,lgr...,r->...",
        lens_weights,
        source_weights,
        xp.take(cell, indices, axis=2),
        cubic(phase, xp),
    )


def polar_density(weights, phi, xp):
    phase = (phi + np.pi) * (NA / (2 * np.pi)) - 0.5
    indices = (xp.floor(phase).astype(int) + xp.arange(-1, 3)) % NA
    return xp.sum(weights[indices] * cubic(phase, xp)) * (NA / (2 * np.pi))
