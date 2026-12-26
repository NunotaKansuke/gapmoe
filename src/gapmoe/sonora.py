"""Offline interpolation of synthetic Sonora Bobcat WFI Vega magnitudes."""

from importlib.resources import files

import numpy as np
from scipy.interpolate import PchipInterpolator

from .source_star import ROMAN_AB_MINUS_VEGA


def _bracket(grid, value):
    """Linear interpolation on tabulated coordinates, never extrapolation."""
    if value < grid[0] or value > grid[-1]:
        return ()
    i = np.searchsorted(grid, value)
    if value == grid[i]:
        return ((grid[i], 1.0),)
    t = (value - grid[i - 1]) / (grid[i] - grid[i - 1])
    return ((grid[i - 1], 1 - t), (grid[i], t))


def _corners(table, log_age, metallicity):
    for z, wz in _bracket(np.unique(table[:, 0]), metallicity):
        part = table[table[:, 0] == z]
        # genulens reports log10(age/yr) rounded to the input table precision.
        ages = np.unique(part[:, 1])
        nearest = np.argmin(abs(np.log10(ages) - (log_age - 9)))
        query = log_age - 9
        if abs(np.log10(ages[nearest]) - query) < 1e-8:
            query = np.log10(ages[nearest])
        for a, wa in _bracket(np.log10(ages), query):
            yield wz * wa, part[np.log10(part[:, 1]) == a, 2:]


def extend_tracks(grid, values, groups, limits, bands):
    """Add a low-mass interval only where every age/metallicity node exists.

    The stellar track columns are two magnitudes, a relative mixture weight
    and the fraction of the adjacent metallicity segment in use.
    """
    names = tuple(ROMAN_AB_MINUS_VEGA)
    columns = (0, 1, 2, *(6 + names.index(b.removesuffix("mag")) for b in bands))
    with files("gapmoe.data").joinpath("sonora_roman.txt").open() as f:
        table = np.loadtxt(f, usecols=columns)
    # Retain the native PARSEC knots and use the union of evolution masses.
    low = np.unique(table[:, 2])
    if grid[0] <= np.log(0.08):
        raise ValueError("log_mass_width too large for the Sonora transition")
    low = low[low <= 0.08]
    full_grid = np.r_[np.log(low), grid]
    result = np.pad(values, ((len(low), 0), (0, 0), (0, 0)), mode="edge")
    intervals = np.full((len(groups), 2, 2), -np.inf)
    intervals[:, 0, :] = limits
    for i, group in enumerate(groups):
        tracks = [list(_corners(table, age, metal)) for age, metal, *_ in group]
        if not all(tracks):
            continue  # e.g. the 12 Gyr thick disk
        lo = max(t[0, 0] for corners in tracks for _, t in corners)
        hi = min(t[-1, 0] for corners in tracks for _, t in corners)
        if lo >= hi:
            continue
        use = (low >= lo) & (low <= hi)
        # Interpolate only the short 0.08--0.09 solar mass transition.
        # Keep larger gaps, typical for young populations, unmodeled.
        bridge = hi >= 0.08 and all(node[-1] < 0.10 for node in group)
        if bridge:
            intervals[i, 0, 0] = np.log(lo)
        else:
            intervals[i, 1] = np.log([lo, hi])
        # The IMF cancels from the relative weights of surviving dwarfs.
        # Carry the genulens age-metallicity probabilities to the first
        # fully populated main-sequence grid point.
        anchor = len(low) + np.searchsorted(grid, np.log(0.10))
        scale = sum(result[anchor, k, 2] for _, _, k, _, _ in group)
        last = np.flatnonzero(use)[-1]
        for (_, _, k, probability, minimum), corners in zip(group, tracks):
            y = sum(
                w * PchipInterpolator(np.log(t[:, 0]), t[:, 1:])(np.log(low[use]))
                for w, t in corners
            )
            result[np.flatnonzero(use), k, :2] = y
            result[: len(low), k, 2] = scale * probability
            result[: len(low), k, 3] = 1.0
            if bridge:
                start = len(low) + np.searchsorted(grid, np.log(minimum))
                # Join value and slope in log mass, retaining all resolved
                # PARSEC magnitudes above the first usable knot.
                knots = [last - 1, last, anchor, anchor + 1]
                result[last + 1 : anchor, k, 2:] = PchipInterpolator(
                    full_grid[knots], result[knots, k, 2:]
                )(full_grid[last + 1 : anchor])
                knots = [last - 1, last, start, start + 1]
                result[last + 1 : start, k, :2] = PchipInterpolator(
                    full_grid[knots], result[knots, k, :2]
                )(full_grid[last + 1 : start])
    return full_grid, result, intervals
