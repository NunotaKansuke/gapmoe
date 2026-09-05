"""Independent NumPy oracle for E06 raw source-group murel acceptance."""

from __future__ import annotations

import numpy as np


class RawMurelOracle:
    """Raw-table nearest and available-corner evaluator, independent of JAX."""

    def __init__(self, raw):
        self.raw = raw
        self.pairs = np.asarray(raw.pairs, dtype=float)
        self.pair_scale = np.asarray(raw.pair_scale, dtype=float)
        self.ds_values = np.asarray(raw.ds_values, dtype=float)
        self.dl_values = np.asarray(raw.dl_values, dtype=float)
        self.grid_index = {
            (float(ds), float(dl)): index
            for index, (ds, dl) in enumerate(self.pairs)
        }

    @staticmethod
    def wrap_phi(value):
        return np.mod(np.asarray(value) + np.pi, 2.0 * np.pi) - np.pi

    @staticmethod
    def _tail_rates(x, y):
        positive = np.flatnonzero(y > 0.0)
        if len(positive) == 0:
            return 1.0, 1.0, 0, 0
        first, last = int(positive[0]), int(positive[-1])
        left = positive[: min(3, len(positive))]
        right = positive[max(0, len(positive) - 3) :]
        left_step = max(float(np.median(np.diff(x[left]))) if len(left) > 1 else 1.0, 1.0e-12)
        right_step = max(float(np.median(np.diff(x[right]))) if len(right) > 1 else 1.0, 1.0e-12)
        left_rate = np.clip(np.polyfit(x[left], np.log(y[left]), 1)[0] if len(left) > 1 else 1.0 / left_step, 1.0 / (3.0 * left_step), 5.0 / left_step)
        right_rate = np.clip(-(np.polyfit(x[right], np.log(y[right]), 1)[0] if len(right) > 1 else -1.0 / right_step), 1.0 / (3.0 * right_step), 5.0 / right_step)
        return float(left_rate), float(right_rate), first, last

    @classmethod
    def _column(cls, values, x, y):
        values = np.asarray(values, dtype=float)
        left_rate, right_rate, first, last = cls._tail_rates(x, y)
        if not np.any(y > 0.0):
            return np.zeros_like(values)
        middle = np.interp(values, x[first : last + 1], y[first : last + 1])
        below = y[first] * np.exp(-left_rate * np.maximum(x[first] - values, 0.0))
        above = y[last] * np.exp(-right_rate * np.maximum(values - x[last], 0.0))
        return np.where(values < x[first], below, np.where(values > x[last], above, middle))

    def _pair_index(self, dl, ds):
        target = np.array([ds * 1000.0, dl * 1000.0])
        return int(np.argmin(np.sum(((self.pairs - target) / self.pair_scale) ** 2, axis=1)))

    def _pair_density(self, index, mu, phi, weights):
        pair = self.pairs[index]
        block = self.raw.rows[self.raw.block_slices[(float(pair[0]), float(pair[1]))]]
        weights = np.asarray(weights, dtype=float)
        mu_mask = block[:, 2] > 0.0
        phi_mask = block[:, 3] != 0.0
        result = []
        for column, mask, values in ((self.raw.source_group_mu, mu_mask, mu), (self.raw.source_group_phi, phi_mask, self.wrap_phi(phi))):
            total = np.zeros_like(np.asarray(values, dtype=float))
            for group, weight in enumerate(weights):
                if weight:
                    total += weight * self._column(values, block[mask, 2 if column is self.raw.source_group_mu else 3], column[self.raw.block_slices[(float(pair[0]), float(pair[1]))]][mask, group])
            result.append(total)
        return tuple(result)

    @staticmethod
    def _bracket(values, value):
        right = int(np.clip(np.searchsorted(values, value, side="right"), 1, len(values) - 1))
        left = right - 1
        weight = np.clip((value - values[left]) / (values[right] - values[left]), 0.0, 1.0)
        return left, right, float(weight), bool(values[0] <= value <= values[-1])

    def nearest(self, dl, ds, mu, phi, weights):
        valid = dl > 0.0 and ds > dl and np.all(np.asarray(mu) > 0.0)
        if not valid:
            zeros = np.zeros_like(np.asarray(mu, dtype=float))
            return zeros, zeros
        return self._pair_density(self._pair_index(dl, ds), mu, phi, weights)

    def bilinear(self, dl, ds, mu, phi, weights):
        d0, d1, wd, in_ds = self._bracket(self.ds_values, ds * 1000.0)
        l0, l1, wl, in_dl = self._bracket(self.dl_values, dl * 1000.0)
        corners = ((d0, l0, (1.0 - wd) * (1.0 - wl)), (d0, l1, (1.0 - wd) * wl), (d1, l0, wd * (1.0 - wl)), (d1, l1, wd * wl))
        pieces = []
        for ds_index, dl_index, weight in corners:
            index = self.grid_index.get((float(self.ds_values[ds_index]), float(self.dl_values[dl_index])))
            if index is not None and weight:
                pieces.append((weight, self._pair_density(index, mu, phi, weights)))
        total_weight = sum(weight for weight, _ in pieces)
        valid = in_ds and in_dl and total_weight > 0.0 and dl > 0.0 and ds > dl and np.all(np.asarray(mu) > 0.0)
        if not valid:
            zeros = np.zeros_like(np.asarray(mu, dtype=float))
            return zeros, zeros
        return tuple(sum(weight * values[index] for weight, values in pieces) / total_weight for index in (0, 1))


def distance_quadrature_weights(ds_values, dl_values):
    """Explicit normalized product trapezoid weights for the fixture grid."""
    def weights(values):
        values = np.asarray(values, dtype=float)
        result = np.ones(len(values), dtype=float)
        result[[0, -1]] = 0.5
        return result * (values[1] - values[0])
    product = np.outer(weights(ds_values), weights(dl_values))
    return product / product.sum()


def weighted_quantile(values, weights, quantile):
    order = np.argsort(values)
    values, weights = np.asarray(values)[order], np.asarray(weights)[order]
    return float(values[np.searchsorted(np.cumsum(weights) / weights.sum(), quantile)])
