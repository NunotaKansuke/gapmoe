#!/usr/bin/env python3
"""Emit reproducible E06 section-11.4 murel acceptance metrics as JSON."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

from gapmoe.density.histogram_backend import MurelHistogram
from gapmoe.density.histogram_tables import HistogramTables


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from e06_murel_oracle import RawMurelOracle, distance_quadrature_weights, weighted_quantile


def _fixture_module():
    path = ROOT / "tests" / "test_e06_murel_metrics.py"
    spec = importlib.util.spec_from_file_location("e06_metric_fixture", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _git_head() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _measure(raw, smooth, nearest, helper):
    groups = {"0": np.eye(5)[0], "1": np.eye(5)[1]}
    mixed = np.array([0.35, 0.65, 0.0, 0.0, 0.0])
    zero = np.eye(5)[2]
    oracle = RawMurelOracle(raw)
    smooth_grids = {axis: helper._grid_evaluator(smooth, axis) for axis in ("mu", "phi")}
    def baseline(axis, dl, ds, weights, grid):
        return helper._oracle_grid(oracle, axis, dl, ds, weights, grid)
    ds_grid, dl_grid = np.linspace(1.0, 2.0, 9), np.linspace(0.25, 0.75, 9)
    points = [(ds, dl) for ds in ds_grid for dl in dl_grid]
    distance_weights = distance_quadrature_weights(ds_grid, dl_grid).ravel()
    metric = {"normalization": {}, "min_density": None, "node_parity": {}, "zero_residual": {}, "tv": {}, "marginal_change": {}, "gradient": {}, "jvp": {}, "boundary": {}}

    normalization_errors, minimums, zero_residuals = [], [], []
    queries = [(ds / 1000.0, dl / 1000.0) for ds in raw.ds_values for dl in raw.dl_values] + [(1.5, .5)]
    for weights in (*groups.values(), mixed):
        for ds, dl in queries:
            for axis in ("mu", "phi"):
                integral = helper._integral(smooth_grids[axis], dl, ds, weights, coordinate=axis, points=2049)
                normalization_errors.append(abs(integral - 1.0))
                grid = np.linspace(1e-6, 80.0, 2049) if axis == "mu" else np.linspace(-np.pi, np.pi, 2049)
                minimums.append(float(np.min(smooth_grids[axis](dl, ds, jnp.asarray(weights), jnp.asarray(grid)))))
    for ds, dl in queries:
        for axis in ("mu", "phi"):
            zero_residuals.append(abs(helper._integral(smooth_grids[axis], dl, ds, zero, coordinate=axis, points=2049)))
    metric["normalization"] = {"max_error": float(max(normalization_errors)), "threshold": 5e-3}
    metric["min_density"] = float(min(minimums))
    metric["zero_residual"] = {"max": float(max(zero_residuals)), "threshold": 1e-12}

    parity = {"mu": [], "phi": []}
    for ds, dl in [(ds / 1000.0, dl / 1000.0) for ds in raw.ds_values for dl in raw.dl_values]:
        for axis, grid in (("mu", np.linspace(.25, 12.0, 21)), ("phi", np.linspace(-np.pi, np.pi, 21))):
            observed = smooth_grids[axis](dl, ds, jnp.asarray(mixed), jnp.asarray(grid))
            parity[axis].append(float(np.max(np.abs(np.asarray(observed) - baseline(axis, dl, ds, mixed, grid)))))
    metric["node_parity"] = {axis: {"max_abs": float(max(values)), "atol": 1e-12, "rtol": 3e-6} for axis, values in parity.items()}

    for name, weights in groups.items():
        for axis in ("mu", "phi"):
            grid = np.linspace(1.0e-6, 80.0, 8193) if axis == "mu" else np.linspace(-np.pi, np.pi, 8193)
            changes = []
            for ds, dl in points:
                left = smooth_grids[axis](dl, ds, jnp.asarray(weights), jnp.asarray(grid))
                right = baseline(axis, dl, ds, weights, grid)
                changes.append(float(0.5 * np.trapezoid(np.abs(np.asarray(left) - np.asarray(right)), grid)))
            metric["tv"].setdefault(name, {})[axis] = {"mean": float(np.average(changes, weights=distance_weights)), "p95": weighted_quantile(changes, distance_weights, .95), "samples": len(changes)}

        changes = []
        for ds, dl in points:
            products = []
            smooth_product = np.prod([helper._integral(smooth_grids[axis], dl, ds, weights, coordinate=axis, points=2049) for axis in ("mu", "phi")])
            nearest_product = np.prod([np.trapezoid(baseline(axis, dl, ds, weights, np.linspace(1e-6, 80.0, 2049) if axis == "mu" else np.linspace(-np.pi, np.pi, 2049)), np.linspace(1e-6, 80.0, 2049) if axis == "mu" else np.linspace(-np.pi, np.pi, 2049)) for axis in ("mu", "phi")])
            products = (smooth_product, nearest_product)
            changes.append(float(abs(products[0] - products[1])))
        metric["marginal_change"][name] = {"max": float(max(changes)), "mean": float(np.average(changes, weights=distance_weights)), "p95": weighted_quantile(changes, distance_weights, .95), "samples": len(changes), "ml_quadrature_nodes": 1}

    finite = 0
    for ds, dl in [(ds / 1000.0, dl / 1000.0) for ds in raw.ds_values for dl in raw.dl_values] + [(1.5, .5)]:
        for weights in groups.values():
            for index in (0, 1):
                grad = jax.grad(lambda d: smooth.densities(d[0], d[1], 3.0, .4, jnp.asarray(weights))[index])(jnp.asarray([dl, ds]))
                assert np.all(np.isfinite(np.asarray(grad)))
                finite += 1
    metric["gradient"] = {"finite": finite, "total": finite}

    jvp_finite = 0
    for index in (0, 1):
        value, tangent = jax.jvp(lambda d: smooth.densities(d[0], d[1], 3.0, .4, jnp.asarray(mixed))[index], (jnp.asarray([.5, 1.5]),), (jnp.asarray([.1, -.1]),))
        assert np.isfinite(float(value)) and np.isfinite(float(tangent))
        jvp_finite += 1
    metric["jvp"] = {"finite": jvp_finite, "total": jvp_finite}

    continuous, max_residual = 0, 0.0
    for boundary, fixed, is_dl in ((.5, 1.5, True), (1.5, .5, False)):
        for axis, grid in (("mu", np.array([3.0])), ("phi", np.array([.4]))):
            evaluate = smooth_grids[axis]
            offset = 1e-8 * (.5 if is_dl else 1.0)
            left, right = ((evaluate(boundary - offset, fixed, jnp.asarray(mixed), jnp.asarray(grid))[0], evaluate(boundary + offset, fixed, jnp.asarray(mixed), jnp.asarray(grid))[0]) if is_dl else (evaluate(fixed, boundary - offset, jnp.asarray(mixed), jnp.asarray(grid))[0], evaluate(fixed, boundary + offset, jnp.asarray(mixed), jnp.asarray(grid))[0]))
            delta, limit = abs(float(left) - float(right)), 1e-6 * max(1.0, abs(float(left)), abs(float(right)))
            assert delta <= limit
            max_residual = max(max_residual, delta / max(1.0, abs(float(left)), abs(float(right))))
            continuous += 1
    metric["boundary"] = {"continuous": continuous, "total": continuous, "max_residual": max_residual, "threshold": 1e-6}
    metric["thresholds"] = {"tv_mean": .05, "tv_p95": .15, "marginal": 5e-3, "minimum_density": -1e-14}
    metric["pass"] = {"normalization": metric["normalization"]["max_error"] <= 5e-3, "positivity": metric["min_density"] >= -1e-14, "node_parity": all(value["max_abs"] <= 3e-6 for value in metric["node_parity"].values()), "zero_group": metric["zero_residual"]["max"] <= 1e-12, "tv": all(item[axis]["mean"] <= .05 and item[axis]["p95"] <= .15 for item in metric["tv"].values() for axis in ("mu", "phi")), "marginal": all(item["max"] <= 5e-3 for item in metric["marginal_change"].values()), "derivatives": finite == 20 and jvp_finite == 2, "boundary": continuous == 4 and max_residual <= 1e-6}
    return metric


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fixture_path = args.output.with_suffix(".murel.dat")
    helper = _fixture_module()
    helper._write_grouped_histogram(fixture_path)
    from gapmoe.density.histogram_tables import MurelHistogram as RawMurelHistogram
    raw_tables = HistogramTables.__new__(HistogramTables)
    raw_tables.murel = RawMurelHistogram.from_file(fixture_path)
    metrics = _measure(raw_tables.murel, MurelHistogram.from_tables(raw_tables, interpolation="bilinear"), MurelHistogram.from_tables(raw_tables, interpolation="nearest"), helper)
    input_hash = hashlib.sha256(fixture_path.read_bytes()).hexdigest()
    args.output.write_text(json.dumps({"contract": "E06 section 11.4", "fixture": fixture_path.name, "input_sha256": input_hash, "interpolation": {"smooth": "bilinear", "baseline": "raw-table NumPy pinned nearest"}, "provenance": {"gapmoe_commit": _git_head(), "python": sys.version.split()[0], "jax": jax.__version__, "jax_x64": bool(jax.config.jax_enable_x64), "backend": jax.default_backend()}, "metrics": metrics}, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
