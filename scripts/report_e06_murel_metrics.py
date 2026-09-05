#!/usr/bin/env python3
"""Emit reproducible E06 section-11.4 murel acceptance metrics as JSON."""

from __future__ import annotations

import argparse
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
    smooth_grids = {axis: helper._grid_evaluator(smooth, axis) for axis in ("mu", "phi")}
    nearest_grids = {axis: helper._grid_evaluator(nearest, axis) for axis in ("mu", "phi")}
    points = [(ds, dl) for ds in np.linspace(1.0, 2.0, 9) for dl in np.linspace(0.25, 0.75, 9)]
    metric = {"tv": {}, "marginal_change": {}, "gradient": {}, "boundary": {}}

    for name, weights in groups.items():
        for axis in ("mu", "phi"):
            grid = np.linspace(1.0e-6, 80.0, 8193) if axis == "mu" else np.linspace(-np.pi, np.pi, 8193)
            changes = []
            for ds, dl in points:
                left = smooth_grids[axis](dl, ds, jnp.asarray(weights), jnp.asarray(grid))
                right = nearest_grids[axis](dl, ds, jnp.asarray(weights), jnp.asarray(grid))
                changes.append(float(0.5 * np.trapezoid(np.abs(np.asarray(left) - np.asarray(right)), grid)))
            metric["tv"].setdefault(name, {})[axis] = {"mean": float(np.mean(changes)), "p95": float(np.quantile(changes, .95)), "samples": len(changes)}

        changes = []
        for ds, dl in points:
            products = []
            for grids in (smooth_grids, nearest_grids):
                products.append(np.prod([helper._integral(grids[axis], dl, ds, weights, coordinate=axis, points=4097) for axis in ("mu", "phi")]))
            changes.append(float(abs(products[0] - products[1])))
        metric["marginal_change"][name] = {"max": float(max(changes)), "mean": float(np.mean(changes)), "samples": len(changes), "ml_quadrature_nodes": 1}

    finite = 0
    for ds, dl in [(ds / 1000.0, dl / 1000.0) for ds in raw.ds_values for dl in raw.dl_values] + [(1.5, .5)]:
        for weights in groups.values():
            for index in (0, 1):
                grad = jax.grad(lambda d: smooth.densities(d[0], d[1], 3.0, .4, jnp.asarray(weights))[index])(jnp.asarray([dl, ds]))
                assert np.all(np.isfinite(np.asarray(grad)))
                finite += 1
    metric["gradient"] = {"finite": finite, "total": finite}

    continuous = 0
    for boundary, fixed, is_dl in ((.5, 1.5, True), (1.5, .5, False)):
        for axis, grid in (("mu", np.array([3.0])), ("phi", np.array([.4]))):
            evaluate = smooth_grids[axis]
            left, right = ((evaluate(boundary - 1e-8, fixed, jnp.asarray(mixed), jnp.asarray(grid))[0], evaluate(boundary + 1e-8, fixed, jnp.asarray(mixed), jnp.asarray(grid))[0]) if is_dl else (evaluate(fixed, boundary - 1e-8, jnp.asarray(mixed), jnp.asarray(grid))[0], evaluate(fixed, boundary + 1e-8, jnp.asarray(mixed), jnp.asarray(grid))[0]))
            delta, limit = abs(float(left) - float(right)), 1e-6 * max(1.0, abs(float(left)), abs(float(right)))
            assert delta <= limit
            continuous += 1
    metric["boundary"] = {"continuous": continuous, "total": continuous}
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
    args.output.write_text(json.dumps({"contract": "E06 section 11.4", "fixture": fixture_path.name, "interpolation": {"smooth": "bilinear", "baseline": "nearest"}, "provenance": {"gapmoe_commit": _git_head(), "python": sys.version.split()[0], "jax": jax.__version__, "jax_x64": bool(jax.config.jax_enable_x64), "backend": jax.default_backend()}, "metrics": metrics}, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
