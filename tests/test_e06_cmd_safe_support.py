import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gapmoe.density.histogram_backend import CmdPriorEvaluator


def _fixture_evaluator():
    return CmdPriorEvaluator(
        reference_centers=jnp.asarray([0.0, 1.0]),
        color_centers=jnp.asarray([0.0, 1.0]),
        density_by_component=jnp.asarray([[[1.0, 2.0], [3.0, 4.0]]]),
        log_radius_moment_by_component=jnp.zeros((1, 2, 2)),
        log_radius_square_moment_by_component=jnp.zeros((1, 2, 2)),
        component_to_column=jnp.asarray([0]),
    )


@pytest.mark.parametrize("reference, expected, gradient", [(-0.1, 0.0, 0.0), (0.0, 1.5, 2.0), (0.1, 1.7, 2.0)])
def test_e06_cmd_support_value_jvp_and_reverse_are_finite(reference, expected, gradient):
    evaluator = _fixture_evaluator()

    def evaluate(x):
        return evaluator._bilinear_all_components(x, jnp.asarray([0.5]))[0]

    value, tangent = jax.jvp(evaluate, (jnp.asarray(reference),), (jnp.asarray(1.0),))
    reverse = jax.grad(evaluate)(jnp.asarray(reference))
    jitted = jax.jit(evaluate)(jnp.asarray(reference))
    assert float(value) == pytest.approx(expected)
    assert float(jitted) == pytest.approx(expected)
    assert float(tangent) == pytest.approx(gradient)
    assert float(reverse) == pytest.approx(gradient)
    assert np.isfinite(float(value)) and np.isfinite(float(tangent)) and np.isfinite(float(reverse))
