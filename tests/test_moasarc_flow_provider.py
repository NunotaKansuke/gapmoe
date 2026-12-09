import jax
import jax.numpy as jnp
import pytest

from gapmoe.moasarc_physical import GapmoeFlowDensityProvider, load_gapmoe_flow_density

jax.config.update("jax_enable_x64", True)

VALUES = dict(ML=0.4, DL=6.0, DS=8.5, mu_N=-2.0, mu_E=-4.0)


def test_bundled_flow_provider_is_finite_and_differentiable():
    provider = load_gapmoe_flow_density(0.0, -3.0)
    assert isinstance(provider, GapmoeFlowDensityProvider)
    assert provider.metadata()["include_event_rate"] is True
    value, gradient = jax.value_and_grad(
        lambda dl: provider.log_density(dict(VALUES, DL=dl))
    )(6.0)
    assert jnp.isfinite(value) and jnp.isfinite(gradient)


def test_relu_smoothing_keeps_density_close():
    sharp = load_gapmoe_flow_density(0.0, -3.0)
    smooth = load_gapmoe_flow_density(0.0, -3.0, flow_relu_beta=200.0)
    assert abs(float(sharp.log_density(VALUES)) - float(smooth.log_density(VALUES))) < 0.05


def test_sightline_outside_release_is_rejected():
    with pytest.raises(ValueError, match="outside Flow release"):
        load_gapmoe_flow_density(30.0, -3.0)
