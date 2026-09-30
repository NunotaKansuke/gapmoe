from .base import DensityModel
from .histogram_backend import HistogramDensity

__all__ = ["DensityModel", "EventKernelFlow", "FlowDensity", "HistogramDensity"]


def __getattr__(name):
    # The Flow backend needs the optional equinox/flowjax dependencies.
    if name in {"EventKernelFlow", "FlowDensity"}:
        from . import flow_backend

        return getattr(flow_backend, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
