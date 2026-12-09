"""gapmoe public API."""

__all__ = [
    "StellarModel",
    "IsochroneSampleGrid",
    "ThetaStarEstimate",
    "theta_star_from_cmd",
    "SynthPopEvents",
    "SynthPopDirectEvents",
    "SynthPopFlow",
    "Flow",
    "Histogram",
    "Isochrone",
    "Model",
    "ParamType",
    "SourcePopulation",
    "AgeMetallicityPoint",
    "calc_vEarth",
    "MagnitudeCalibration",
    "MoasarcGalaxyProvider",
]


def __getattr__(name):
    if name in {"StellarModel", "ThetaStarEstimate", "theta_star_from_cmd"}:
        from . import source_star
        return getattr(source_star, name)
    if name in {"Flow", "Histogram", "Isochrone", "Model"}:
        from .model import Flow, Histogram, Isochrone, Model
        return {
            "Flow": Flow,
            "Histogram": Histogram,
            "Isochrone": Isochrone,
            "Model": Model,
        }[name]
    if name == "IsochroneSampleGrid":
        from .source_selection import IsochroneSampleGrid
        return IsochroneSampleGrid
    if name == "SynthPopFlow":
        from .synthpop_flow import SynthPopFlow
        return SynthPopFlow
    if name == "SynthPopDirectEvents":
        from .synthpop_direct import SynthPopDirectEvents
        return SynthPopDirectEvents
    if name == "SynthPopEvents":
        from .synthpop import SynthPopEvents
        return SynthPopEvents
    if name == "ParamType":
        from .param_types import ParamType
        return ParamType
    if name == "calc_vEarth":
        from .param_types import calc_vEarth
        return calc_vEarth
    if name in {"MagnitudeCalibration", "MoasarcGalaxyProvider"}:
        from .moasarc_provider import MagnitudeCalibration, MoasarcGalaxyProvider
        return {
            "MagnitudeCalibration": MagnitudeCalibration,
            "MoasarcGalaxyProvider": MoasarcGalaxyProvider,
        }[name]
    if name in {"SourcePopulation", "AgeMetallicityPoint"}:
        from .source_selection import AgeMetallicityPoint, SourcePopulation
        return {"SourcePopulation": SourcePopulation, "AgeMetallicityPoint": AgeMetallicityPoint}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
