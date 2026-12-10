"""Compatibility imports for the optional SynthPop generator."""

try:
    from gapmoe_synthpop.events import SynthPopEvents, _Field
except ModuleNotFoundError as exc:
    if exc.name != "gapmoe_synthpop":
        raise
    raise ModuleNotFoundError(
        "SynthPop generation requires gapmoe-synthpop, which gapmoe installs; "
        "reinstall gapmoe"
    ) from exc

__all__ = ["SynthPopEvents"]
