"""Compatibility entry point for the legacy SynthPop histogram writer."""


def prepare(*args, **kwargs):
    from gapmoe_synthpop.tables import prepare as write_tables

    return write_tables(*args, **kwargs)
