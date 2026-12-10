# gapmoe SynthPop generator

This GPL-3.0-only distribution draws lens and source stars using the
[SynthPop Galactic population model](https://github.com/synthpop-galaxy/synthpop).
It uses the population generation interfaces and processing sequence of
Klüter, Johnson, Huston, Aronica and Penny. The dependency is pinned to the
upstream revision tested with this adapter. Stellar evolution tables are
installed separately according to the chosen model.

## Generate events or prepare a histogram

gapmoe installs it as a dependency, so `python -m pip install .` from the
gapmoe checkout is enough. While working on this adapter, install it from the checkout instead with
`python -m pip install -e ./integrations/synthpop`. MIST isochrones download
on first use; `python -m synthpop.migrate_interactive_part` optionally moves
SynthPop's data out of the installed package. The Python interface is
`gapmoe.SynthPopEvents`. Run `gapmoe-synthpop --help` to generate tables
in a separate environment for use with `gapmoe.Histogram.open`.

For a complete Python example, follow the [SynthPop user guide](https://github.com/NunotaKansuke/gapmoe/blob/main/docs/synthpop.rst).

For scientific use cite [Klüter & Huston et al. (2025)](https://ui.adsabs.harvard.edu/abs/2025AJ....169..317K/abstract)
and the components used for the selected population model.
