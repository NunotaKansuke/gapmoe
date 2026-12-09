# GAPMOE SynthPop generator

This GPL-3.0-only distribution draws lens and source stars using the
[SynthPop Galactic population model](https://github.com/synthpop-galaxy/synthpop).
It uses the population generation interfaces and processing sequence of
Klüter, Johnson, Huston, Aronica and Penny. The dependency is pinned to the
upstream revision tested with this adapter. Stellar evolution tables are
installed separately according to the chosen model.

## Generate events or prepare a histogram

From the GAPMOE checkout, install both projects:

```bash
python -m pip install '.[synthpop]' ./integrations/synthpop
```

Follow the upstream first-install steps, including
`python -m synthpop.migrate_interactive_part`. The Python interface is
`gapmoe.SynthPopEvents`. Run `gapmoe-synthpop --help` to generate tables
in a separate environment for use with `gapmoe.Histogram.open`.

For a complete Python example, follow the [SynthPop user guide](https://github.com/NunotaKansuke/gapmoe/blob/dev/docs/synthpop.rst).

For scientific use cite [Klüter & Huston et al. (2025)](https://ui.adsabs.harvard.edu/abs/2025AJ....169..317K/abstract)
and the components used for the selected population model.
