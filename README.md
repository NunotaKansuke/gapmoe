# GAPMOE

GAPMOE evaluates Galactic priors for microlensing light-curve fits. Give it
an event sightline and a light-curve parameterization. The resulting model
maps your fitted parameters to lens mass, lens and source distance, and
relative proper motion. Choose the Koshimoto Galactic model (genulens) or
use the optional **SynthPop** adapter to draw microlensing lens–source pairs
from a stellar population such as Huston2025. Both generators feed the same
GAPMOE histogram and inference API.

| What do you want to do? | Start here |
| --- | --- |
| Build a prior for one field with the default Koshimoto model | [Prepare a histogram](docs/getting-started.rst) |
| Draw weighted SynthPop events or prepare a Huston2025 histogram | [SynthPop guide](docs/synthpop.rst) |
| Use a pretrained genulens prior in a sampled-distance fit | [Use the bundled Flow](docs/flow.rst) |
| Include source colour and brightness in a MOASARC fit | [Source photometry](docs/source-selection.rst) |

## Your first histogram

From this checkout, run:

```bash
python -m pip install .
```

The installation includes genulens and GAPMOE’s native adapter and requires Git, a
C++ compiler, CMake and GSL. Prepare a table once per sightline. This small
grid is for trying the API; production settings are described in the guide.

```python
from gapmoe import Histogram, Model, ParamType

l, b = 1.0, -3.0  # Galactic longitude and latitude in degrees
backend = Histogram.prepare(
    "runs/first-field", l=l, b=b,
    distance_max_pc=3000, rho_step_pc=100, murel_distance_step_pc=1000,
    n_simu=1024, autoerr=False, seed=42,
)
model = Model(ParamType(parallax=True, distance="sample"), l=l, b=b, backend=backend)
print(model.names)
```

On subsequent runs, use `Histogram.open("runs/first-field")`. For a fit with
the bundled Flow, install `python -m pip install '.[flow]'` from this checkout
and follow the [Flow example](docs/flow.rst).

## Use SynthPop

Install the generator from the GAPMOE checkout and run SynthPop’s first-time setup:

```bash
python -m pip install '.[synthpop]' ./integrations/synthpop
python -m synthpop.migrate_interactive_part
```

Install the stellar evolution data for your chosen population model. Then
use `SynthPopEvents.sample` for weighted five-dimensional events, or pass
the configured field as `galaxy=field` to `Histogram.prepare`. The saved
directory can be opened with `Histogram.open` in a base GAPMOE installation.
The [Huston2025 example](docs/synthpop.rst) covers field setup, event
weights and Roman source photometry.

## Guides and examples

- [Evaluate a prior in light-curve coordinates](docs/workflow.rst)
- [Choose sampled and marginalized parameters](docs/parameterizations.rst)
- [Example notebooks](example/) · [Rendered documentation](https://nunotakansuke.github.io/gapmoe/)

## Publication

If you use `gapmoe`, please cite the published paper.

> Nunota, K., & Masuda, K. (2026). [“A Bayesian Inference Framework for Binary
> Lens Events Fully Incorporating Higher-order Effects”](https://doi.org/10.3847/1538-3881/aeacc7).
> *The Astronomical Journal*, **172**(5), 274. [arXiv:2609.36673](https://arxiv.org/abs/2609.36673).

## Development

```bash
python -m pip install -e '.[dev,docs,flow]'
pytest -q
sphinx-build -W -b html docs docs/_build/html
```

This project is developed with assistance from OpenAI Codex and Anthropic Claude.
The GAPMOE Python package is [MIT licensed](LICENSE). Its [genulens adapter](integrations/genulens/README.md) and optional [SynthPop adapter](integrations/synthpop/README.md) are separate GPL-3.0-only distributions.
