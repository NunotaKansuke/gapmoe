# gapmoe

gapmoe turns a Galactic population model into a prior for microlensing
light-curve fits. Give it an event sightline and a light-curve
parameterization, and it returns a JAX-differentiable log prior that maps your
fitted parameters to lens mass, lens and source distance, and relative proper
motion.

gapmoe does not simulate the Galaxy itself. It reads weighted lens–source
events from a population model:

| Population model | Package | What gapmoe adds |
| --- | --- | --- |
| Koshimoto, Baba & Bennett (2021) | [genulens](https://github.com/NunotaKansuke/genulens) | default generator |
| SynthPop (for example Huston2025) | optional adapter | alternative generator |

Both models produce the same tables, so the inference API does not change when
you switch generators.

## Install

From this checkout:

```bash
python -m pip install . ./integrations/genulens
```

The first package is gapmoe (MIT). The second is the native adapter that runs
the Koshimoto model when preparing a histogram (GPL-3.0-only). Both pull in
the pinned genulens commit, and building it needs Git, a C++ compiler, CMake
and GSL. If GSL lives in a non-standard prefix, set `GSL_ROOT=/path/to/gsl`.

Extras:

| Purpose | Command |
| --- | --- |
| Bundled pretrained Flow priors | `python -m pip install '.[flow]'` |
| SynthPop generator | `python -m pip install '.[synthpop]' ./integrations/synthpop` |
| Development (tests, docs) | `python -m pip install -e '.[dev,docs,flow]' ./integrations/genulens` |

## Your first prior

Prepare tables once per sightline, then reopen them on later runs. This small
grid is just for trying the API; the [getting-started guide](docs/getting-started.rst)
gives production settings.

```python
from gapmoe import Histogram, Model, ParamType

l, b = 1.0, -3.0  # Galactic longitude and latitude, degrees
backend = Histogram.prepare(
    "runs/first-field", l=l, b=b,
    distance_max_pc=3000, rho_step_pc=100, murel_distance_step_pc=1000,
    n_simu=1024, autoerr=False, seed=42,
)
model = Model(ParamType(parallax=True, distance="sample"), l=l, b=b, backend=backend)
print(model.names)
```

Next time, use `Histogram.open("runs/first-field")` instead of `prepare`.

## Guides

| What do you want to do? | Guide |
| --- | --- |
| Prepare a histogram prior for one sightline | [Getting started](docs/getting-started.rst) |
| Evaluate the prior in light-curve coordinates | [Workflow](docs/workflow.rst) |
| Choose which parameters to sample or marginalize | [Parameterizations](docs/parameterizations.rst) |
| Use a pretrained genulens Flow instead of a histogram | [Flow](docs/flow.rst) |
| Add source colour and brightness (moasarc fits) | [Source photometry](docs/source-selection.rst) |
| Use SynthPop / Huston2025 populations | [SynthPop](docs/synthpop.rst) |

Example notebooks are in [example/](example/). Rendered documentation is at
<https://nunotakansuke.github.io/gapmoe/>.

## Development

```bash
python -m pip install -e '.[dev,docs,flow]' ./integrations/genulens
pytest -q
sphinx-build -W -b html docs docs/_build/html
```

## Citation

If you use gapmoe, please cite:

> Nunota, K., & Masuda, K. (2026). [“A Bayesian Inference Framework for Binary
> Lens Events Fully Incorporating Higher-order Effects”](https://doi.org/10.3847/1538-3881/aeacc7).
> *The Astronomical Journal*, **172**(5), 274. [arXiv:2609.36673](https://arxiv.org/abs/2609.36673).

When you use the default generator, also cite the genulens papers listed in its
README.

## License

gapmoe is [MIT licensed](LICENSE). The [genulens adapter](integrations/genulens/README.md)
and the [SynthPop adapter](integrations/synthpop/README.md) are separate
GPL-3.0-only distributions.

This project is developed with assistance from OpenAI Codex and Anthropic Claude.
