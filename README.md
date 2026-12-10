# gapmoe

gapmoe turns a Galactic population model into a prior for microlensing
light-curve fits. Give it an event sightline and a light-curve
parameterization, and it returns a JAX-differentiable log prior over lens
mass, lens and source distance, and relative proper motion.

## Install

Install gapmoe together with the Galactic model you want to use:

```bash
python -m pip install . ./integrations/genulens   # Koshimoto model via genulens (default)
python -m pip install . ./integrations/synthpop   # SynthPop populations
```

You can install both. Building genulens needs a C++ compiler, CMake and GSL;
set `GSL_ROOT=/path/to/gsl` if GSL is not on the default path. To use the
bundled pretrained Flow priors, add the `flow` extra: `'.[flow]'`.

## Your first prior

Prepare tables once per sightline, then build a model from them:

```python
from gapmoe import Histogram, Model, ParamType

l, b = 1.0, -3.0  # Galactic longitude and latitude, degrees
backend = Histogram.prepare(
    "runs/first-field", galaxy="koshimoto", l=l, b=b,
    distance_max_pc=3000, rho_step_pc=100, murel_distance_step_pc=1000,
    n_simu=1024, autoerr=False, seed=42,
)
model = Model(ParamType(parallax=True, distance="sample"), l=l, b=b, backend=backend)
print(model.names)
```

To use SynthPop instead, pass a configured `SynthPopEvents` field as `galaxy`
(see [SynthPop](docs/synthpop.rst)). Everything after `prepare` stays the same.
On later runs, reopen the tables with `Histogram.open("runs/first-field")`.
This small grid is only for trying the API; the
[getting-started guide](docs/getting-started.rst) gives production settings.

## Documentation

- [Getting started](docs/getting-started.rst)
- [Workflow](docs/workflow.rst)
- [Parameterizations](docs/parameterizations.rst)
- [Flow priors](docs/flow.rst)
- [Source photometry](docs/source-selection.rst)
- [SynthPop](docs/synthpop.rst)

Example notebooks are in [example/](example/), and the rendered docs are at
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

Please also cite the Galactic model you used, as listed in the
[genulens](https://github.com/NunotaKansuke/genulens) or
[SynthPop](docs/synthpop.rst) documentation.

## License

gapmoe is [MIT licensed](LICENSE). The [genulens](integrations/genulens/README.md)
and [SynthPop](integrations/synthpop/README.md) adapters are separate
GPL-3.0-only packages.

This project is developed with assistance from OpenAI Codex and Anthropic Claude.
