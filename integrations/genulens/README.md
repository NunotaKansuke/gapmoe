# gapmoe genulens adapter

This package lets gapmoe prepare histogram priors from the Koshimoto Galactic
model. It compiles small native tools against the installed genulens model
library and runs them when you call `gapmoe.Histogram.prepare` with the
default `galaxy="koshimoto"`.

Install it from the gapmoe checkout:

```bash
python -m pip install . ./integrations/genulens
```

genulens itself stays a general-purpose simulator; everything specific to
gapmoe's tables lives here. The executables are private package files and are
not meant to be called directly.

The native sources originally lived in the genulens development fork
(commit `3ed91a9`) and keep its GPL-3.0-only license. See [LICENSE](LICENSE).
