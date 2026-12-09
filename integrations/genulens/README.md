# GAPMOE genulens adapter

GAPMOE installs this adapter with its default Koshimoto histogram backend.
Call `gapmoe.Histogram.prepare` to prepare a prior for a sightline. The
adapter builds native mass, distance, proper-motion and flow-sample tools
against the same pinned genulens model library and headers used at runtime.
The executables are private package files.

The native helper sources were moved from the genulens development fork
(commit `3ed91a9`) and retain its GPL-3.0-only license. See [LICENSE](LICENSE).
