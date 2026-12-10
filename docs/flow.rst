Use the bundled Flow
====================

The bundled Flow evaluates a pretrained, event-rate-weighted genulens model.
Use it for fits that explicitly sample source distance, within Galactic
longitude −5° to +5° and latitude −6° to −2°. The training configuration
uses REMNANT=0 and BINARY=0. For a different field or a SynthPop population,
see :doc:`getting-started` and :doc:`synthpop`.

Build a model
-------------

Install the optional dependencies from this checkout:

.. code-block:: bash

   python -m pip install '.[flow]'

The checkpoint ships with gapmoe. Supply a source model for your bands and
the extinction appropriate to your field. This example uses V and I with
zero extinction for illustration.

.. code-block:: python

   from gapmoe import Flow, Isochrone, Model, ParamType

   source = Isochrone(reference_band="Imag", color_bands=("Vmag", "Imag"))
   model = Model(
       ParamType(parallax=True, distance="sample"),
       l=1.0, b=-3.0, source=source, backend=Flow(),
       extinction={"Vmag": 0.0, "Imag": 0.0},
   )
   print(model.names)

Use this model in the same :doc:`inference workflow <workflow>` as a
histogram. The bundled release already includes the microlensing event rate;
``Model.log_density`` applies the light-curve coordinate Jacobian.

Draw a lens at a known source distance
--------------------------------------

.. code-block:: python

   from jax import random

   ml, dl, ds, mu_n, mu_e = model.physical.sample_kernel(
       random.key(42), ds=8.5, source_group=0,
   )

This draws from the conditional event kernel at the given sightline and
source distance. Groups 0–4 denote thin disk, thick disk, bulge, nuclear
stellar disk and halo, respectively. Mass is in solar masses, distances are
in kpc and relative proper motions are in mas/yr.

Smoothing in gradient-based fits
--------------------------------

``Flow()`` uses the released activation and source-distance profile.
``flow_relu_beta`` enables softplus smoothing of the activation and
``source_smoothing_pc`` sets the Gaussian smoothing width of the source
profile in pc. Both default to zero. Changing either changes the density
being fitted.

Training samples for rare source groups
---------------------------------------

For genulens training runs that need nuclear stellar disk or halo sources,
use ``PreRunner.write_flow_samples``. This streams native weighted event
rows to disk with the genulens column headings and distances in pc.

.. code-block:: python

   from gapmoe.pre_runner import PreRunner

   path = PreRunner(output_dir="runs").write_flow_samples(
       "halo.dat", l=1.0, b=-3.9, source_group=4, n_simu=1000, seed=42,
       model_options={"REMNANT": 0, "BINARY": 0},
   )
