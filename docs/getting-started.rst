Prepare a histogram
===================

Install gapmoe and its genulens adapter from the checkout with
``python -m pip install . ./integrations/genulens``. Building the native
genulens model and the adapter requires Git, a C++ compiler, CMake and GSL.
For a pretrained model on a supported bulge sightline, see :doc:`flow`.

Choose a sightline
------------------

``Histogram.prepare`` creates a new directory for a Galactic longitude and
latitude in degrees. The default generator uses the Koshimoto model in
genulens. For example, to prepare Roman source photometry alongside the
Galactic prior:

.. code-block:: python

   from gapmoe import Histogram

   backend = Histogram.prepare(
       "runs/roman-field", l=1.0, b=-3.0,
       galaxy="koshimoto", source_bands=("F087mag", "F146mag"),
   )

With the defaults, preparation refines the motion counts for each distance
pair up to the draw limit or the precision target. For a quick installation
check, use the small grid in the repository README. For SynthPop, pass a
configured field as ``galaxy`` and select its native bands; see :doc:`synthpop`.

Reuse the prepared table
------------------------

.. code-block:: python

   from gapmoe import Histogram, Model, ParamType

   backend = Histogram.open("runs/roman-field")
   model = Model(
       ParamType(parallax=True, distance="sample"),
       l=backend.pre_run.l_deg, b=backend.pre_run.b_deg, backend=backend,
   )
   print(model.names)

The model restores the prepared source table and distance interpolation setting.
Its physical coordinates are lens mass in solar masses, lens and source
distances in kpc, and north/east relative proper motion in mas/yr.
Continue with :doc:`workflow` to evaluate a light-curve prior or
:doc:`source-selection` to include photometry.

Existing PreRunner workflows
----------------------------

``PreRunner.run`` also accepts equatorial coordinates (``ra_deg``, ``dec_deg``)
and can read executables from a legacy genulens checkout with its original
helper directory. New installations get their native tools from gapmoe. Keep this route when
reproducing tables made with it. Preparing a new component-conditioned joint
motion histogram uses ``Histogram.prepare``.
