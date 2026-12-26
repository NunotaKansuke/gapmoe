Inference workflow
==================

The public model is assembled from three objects:

1. :class:`gapmoe.Histogram` opens one prepared event directory.
2. :class:`gapmoe.Isochrone` describes the source bands and optional selection.
3. :class:`gapmoe.Model` combines them with a :class:`gapmoe.ParamType`.

.. code-block:: python

   import gapmoe

   backend = gapmoe.Histogram.open("runs/event-001")
   source = gapmoe.Isochrone(
       reference_band="Imag",
       color_bands=("Vmag", "Imag"),
       magnitude_range=(15.0, 21.0),
       color_range=(0.5, 3.0),
   )
   model = gapmoe.Model(
       gapmoe.ParamType(parallax=True, distance="sample"),
       l=backend.pre_run.l_deg,
       b=backend.pre_run.b_deg,
       source=source,
       extinction={"Imag": 0.0, "Vmag": 0.0},
       backend=backend,
   )

   print(model.names)

``model.names`` is the exact order expected by ``model.log_density``. For the
parallax, sampled-distance configuration above it is
``(t0, tE, u0, rho, piEN, piEE, DS)``.

``context`` contains values not sampled in the light-curve parameter vector.
For example, parameterizations that use finite-source information need
``thS``; geocentric transformations additionally use the Earth velocity from
:func:`gapmoe.calc_vEarth`.

.. code-block:: python

   context = {"thS": theta_star_mas, "vEarth": v_earth_ne}
   logp = model.log_density(theta, context=context)

Use ``model.to_physical(theta, context=...)`` to inspect the corresponding
``(ML, DL, DS, mu_N, mu_E)`` values. ``model.log_density_batch`` is suitable
for JAX-vectorized evaluation.

The physical model is available as ``model.physical`` for diagnostic work such
as evaluating the five-dimensional histogram density directly. Inference code
should use ``Model`` so the parameterization Jacobian is included.

For samplers that save physical parameters, use
``model.log_density_and_physical(theta, context=context, uniforms=(u1, u2))``.
It returns the log density and a dictionary of physical parameters. Supply two
independent uniform draws in [0, 1) to select hidden coordinates when using
a supported marginalized parameterization.

For a worked example using :doc:`flow`, ``model.physical.sample_kernel(key, ds=8.5, source_group=0)``
draws a lens conditional on source distance (kpc) and source group (0 through
4). The output order is ``(ML, DL, DS, mu_N, mu_E)``.

Histogram densities and gradients
---------------------------------

Mass tables are read per dex and converted to densities per solar mass.
Interpolation between nodes uses linear mass. Distance tables use pc
internally. The public source and lens distance densities, including
``ConditionedSourceDensity.source_pdf``, are per kpc. A source selection
normalized on a finite grid has zero density outside that grid.

Within each mass or distance cell a slope-limited quartic preserves
both endpoint densities and the trapezoidal probability. Interior knots
have continuous first derivatives. This guarantee excludes outer joins
to exponential tails, selection boundaries and physical support limits.
The joint foreground convention preserves the probability of a lens
being in front of the source. Only the conditional foreground convention
renormalizes over the interval from zero to the given source distance.

The relative-motion table has a separate distance grid. Bilinear mixing
has slope changes at its knots. The density interpolation described above
does not change the relative-motion weights or the recorded mixing method.
