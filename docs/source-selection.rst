Source selection
================

gapmoe conditions source-distance density on the observed source population.
``PreRunner`` enables the genulens source-selection calculation by default, so
``rho.dat`` contains the ``rhoD_S`` columns used by the histogram backend.

An :class:`gapmoe.Isochrone` can apply a fixed source selection:

.. code-block:: python

   source = gapmoe.Isochrone(
       reference_band="Imag",
       color_bands=("Vmag", "Imag"),
       magnitude_range=(15.0, 21.0),
       color_range=(0.5, 3.0),
   )

Alternatively, evaluate the event prior conditional on current measured
photometry by passing named magnitudes to ``model.log_density``:

.. code-block:: python

   model.log_density(
       theta,
       context={"thS": theta_star_mas},
       magnitudes={"Imag": i_s, "Vmag": v_s},
   )

This is a conditional event density. Use ``model.log_joint_density`` when the
source-photometry factor itself belongs in the target density.

``model.source_radius`` and ``model.log_theta_star_density`` expose the source
population summaries associated with the same CMD model.

Angular source radius from photometry
-------------------------------------

Use :class:`gapmoe.StellarModel` for an empirical surface-brightness relation
or a mixture of weighted stellar grid rows. For a population represented by
``IsochroneSampleGrid``, the same absolute magnitudes, radii and row masses
can be used in both the Galactic CMD table and the standalone radius model:

.. code-block:: python

   relation = gapmoe.StellarModel.from_sample_grid(
       samples, bands=("V", "I"), magnitude_covariance=model_covariance
   )
   estimate = gapmoe.theta_star_from_cmd(
       vi0, i0, bands=("V", "I"), relation=relation,
       cmd_covariance=measurement_covariance,
   )

Here the magnitudes are dereddened. The stellar-model covariance is in band
magnitudes, and the measurement covariance is in (V-I, I), both in mag squared.
The standalone mixture conditions on photometry with a flat reference prior
in log angular radius. The Galactic joint density conditions on source
distance and population and uses the radius moments in its CMD table.

For joint Galactic inference, pass a mapping of Galactic component indices
to those same grids to ``Isochrone.from_sample_grids``:

.. code-block:: python

   source = gapmoe.Isochrone.from_sample_grids(
       samples_by_component, reference_band="I", color_bands=("V", "I"),
       cmd_sigma=(sigma_i, sigma_vi), log_radius_sigma=sigma_ln_r,
   )

For each proposed source distance, each row predicts its apparent CMD
with the sightline extinction and its angular radius from its physical radius.
The joint density sums over those rows within each Galactic component.
The user-supplied intrinsic widths define independent Gaussian kernels in
reference magnitude, colour and natural log radius. Rectangular source cuts
integrate those same CMD kernels. The existing binned isochrone API remains
available for precomputed CMD tables. The source_radius summary uses
log-radius moments; use log_theta_star_density to evaluate the full mixture.
