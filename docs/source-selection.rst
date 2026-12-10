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

Joint stellar model for moasarc
-------------------------------

Build one source model from the absolute magnitudes, radii in solar units, and
row probability masses in each Galactic component. Specify bands in blue-to-red
order. The red band is the default reference.

.. code-block:: python

   source = gapmoe.StellarModel.population(
       samples_by_component,  # component index -> gapmoe.IsochroneSampleGrid
       bands=("V", "I"), cmd_sigma=(sigma_i, sigma_vi),
       log_radius_sigma=sigma_ln_r,
   )
   galaxy = gapmoe.Model(
       gapmoe.ParamType(parallax=True, distance="sample"),
       l=l_deg, b=b_deg, source=source, backend=gapmoe.Flow(),
       extinction=extinction_at_rc,
   )
   calibrations = {
       "V": gapmoe.MagnitudeCalibration("Fs_surveyV", zp_v),
       "I": gapmoe.MagnitudeCalibration("Fs_surveyI", zp_i),
   }
   # fit is a moasarc BayesModel with surveyV and surveyI datasets.
   fit.photometry(reference="surveyI")
   prior = galaxy.moasarc_prior(calibrations=calibrations, context={"vEarth": v_earth})
   fit.galactic_prior(prior, source_from_provider=True)

The calibrations convert dataset fluxes to apparent magnitudes. gapmoe
evaluates their joint density and the density in log angular radius, with
the flux Jacobian applied once. Configure the remaining event parameters,
blend fluxes and Gaussian likelihood in moasarc.

For each proposed source distance, each row predicts its apparent CMD
with the sightline extinction and its angular radius from its physical radius.
The joint density sums over those rows within each Galactic component.
The user-supplied intrinsic widths define independent Gaussian kernels in
reference magnitude, colour and natural log radius. Rectangular source cuts
integrate those same CMD kernels. The existing binned isochrone API remains
available for precomputed CMD tables. The source_radius summary uses
log-radius moments; use log_theta_star_density to evaluate the full mixture.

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
in log angular radius.

Choosing the stellar population at preparation
----------------------------------------------

Pass the foreground galaxy and the two source bands (blue, red) to Histogram.prepare.
The red band is the reference magnitude. gapmoe prepares the intrinsic CMD and
conditional log-radius moments once and loads them from cmd_prior.npz at inference::

    backend = Histogram.prepare("runs/field", galaxy="koshimoto", l=l, b=b,
                                source_bands=("Vmag", "Imag"))
    galaxy = Model(param_type, backend=backend, l=l, b=b, extinction=extinction)

For Koshimoto the stellar tracks, component population prior and IMF quadrature
come from genulens' forward-source API. This is an optional stellar prediction
added to the event histogram. Omitting source_bands prepares only the event
tables. An explicit built Isochrone or StellarModel.population can override the
prepared CMD. For the same genulens population and bands, a built source can
also be reused across sightlines by passing it to Model(source=...).

For a SynthPopEvents field use native band names, for example ("Z087","W146").
Configure the source with those chosen_bands, a sufficiently faint maglim with
action "keep", no low-mass trimming, and log_R (or log_L and log_Teff) in
opt_iso_props. Apply apparent magnitude selection at inference. The table
uses the source field's selected native stellar rows, photometric system and
physical count weights. Intrinsic magnitudes exclude distance and extinction.
The CMD is averaged within each component along the prepared sightline. The
finite number of luminous stars in brief evolutionary phases limits its precision.

Choosing source photometry in moasarc
-------------------------------------

After photometry(), attach the galaxy at inference::

    model.galactic_prior(galaxy, source_photometry="conditional",
                         calibrations=calibrations, source_context=context,
                         source_from_provider=True)

With "conditional" the event and optional radius are conditioned on the
calibrated source fluxes. Declare separate proper priors for sampled fluxes.
With "joint_cmd" the galaxy supplies their CMD prior and the flux-coordinate
Jacobian. source_from_provider=True registers the population radius and, in
joint mode, the flux supports. For an empirical radius set source_from_provider
to False, call model.theta_star(relation), and in joint mode declare CmdFluxSupport
for each calibrated flux. The photometric likelihood is used in all four cases.

Roman WFI
---------

For a Koshimoto field pass e.g. `source_bands=("F087mag", "F146mag")` to
`Histogram.prepare`. Pure WFI pairs use genulens' Roman2024 Vega isochrones.
For source fluxes in microjanskys use the band-specific Vega zero points::

    cal = {b: MagnitudeCalibration.roman_microjy(b, "Fs_" + b.removesuffix("mag"))
           for b in ("F087mag", "F146mag")}
    model.galactic_prior(galaxy, source_photometry="joint_cmd",
                         source_from_provider=True, calibrations=cal)

Use apparent fluxes and specify the sightline extinction separately on the
gapmoe model. Previously saved tables retain the model that generated them.
Prepare a new directory to use Roman2024 and the native component quadrature.
