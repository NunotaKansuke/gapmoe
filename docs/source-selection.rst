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

Luminous Roman lenses
------------------------

Use a genulens histogram with joint motion and source_bands. Build the
population once outside JIT. The covariance below is illustrative intrinsic
scatter in squared magnitudes. Exclude noise in the image likelihood.

.. code-block:: python

    import gapmoe

    population = gapmoe.LensPopulation.from_genulens(
        ("F062mag", "F213mag"),
        covariance=[[0.0025, 0.0], [0.0, 0.0025]],
    )

    def stellar_prior(theta, context, source_mags, host_mags, theta_star_mas, q):
        return galaxy.log_joint_density(
            theta, context=context, magnitudes=source_mags,
            theta_star_mas=theta_star_mas,
            lens=population.photometry(host_mags, mass_ratio=q, modeled_only=True),
        )

Use a gapmoe.Model with explicit distance and motion coordinates. Supply
apparent magnitudes keyed by band. Source and host share the model dust
law at their respective distances. The density uses two source magnitudes,
two host magnitudes and log angular source radius when supplied. Include
the Jacobian if sampling other coordinates. Apply this joint prior once.

The Galactic model always evaluates ``mass.dat`` at total mass. For a
dark planet with mass ratio q, the photometry uses host mass equal to
total mass divided by (1+q). This is a conditional prediction, so it
introduces no mass Jacobian. Use remnant=0 and binary=0.

**Coverage matters.** The example explicitly fits the part of the
population for which the table predicts two magnitudes. It can exclude
low-mass hosts or particular Galactic components. Do not use this
restriction for a complete population analysis. Without lens photometry
omit ``lens`` entirely, including for a source-only analysis.

For each positive host mass and Galactic component, the integral of
``exp(population.log_density(mass, absolute_mags))`` over both magnitudes
plus ``population.unmodeled_probability(mass)`` equals one. Missing
predictions are neither dark lenses nor nondetections. The split near
each table edge uses the integrated triweight kernel over one bandwidth
on each side of the effective endpoint. It describes table coverage,
not a calibrated physical fraction.

For a complete light prior, pass ``outside=logpdf`` to
``LensPopulation.from_genulens`` and omit ``modeled_only``.
The JAX function ``logpdf(host_mass, absolute_mags)`` must return eleven
normalized log densities per two magnitudes in the same component and
band order. It must be defined even in the overlap. The additional
model carries the uncovered weight. Marginalizing the two magnitudes
then recovers the original Galactic density. No low-mass extrapolation
is supplied.

The genulens source age and metallicity distributions serve as proxies
for hosts within each component, using the thick disk for the halo.
For each age and metallicity, genulens integrates the IMF between
isochrone knots within 0.09 to 100 initial solar masses. We drop the
terminal label-9 interval and preserve each track's total probability.
A compact triweight kernel smooths natural log present mass across
track endpoints (default half-width 0.01). Check bandwidth sensitivity
near turnoffs.

* For labels 0 and 1 the magnitudes follow the single-valued track.
  The kernel smooths its weighted cumulative mass distribution.
  By default each metallicity node retains its probability over a
  midpoint cell. Linear magnitude interpolation shrinks to the node
  when an adjacent track ends. Gaussian scatter is integrated along
  the segment. Use metallicity="discrete" for point masses.
* Later stages retain individual weighted magnitudes at the original
  metallicity nodes. This preserves multiple luminosities at one
  present mass. Within each initial-mass interval the IMF quadrature
  (subdivisions=16) is refined by local linear interpolation where
  mass or magnitudes change rapidly. Increase subdivisions to check
  resolution, particularly for small intrinsic scatter.

Low-mass lens light in Roman bands
-----------------------------------

To extend host light below the PARSEC limit, opt in when building
the population. The Galactic mass distribution and source model
are unchanged.

.. code-block:: python

    from gapmoe import LensPopulation

    hosts = LensPopulation.from_genulens(
        ("F062mag", "F213mag"),
        covariance=[[0.0025, 0.0], [0.0, 0.0025]],
        substellar="sonora",
    )
    missing = hosts.unmodeled_probability(0.05)  # one entry per component

This example assumes independent 0.05 mag scatter. The conditional
distribution uses genulens age and metallicity probabilities for
surviving low-mass objects. It interpolates magnitudes in log mass
with PCHIP and linearly in log age and metallicity. It requires common
coverage of all age and metallicity nodes within a Galactic component.

* When every track reaches 0.08 solar masses, a short PCHIP transition
  connects it to the first usable PARSEC knot near 0.09 solar masses.
  There is no overlap to calibrate this interpolation. Relative weights
  join the fully populated PARSEC grid at 0.10 solar masses.
* Young populations can have a gap below PARSEC. The 12 Gyr thick disk
  and its halo proxy exceed the 10 Gyr limit. These regions still require
  an explicit choice of ``outside`` or ``modeled_only`` as described above.
  Restricting the fit to modeled objects changes the selected population.
  Remnants require their own light model.

The bundled table contains synthetic absolute Vega magnitudes in eight
WFI bands. It uses the cloud-free, solar C/O models of Marley et al. (2021),
`Sonora Bobcat <https://doi.org/10.5281/zenodo.5063476>`_
(`CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_),
at [M/H] = -0.5, 0 and +0.5. The builder integrates
`species spectra at R=5000 <https://home.strw.leidenuniv.nl/~stolker/species/sonora-bobcat.tgz>`_
against the mean photon response of the 18
`Roman WFI detectors <https://roman.gsfc.nasa.gov/science/WFI_Technical.html>`_
(v8, 2024-03-01). It interpolates magnitudes inside the atmosphere
grid in log temperature and log gravity and scales the flux using
the evolutionary radius at 10 pc. Cloud effects and offsets between
model families are not calibrated.

To rebuild, supply the two archives and the directory containing
``Roman_effarea_v8_SCA01_20240301.ecsv`` through SCA18::

    python scripts/build_sonora_roman.py sonora.tgz evolution_and_photometery.tar.gz response src/gapmoe/data/sonora_roman.txt

Integrating over lens ages
~~~~~~~~~~~~~~~~~~~~~~~~~~

For young lenses, magnitude at fixed mass can change appreciably between
age nodes. Supply a denser, unreddened
`PARSEC CMD <https://stev.oapd.inaf.it/cgi-bin/cmd>`_ table for the
desired component. For the youngest thin disk (index 0) use PARSEC
v1.2S, Roman 2024 Vega magnitudes, ages 50 to 150 Myr in 5 Myr steps
and [M/H] from -0.5 to +0.25 in steps of 0.25 dex::

    population = LensPopulation.from_genulens(
        ("F062mag", "F213mag"),
        covariance=np.eye(2) * 0.05**2,
        age_cmd={0: "roman_young_disk.dat"},
    )

The local table must include the original ages and metallicities.
Each age and metallicity cell retains its conditional probability at
the given host mass. Within each age cell we assume uniform linear age,
splitting at midpoints and truncating at the first and last original
ages. Magnitudes are interpolated linearly in age at fixed present mass.
Four Gauss-Legendre points per subinterval integrate the photometric
likelihood with the existing metallicity model.

This refinement applies only to the common unevolved mass range
(PARSEC labels 0 and 1). The density blends back to the original over
twice the log-mass bandwidth at each edge. The host mass prior,
unmodeled probability, evolved tracks and unselected components are
unchanged. Omitting age_cmd retains discrete ages.
