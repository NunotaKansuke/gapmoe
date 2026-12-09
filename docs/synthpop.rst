SynthPop event sampling and field Flow
======================================

Draw events from stellar populations
------------------------------------

Supply dedicated SynthPop models for the same narrow sightline. Pass the
same model twice for identical lens and source configurations.

.. code-block:: python

   from gapmoe import SynthPopEvents

   field = SynthPopEvents(
       lens_model, source_model, l_deg=l_deg, b_deg=b_deg, solid_angle_deg2=0.01,
   )
   events = field.sample(100_000, rng=42)
   weights = events["weight"]

Setup tabulates native expected counts per population and distance shell,
including configured low-mass generation limits. The source shell probability
includes the number of foreground lenses, counting half of its own shell.
When both stars occupy the same shell, two uniform-in-volume draws are sorted.
Each population's IMF, age, metallicity, evolution, extinction and velocity
routines run at the new positions. Magnitude cuts and row-wise post-processing
apply before pairs are returned. Both stars are fresh for every proposal.

Keep the configured models dedicated to this field. Native stellar draws and
Monte Carlo shell counts use SynthPop's NumPy random state. Record its seed
as well as the proposal seed. Field-wide post-processing, end-of-field
kinematics, alternate star generators and mass-loss option 3 are unsupported. Row-wise post-processors must preserve the internal pair ID
and physical column meanings.

For sparse selections, sample_proposals(n, rng=rng) tries a fixed number of
pairs and returns those that survive. sample fills the requested count in
batches with a configurable max_proposals budget (default 100 times the
requested count). The proposals metadata records the number tried.

The sample columns are current lens mass ML (solar masses), DL and DS (kpc),
and signed heliocentric mu_N and mu_E (mas/yr). The rotation uses the tangent
plane at the field centre and the lens-minus-source convention. The source and
lens population numbers identify the SynthPop components.
The weight is twice the angular Einstein radius times relative angular speed
for a maximum impact parameter of one. The proposal already includes the cone volume element. Use these weights once, e.g. as histogram weights.
The normalization across survey fields or an absolute event rate requires
their sky areas, stellar surface densities and selection functions.

Prepare GAPMOE histogram tables
-------------------------------

Pass the configured field to the same histogram backend used for genulens
pre-runs. Here field is the SynthPopEvents instance constructed above.
Supply a new output directory. The result can be passed directly
as the backend of Model or reopened in a later process.

.. code-block:: python

   from gapmoe import Histogram

   backend = Histogram.from_synthpop(field, "runs/huston-field", rng=42)
   backend = Histogram.open("runs/huston-field", murel_interpolation="bilinear")

Preparation samples each populated SynthPop component at native distance-shell
centres and tabulates the selected present-day lens mass per component,
lens number density per cubic parsec, and source number density times the
source volume factor. The rho table records a separate source base, so a
source model or cut can differ from the lens model or cut. For each tabulated
foreground distance pair, the proper-motion table contains the speed and
position-angle marginals for the five standard source groups. The component
mapping defaults to Huston2025. For another model, supply component_map from
native population names to the names in GAPMOE's component order.

The outputs are mass.dat, rho.dat, murel.dat and manifest.json. They use the
standard GAPMOE factorization and existing interpolation and event-rate
calculation. The sampler's event weights do not enter these tables.
The histogram uses GAPMOE's normalized source radial prior and foreground
lens density conditional on source distance. The direct sampler instead draws
source shells in proportion to the number of available foreground pairs.
The table also averages the mass function within each Galactic component
and represents motion magnitude and angle with separate histograms. Provide a compatible source isochrone
when conditioning on photometry; selections already imposed on SynthPop
stars are included in the tables.

stars_per_component controls the number of native star proposals per component
and shell (default 256). motion_stride selects distance centres for the motion
grid (default every fifth centre plus the last). pairs_per_group sets the
number of motion pairs per populated source group and distance pair (default
2048). The manifest records these settings and the largest speed edge
used to include all sampled relative motions. Check resolution and counts
for each application, particularly in the nuclear stellar disk.

Train and reuse a density
-------------------------

Install the flow extra. Fit the five-dimensional joint distribution of one
field with weighted maximum likelihood. Its density is in the physical
coordinates listed above; the transformation enforces positive lens mass
and lens distance and positive source-minus-lens distance.

.. code-block:: python

   import jax
   from gapmoe import SynthPopFlow

   emulator = SynthPopFlow.fit(events, seed=43, selection="lens.cfg; source.cfg; W146 < 25")
   emulator.save("field.eqx")
   emulator = SynthPopFlow.load("field.eqx")
   samples = emulator.sample(jax.random.key(44), 1000)
   log_p = emulator.log_density(ML=0.4, DL=5., DS=8., mu_N=-2., mu_E=3.)

Draws from the fitted emulator have equal weight. The checkpoint describes
the field and its selection, with Galactic components marginalized. Refit for
a new field or source selection. Validate against independent stars, including
the distance correlation, proper-motion directions and Einstein timescale
tails, before using a checkpoint for inference. The bundled genulens Flow
and its component-conditioned source model are a separate release.
