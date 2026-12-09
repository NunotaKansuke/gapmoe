SynthPop event sampling and field Flow
======================================

Draw events from stellar populations
------------------------------------

Supply dedicated SynthPop models for the same narrow sightline. Pass the
same model twice for identical lens and source configurations.

.. code-block:: python

   from gapmoe import SynthPopEvents

   field = SynthPopEvents.from_populations(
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
apply before pairs are returned. Columns and weights use the catalog sampler's
physical conventions. Both stars are fresh for every proposal.

Keep the configured models dedicated to this field. Native stellar draws and
Monte Carlo shell counts use SynthPop's NumPy random state. Record its seed
as well as the proposal seed. Field-wide post-processing, end-of-field
kinematics, alternate star generators and mass-loss option 3 require the
catalog path. Row-wise post-processors must preserve the internal pair ID
and physical column meanings.

For sparse selections, sample_proposals(n, rng=rng) tries a fixed number of
pairs and returns those that survive. sample fills the requested count in
batches with a configurable max_proposals budget (default 100 times the
requested count). The proposals metadata records the number tried.

Sample existing catalogs
-----------------------

Generate a relative event-rate distribution for one narrow sightline with
:class:`gapmoe.SynthPopEvents`. Provide independent lens and source number
catalogs for the same field. Each row represents one star; cuts on either
catalog become part of the target population. Keep the SynthPop configuration,
field, generation seeds and selection with your outputs.

.. code-block:: python

   from gapmoe import SynthPopEvents

   # DataFrames returned by SynthPop, or mappings of the same named columns.
   field = SynthPopEvents(lenses, sources, l_deg=l_deg, b_deg=b_deg)
   events = field.sample(100_000, rng=42)
   events.write("events.fits")

With SynthPop installed, generate both catalogs directly from configured
SynthPop instances. Supply the field area in square degrees.

.. code-block:: python

   field = SynthPopEvents.from_models(
       lens_model, source_model, l_deg=l_deg, b_deg=b_deg, solid_angle_deg2=0.01,
   )

The generator sorts lenses by distance once and indexes all strictly
foreground pairs by cumulative counts. Each random integer identifies one
pair, so memory scales with the two catalogs and the requested batch size.
Pass the same NumPy Generator to repeated sample calls to stream new batches.

The sample columns are current lens mass ML (solar masses), DL and DS (kpc),
and signed heliocentric mu_N and mu_E (mas/yr). The rotation uses the tangent
plane at the field centre and the lens-minus-source convention. Source and
lens population numbers and row offsets refer to the input catalogs.
The weight is twice the angular Einstein radius times relative angular speed
for a maximum impact parameter of one. The catalog counts already include the
cone volume element. Use these weights once, e.g. as histogram weights.
The normalization across survey fields or an absolute event rate requires
their sky areas, stellar surface densities and selection functions.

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
