SynthPop event sampling and field Flow
======================================

Installation
------------

From a checkout of this development branch, install both distributions together::

   python -m pip install '.[synthpop]' ./integrations/synthpop
   python -m synthpop.migrate_interactive_part

The gapmoe-synthpop generator is licensed under GPLv3 and depends on the
astronomical SynthPop repository at a pinned revision. The upstream migration
command sets up its interactive files on first installation. Follow the
chosen evolution model's instructions for installing its data. For scientific
work, cite Klüter & Huston et al. (2025) and the selected model components.

To keep generation in a separate environment, run the installed command::

   gapmoe-synthpop runs/huston --lens lens.synthpop_conf --l 1 --b -3 --solid-angle-deg2 0.01

Use --source for a separate source configuration and --options for a JSON
file of Histogram.prepare sampling settings. Transfer the resulting directory
and use Histogram.open in a base GAPMOE installation. The Python interface
below uses the installed generator in the same process.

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

Use the same preparation call for either galaxy and give each result a new
directory. The Koshimoto model uses the native genulens preprocessors. A
configured SynthPopEvents field supplies the populations, stellar evolution,
selection and kinematics for the SynthPop version.

.. code-block:: python

   from gapmoe import Histogram

   options = dict(l=field.l_deg, b=field.b_deg, seed=42)
   koshimoto = Histogram.prepare("runs/koshimoto", galaxy="koshimoto", **options)
   huston = Histogram.prepare("runs/huston", galaxy=field, **options)

Pass either result as the backend of Model. Histogram.open restores the saved
motion interpolation (bilinear by default). Both paths use the same log-mass
edges, distance grid, speed bins, position-angle bins and five source groups.
The same GAPMOE reader applies the interpolation and tails. Neither preparation
applies a KDE. Mass is conditional on Galactic component. Speed and angle are
separate marginals at each foreground distance pair. The joint distance factor
is proportional to lens number density times source number density times
source distance squared, restricted to foreground lenses. Model supplies the
event-rate factor once. Absolute rates across fields require additional
normalization.

At each distance pair the two generators check precision every err_check
accepted pairs (default 100000), up to n_simu (10000000). In both the speed
and angle marginals, at least 90 percent of eligible bins must reach
1/sqrt(count) <= err_target (0.03). Eligible bins have midpoint CDF between
0.01 and 0.99 and contain at least 0.0001 of all accepted draws. The criterion
covers the aggregate marginals. Individual source groups can be sparse.
Inspect the precision lines in murel.dat for convergence and speed overflow.
Set autoerr=False for a fixed accepted count per pair.

SynthPop estimates the mass distribution and selection fraction from
stars_per_component proposals (default 256) per occupied native shell and
component. It evaluates each shell density on the common output distance grid.
The native shell width sets the available spatial resolution. Motion uses
independent, freshly generated selected stars at each tabulated distance pair.
The default component mapping supports Huston2025. Supply component_map for
other population names. Match lens and source cuts when comparing galaxies,
and apply photometric evidence only once. The older Histogram.from_synthpop
and PreRunner interfaces remain available for reproducing earlier preparations.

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
