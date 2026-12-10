Use SynthPop with gapmoe
========================

Draw weighted microlensing events from a SynthPop population, prepare a
reusable histogram for inference, or train a flow for one selected field.
SynthPop supplies stellar populations and their kinematics. gapmoe pairs a
foreground lens with a background source and computes the event-rate weight.

Installation
------------

Install gapmoe with the ``synthpop`` extra::

   python -m pip install '.[synthpop]'

This adds the gapmoe-synthpop generator and the SynthPop repository at a
pinned revision. Both are licensed under GPLv3 and installed as separate
packages; gapmoe itself stays MIT. The MIST isochrones download on first use.
They can reach several GB inside the installed package, so optionally run
``python -m synthpop.migrate_interactive_part`` first to keep SynthPop's
models and data in a directory of your choice. For scientific
work, cite Klüter & Huston et al. (2025) and the selected model components.

To keep generation in a separate environment, run the installed command::

   gapmoe-synthpop runs/huston --lens lens.synthpop_conf --l 1 --b -3 --solid-angle-deg2 0.01

Use --source for a separate source configuration and --options for a JSON
file of Histogram.prepare sampling settings. Transfer the resulting directory
and use Histogram.open in a base gapmoe installation. The Python interface
below uses the installed generator in the same process.

Draw events from stellar populations
------------------------------------

This example uses the Huston2025 configuration with the MIST WFIRST
isochrones. It keeps stars of all apparent magnitudes, removes dark compact
objects and uses zero extinction for illustration. The 3 kpc distance limit
keeps the example small; choose the distance range and selection for your
science field.

.. code-block:: python

   from synthpop import SynthPop
   from gapmoe import SynthPopEvents

   population = SynthPop(
       "huston2025_defaults.synthpop_conf", random_seed=971, max_distance=3.0,
       output_location="runs/huston-native",
       chosen_bands=["Z087", "W146"], maglim=["W146", 99, "keep"],
       opt_iso_props=["phase", "log_L", "log_Teff"],
       extinction_map_kwargs={"name": "NoExtinction"},
       post_processing_kwargs=[
           {"name": "ProcessDarkCompactObjects", "remove": True},
           {"name": "ConvertMistMags", "conversions": {"AB": ["Z087", "W146"]}},
       ],
   )
   field = SynthPopEvents(
       population, population, l_deg=-0.1, b_deg=-0.1, solid_angle_deg2=0.00001,
   )
   events = field.sample(256, rng=42)
   print(events["ML", "DL", "DS", "mu_N", "mu_E", "weight"][:3])

Pass two dedicated models to use different populations or selections for the
lens and source. The example shares one model between them.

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

Prepare gapmoe histogram tables
-------------------------------

Use the same preparation call for either galaxy and give each result a new
directory. The Koshimoto model uses the native genulens preprocessors. A
configured SynthPopEvents field supplies the populations, stellar evolution,
selection and kinematics for the SynthPop version.

.. code-block:: python

   from gapmoe import Histogram

   options = dict(
       l=field.l_deg, b=field.b_deg, seed=42, distance_max_pc=3000,
       rho_step_pc=100, murel_distance_step_pc=1000,
       n_simu=256, autoerr=False, stars_per_component=64,
   )
   koshimoto = Histogram.prepare("runs/koshimoto", galaxy="koshimoto", **options)
   huston = Histogram.prepare("runs/huston", galaxy=field, **options)

These small grids demonstrate the interface. Pass either result as the backend of Model. Histogram.open restores the saved
motion interpolation (bilinear by default). Both paths use the same log-mass
edges, distance grid, speed bins, position-angle bins and five source groups.
For each distance pair, gapmoe multiplies each lens component's present-day
mass function by its joint speed and position-angle density for the selected
source group. It then sums over lens components and source groups with their
distance-dependent number fractions. Source photometry updates the source
group weights in this sum. This preserves mass–motion dependence through
population membership and assumes conditional independence within each lens
component and source group. The joint distance factor
is proportional to lens number density times source number density times
source distance squared, restricted to foreground lenses. Model supplies the
event-rate factor once. Absolute rates across fields require additional
normalization.

At each distance pair the two generators check precision every err_check
accepted pairs (default 100000), up to n_simu (10000000). In both the speed
and angle marginals, at least 90 percent of eligible bins must reach
1/sqrt(count) <= err_target (0.03). Eligible bins have midpoint CDF between
0.01 and 0.99 and contain at least 0.0001 of all accepted draws. The criterion
covers the aggregate marginals. Sparse component pairs can have larger errors.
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

Component-conditioned motion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both generators record the same accepted pairs in a 24 by 24 count grid
per lens component and source group. The radial coordinate is
u = μ²/(36+μ²) for speed in mas/yr. gapmoe adds one pseudo-observation
distributed like the pooled cell to each component pair, then fits a
normalized cubic B-spline mixture with ten binned EM updates. The radial
basis reflects at both ends of the unit interval and the angular basis is
periodic. The speed density includes the radial Jacobian. Integrating the
angular basis gives the speed marginal used by scalar-motion inference.
Previously prepared tables without the joint counts retain their original
factorized evaluator. Run Histogram.prepare to generate joint counts.

A fixed-distance Huston2025 cross-check used independent training and test
pairs at (l, b) = (−0.1°, −0.1°). The sources retained their native mixture.
Using training-set population fractions and mass moments isolates the motion
estimator from errors in the distance and mass tables. The event-rate-weighted
probability of north-positive, east-negative motion with speed at least
5 mas/yr was:

.. list-table::
   :header-rows: 1

   * - Lens/source distance (kpc)
     - Mass bins (M☉)
     - Joint spline (%)
     - Independent direct pairs (%)
   * - 2 / 6
     - <0.3, 0.3–<0.7, ≥0.7
     - 7.55, 7.48, 6.25
     - 7.82, 7.57, 5.71
   * - 6 / 10
     - <0.3, 0.3–<0.7, ≥0.7
     - 5.59, 5.54, 4.29
     - 5.56, 5.45, 4.01

Training used native/proposal seeds 89173/12731, and testing used
7742/43611. Splitting each lens population at its median training age
changed the unsmoothed component prediction by less than 0.01 percentage
points in these six bins.

Legacy factorized motion histogram
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At fixed lens and source distances, the legacy histogram evaluates the
product of the lens mass, relative speed and direction densities. A check
on Huston2025 at (l, b) = (−0.1°, −0.1°) compared it with independent
selected star pairs at two distance-grid centres. The observable below is
the event-rate-weighted probability of north-positive, east-negative motion
with speed at least 5 mas/yr. At fixed distances the event weight is
proportional to the square root of current lens mass times relative speed.

.. list-table::
   :header-rows: 1

   * - Lens/source distance (kpc)
     - Direct, mass < 0.3 M☉
     - Direct, 0.3 to < 0.7
     - Direct, ≥ 0.7
     - Histogram, all three bins
   * - 2 / 6
     - 7.82%
     - 7.57%
     - 5.71%
     - 10.42%
   * - 6 / 10
     - 5.56%
     - 5.45%
     - 4.01%
     - 9.80%

Separating mass from the velocity vector in the direct population gives
7.65% and 5.42%, respectively. Also treating speed and direction as
independent gives 10.29% and 8.97%. For this observable the speed–direction
factorization accounts for much of the discrepancy. Increasing the histogram
sample count alone cannot restore this correlation. For inference sensitive
to the signed motion vector, use direct pairs to validate the region of
interest.

The direct comparison used 65,536 proposals per distance pair, native seed
7742 and population-proposal seed 43611. Both paths used 2MASS_Ks with
maglim 99 and action keep, zero extinction, and removed dark compact objects.
The accepted pair counts were 56,208 and 55,587, respectively. Direct Monte Carlo
standard errors by mass bin were 0.14–0.41 percentage points. The histogram
used seed 971 (native seed 20261209), up to 4096 motion pairs per cell,
0.5 mas/yr speed bins, 72 direction bins and bilinear distance interpolation.
The percentages describe this field and selection.

Roman source photometry in moasarc
----------------------------------

The Huston2025 MIST v1.2 WFIRST isochrones provide native Vega magnitudes
in Z087 and W146. These are the historical WFIRST passbands. Translating
dataset labels to F087 and F146 does not change the filter response.
For AB-calibrated data in microjanskys, configure SynthPop with both bands,
keep the whole source population, request log_L and log_Teff (or log_R),
and include the native ConvertMistMags processor with
``conversions={"AB": ["Z087", "W146"]}``. Use the AB flux zero point for
this table. The genulens Roman2024 Vega calibration is specific to its grid.

.. code-block:: python

   import math
   from gapmoe import Histogram, MagnitudeCalibration, Model, ParamType

   histogram = Histogram.prepare(
       "runs/huston-wfirst", galaxy=field, l=field.l_deg, b=field.b_deg,
       source_bands=("Z087", "W146"), distance_max_pc=3000,
   )
   galaxy = Model(
       ParamType(parallax=True, distance="sample"), l=field.l_deg, b=field.b_deg,
       backend=histogram, extinction={"Z087": A_Z087_rc, "W146": A_W146_rc},
       dm_rc=dm_rc,
   )
   zp_ab = 2.5 * math.log10(3631e6)
   calibrations = {"Z087": MagnitudeCalibration("Fs_F087", zp_ab),
                   "W146": MagnitudeCalibration("Fs_F146", zp_ab)}
   model.photometry(reference="F146")
   model.galactic_prior(
       galaxy, source_photometry="joint_cmd", source_from_provider=True,
       calibrations=calibrations, source_context={"vEarth": v_earth},
   )

The table stores intrinsic magnitudes. The model applies the distance
modulus and the supplied extinction when evaluating apparent fluxes.
Use ``source_photometry="conditional"`` and proper priors on both sampled
fluxes to condition on the measured colour and brightness.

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
