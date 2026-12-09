"""Event-rate weighted samples for one narrow SynthPop sightline."""

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table, vstack

from gapmoe.priors.event_rate import KAPPA


def _motion_basis(l_deg, b_deg):
    # The SynthPop mul column already contains cos(b). Rotate the two
    # tangent basis vectors once; the sampling loop uses only array math.
    angular_speed = u.mas / u.yr
    basis = SkyCoord(l=[l_deg, l_deg]*u.deg, b=[b_deg, b_deg]*u.deg,
                     pm_l_cosb=[1, 0]*angular_speed, pm_b=[0, 1]*angular_speed,
                     frame="galactic").icrs
    return basis.pm_dec.to_value(angular_speed), basis.pm_ra_cosdec.to_value(angular_speed)


def _event_columns(mass, dl, ds, mul, mub, basis):
    north = basis[0][0]*mul + basis[0][1]*mub
    east = basis[1][0]*mul + basis[1][1]*mub
    pi_rel = ((ds - dl) / ds) / dl
    weight = 2 * np.sqrt(KAPPA * mass * pi_rel) * np.hypot(north, east)
    return dict(ML=mass, DL=dl, DS=ds, mu_N=north, mu_E=east, weight=weight)


class _Field:
    def __init__(self, model, l, b, area):
        self.model = model
        model.init_populations()
        model.save_data = False
        model.update_location(l, b, area, solid_angle_unit="deg^2")
        self.profiles = []
        self.mass_limits = []
        if model.parms.kinematics_at_the_end:
            raise ValueError("field-dependent kinematics require a full SynthPop catalog")
        if not model.populations:
            raise ValueError("SynthPop model has no populations")
        for pop in model.populations:
            if pop.generator.generator_name != "StarGenerator" or pop.lost_mass_option == 3:
                raise ValueError("direct sampling requires StarGenerator and lost_mass_option other than 3")
            edges = np.arange(0, pop.max_distance + pop.step_size, pop.step_size)
            mean = pop.imf.average_mass(min_mass=pop.min_mass, max_mass=pop.max_mass)
            correction = pop.get_mass_loss_for_option(pop.lost_mass_option)
            counts, _ = pop.get_n_star_expected(edges, mean, correction)
            # Use physical counts for component and foreground-pair probabilities.
            # SynthPop applies scale_factor when thinning an output catalogue.
            counts = np.asarray(counts, dtype=float).copy()
            floor = np.full(len(counts), float(pop.min_mass))
            band, limit, _ = model.parms.maglim
            if (pop.skip_lowmass_stars and model.parms.obsmag and limit <= 50
                    and not isinstance(pop.evolution, list)):
                floor = np.clip(pop.evolution.get_mass_min(band, limit, edges[:-1],
                                                           pop.age.get_maximum_age()),
                                pop.min_mass, pop.max_mass)
                upper = pop.imf.F_imf(pop.max_mass)
                counts *= (upper - pop.imf.F_imf(floor)) / (upper - pop.imf.F_imf(pop.min_mass))
            self.mass_limits.append(floor)
            if np.any(counts < 0) or not np.all(np.isfinite(counts)):
                raise ValueError("invalid SynthPop shell counts")
            self.profiles.append((edges, counts))
            pop.population_density.average_mass = mean * correction
            pop.population_density.av_mass_corr = correction

    def counts_on(self, edges):
        # Native SynthPop is uniform in volume inside each original shell.
        return np.array([np.diff(np.interp(edges**3, native**3, np.r_[0, counts.cumsum()]))
                         for native, counts in self.profiles])

    def stars(self, distance, components, *, source_bands=()):
        import pandas as pd
        from synthpop.constants import COL_NAMES, REQ_ISO_PROPS

        frames = []
        for i in np.unique(components):
            pop = self.model.populations[i]
            ids = np.flatnonzero(components == i)
            d = distance[ids]
            x, y, z, _, l, b = pop.position.draw_random_point_in_slice(d, d, len(d))
            u, v, w, vr, mul, mub, vlsr = pop.do_kinematics(d, l, b, x, y, z)
            extra = pop.glbl_params.opt_iso_props
            keys = set(REQ_ISO_PROPS + extra + pop.bands)
            native = self.profiles[i][0]
            shell = np.searchsorted(native[1:-1], d, side="right")
            initial, age, met, mag, props, final, inside, unevolved = (
                pop.generator.generate_star_at_location(np.column_stack((x, y, z)), keys,
                                                        self.mass_limits[i][shell], pop.max_mass))
            coords = np.column_stack((d, l, b))
            inner = native[shell]
            if source_bands:
                intrinsic = {b: np.array(props[b], copy=True) for b in source_bands}
                if "log_R" in props:
                    radius = 10.0 ** props["log_R"]
                elif "log_L" in props and "log_Teff" in props:
                    radius = 10.0 ** (0.5 * props["log_L"] - 2 * props["log_Teff"]) * 5772.0**2
                else:
                    raise ValueError("configure SynthPop opt_iso_props with log_R or log_L and log_Teff")
            mags, extinction = pop.extract_magnitudes(inner, coords, mag, props, inside, unevolved)
            if source_bands:
                for band in source_bands:
                    hidden = inside & ~unevolved & np.isfinite(intrinsic[band]) & ~np.isfinite(mags[:, list(pop.bands).index(band)])
                    if np.any(hidden):
                        raise ValueError("SynthPop maglim masks luminous source photometry; use a fainter limit for the intrinsic CMD")
            mass, required, optional = pop.extract_properties(initial, props, REQ_ISO_PROPS,
                                                              extra, inside, unevolved)
            headers = [pop.extinction.A_or_E_type if k == "ExtinctionInMap" else k
                       for k in COL_NAMES + extra + pop.bands]
            frame = pop.convert_to_dataframe(
                pop.popid, np.column_stack((initial, age, met)), mass, final, coords,
                np.column_stack((vr, mul, mub)), np.column_stack((x, y, z)),
                np.column_stack((u, v, w)), vlsr, extinction, required, optional, mags, headers)
            if source_bands:
                frame["_radius_rsun"] = np.where(inside & ~unevolved, radius, np.nan)
                for band in source_bands:
                    # Undo only the native distance/extinction shift after the
                    # processor has applied its configured photometric zero point.
                    frame["_offset_" + band] = frame[band] - intrinsic[band]
            frame["_gapmoe_pair"] = ids
            frames.append(frame)
        frame = pd.concat(frames, ignore_index=True)
        band, limit, action = self.model.parms.maglim
        if action != "keep":
            frame = frame[frame[band] < limit]
        processors = self.model.post_processing
        for process in processors if isinstance(processors, list) else [processors]:
            if len(frame):
                frame = process(frame)
        for band in source_bands:
            frame["_absolute_" + band] = frame[band] - frame["_offset_" + band]
        return frame.set_index("_gapmoe_pair", verify_integrity=True)


class SynthPopEvents:
    """Generate fresh lens/source stars, conditional on foreground ordering.

    Supply dedicated SynthPop models with row-wise post-processing. The models
    retain their configured native RNG. The sample RNG controls distance and
    population proposals. Weights describe the relative event-rate distribution.
    """

    def __init__(self, lens_model, source_model, *, l_deg, b_deg, solid_angle_deg2):
        if not np.isfinite(l_deg) or not -90 <= b_deg <= 90:
            raise ValueError("invalid Galactic field centre")
        if not np.isfinite(solid_angle_deg2) or solid_angle_deg2 <= 0:
            raise ValueError("solid_angle_deg2 must be positive and finite")
        self.l_deg, self.b_deg = l_deg, b_deg
        self._basis = _motion_basis(l_deg, b_deg)
        self._lens = _Field(lens_model, l_deg, b_deg, solid_angle_deg2)
        self._source = (self._lens if lens_model is source_model else
                        _Field(source_model, l_deg, b_deg, solid_angle_deg2))
        self.edges = np.unique(np.concatenate([edges for field in (self._lens, self._source)
                                               for edges, _ in field.profiles]))
        self._lens_counts = self._lens.counts_on(self.edges)
        self._source_counts = self._source.counts_on(self.edges)
        lenses = self._lens_counts.sum(axis=0)
        self._lens_cdf = lenses.cumsum()
        self._before = np.r_[0., self._lens_cdf[:-1]]
        self._foreground = self._before + 0.5 * lenses
        self._source_cdf = (self._source_counts.sum(axis=0) * self._foreground).cumsum()
        if self._source_cdf[-1] <= 0:
            raise ValueError("no foreground lens/source pairs")

    @classmethod
    def from_populations(cls, lens_model, source_model, *, l_deg, b_deg, solid_angle_deg2):
        """Construct the sampler from two dedicated SynthPop models."""
        return cls(lens_model, source_model, l_deg=l_deg, b_deg=b_deg, solid_angle_deg2=solid_angle_deg2)

    def _distances(self, size, rng):
        s = self._source_cdf.searchsorted(rng.random(size) * self._source_cdf[-1], side="right")
        l = self._lens_cdf.searchsorted(rng.random(size) * self._foreground[s], side="right")
        volume = self.edges**3

        def draw(shell):
            return np.cbrt(volume[shell] + rng.random(size) * np.diff(volume)[shell])

        dl, ds = draw(l), draw(s)
        swap = (l == s) & (dl > ds)
        dl[swap], ds[swap] = ds[swap], dl[swap]
        return dl, ds, l, s

    @staticmethod
    def _components(counts, shell, rng):
        cdf = counts.cumsum(axis=0)
        ranks = rng.random(len(shell)) * cdf[-1, shell]
        return np.sum(cdf[:, shell] <= ranks, axis=0)

    def sample_proposals(self, size, *, rng):
        """Try size foreground pairs once. Return those passing both models' selections."""
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
            raise ValueError("size must be a positive integer")
        rng = np.random.default_rng(rng)
        dl, ds, l, s = self._distances(size, rng)
        lenses = self._lens.stars(dl, self._components(self._lens_counts, l, rng))
        sources = self._source.stars(ds, self._components(self._source_counts, s, rng))
        ids = lenses.index.intersection(sources.index).sort_values()
        lens, source = lenses.loc[ids], sources.loc[ids]
        mass = lens.Mass.to_numpy()
        mul = (lens["mul"] - source["mul"]).to_numpy()
        mub = (lens["mub"] - source["mub"]).to_numpy()
        if not np.all(np.isfinite([mass, mul, mub])) or np.any(mass <= 0):
            raise ValueError("selected stars require finite proper motions and positive current lens masses")
        columns = _event_columns(mass, dl[ids], ds[ids], mul, mub, self._basis)
        return Table(dict(**columns, lens_pop=lens["pop"], source_pop=source["pop"]),
                     meta=dict(l_deg=self.l_deg, b_deg=self.b_deg, motion_frame="heliocentric",
                               u_max=1., proposals=size))

    def sample(self, size, *, rng, batch_size=4096, max_proposals=None):
        """Return exactly size selected pairs, bounded by a proposal budget."""
        for n in (size, batch_size, size * 100 if max_proposals is None else max_proposals):
            if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
                raise ValueError("size, batch_size and max_proposals must be positive integers")
        budget = size * 100 if max_proposals is None else max_proposals
        rng = np.random.default_rng(rng)
        rows, used, accepted = [], 0, 0
        while accepted < size and used < budget:
            remaining = size - accepted
            estimate = remaining if not used else (remaining * used + max(accepted, 1) - 1) // max(accepted, 1)
            n = min(estimate, batch_size, budget - used)
            batch = self.sample_proposals(n, rng=rng)
            if len(batch):
                rows.append(batch[:remaining])
            used += n
            accepted += len(batch)
        if accepted < size:
            raise RuntimeError(f"only {accepted} selected pairs in {used} proposals")
        result = vstack(rows, metadata_conflicts="silent")
        result.meta["proposals"] = used
        return result
