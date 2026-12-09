"""Event-rate weighted samples for one narrow SynthPop sightline."""

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

from .priors.event_rate import KAPPA


def _catalog_columns(catalog, names):
    columns = {}
    for name in names:
        if np.ma.is_masked(catalog[name]):
            raise ValueError(f"{name} contains masked values")
        column = np.array(catalog[name], dtype=float, copy=True)
        if column.ndim != 1 or not np.all(np.isfinite(column)):
            raise ValueError(f"{name} must be a finite one-dimensional column")
        columns[name] = column
    if len({len(column) for column in columns.values()}) != 1:
        raise ValueError("catalog columns have different lengths")
    if np.any(columns["Dist"] <= 0):
        raise ValueError("Dist must be positive (kpc)")
    return columns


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


class SynthPopEvents:
    """Uniform proposals over all foreground lens/source pairs of two number catalogs.

    Both catalogs describe the same narrow field and have equal number weights
    within each catalog. Their selection functions carry through to the output.
    Proper motions are projected onto the tangent plane at the field centre.
    """

    def __init__(self, lenses, sources, *, l_deg, b_deg):
        self.l_deg, self.b_deg = float(l_deg), float(b_deg)
        if not np.isfinite(self.l_deg) or not -90 <= self.b_deg <= 90:
            raise ValueError("invalid Galactic field centre")
        common = ("Dist", "mul", "mub", "pop")
        self._lens = _catalog_columns(lenses, (*common, "Mass"))
        self._source = _catalog_columns(sources, common)
        if np.any(self._lens["Mass"] <= 0):
            raise ValueError("Mass must be positive (current lens mass in solar masses)")
        self._order = np.argsort(self._lens["Dist"], kind="stable")
        counts = np.searchsorted(self._lens["Dist"][self._order], self._source["Dist"], side="left")
        self._ends = np.cumsum(counts, dtype=np.int64)
        if not self._ends.size or self._ends[-1] == 0:
            raise ValueError("no foreground lens/source pairs")
        self._basis = _motion_basis(l_deg, b_deg)

    @staticmethod
    def from_populations(lens_model, source_model, *, l_deg, b_deg, solid_angle_deg2):
        """Draw fresh stars from the configured SynthPop populations for every pair."""
        from .synthpop_direct import _PopulationEvents
        return _PopulationEvents(lens_model, source_model, l_deg=l_deg, b_deg=b_deg,
                                 solid_angle_deg2=solid_angle_deg2)

    @classmethod
    def from_models(cls, lens_model, source_model, *, l_deg, b_deg, solid_angle_deg2):
        """Generate two fixed field catalogs and sample their foreground pairs."""
        if not np.isfinite(solid_angle_deg2) or solid_angle_deg2 <= 0:
            raise ValueError("solid_angle_deg2 must be positive and finite")
        catalogs = []
        for model in (lens_model, source_model):
            model.init_populations()
            stars, _ = model.process_location(l_deg, b_deg, solid_angle_deg2,
                                               solid_angle_unit="deg^2", save_data=False)
            catalogs.append(stars)
        return cls(*catalogs, l_deg=l_deg, b_deg=b_deg)

    @property
    def pair_count(self):
        return int(self._ends[-1])

    def sample(self, size, *, rng):
        """Draw with replacement. weight is 2 theta_E |mu_hel| for u_max=1."""
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 0:
            raise ValueError("size must be a nonnegative integer")
        ranks = np.random.default_rng(rng).integers(self.pair_count, size=size)
        return self._pairs(ranks)

    def _pairs(self, ranks):
        source = np.searchsorted(self._ends, ranks, side="right")
        start = np.where(source == 0, 0, self._ends[source - 1])
        lens = self._order[ranks - start]
        mass = self._lens["Mass"][lens]
        dl, ds = self._lens["Dist"][lens], self._source["Dist"][source]
        mul = self._lens["mul"][lens] - self._source["mul"][source]
        mub = self._lens["mub"][lens] - self._source["mub"][source]
        columns = _event_columns(mass, dl, ds, mul, mub, self._basis)
        return Table(dict(**columns,
                          source_pop=self._source["pop"][source], lens_pop=self._lens["pop"][lens],
                          source_index=source, lens_index=lens),
                     meta=dict(l_deg=self.l_deg, b_deg=self.b_deg, pair_count=self.pair_count,
                               motion_frame="heliocentric", u_max=1.0))
