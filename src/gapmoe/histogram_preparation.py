"""Common GAPMOE preprocessing prescription for native Galactic population models."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .density.histogram_tables import COMPONENT_NAMES, SOURCE_GROUP_BY_COMPONENT
from .pre_runner import PreRunner


@dataclass(frozen=True)
class _Settings:
    distance_max_pc: float
    rho_step_pc: float
    murel_distance_step_pc: float
    mu_max_masyr: float
    dmu_masyr: float
    n_simu: int
    autoerr: bool
    err_target: float
    err_check: int
    seed: int

    def validate(self):
        if not isinstance(self.autoerr, (bool, np.bool_)):
            raise TypeError("autoerr must be boolean")
        for value in (
            self.distance_max_pc,
            self.rho_step_pc,
            self.murel_distance_step_pc,
            self.mu_max_masyr,
            self.dmu_masyr,
            self.err_target,
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    "grid widths, ranges and precision target must be positive"
                )
        for value in (self.n_simu, self.err_check, self.seed):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError("draw budgets and seed must be integers")
        if self.n_simu < 1 or self.err_check < 1 or not 0 <= self.seed < 2**32:
            raise ValueError("invalid draw budget or seed")
        if (
            self.distance_max_pc < 2 * self.murel_distance_step_pc
            or self.distance_max_pc < 100 + self.rho_step_pc
        ):
            raise ValueError("each distance grid needs at least two points")

    @property
    def rho_pc(self):
        # The native rho writer includes the last point within half a step.
        count = int((self.distance_max_pc - 100.0) / self.rho_step_pc + 0.5) + 1
        return 100.0 + np.arange(count) * self.rho_step_pc

    @property
    def motion_pc(self):
        step = self.murel_distance_step_pc
        return (np.arange(int(self.distance_max_pc / step)) + 0.5) * step


def _precision(hist, draws, target):
    if not hist.sum():
        return False
    mid = (np.cumsum(hist) - 0.5 * hist) / hist.sum()
    active = (mid >= 0.01) & (mid <= 0.99) & (hist / draws >= 0.0001) & (hist > 0)
    return bool(np.any(active) and np.mean(1 / np.sqrt(hist[active]) <= target) >= 0.90)


def _mixture(field, distance):
    rates = []
    for edges, counts in field.profiles:
        shell = np.searchsorted(edges, distance, side="right") - 1
        if 0 <= shell < len(counts):
            volume = edges[shell + 1] ** 3 - edges[shell] ** 3
            rates.append(counts[shell] / volume)
        else:
            rates.append(0.0)
    rates = np.asarray(rates)
    return rates / rates.sum() if rates.sum() > 0 else None


def _stars_at(field, distance, rates, size, rng):
    """Draw fresh stars from the native number mixture, then apply its selection."""
    components = rng.choice(len(rates), size=size, p=rates)
    frame = field.stars(np.full(size, distance), components).sort_index()
    velocity = frame[["mul", "mub"]].to_numpy()
    if not np.isfinite(velocity).all():
        raise ValueError("nonfinite SynthPop proper motion")
    return velocity, components[frame.index.to_numpy(dtype=int)]


def _motion(stream, field, settings, mapping, rng):
    cfg = settings
    centers = cfg.motion_pc
    nmu = int(cfg.mu_max_masyr / cfg.dmu_masyr) + 1
    phi_width = 2 * np.pi / 72
    rows = max(nmu, 72)
    group = np.array(
        [
            SOURCE_GROUP_BY_COMPONENT[COMPONENT_NAMES.index(mapping[p.name])]
            for p in field._source.model.populations
        ]
    )
    for axis in ("DL", "DS"):
        stream.write(
            f"# Grid: {axis} [0, {cfg.distance_max_pc:g}] step {cfg.murel_distance_step_pc:g} pc ({len(centers)} bins)\n"
        )
    stream.write("# gapmoe_schema: murel_source_groups_v1\n")
    lens_mixtures = [_mixture(field._lens, dl / 1000) for dl in centers]
    cells_written = 0
    for s, ds in enumerate(centers):
        source_mix = _mixture(field._source, ds / 1000)
        if source_mix is None:
            continue
        for dl, lens_mix in zip(centers[:s], lens_mixtures):
            if lens_mix is None:
                continue
            speed = np.zeros((nmu, 5), dtype=np.int64)
            angle = np.zeros((72, 5), dtype=np.int64)
            draws = 0
            proposed = 0
            empty_proposals = 0
            accepted_groups = np.zeros(5, dtype=int)
            converged = False
            while draws < cfg.n_simu:
                goal = min(cfg.n_simu, (draws // cfg.err_check + 1) * cfg.err_check)
                needed = goal - draws
                # Read the two independently selected star streams in bounded chunks.
                size = min(
                    16384, max(64, int(np.ceil(needed * (proposed + 1) / (draws + 1))))
                )
                lens, _ = _stars_at(field._lens, dl / 1000.0, lens_mix, size, rng)
                source, pop = _stars_at(
                    field._source, ds / 1000.0, source_mix, size, rng
                )
                count = min(len(lens), len(source), needed)
                proposed += size
                empty_proposals = 0 if count else empty_proposals + size
                if empty_proposals >= 65536:
                    raise RuntimeError(
                        f"SynthPop selection too sparse at DL={dl}, DS={ds} pc"
                    )
                if not count:
                    continue
                north, east = (
                    np.asarray(field._basis) @ (lens[:count] - source[:count]).T
                )
                g = group[pop[:count]]
                accepted_groups += np.bincount(g, minlength=5)
                speed_bin = (np.hypot(north, east) / cfg.dmu_masyr).astype(int)
                ok = speed_bin < nmu
                np.add.at(speed, (speed_bin[ok], g[ok]), 1)
                phi_bin = ((np.arctan2(east, north) + np.pi) / phi_width).astype(int)
                inside = phi_bin < 72
                np.add.at(angle, (phi_bin[inside], g[inside]), 1)
                draws += count
                if cfg.autoerr and draws == goal:
                    converged = _precision(
                        speed.sum(1), draws, cfg.err_target
                    ) and _precision(angle.sum(1), draws, cfg.err_target)
                    if converged:
                        break
            total_mu, total_phi = speed.sum(1), angle.sum(1)
            block = np.zeros((rows, 21 if cfg.autoerr else 16))
            block[:, :2] = ds, dl
            block[:nmu, 2] = (np.arange(nmu) + 0.5) * cfg.dmu_masyr
            block[:72, 3] = -np.pi + (np.arange(72) + 0.5) * phi_width
            block[:nmu, 4] = total_mu / (draws * cfg.dmu_masyr)
            block[:72, 5] = total_phi / (draws * phi_width)
            denom = np.maximum(1, accepted_groups)
            block[:nmu, 6:11] = speed / (denom * cfg.dmu_masyr)
            block[:72, 11:16] = angle / (denom * phi_width)
            if cfg.autoerr:
                for h, k in ((total_mu, 16), (total_phi, 18)):
                    block[: len(h), k] = h
                    block[: len(h), k + 1] = np.divide(
                        1.0, np.sqrt(h), where=h > 0, out=np.zeros_like(h, dtype=float)
                    )
                block[:, 20] = draws
                stream.write(
                    f"# precision DS={ds:g} DL={dl:g} Ndraw={draws} mu_overflow={draws - total_mu.sum()} converged={int(converged)}\n"
                )
            np.savetxt(stream, block, fmt="%.10g")
            cells_written += 1
    if not cells_written:
        raise ValueError("no supported foreground pair on the motion grid")


def _synthpop(stage, field, cfg, mass_edges, stars_per_component, component_map):
    from .synthpop_tables import _HUSTON, _sample_stars

    if (
        not isinstance(stars_per_component, (int, np.integer))
        or isinstance(stars_per_component, bool)
        or stars_per_component < 1
    ):
        raise ValueError("stars_per_component must be a positive integer")
    if cfg.distance_max_pc > 1000 * field.edges[-1]:
        raise ValueError("requested distance range exceeds the SynthPop field")
    edges = np.r_[
        field.edges[field.edges < cfg.distance_max_pc / 1000],
        cfg.distance_max_pc / 1000,
    ]
    mapping = _HUSTON if component_map is None else component_map
    lens, lens_rho, all_rho = _sample_stars(
        field._lens, edges, stars_per_component, mapping
    )
    source_rho = (
        lens_rho
        if field._source is field._lens
        else _sample_stars(field._source, edges, stars_per_component, mapping)[1]
    )
    w = lens.number.to_numpy()
    logmass = np.log10(lens.Mass.to_numpy())
    if np.any((logmass < mass_edges[0]) | (logmass > mass_edges[-1])):
        raise ValueError("mass_range does not cover the selected SynthPop lens masses")
    mass = np.array(
        [
            np.histogram(
                logmass[lens.component == i],
                bins=mass_edges,
                weights=w[lens.component == i],
            )[0]
            for i in range(11)
        ]
    ).T

    # Native proposals are uniform in volume within each shell. Only the
    # common downstream distance interpolator should smooth this profile.
    shell = np.searchsorted(1000 * edges[1:-1], cfg.rho_pc, side="right")
    lens_rho, all_rho = lens_rho[shell], all_rho[shell]
    source = source_rho[shell] * (cfg.rho_pc[:, None] / 1000) ** 2
    np.savetxt(
        stage / "rho.dat",
        np.column_stack(
            (
                cfg.rho_pc,
                lens_rho,
                lens_rho.sum(1),
                all_rho,
                all_rho.sum(1),
                source,
                source.sum(1),
            )
        ),
        header="GAPMOE source_base=rhoD_S",
    )
    with (stage / "murel.dat").open("w") as stream:
        _motion(stream, field, cfg, mapping, np.random.default_rng(cfg.seed))
    return mass, {
        "generator": "SynthPop",
        "lens_model": field._lens.model.parms.model_name,
        "source_model": field._source.model.parms.model_name,
        "component_map": mapping,
        "stars_per_component": int(stars_per_component),
        "lens_native_seed": field._lens.model.parms.random_seed,
        "source_native_seed": field._source.model.parms.random_seed,
    }


def prepare(
    directory,
    galaxy,
    l,
    b,
    *,
    settings,
    mass_range,
    mass_bins,
    stars_per_component,
    component_map,
    interpolation,
):
    cfg = _Settings(**settings)
    cfg.validate()
    if not (np.isfinite(l) and -90 <= b <= 90) or interpolation not in (
        "nearest",
        "bilinear",
    ):
        raise ValueError("invalid sightline or proper-motion interpolation")
    lo, hi = mass_range
    if (
        not 0 < lo < hi
        or not np.isfinite(hi)
        or isinstance(mass_bins, bool)
        or not isinstance(mass_bins, (int, np.integer))
        or mass_bins < 2
    ):
        raise ValueError(
            "mass_range and mass_bins must define a positive log-mass grid"
        )
    mass_edges = np.linspace(np.log10(lo), np.log10(hi), mass_bins + 1)
    directory = Path(directory).expanduser().resolve()
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp) / "tables"
        if isinstance(galaxy, str) and galaxy == "koshimoto":
            result = PreRunner(output_dir=tmp).run(
                l=l,
                b=b,
                run_name=stage.name,
                distance_max_pc=cfg.distance_max_pc,
                rho_step_pc=cfg.rho_step_pc,
                murel_distance_step_pc=cfg.murel_distance_step_pc,
                n_simu=cfg.n_simu,
                mu_max_masyr=cfg.mu_max_masyr,
                dmu_masyr=cfg.dmu_masyr,
                autoerr=cfg.autoerr,
                err_target=cfg.err_target,
                seed=cfg.seed,
                murel_options={"ERR_CHECK": cfg.err_check},
            )
            raw = np.loadtxt(result.mass_path)
            # Integrate the native piecewise-linear PDMF onto the common grid.
            x = np.unique(np.r_[raw[:, 0], mass_edges])
            y = np.column_stack(
                [np.interp(x, raw[:, 0], v, left=0, right=0) for v in raw[:, 1:12].T]
            )
            widths = np.diff(x)
            inside = (x[:-1] >= raw[0, 0]) & (x[1:] <= raw[-1, 0])
            integral = np.vstack(
                [
                    np.zeros(11),
                    np.cumsum(
                        (y[1:] + y[:-1]) * 0.5 * (widths * inside)[:, None], axis=0
                    ),
                ]
            )
            mass = np.diff(integral[np.searchsorted(x, mass_edges)], axis=0)
            if not np.allclose(mass.sum(0), integral[-1], rtol=1e-5, atol=1e-15):
                raise ValueError(
                    "mass_range does not cover the native Koshimoto lens masses"
                )
            manifest = json.loads(result.manifest_path.read_text())
            for key in (
                "mass_path",
                "rho_path",
                "murel_path",
                "source_evidence_path",
                "cmd_prior_path",
            ):
                if manifest.get(key):
                    manifest[key] = Path(manifest[key]).name
            manifest.update(generator="genulens", output_dir=str(directory))
        else:
            from .synthpop import SynthPopEvents

            if not isinstance(galaxy, SynthPopEvents):
                raise TypeError(
                    "galaxy must be 'koshimoto' or a configured SynthPopEvents"
                )
            if not np.allclose(
                [galaxy.l_deg, galaxy.b_deg], [l, b], rtol=0, atol=1e-10
            ):
                raise ValueError("SynthPop field and requested sightline differ")
            stage.mkdir()
            state = np.random.get_state()
            try:
                np.random.seed(cfg.seed)
                mass, manifest = _synthpop(
                    stage, galaxy, cfg, mass_edges, stars_per_component, component_map
                )
            finally:
                np.random.set_state(state)
            from .source_selection import SourceEvidenceGrid

            SourceEvidenceGrid.unit_evidence(cfg.rho_pc, n_components=11).save_npz(
                stage / "source_evidence.npz"
            )
            manifest["source_evidence_path"] = "source_evidence.npz"
        total = mass.sum(axis=0)
        dens = (
            np.divide(mass, total, where=total > 0, out=np.zeros_like(mass))
            / np.diff(mass_edges)[:, None]
        )
        np.savetxt(
            stage / "mass.dat",
            np.column_stack(
                ((mass_edges[1:] + mass_edges[:-1]) / 2, dens, dens.sum(1))
            ),
            header="log10(ML/Msun) conditional density per dex for each component and their sum",
        )
        rho = stage / "rho.dat"
        rho.write_bytes(b"# GAPMOE foreground=joint\n" + rho.read_bytes())
        manifest.update(
            l_deg=l,
            b_deg=b,
            mass_path="mass.dat",
            rho_path="rho.dat",
            murel_path="murel.dat",
            preparation=asdict(cfg),
            foreground="joint",
            mass_range=list(mass_range),
            mass_bins=mass_bins,
            murel_interpolation=interpolation,
        )
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=int) + "\n"
        )
        stage.rename(directory)
