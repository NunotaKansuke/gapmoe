"""Common gapmoe preprocessing prescription for native Galactic population models."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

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
    source_bands=None,
):
    cfg = _Settings(**settings)
    cfg.validate()
    coordinates = None
    if source_bands is not None:
        from .source_selection import CmdCoordinates

        if (
            isinstance(source_bands, str)
            or len(source_bands) != 2
            or not all(isinstance(b, str) and b for b in source_bands)
            or source_bands[0] == source_bands[1]
        ):
            raise ValueError("source_bands must contain a blue and a distinct red band")
        blue, red = source_bands
        coordinates = CmdCoordinates(red, blue, red)

    if not (np.isfinite(l) and -90 <= b <= 90) or interpolation not in (
        "nearest",
        "bilinear",
        "smoothstep",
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
                murel_options={"ERR_CHECK": cfg.err_check, "JOINTMOTION": 1},
            )
            with Path(result.murel_path).open() as stream:
                for line in stream:
                    if line.strip() == "# gapmoe_schema: joint_motion_v1":
                        break
                    if not line.startswith("#"):
                        raise RuntimeError("genulens lacks joint_motion_v1; install the pinned version")
                else:
                    raise ValueError("genulens produced an empty motion table")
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
            if coordinates is not None:
                from .model import _default_reference_edges, _default_color_edges
                from .source_selection import GenulensSourceModel

                table = GenulensSourceModel(bands=coordinates.bands).build_cmd_prior(
                    coordinates,
                    reference_edges=_default_reference_edges(),
                    color_edges=_default_color_edges(),
                )
                table.save_npz(stage / "cmd_prior.npz")
        else:
            if isinstance(galaxy, str):
                raise TypeError(
                    "galaxy must be 'koshimoto' or a configured SynthPopEvents"
                )
            from .synthpop import SynthPopEvents

            from gapmoe_synthpop.histogram import prepare_inputs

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
                mass, manifest = prepare_inputs(
                    stage,
                    galaxy,
                    cfg,
                    mass_edges,
                    stars_per_component,
                    component_map,
                    coordinates,
                )
            finally:
                np.random.set_state(state)
            from .source_selection import SourceEvidenceGrid

            SourceEvidenceGrid.unit_evidence(cfg.rho_pc, n_components=11).save_npz(
                stage / "source_evidence.npz"
            )
            manifest["source_evidence_path"] = "source_evidence.npz"
        if coordinates is not None:
            manifest["cmd_prior_path"] = "cmd_prior.npz"
            manifest["source_bands"] = list(source_bands)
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
        rho.write_bytes(b"# gapmoe foreground=joint\n" + rho.read_bytes())
        manifest.update(
            l_deg=l,
            b_deg=b,
            mass_path="mass.dat",
            rho_path="rho.dat",
            murel_path="murel.dat",
            preparation=asdict(cfg),
            foreground="joint",
            motion_schema="joint_motion_v1",
            mass_range=list(mass_range),
            mass_bins=mass_bins,
            murel_interpolation=interpolation,
        )
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=int) + "\n"
        )
        stage.rename(directory)
