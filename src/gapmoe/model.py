"""Complete, sampler-independent Galactic inference models."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Mapping

from .priors.high_level import GalaxyModel, IsochroneModel as Isochrone
from .priors.parameterized import ParameterizedGalaxyModel
from .pre_runner import PreRunResult


@dataclass(frozen=True)
class Flow:
    """Bundled rate-weighted Flow for explicitly sampled physical distances."""

    release: str = "rate-included-v1"
    flow_relu_beta: float = 0.0
    source_smoothing_pc: float = 0.0

    def build(self, *, source, l, b, extinction, dm_rc, dust_scale_height_pc,
              include_event_rate, remnant, binary):
        from .flow_releases import get_flow_release
        from .moasarc_physical import load_gapmoe_flow_density

        release = get_flow_release(self.release)
        release.validate_model_options(remnant=remnant, binary=binary)
        if not (release.event_rate_included and include_event_rate):
            raise ValueError("Flow requires a rate-included release and include_event_rate=True")
        provider = load_gapmoe_flow_density(
            l, b, release=self.release, flow_relu_beta=self.flow_relu_beta,
            source_smoothing_pc=self.source_smoothing_pc,
        )
        return GalaxyModel(
            density=provider.density, isochrone=source, l_deg=l, b_deg=b,
            extinction_at_rc=extinction, dm_rc=dm_rc,
            dust_scale_height_pc=dust_scale_height_pc, include_event_rate=True,
        )


@dataclass(frozen=True)
class Histogram:
    """A precomputed event-local histogram backend."""

    pre_run: PreRunResult
    murel_interpolation: str = "nearest"

    @classmethod
    def prepare(
        cls,
        directory,
        *,
        galaxy="koshimoto",
        l,
        b,
        seed=0,
        distance_max_pc=16000.0,
        rho_step_pc=1.0,
        murel_distance_step_pc=250.0,
        mu_max_masyr=300.0,
        dmu_masyr=0.5,
        n_simu=10_000_000,
        autoerr=True,
        err_target=0.03,
        err_check=100_000,
        mass_range=(0.001, 120.0),
        mass_bins=80,
        murel_interpolation="bilinear",
        stars_per_component=256,
        component_map=None,
        source_bands=None,
    ):
        """Build event-local mass, distance and motion tables in a new directory.

        Supply a SynthPopEvents field or use the Koshimoto/genulens default.
        Distances are in pc, proper motions in mas/yr and mass_range in solar
        masses. Adaptive motion draws stop per distance pair at the precision
        target or n_simu. Reopening the directory restores its interpolation.
        ``murel_interpolation="smoothstep"`` uses a smooth mixture between
        distance knots while retaining the tabulated distance support.
        """
        from .histogram_preparation import prepare

        settings = dict(
            distance_max_pc=distance_max_pc,
            rho_step_pc=rho_step_pc,
            murel_distance_step_pc=murel_distance_step_pc,
            mu_max_masyr=mu_max_masyr,
            dmu_masyr=dmu_masyr,
            n_simu=n_simu,
            autoerr=autoerr,
            err_target=err_target,
            err_check=err_check,
            seed=seed,
        )
        prepare(
            directory,
            galaxy,
            l,
            b,
            settings=settings,
            mass_range=mass_range,
            mass_bins=mass_bins,
            stars_per_component=stars_per_component,
            component_map=component_map,
            interpolation=murel_interpolation,
            source_bands=source_bands,
        )
        return cls.open(directory)

    @classmethod
    def from_synthpop(cls, field, directory, *, rng, stars_per_component=256,
                      pairs_per_group=2048, motion_stride=5, component_map=None,
                      murel_interpolation="nearest") -> Histogram:
        """Reproduce the earlier fixed-pool SynthPop histogram prescription."""
        from .synthpop_tables import prepare
        if murel_interpolation not in {"nearest", "bilinear", "smoothstep"}:
            raise ValueError("murel interpolation must be nearest, bilinear or smoothstep")
        prepare(field, directory, stars_per_component=stars_per_component,
                pairs_per_group=pairs_per_group, motion_stride=motion_stride,
                rng=rng, component_map=component_map)
        return cls.open(directory, murel_interpolation=murel_interpolation)

    @classmethod
    def open(cls, directory: str | Path, *, murel_interpolation: str | None = None) -> "Histogram":
        directory = Path(directory).expanduser().resolve()
        manifest = json.loads((directory / "manifest.json").read_text())
        if murel_interpolation is None:
            murel_interpolation = manifest.get("murel_interpolation", "nearest")
        paths = {
            name: _artifact_path(directory, manifest[f"{name}_path"])
            for name in ("mass", "rho", "murel")
        }
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"incomplete gapmoe histogram: missing {', '.join(missing)}"
            )
        source_path = manifest.get("source_evidence_path")
        cmd_path = manifest.get("cmd_prior_path")
        return cls(
            PreRunResult(
                ra_deg=manifest.get("ra_deg"),
                dec_deg=manifest.get("dec_deg"),
                l_deg=float(manifest["l_deg"]),
                b_deg=float(manifest["b_deg"]),
                output_dir=directory,
                mass_path=paths["mass"],
                rho_path=paths["rho"],
                murel_path=paths["murel"],
                manifest_path=directory / "manifest.json",
                source_evidence_path=(
                    _artifact_path(directory, source_path) if source_path else None
                ),
                cmd_prior_path=(
                    _artifact_path(directory, cmd_path) if cmd_path else None
                ),
                commands=manifest.get("commands", {}),
            ),
            murel_interpolation=murel_interpolation,
        )

    def build(
        self,
        *,
        source: Isochrone,
        l: float,
        b: float,
        extinction: Mapping[str, float],
        dm_rc: float | None,
        dust_scale_height_pc: float,
        include_event_rate: bool,
        remnant: int,
        binary: int,
    ) -> GalaxyModel:
        remnant = _binary_model_option("remnant", remnant)
        binary = _binary_model_option("binary", binary)
        _validate_prepared_model_option(
            "remnant",
            remnant,
            _prepared_model_option(self.pre_run, "REMNANT"),
        )
        _validate_prepared_model_option(
            "binary",
            binary,
            _prepared_model_option(self.pre_run, "BINARY"),
        )
        if not _same_sightline(l, self.pre_run.l_deg) or not _same_sightline(
            b, self.pre_run.b_deg
        ):
            raise ValueError(
                "Histogram sightline disagrees with Model(l=..., b=...)"
            )
        return GalaxyModel.from_pre_run(
            self.pre_run,
            murel_interpolation=self.murel_interpolation,
            isochrone=source,
            extinction_at_rc=extinction,
            dm_rc=dm_rc,
            dust_scale_height_pc=dust_scale_height_pc,
            include_event_rate=include_event_rate,
        )


class Model:
    """A complete Galactic prior expressed in user-selected coordinates.

    The model is independent of any sampler or light-curve package.  It owns
    the physical density, parameter transform, Jacobian, and any hidden-variable
    integration required by ``param_type``.
    """

    def __init__(
        self,
        param_type: Any,
        *,
        l: float,
        b: float,
        source: Isochrone | None = None,
        extinction: Mapping[str, float] | None = None,
        backend: Histogram | Flow,
        dm_rc: float | None = None,
        dust_scale_height_pc: float = 164.0,
        include_event_rate: bool = True,
        remnant: int = 0,
        binary: int = 0,
        integration_samples: int = 512,
        direction_samples: int = 32,
        seed: int = 0,
    ) -> None:
        if isinstance(backend, Histogram) and backend.pre_run.cmd_prior_path is not None:
            if source is None or (source.table is None and source.row_prior is None):
                from .source_selection import CmdPriorTable

                table = CmdPriorTable.load_npz(backend.pre_run.cmd_prior_path)
                coords = table.coordinates
                if source is None:
                    source = Isochrone(coords.reference_band, (coords.blue_band, coords.red_band))
                if source.coordinates != coords or source.population is not None:
                    raise ValueError("prepared CMD coordinates/population disagree with source")
                source = replace(source, table=table)
        if source is None and not isinstance(backend, Histogram):
            raise ValueError("supply source for this backend")
        if source is not None and source.table is None and source.row_prior is None:
            if isinstance(backend, Histogram):
                manifest = json.loads(backend.pre_run.manifest_path.read_text())
                if "synthpop" in str(manifest.get("generator", "")).lower():
                    raise ValueError("prepare SynthPop source_bands or supply an explicit stellar table")
            source = source.build(
                reference_edges=_default_reference_edges(),
                color_edges=_default_color_edges(),
            )
        build = getattr(backend, "build", None)
        if build is None:
            raise TypeError(
                "backend must provide build(source=..., l=..., b=..., extinction=..., ...)"
            )
        physical = build(
            source=source,
            l=float(l),
            b=float(b),
            extinction={
                str(name): float(value)
                for name, value in ({} if extinction is None else extinction).items()
            },
            dm_rc=None if dm_rc is None else float(dm_rc),
            dust_scale_height_pc=float(dust_scale_height_pc),
            include_event_rate=bool(include_event_rate),
            remnant=int(remnant),
            binary=int(binary),
        )
        self._lens_generator = None
        self._single_luminous = not (remnant or binary)
        if isinstance(backend, Histogram) and backend.pre_run.cmd_prior_path is not None:
            self._lens_generator = json.loads(backend.pre_run.manifest_path.read_text()).get("generator")
        self.physical = physical
        self.source = source
        self.isochrone = source
        self.backend = backend
        self.param_type = param_type
        self._model = ParameterizedGalaxyModel(
            physical,
            param_type,
            integration_samples=integration_samples,
            direction_samples=direction_samples,
            seed=seed,
        )

    @property
    def names(self) -> tuple[str, ...]:
        return self._model.names

    @property
    def integration_samples(self) -> int:
        return self._model.integration_samples

    @property
    def direction_samples(self) -> int:
        return self._model.direction_samples

    def moasarc_prior(self, *, calibrations, context=None, mode="joint_cmd", theta_star_owned=True):
        """Select CMD density and radius ownership when attaching to moasarc.

        The existing joint, population-radius call remains the default. Set
        theta_star_owned=False for a separate empirical radius relation.
        """
        from .moasarc_provider import MoasarcGalaxyProvider

        if self.source is None and (mode != "conditional" or calibrations or theta_star_owned):
            raise ValueError("calibrated source inference requires a prepared or explicit source model")
        if theta_star_owned and not self.source.has_radius_model:
            raise ValueError("the stellar prior requires source radius information")
        return MoasarcGalaxyProvider(
            self, mode=mode, calibrations=calibrations,
            reference_band=self.source.reference_band if self.source else None,
            color_bands=self.source.color_bands if self.source else None,
            theta_star_owned=theta_star_owned, context=context,
        )

    def log_marginal_cmd_density(self, magnitudes, *, context=None):
        return self.physical.log_marginal_cmd_density(magnitudes, context=context)

    def provider_metadata(self):
        """Describe the coordinates, units and density ownership to sampler adapters."""
        return self._model.provider_metadata()

    def prior(self, fn):
        """Add a JAX-compatible prior over physical or derived quantities."""

        return self._model.prior(fn)

    def log_density(self, theta, *, context=None, magnitudes=None, theta_star_mas=None):
        return self._model.log_density(
            theta,
            context=context,
            magnitudes=magnitudes,
            theta_star_mas=theta_star_mas,
        )

    def log_joint_density(self, theta, *, magnitudes, context=None, theta_star_mas=None, lens=None):
        """Joint event and source CMD density.

        Lens photometry is conditional on host mass and Galactic component.
        The histogram always supplies the total lens mass prior.
        """
        if lens is not None:
            if not self._single_luminous:
                raise ValueError("lens light requires remnant=0 and binary=0")
            if self._lens_generator != "genulens" or self.source is None:
                raise ValueError("lens light requires a genulens histogram prepared with source_bands")
            if self.source.color_bands != lens.population.bands:
                raise ValueError("lens and source must use the same blue and red bands")
            if any(getattr(self.param_type, key, False) for key in
                   ("marginalizes_distance", "uses_theta_mu_physical", "uses_mu_physical")):
                raise ValueError("lens light requires explicit mass, distances and motion")
        return self._model.log_joint_density(
            theta,
            lens=lens,
            magnitudes=magnitudes,
            context=context,
            theta_star_mas=theta_star_mas,
        )

    def log_density_batch(
        self, theta, *, context=None, magnitudes=None, joint=False, theta_star_mas=None
    ):
        return self._model.log_density_batch(
            theta,
            context=context,
            magnitudes=magnitudes,
            joint=joint,
            theta_star_mas=theta_star_mas,
        )

    def log_density_and_physical(
        self,
        theta,
        *,
        uniforms,
        context=None,
        magnitudes=None,
        joint=False,
        theta_star_mas=None,
    ):
        return self._model.log_density_and_physical(
            theta,
            uniforms=uniforms,
            context=context,
            magnitudes=magnitudes,
            joint=joint,
            theta_star_mas=theta_star_mas,
        )

    def is_valid(self, theta, *, context=None):
        return self._model.is_valid(theta, context=context)

    def to_physical(self, theta, *, context=None):
        return self._model.to_physical(theta, context=context)

    def to_deterministic_physical(self, theta, *, context=None):
        return self._model.to_deterministic_physical(theta, context=context)

    def to_derived(self, theta, *, context=None):
        return self._model.to_derived(theta, context=context)

    def log_abs_det_jacobian(self, theta, *, context=None):
        return self._model.log_abs_det_jacobian(theta, context=context)

    def sample_physical(
        self,
        theta,
        *,
        context=None,
        magnitudes=None,
        joint=False,
        rng=None,
    ):
        return self._model.sample_physical(
            theta,
            context=context,
            magnitudes=magnitudes,
            joint=joint,
            rng=rng,
        )

    def log_source_density(self, *, ds, magnitudes, context=None):
        return self.physical.log_source_density(
            ds=ds,
            magnitudes=magnitudes,
            context=context,
        )

    def source_radius(self, *, ds, magnitudes, context=None):
        return self.physical.source_radius(
            ds=ds,
            magnitudes=magnitudes,
            context=context,
        )

    def log_theta_star_density(
        self,
        *,
        theta_star_mas,
        ds,
        magnitudes,
        context=None,
    ):
        return self.physical.log_theta_star_density(
            theta_star_mas=theta_star_mas,
            ds=ds,
            magnitudes=magnitudes,
            context=context,
        )

    # Small private protocol used by consumers that jointly integrate source
    # photometry, theta-star, and hidden Galactic variables.
    def _isochrone_conditional_terms(self, theta, *, magnitudes, context=None):
        """Return QMC terms for ``p(physical | magnitudes)``.

        The marginal CMD factor ``log p(magnitudes)`` is excluded. Consumers
        requiring a joint target must add it separately or call the public
        :meth:`log_joint_density` method.
        """

        return self._model._isochrone_conditional_terms(
            theta,
            magnitudes=magnitudes,
            context=context,
        )


def _default_reference_edges():
    import numpy as np

    return np.linspace(-8.0, 20.0, 561)


def _default_color_edges():
    import numpy as np

    return np.linspace(-2.0, 8.0, 201)


def _same_sightline(left: float, right: float) -> bool:
    return abs(float(left) - float(right)) <= 1.0e-10


def _artifact_path(directory: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else directory / path


def _binary_model_option(name: str, value: int) -> int:
    if value not in (0, 1, False, True):
        raise ValueError(f"{name} must be 0 or 1")
    return int(value)


def _prepared_model_option(pre_run: PreRunResult, option: str) -> int | None:
    values = set()
    for command in pre_run.commands.values():
        tokens = [str(token) for token in command]
        for index, token in enumerate(tokens[:-1]):
            if token.upper() == option:
                values.add(
                    _binary_model_option(option.lower(), int(tokens[index + 1]))
                )
    if len(values) > 1:
        raise ValueError(f"Histogram manifest disagrees on prepared {option}")
    return next(iter(values), None)


def _validate_prepared_model_option(
    name: str,
    requested: int,
    prepared: int | None,
) -> None:
    if prepared is None:
        if requested != 0:
            raise ValueError(
                f"Histogram metadata does not record {name}; "
                f"cannot use {name}={requested}"
            )
        return
    if requested != prepared:
        raise ValueError(
            f"Histogram was prepared with {name}={prepared}, not {requested}"
        )


__all__ = ["Flow", "Histogram", "Isochrone", "Model"]
