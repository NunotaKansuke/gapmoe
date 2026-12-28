"""Generate the SynthPop inputs for the common gapmoe histogram writer."""

import numpy as np

from gapmoe.density.histogram_tables import COMPONENT_NAMES, SOURCE_GROUP_BY_COMPONENT
from gapmoe.density.joint_motion import add_motion, motion_counts, write_counts
from gapmoe.histogram_preparation import _precision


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
    lens_components = np.array(
        [COMPONENT_NAMES.index(mapping[p.name]) for p in field._lens.model.populations]
    )
    stream.write("# gapmoe_schema: joint_motion_v1\n")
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
            joint = motion_counts()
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
                lens, lens_pop = _stars_at(
                    field._lens, dl / 1000.0, lens_mix, size, rng
                )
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
                add_motion(joint, lens_components[lens_pop[:count]], g, north, east)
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
            write_counts(stream, ds, dl, joint)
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


def _save_source_cmd(stage, stars, coordinates):
    from gapmoe.model import _default_reference_edges, _default_color_edges
    from gapmoe.source_selection import CmdPriorTable, IsochroneSampleGrid

    from dataclasses import replace

    edges = _default_reference_edges(), _default_color_edges()
    grids = {}
    fractions = []
    for component in range(len(COMPONENT_NAMES)):
        rows = stars[stars.component == component]
        mags = {b: rows["_absolute_" + b].to_numpy() for b in coordinates.bands}
        radius = rows["_radius_rsun"].to_numpy()
        weights = rows.number.to_numpy()
        valid = (
            np.isfinite(radius)
            & (radius > 0)
            & np.all(np.isfinite(list(mags.values())), axis=0)
        )
        mags = {b: values[valid] for b, values in mags.items()}
        grids[component] = IsochroneSampleGrid(mags, radius[valid], weights[valid])
        ref, colour = coordinates.absolute_values(mags)
        inside = (
            (ref >= edges[0][0])
            & (ref <= edges[0][-1])
            & (colour >= edges[1][0])
            & (colour <= edges[1][-1])
        )
        fractions.append(
            weights[valid][inside].sum() / weights.sum() if weights.sum() else 0.0
        )
    table = CmdPriorTable.from_isochrone_samples(
        grids,
        coordinates,
        reference_edges=edges[0],
        color_edges=edges[1],
        metadata={"generator": "SynthPop"},
    )
    # Dark and out-of-chart sources count in the distance table. Preserve
    # their missing probability in the CMD, including for sparse components.
    area = np.diff(edges[0])[:, None] * np.diff(edges[1])
    integral = np.sum(table.density_by_component * area, axis=(1, 2))
    scale = np.divide(
        fractions, integral, where=integral > 0, out=np.zeros_like(integral)
    )[:, None, None]
    table = replace(
        table,
        density_by_component=table.density_by_component * scale,
        log_radius_moment_by_component=table.log_radius_moment_by_component * scale,
        log_radius_square_moment_by_component=table.log_radius_square_moment_by_component
        * scale,
        metadata={**table.metadata, "probability_inside_grid_by_component": fractions},
    )
    table.save_npz(stage / "cmd_prior.npz")


def prepare_inputs(
    stage, field, cfg, mass_edges, stars_per_component, component_map, coordinates=None
):
    from .tables import _HUSTON, _sample_stars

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
    bands = coordinates.bands if coordinates is not None else ()
    shared = field._source is field._lens
    if bands:
        source = field._source
        if source.model.parms.maglim[-1] != "keep" or any(
            np.any(floor > pop.min_mass)
            for pop, floor in zip(source.model.populations, source.mass_limits)
        ):
            raise ValueError(
                "prepare intrinsic source_bands with maglim action 'keep' and no low-mass trimming; apply apparent cuts in inference"
            )
        for pop in source.model.populations:
            if not set(bands).issubset(pop.bands):
                raise ValueError(
                    "source_bands must be in the native SynthPop chosen_bands"
                )
    lens, lens_rho, all_rho = _sample_stars(
        field._lens, edges, stars_per_component, mapping, bands if shared else ()
    )
    if shared:
        source_stars, source_rho = lens, lens_rho
    else:
        source_stars, source_rho, _ = _sample_stars(
            field._source, edges, stars_per_component, mapping, bands
        )
    if bands:
        _save_source_cmd(stage, source_stars, coordinates)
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
        header="gapmoe foreground=joint\ngapmoe source_base=rhoD_S",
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
