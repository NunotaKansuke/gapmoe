"""Prepare the standard gapmoe mass, density and proper-motion tables from SynthPop."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gapmoe.density.histogram_tables import (
    COMPONENT_NAMES,
    SOURCE_GROUP_BY_COMPONENT,
    SOURCE_GROUP_NAMES,
)

# gapmoe numbers its seven thin disk age bins from zero, Huston2025 from one.
_HUSTON = {f"thin_disk_{i + 1}": f"thin_disk_{i}" for i in range(7)}
_HUSTON.update(thick_disk="thick_disk", bulge="bulge", nsd="NSD", halo="halo")


def _sample_stars(field, edges, n, component_map, source_bands=()):
    """Stratify by shell and native population; each accepted star has a number weight."""
    centers = (edges[:-1] + edges[1:]) / 2
    counts = field.counts_on(edges)
    populations = field.model.populations
    blocks = []
    proposal_numbers = np.zeros((len(centers), len(COMPONENT_NAMES)))
    for i, pop in enumerate(populations):
        target = component_map.get(pop.name)
        if target not in COMPONENT_NAMES:
            raise ValueError(
                f"no gapmoe component mapping for SynthPop population {pop.name!r}"
            )
        component = COMPONENT_NAMES.index(target)
        proposal_numbers[:, component] += counts[i]
        active = np.flatnonzero(counts[i] > 0)
        # Bound native stellar-evolution batches even for long sightlines.
        chunk = max(1, 16384 // n)
        for start in range(0, len(active), chunk):
            shell = np.repeat(active[start : start + chunk], n)
            kwargs = {"source_bands": source_bands} if source_bands else {}
            frame = field.stars(centers[shell], np.full(len(shell), i), **kwargs)
            accepted = shell[frame.index.to_numpy(dtype=int)]
            weight = counts[i, accepted] / n
            columns = ["Mass", "mul", "mub"]
            if source_bands:
                columns.extend(["_radius_rsun", *("_absolute_" + b for b in source_bands)])
            block = frame[columns].copy()
            block["shell"], block["component"], block["number"] = (
                accepted,
                component,
                weight,
            )
            blocks.append(block)
    import pandas as pd

    if not blocks or not any(len(b) for b in blocks):
        raise ValueError("SynthPop selection produced no stars")
    stars = pd.concat(blocks, ignore_index=True)
    if not np.all(np.isfinite(stars[["Mass","mul","mub","number"]])) or np.any(stars["Mass"] <= 0):
        raise ValueError("SynthPop returned invalid selected masses or proper motions")
    numbers = np.zeros((len(centers), len(COMPONENT_NAMES)))
    np.add.at(numbers, (stars.shell, stars.component), stars.number)
    volume_pc3 = populations[0].solid_angle_sr * np.diff((1000 * edges) ** 3) / 3
    return stars, numbers / volume_pc3[:, None], proposal_numbers / volume_pc3[:, None]


def _motion_blocks(stream, lens, source, centers, indices, n, basis, rng):
    phi_edges = np.linspace(-np.pi, np.pi, 73)
    phi_centers = (phi_edges[:-1] + phi_edges[1:]) / 2

    def pool(rows):
        return rows[
            ["mul", "mub"]
        ].to_numpy(), rows.number.to_numpy() / rows.number.sum()

    lenses = {j: pool(g) for j, g in lens.groupby("shell") if j in indices}
    source_groups = SOURCE_GROUP_BY_COMPONENT[source.component.to_numpy()]
    sources = {
        (j, k): pool(g)
        for (j, k), g in source.groupby([source.shell, source_groups])
        if j in indices
    }
    nblocks = 0
    maximum_speed = 0.0
    for s in indices:
        group_number = np.bincount(
            source_groups[source.shell == s],
            weights=source.number[source.shell == s],
            minlength=len(SOURCE_GROUP_NAMES),
        )
        if group_number.sum() == 0:
            continue
        mixture = group_number / group_number.sum()
        for l in indices[indices < s]:
            if l not in lenses:
                continue
            group_speeds = {}
            angle = np.zeros((72, len(mixture)))
            for g in np.flatnonzero(mixture):
                lv, lp = lenses[l]
                sv, sp = sources[s, g]
                rel = (
                    lv[rng.choice(len(lv), n, p=lp)] - sv[rng.choice(len(sv), n, p=sp)]
                )
                north, east = np.asarray(basis) @ rel.T
                group_speeds[g] = np.hypot(north, east)
                angle[:, g] = np.histogram(np.arctan2(east, north), bins=phi_edges)[
                    0
                ] / (n * np.diff(phi_edges))
            # Retain nearby high-speed stars while resolving the low-speed core.
            top = max(36.0, max(v.max() for v in group_speeds.values()))
            mu_edges = np.r_[np.arange(0.0, 30.0, 0.5), np.geomspace(30.0, top, 13)]
            mu_centers = (mu_edges[:-1] + mu_edges[1:]) / 2
            speed = np.zeros_like(angle)
            for g, values in group_speeds.items():
                speed[:, g] = np.histogram(values, bins=mu_edges)[0] / (
                    n * np.diff(mu_edges)
                )
            maximum_speed = max(maximum_speed, top)
            total_speed = speed @ mixture
            block = np.column_stack(
                (
                    np.full(len(total_speed), centers[s] * 1000),
                    np.full(len(total_speed), centers[l] * 1000),
                    mu_centers,
                    phi_centers,
                    total_speed,
                    angle @ mixture,
                    speed,
                    angle,
                )
            )
            np.savetxt(stream, block, fmt="%.10g")
            nblocks += 1
    if nblocks == 0:
        raise ValueError("no foreground distance-grid pairs with selected stars")
    return nblocks, maximum_speed


def prepare(
    field,
    directory,
    *,
    stars_per_component,
    pairs_per_group,
    motion_stride,
    rng,
    component_map,
):
    directory = Path(directory).expanduser().resolve()
    if directory.exists():
        raise FileExistsError(f"histogram output directory already exists: {directory}")
    for n in (stars_per_component, pairs_per_group, motion_stride):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(
                "sampling counts and motion_stride must be positive integers"
            )
    mapping = _HUSTON if component_map is None else component_map
    edges = field.edges
    centers = (edges[:-1] + edges[1:]) / 2
    if len(centers) < 2:
        raise ValueError("at least two distance shells are required")
    lens, lens_density, lens_proposal_density = _sample_stars(
        field._lens, edges, stars_per_component, mapping
    )
    source, source_density, _ = (
        (lens, lens_density, lens_proposal_density)
        if field._source is field._lens
        else _sample_stars(field._source, edges, stars_per_component, mapping)
    )
    log_mass = np.log10(lens.Mass.to_numpy())
    mass_edges = np.histogram_bin_edges(log_mass, bins=80)
    columns = [
        np.histogram(
            log_mass[lens.component == i],
            bins=mass_edges,
            weights=lens.number[lens.component == i],
        )[0]
        / np.diff(mass_edges)
        for i in range(len(COMPONENT_NAMES))
    ]
    source_radial = source_density * centers[:, None] ** 2
    indices = np.unique(
        np.r_[np.arange(0, len(centers), motion_stride), len(centers) - 1]
    )
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp) / "tables"
        stage.mkdir()
        np.savetxt(
            stage / "mass.dat",
            np.column_stack(
                (
                    (mass_edges[:-1] + mass_edges[1:]) / 2,
                    *columns,
                    np.sum(columns, axis=0),
                )
            ),
            header="log10(ML/Msun)   number per dex by gapmoe component and total",
        )
        # 37 columns. Selected source and lens populations may be different;
        # the marked rhoD_S columns contain the explicit source number * DS^2.
        np.savetxt(
            stage / "rho.dat",
            np.column_stack(
                (
                    centers * 1000,
                    lens_density,
                    lens_density.sum(1),
                    lens_proposal_density,
                    lens_proposal_density.sum(1),
                    source_radial,
                    source_radial.sum(1),
                )
            ),
            header="gapmoe foreground=joint\ngapmoe source_base=rhoD_S\nD_pc lens_components total proposed_lens_components total source_radial_components total",
        )
        with (stage / "murel.dat").open("w") as stream:
            stream.write(
                "# DS_pc DL_pc mu_mas_yr phi_rad p_mu p_phi p_mu_by_source_group p_phi_by_source_group\n"
            )
            blocks, speed_limit = _motion_blocks(
                stream,
                lens,
                source,
                centers,
                indices,
                pairs_per_group,
                field._basis,
                np.random.default_rng(rng),
            )
        manifest = {
            "generator": "SynthPop",
            "lens_model": field._lens.model.parms.model_name,
            "source_model": field._source.model.parms.model_name,
            "solid_angle_sr": field._lens.model.populations[0].solid_angle_sr,
            "l_deg": field.l_deg,
            "b_deg": field.b_deg,
            "mass_path": "mass.dat",
            "rho_path": "rho.dat",
            "foreground": "joint",
            "murel_path": "murel.dat",
            "component_map": dict(mapping),
            "stars_per_component_per_shell": int(stars_per_component),
            "pairs_per_group": int(pairs_per_group),
            "motion_stride": int(motion_stride),
            "distance_blocks": blocks,
            "max_speed_edge_mas_yr": speed_limit,
            "pair_seed": int(rng) if isinstance(rng, (int, np.integer)) else None,
            "lens_native_seed": field._lens.model.parms.random_seed,
            "source_native_seed": field._source.model.parms.random_seed,
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=int) + "\n"
        )
        stage.rename(directory)
