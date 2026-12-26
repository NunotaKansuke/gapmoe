"""Build a small Roman WFI absolute-magnitude table. See source-selection.rst."""

import argparse
import hashlib
import io
from pathlib import Path
import tarfile

import numpy as np
from scipy.constants import parsec
from scipy.integrate import trapezoid
from scipy.interpolate import LinearNDInterpolator

from gapmoe.source_star import ROMAN_AB_MINUS_VEGA

BANDS = tuple(ROMAN_AB_MINUS_VEGA)
R_SUN = 6.957e8  # nominal radius in metres
AB_ZERO = 3631e-26  # W m^-2 Hz^-1


def response(directory):
    files = [
        directory / f"Roman_effarea_v8_SCA{i:02d}_20240301.ecsv" for i in range(1, 19)
    ]
    data = np.stack(
        [np.genfromtxt(f, delimiter=",", skip_header=17, names=True) for f in files]
    )
    wave = data["Wave"][0]
    if not (np.all(data["Wave"] == wave) and np.all(np.diff(wave) > 0)):
        raise ValueError("inconsistent response wavelength grids")
    return wave, np.stack([data[b].mean(axis=0) for b in BANDS])


def magnitudes(wave, flux, filters):
    """Surface F_lambda (W/m²/µm) to Vega magnitudes at 10 pc for one solar radius."""
    x, area = filters
    use = x[area.max(axis=0) > 0]
    if wave[0] > use[0] or wave[-1] < use[-1] or np.any(np.diff(wave) <= 0):
        raise ValueError("spectrum must cover all nonzero filter responses")
    w = wave[wave <= x[-1]]
    throughput = np.array([np.interp(w, x, a, left=0.0) for a in area])
    # Photon counts are proportional to integral(lambda F_lambda A dlambda).
    signal = trapezoid(throughput * w * flux[: len(w)], w, axis=1)
    reference = AB_ZERO * 2.99792458e14 * trapezoid(throughput / w, w, axis=1)
    if not np.all(np.isfinite(signal) & (signal > 0)):
        raise ValueError("invalid integrated flux")
    return -2.5 * np.log10(signal / reference * (R_SUN / (10 * parsec)) ** 2) - list(
        ROMAN_AB_MINUS_VEGA.values()
    )


def check(path, expected):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"unexpected input archive: {path}")


def build(spectra, evolution, filters):
    check(spectra, "e1fa30f22971eec72bc977343308a6bee2eff2cf2e7d979accfcc0e14b1184c5")
    check(evolution, "2198426d1ca0e410fda7b63c3b7f45f3890a8d9f2fcf0a3a1e36e14185283ca5")
    atmospheres = []
    with tarfile.open(spectra, "r|gz") as tar:
        for member in tar:
            if not member.name.endswith("_spec.npy"):
                continue
            _, _, temp, _, gravity, _, metal, _ = member.name.split("_")
            wave, flux = np.load(
                io.BytesIO(tar.extractfile(member).read()), allow_pickle=False
            ).T
            atmospheres.append(
                [
                    float(metal),
                    float(temp),
                    float(gravity),
                    *magnitudes(wave, flux, filters),
                ]
            )
    models = np.asarray(atmospheres)
    tables = []
    with tarfile.open(evolution) as tar:
        for z in np.unique(models[:, 0]):
            name = f"evolution_tables/evo_tables{z:+.1f}/nc{z:+.1f}_co1.0_age"
            rows = [line.split() for line in tar.extractfile(name).readlines()[1:]]
            age, mass, _, teff, logg, radius = np.array(
                [r for r in rows if len(r) == 6], float
            ).T
            a = models[models[:, 0] == z]
            # No extrapolation beyond the atmosphere grid.
            interp = LinearNDInterpolator(
                np.c_[np.log(a[:, 1]), a[:, 2]], a[:, 3:], rescale=True
            )
            mags = interp(np.log(teff), logg) - 5 * np.log10(radius[:, None])
            good = np.all(np.isfinite(mags), axis=1)
            tables.append(np.c_[age * 0 + z, age, mass, teff, logg, radius, mags][good])
    return np.vstack(tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spectra", "evolution", "response", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    table = build(args.spectra, args.evolution, response(args.response))
    np.savetxt(
        args.output,
        table,
        fmt="%.8g",
        header=(
            "Derived from Marley et al. 2021 Sonora Bobcat, doi:10.5281/zenodo.5063476 (CC BY 4.0 https://creativecommons.org/licenses/by/4.0/)\n"
            "species R=5000 spectra, WFI v8 20240301 mean of 18 SCAs, synthetic Vega M at 10 pc\n"
            "MH age_Gyr mass_Msun Teff_K logg R_Rsun " + " ".join(BANDS)
        ),
    )
