"""Prepare a histogram from native SynthPop configuration files."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new histogram directory")
    parser.add_argument("--lens", required=True, help="SynthPop lens configuration file")
    parser.add_argument("--source", help="source configuration file (defaults to lens model)")
    parser.add_argument("--l", required=True, type=float, help="Galactic longitude in degrees")
    parser.add_argument("--b", required=True, type=float, help="Galactic latitude in degrees")
    parser.add_argument("--solid-angle-deg2", required=True, type=float)
    parser.add_argument("--options", type=Path, help="JSON object of Histogram.prepare sampling options")
    args = parser.parse_args()
    options = json.loads(args.options.read_text()) if args.options else {}
    if not isinstance(options, dict) or {"galaxy", "directory", "l", "b"}.intersection(options):
        parser.error("--options must contain only histogram sampling options")

    from synthpop import SynthPop

    from gapmoe import Histogram
    from gapmoe_synthpop.events import SynthPopEvents

    lens = SynthPop(args.lens)
    source = SynthPop(args.source) if args.source else lens
    field = SynthPopEvents(lens, source, l_deg=args.l, b_deg=args.b,
                           solid_angle_deg2=args.solid_angle_deg2)
    Histogram.prepare(args.directory, galaxy=field, l=args.l, b=args.b, **options)
