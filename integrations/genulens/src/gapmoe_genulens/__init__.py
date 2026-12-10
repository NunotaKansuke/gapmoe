"""Locations of the native tools used by gapmoe's Koshimoto histogram provider."""

import os
from importlib.metadata import distribution
from pathlib import Path


def binary_dir():
    return Path(__file__).resolve().parent / "bin"


def input_dir():
    override = os.environ.get("GENULENS_INPUT_DIR")
    if override:
        return Path(override).resolve()
    return Path(distribution("genulens").locate_file("share/genulens/input_files"))
