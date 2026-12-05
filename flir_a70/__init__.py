"""Radiometric thermography for the FLIR A70 over GigE Vision.

The camera transport and the counts-to-Celsius conversion live in `camera`;
the colour tables live in `palettes`. Everything public from `camera` is
re-exported here, so `import flir_a70` behaves as it did when this was a
single module.
"""

from __future__ import annotations

from . import palettes, paths
from .camera import *  # noqa: F401,F403
from .camera import (  # noqa: F401  explicit, so editors can follow them
    Calibration,
    FlirA70,
    Frame,
    GigEError,
    ObjectParameters,
    counts_to_celsius,
    discover,
    fetch_jpeg,
    find_camera,
)
