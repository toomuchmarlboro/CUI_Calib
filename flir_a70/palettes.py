"""FLIR colour palettes, recovered from the camera rather than approximated.

A palette here is a 256-entry BGR lookup table stored as JSON in `palettes/`.
Each one is extracted from the camera's own colorized output by
`extract_palette.py`, so the rendering matches what CamWeb shows instead of
standing in for it with a near-enough OpenCV colormap.

`BUILTIN` holds the OpenCV approximations, used only as a fallback for palettes
that have not been extracted yet.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import paths

PALETTE_DIR = paths.PALETTES

# Fallbacks. These are *not* FLIR's palettes, only the closest stock colormaps.
BUILTIN: dict[str, int | None] = {
    "Iron": cv2.COLORMAP_INFERNO,
    "Rainbow": cv2.COLORMAP_JET,
    "Lava": cv2.COLORMAP_HOT,
    "Arctic": cv2.COLORMAP_OCEAN,
    "White Hot": None,
    "Black Hot": None,
}

# The order CamWeb lists them in, so the cycle button feels the same.
ORDER = ["Iron", "Rainbow", "Rainbow HC", "Arctic", "Lava", "White Hot", "Black Hot"]


def _builtin_lut(name: str) -> np.ndarray:
    """Render a fallback colormap into the same 256x3 BGR table shape."""
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
    colormap = BUILTIN.get(name, cv2.COLORMAP_INFERNO)
    if name == "Black Hot":
        ramp = 255 - ramp
    if colormap is None:
        return cv2.cvtColor(ramp, cv2.COLOR_GRAY2BGR).reshape(256, 3)
    return cv2.applyColorMap(ramp, colormap).reshape(256, 3)


def load_all(directory: Path | None = None) -> dict[str, np.ndarray]:
    """Return every palette by name, extracted ones taking precedence."""
    palettes: dict[str, np.ndarray] = {}
    for name in BUILTIN:
        palettes[name] = _builtin_lut(name)

    folder = directory or PALETTE_DIR
    if folder.is_dir():
        for path in sorted(folder.glob("*.json")):
            try:
                data = json.loads(path.read_text())
                lut = np.asarray(data["lut"], dtype=np.uint8).reshape(256, 3)
            except (ValueError, KeyError, OSError):
                continue
            palettes[data.get("name", path.stem)] = lut

    ordered = {n: palettes[n] for n in ORDER if n in palettes}
    ordered.update({n: lut for n, lut in palettes.items() if n not in ordered})
    return ordered


def extracted_names(directory: Path | None = None) -> set[str]:
    """Names backed by a real extracted table, not a stock colormap."""
    folder = directory or PALETTE_DIR
    if not folder.is_dir():
        return set()
    names = set()
    for path in folder.glob("*.json"):
        try:
            names.add(json.loads(path.read_text()).get("name", path.stem))
        except (ValueError, OSError):
            continue
    return names


def save(name: str, lut: np.ndarray, source: str,
         directory: Path | None = None) -> Path:
    folder = directory or PALETTE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name.replace(" ", "_") + ".json")
    path.write_text(json.dumps({
        "name": name,
        "source": source,
        "lut": np.asarray(lut, dtype=np.uint8).reshape(256, 3).tolist(),
    }))
    return path


def apply(celsius: np.ndarray, low: float, high: float, lut: np.ndarray) -> np.ndarray:
    """Colorize a temperature field through a palette table."""
    scaled = np.clip((celsius - low) / max(high - low, 0.1) * 255.0, 0, 255).astype(np.uint8)
    return lut[scaled]


def css_stops(lut: np.ndarray, count: int = 16) -> str:
    """A CSS gradient stop list for drawing the same palette in a browser."""
    picks = np.linspace(0, 255, count).astype(int)
    return ",".join(f"#{lut[i][2]:02x}{lut[i][1]:02x}{lut[i][0]:02x}" for i in picks)


def strip(lut: np.ndarray, width: int = 512, height: int = 48) -> np.ndarray:
    """A horizontal preview image of the palette."""
    row = np.asarray(lut, dtype=np.uint8).reshape(1, 256, 3)
    return cv2.resize(np.repeat(row, height, axis=0), (width, height),
                      interpolation=cv2.INTER_LINEAR)
