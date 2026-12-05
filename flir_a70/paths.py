"""Where things live, resolved from this file rather than the working directory.

Scripts can then be started by double-clicking a .bat from anywhere, and still
read and write the same folders.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ROOT / "captures"
PALETTES = ROOT / "palettes"
PRESENTATION = ROOT / "presentation"
