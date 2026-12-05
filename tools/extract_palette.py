"""Recover a FLIR palette from the camera's own colorized output.

The palettes live inside the camera and are not exposed over GenICam, so they
are measured instead: every pixel of the camera's JPEG is paired with the
temperature we independently measured for that same pixel, which gives colour
as a function of position along the colour scale.

Pick the palette you want in CamWeb first, set Colorization to *linear*, then:

    python extract_palette.py --name Rainbow            # live, needs the camera
    python extract_palette.py --name Iron --frames 40

If something else is already using the camera (webui.py, say), work from
captures that tool already wrote instead:

    python extract_palette.py --name Rainbow --from-capture 20261203_155011_086

Aim the camera at a scene with a wide, smooth spread of temperatures — a warm
object with a halo around it works well. Plain scenes only exercise part of the
scale and leave the rest to interpolation.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import sys
from pathlib import Path

# Allow the script to be launched directly, or from a .bat, without the
# repository root being on the import path already.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flir_a70 import camera as flir_a70
from flir_a70 import palettes as flir_palettes
from flir_a70 import paths
from flir_a70.camera import FlirA70, ObjectParameters

# Colour distance, in 0-255 BGR units, below which two colours count as equal.
PLATEAU_TOLERANCE = 14.0


def detect_clip(celsius: np.ndarray, colours: np.ndarray, hot: bool) -> float:
    """Find the temperature where the colour stops changing.

    Beyond the scale limits the camera paints every pixel the same end colour,
    so the limit is where that plateau breaks.
    """
    order = np.argsort(celsius)
    temperatures = celsius[order]
    ordered = colours[order]
    if hot:
        temperatures, ordered = temperatures[::-1], ordered[::-1]

    sample = min(200, len(ordered) // 10 or 1)
    reference = np.median(ordered[:sample], axis=0)
    distance = np.linalg.norm(ordered - reference, axis=1)
    departed = np.convolve((distance > PLATEAU_TOLERANCE).astype(float),
                           np.ones(60) / 60, "same") > 0.8
    if not departed.any():
        return float(temperatures[-1])
    return float(temperatures[int(np.argmax(departed))])


def build_lut(celsius: np.ndarray, colours: np.ndarray,
              low: float, high: float) -> tuple[np.ndarray, int]:
    """Median colour per scale position, with unsampled positions interpolated."""
    position = np.clip((celsius - low) / max(high - low, 1e-6), 0, 1)
    bins = np.clip((position * 255).astype(int), 0, 255)

    lut = np.zeros((256, 3), dtype=np.float64)
    populated = np.zeros(256, dtype=bool)
    for index in range(256):
        mask = bins == index
        if mask.sum() >= 3:
            lut[index] = np.median(colours[mask], axis=0)
            populated[index] = True

    if populated.sum() < 8:
        raise SystemExit("too few distinct temperatures in this scene to "
                         "recover a palette; aim at something with a wider "
                         "thermal spread")

    axis = np.arange(256)
    for channel in range(3):
        lut[:, channel] = np.interp(axis, axis[populated], lut[populated, channel])
    # A light smooth takes out JPEG chroma noise without flattening the ramp.
    smoothed = cv2.GaussianBlur(lut.astype(np.float32), (1, 5), 0).reshape(256, 3)
    return np.clip(smoothed, 0, 255).astype(np.uint8), int(populated.sum())


def gather_live(ip: str, frames: int, objects: ObjectParameters,
                settle: float) -> tuple[np.ndarray, np.ndarray]:
    camera = FlirA70(ip)
    camera.open()
    try:
        camera.configure(objects)
        camera.start_stream()
        camera.grab(timeout=5.0)

        temperatures, colours = [], []
        for index in range(frames):
            frame = camera.grab(timeout=5.0)
            celsius = camera.to_celsius(frame.counts)
            try:
                jpeg = flir_a70.fetch_jpeg(ip)
            except Exception as exc:
                raise SystemExit(f"cannot read the camera JPEG: {exc}")
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != celsius.shape:
                continue
            temperatures.append(celsius.ravel())
            colours.append(image.reshape(-1, 3))
            print(f"  frame {index + 1}/{frames}", end="\r", flush=True)
            if settle:
                time.sleep(settle)
        print()
        if not temperatures:
            raise SystemExit("no usable frame pairs were collected")
        return np.concatenate(temperatures), np.concatenate(colours).astype(np.float64)
    finally:
        camera.close()


def gather_capture(stamp: str, outdir: Path) -> tuple[np.ndarray, np.ndarray]:
    folder = outdir / stamp
    if folder.is_dir():
        celsius_path, jpeg_path = folder / "celsius.npy", folder / "camweb.jpg"
    else:  # the older flat layout
        celsius_path = outdir / f"{stamp}.celsius.npy"
        jpeg_path = outdir / f"{stamp}.camweb.jpg"
    if not celsius_path.exists() or not jpeg_path.exists():
        raise SystemExit(f"need both {celsius_path.name} and {jpeg_path.name}")
    celsius = np.load(celsius_path)
    image = cv2.imread(str(jpeg_path))
    if image is None or image.shape[:2] != celsius.shape:
        raise SystemExit("the capture and its JPEG are different sizes")
    return celsius.ravel(), image.reshape(-1, 3).astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True,
                        help="palette name as CamWeb calls it, e.g. Rainbow")
    parser.add_argument("--ip", default=None)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--settle", type=float, default=0.1,
                        help="pause between frame pairs, seconds")
    parser.add_argument("--from-capture", default=None, metavar="STAMP",
                        help="use an existing capture instead of the live camera")
    parser.add_argument("--outdir", default=str(paths.CAPTURES))
    parser.add_argument("--low", type=float, default=None,
                        help="scale lower limit; detected from the image if omitted")
    parser.add_argument("--high", type=float, default=None)
    parser.add_argument("--emissivity", type=float, default=0.95)
    parser.add_argument("--distance", type=float, default=1.0)
    args = parser.parse_args()

    if args.from_capture:
        celsius, colours = gather_capture(args.from_capture, Path(args.outdir))
        source = f"capture {args.from_capture}"
    else:
        ip = args.ip or flir_a70.find_camera(args.serial)
        celsius, colours = gather_live(
            ip, args.frames,
            ObjectParameters(emissivity=args.emissivity, distance_m=args.distance),
            args.settle)
        source = f"{args.frames} live frame pairs from {ip}"

    low = args.low if args.low is not None else detect_clip(celsius, colours, hot=False)
    high = args.high if args.high is not None else detect_clip(celsius, colours, hot=True)
    if high <= low:
        raise SystemExit(f"detected scale limits are not usable: {low} .. {high}")
    print(f"scale limits: {low:.1f} .. {high:.1f} C")

    lut, populated = build_lut(celsius, colours, low, high)
    print(f"sampled {populated}/256 positions directly, "
          f"{256 - populated} interpolated")
    if populated < 100:
        print("  WARNING: this scene covers too little of the colour scale for a\n"
              "  trustworthy table. The clip detection goes astray when the hot\n"
              "  region is only a few pixels. Re-shoot with a larger warm object,\n"
              "  or pass --low/--high with the limits CamWeb is showing.")

    path = flir_palettes.save(args.name, lut,
                              f"{source}, scale {low:.1f}-{high:.1f}C")
    preview = Path(args.outdir) / f"palette_{args.name.replace(' ', '_')}.png"
    preview.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(preview), flir_palettes.strip(lut))

    print(f"saved {path}")
    print(f"preview {preview}")
    for index in (0, 64, 128, 192, 255):
        b, g, r = lut[index]
        print(f"  {index:3d}  #{r:02x}{g:02x}{b:02x}")


if __name__ == "__main__":
    main()
