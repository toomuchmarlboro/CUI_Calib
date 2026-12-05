"""Live thermographic viewer for the FLIR A70, with radiometric capture.

Shows the IR stream with a palette and a temperature readout under the cursor,
and saves matched radiometric and JPEG captures on request.

    python viewer.py --ip 169.254.127.30 --emissivity 0.95 --distance 1.0

Keys:
    s   save a capture set (radiometric .npy + 16-bit .tiff + .png + camera .jpg)
    p   cycle palette
    a   toggle auto scaling / fixed span
    [ ] lower / raise the fixed span by 5 degrees
    n   run a NUC (shutter click)
    q   quit
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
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

PALETTES = list(flir_palettes.load_all().items())


def colorize(celsius: np.ndarray, low: float, high: float, palette: np.ndarray) -> np.ndarray:
    return flir_palettes.apply(celsius, low, high, palette)


def draw_scale_bar(image: np.ndarray, low: float, high: float,
                   palette: np.ndarray) -> np.ndarray:
    """Append a vertical colour scale, hot at the top, to the right edge."""
    height = image.shape[0]
    ramp = np.linspace(high, low, height, dtype=np.float32).reshape(height, 1)
    bar = colorize(np.repeat(ramp, 28, axis=1), low, high, palette)
    bar = cv2.copyMakeBorder(bar, 0, 0, 8, 62, cv2.BORDER_CONSTANT, value=(20, 20, 20))
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = int(np.clip(fraction * (height - 1), 10, height - 6))
        value = high - fraction * (high - low)
        cv2.putText(bar, f"{value:5.1f}", (40, y + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (235, 235, 235), 1, cv2.LINE_AA)
    return np.hstack([image, bar])


def label(image: np.ndarray, text: str, origin: tuple[int, int], colour=(255, 255, 255)) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)


def save_capture(outdir: Path, celsius: np.ndarray, counts: np.ndarray,
                 rendered: np.ndarray, camera: FlirA70, ip: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    # Every capture gets its own folder, so one shot is one tidy unit.
    base = outdir / stamp
    base.mkdir(parents=True, exist_ok=True)

    np.save(base / "celsius.npy", celsius)
    np.save(base / "counts.npy", counts)
    # 16-bit TIFF in centi-degrees Celsius, offset so it stays unsigned: any
    # image tool can open it, and value/100 - 100 gives degrees back.
    tiff = np.clip((celsius + 100.0) * 100.0, 0, 65535).astype(np.uint16)
    cv2.imwrite(str(base / "thermal.tiff"), tiff)
    cv2.imwrite(str(base / "thermal.png"), rendered)

    with open(base / "celsius.csv", "w", newline="") as handle:
        csv.writer(handle).writerows(np.round(celsius, 2))

    try:
        (base / "camweb.jpg").write_bytes(flir_a70.fetch_jpeg(ip))
    except Exception as exc:
        print(f"  camera JPEG unavailable: {exc}")

    obj = camera.objects
    cal = camera.calibration
    meta = {
        "timestamp": stamp,
        "ip": ip,
        "min_c": float(celsius.min()),
        "max_c": float(celsius.max()),
        "mean_c": float(celsius.mean()),
        "object_parameters": vars(obj),
        "calibration": vars(cal) if cal else None,
        "housing_c": camera.housing_temperature(),
    }
    (base / "metadata.json").write_text(json.dumps(meta, indent=2))
    return base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", default=None,
                        help="camera address; omit to discover it on the network")
    parser.add_argument("--serial", default=None,
                        help="pick a specific camera by serial when several answer")
    parser.add_argument("--emissivity", type=float, default=0.95)
    parser.add_argument("--reflected", type=float, default=20.0, help="reflected temperature, C")
    parser.add_argument("--atmospheric", type=float, default=20.0, help="atmospheric temperature, C")
    parser.add_argument("--distance", type=float, default=1.0, help="object distance, m")
    parser.add_argument("--humidity", type=float, default=0.5, help="relative humidity, 0..1")
    parser.add_argument("--outdir", default=str(paths.CAPTURES))
    parser.add_argument("--scale", type=float, default=1.5, help="display magnification")
    args = parser.parse_args()

    objects = ObjectParameters(
        emissivity=args.emissivity,
        reflected_c=args.reflected,
        atmospheric_c=args.atmospheric,
        distance_m=args.distance,
        humidity=args.humidity,
    )

    ip = args.ip or flir_a70.find_camera(args.serial)
    camera = FlirA70(ip)
    camera.open()
    print(f"connected to {ip}")
    camera.configure(objects)
    for key, value in camera.status().items():
        print(f"  {key}: {value}")

    outdir = Path(args.outdir)
    window = "FLIR A70 thermography"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    state = {"x": 0, "y": 0}

    def on_mouse(event, x, y, flags, _param):
        state["x"], state["y"] = x, y

    cv2.setMouseCallback(window, on_mouse)

    palette_index = 0
    auto_scale = True
    span_low, span_high = 20.0, 40.0
    frames = 0
    fps = 0.0
    last_tick = time.time()

    camera.start_stream()
    try:
        while True:
            frame = camera.grab(timeout=5.0)
            celsius = camera.to_celsius(frame.counts)
            celsius = np.nan_to_num(celsius, nan=-273.15, posinf=2000.0, neginf=-273.15)

            if auto_scale:
                # Chase the scene gradually. Taking the raw percentiles every
                # frame makes the picture pulse, because they jitter.
                target_low, target_high = np.percentile(celsius, [1, 99.5])
                target_high = max(target_high, target_low + 1.0)
                for target, name in ((target_low, "low"), (target_high, "high")):
                    current = span_low if name == "low" else span_high
                    if abs(target - current) > 0.15:
                        current += 0.08 * (target - current)
                    if name == "low":
                        span_low = current
                    else:
                        span_high = current

            palette_name, palette = PALETTES[palette_index]
            rendered = colorize(celsius, span_low, span_high, palette)
            rendered = cv2.resize(rendered, None, fx=args.scale, fy=args.scale,
                                  interpolation=cv2.INTER_CUBIC)

            hottest = np.unravel_index(int(np.argmax(celsius)), celsius.shape)
            coldest = np.unravel_index(int(np.argmin(celsius)), celsius.shape)
            for (row, col), colour in ((hottest, (255, 255, 255)), (coldest, (255, 160, 0))):
                point = (int(col * args.scale), int(row * args.scale))
                cv2.drawMarker(rendered, point, colour, cv2.MARKER_CROSS, 14, 1)

            display = draw_scale_bar(rendered, span_low, span_high, palette)

            frames += 1
            if time.time() - last_tick >= 1.0:
                fps = frames / (time.time() - last_tick)
                frames, last_tick = 0, time.time()

            label(display, f"min {celsius.min():.1f}C   max {celsius.max():.1f}C   "
                           f"mean {celsius.mean():.1f}C", (10, 20))
            label(display, f"{palette_name}  {'auto' if auto_scale else 'fixed'} "
                           f"{span_low:.1f}-{span_high:.1f}C   {fps:4.1f} fps   "
                           f"e={camera.objects.emissivity:.2f} d={camera.objects.distance_m:.1f}m",
                  (10, 40))

            col = int(state["x"] / args.scale)
            row = int(state["y"] / args.scale)
            if 0 <= row < celsius.shape[0] and 0 <= col < celsius.shape[1]:
                label(display, f"{celsius[row, col]:.1f}C @ ({col},{row})",
                      (10, display.shape[0] - 12), (0, 255, 255))
                cv2.circle(display, (state["x"], state["y"]), 4, (0, 255, 255), 1)

            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key == ord("s"):
                base = save_capture(outdir, celsius, frame.counts, rendered, camera, ip)
                print(f"saved {base}/ "
                      f"(min {celsius.min():.1f}C, max {celsius.max():.1f}C)")
            elif key == ord("p"):
                palette_index = (palette_index + 1) % len(PALETTES)
            elif key == ord("a"):
                auto_scale = not auto_scale
            elif key == ord("["):
                auto_scale = False
                span_low, span_high = span_low - 5.0, span_high - 5.0
            elif key == ord("]"):
                auto_scale = False
                span_low, span_high = span_low + 5.0, span_high + 5.0
            elif key == ord("n"):
                print("running NUC")
                camera.trigger_nuc()
    finally:
        cv2.destroyAllWindows()
        camera.close()
        print("disconnected")


if __name__ == "__main__":
    main()
