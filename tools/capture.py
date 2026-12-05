"""One-shot thermographic capture from the FLIR A70. No GUI required.

Saves, for every frame, both products asked of it: the radiometric temperature
field and a colorized picture, plus the camera's own web-interface JPEG.

    python capture.py                        # one frame
    python capture.py -n 20 --interval 0.5   # a sequence
    python capture.py --emissivity 0.85 --distance 2.5
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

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

PALETTES = flir_palettes.load_all()


def render(celsius: np.ndarray, palette: str) -> np.ndarray:
    low, high = np.percentile(celsius, [1, 99.5])
    return flir_palettes.apply(celsius, float(low), float(high), PALETTES[palette])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", default=None,
                        help="camera address; omit to discover it on the network")
    parser.add_argument("--serial", default=None,
                        help="pick a specific camera by serial when several answer")
    parser.add_argument("-n", "--frames", type=int, default=1)
    parser.add_argument("--interval", type=float, default=0.0, help="seconds between frames")
    parser.add_argument("--emissivity", type=float, default=0.95)
    parser.add_argument("--reflected", type=float, default=20.0)
    parser.add_argument("--atmospheric", type=float, default=20.0)
    parser.add_argument("--distance", type=float, default=1.0)
    parser.add_argument("--humidity", type=float, default=0.5)
    parser.add_argument("--palette", choices=list(PALETTES),
                        default=next(iter(PALETTES)))
    parser.add_argument("--outdir", default=str(paths.CAPTURES))
    parser.add_argument("--no-csv", action="store_true", help="skip the per-pixel CSV")
    parser.add_argument("--nuc", action="store_true", help="run a NUC before capturing")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ip = args.ip or flir_a70.find_camera(args.serial)
    camera = FlirA70(ip)
    camera.open()
    try:
        camera.configure(ObjectParameters(
            emissivity=args.emissivity,
            reflected_c=args.reflected,
            atmospheric_c=args.atmospheric,
            distance_m=args.distance,
            humidity=args.humidity,
        ))
        if args.nuc:
            camera.trigger_nuc()
            time.sleep(1.5)

        camera.start_stream()
        camera.grab(timeout=5.0)  # discard the first frame, it may be torn

        for index in range(args.frames):
            frame = camera.grab(timeout=5.0)
            celsius = np.nan_to_num(camera.to_celsius(frame.counts),
                                    nan=-273.15, posinf=2000.0, neginf=-273.15)

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            # Every capture gets its own folder, so one shot is one tidy unit.
            base = outdir / stamp
            base.mkdir(parents=True, exist_ok=True)

            np.save(base / "celsius.npy", celsius)
            np.save(base / "counts.npy", frame.counts)

            import cv2
            # 16-bit TIFF in centi-degrees, offset by 100 C so it stays
            # unsigned: value / 100 - 100 recovers degrees Celsius.
            cv2.imwrite(str(base / "thermal.tiff"),
                        np.clip((celsius + 100.0) * 100.0, 0, 65535).astype(np.uint16))
            cv2.imwrite(str(base / "thermal.png"), render(celsius, args.palette))

            if not args.no_csv:
                with open(base / "celsius.csv", "w", newline="") as handle:
                    csv.writer(handle).writerows(np.round(celsius, 2))

            try:
                (base / "camweb.jpg").write_bytes(flir_a70.fetch_jpeg(ip))
            except Exception as exc:
                print(f"  camera JPEG unavailable: {exc}")

            (base / "metadata.json").write_text(json.dumps({
                "timestamp": stamp,
                "ip": ip,
                "block_id": frame.block_id,
                "complete": frame.complete,
                "min_c": float(celsius.min()),
                "max_c": float(celsius.max()),
                "mean_c": float(celsius.mean()),
                "object_parameters": vars(camera.objects),
                "calibration": vars(camera.calibration),
                "housing_c": camera.housing_temperature(),
                "palette": args.palette,
            }, indent=2))

            print(f"[{index + 1}/{args.frames}] {base.name}  "
                  f"min {celsius.min():6.1f}C  max {celsius.max():6.1f}C  "
                  f"mean {celsius.mean():6.1f}C  complete={frame.complete}")

            if args.interval and index + 1 < args.frames:
                time.sleep(args.interval)
    finally:
        camera.close()


if __name__ == "__main__":
    main()
