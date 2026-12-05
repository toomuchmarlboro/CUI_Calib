"""Group loose capture files into one folder per capture.

Earlier versions wrote every file flat into `captures/`, so a session looked
like `20261203_155011_086.celsius.npy`, `20261203_155011_086.tiff` and so on
side by side. This moves each set into `captures/<timestamp>/` with the plain
names the current tools use.

    python tidy_captures.py --dry-run     # show what would move, change nothing
    python tidy_captures.py               # do it

Nothing is overwritten: if a destination file already exists the whole capture
is skipped and reported. Pass `--copy` to leave the originals in place.
"""

from __future__ import annotations

import argparse
import re
import shutil
from collections import defaultdict
from pathlib import Path

import sys
from pathlib import Path

# Allow the script to be launched directly, or from a .bat, without the
# repository root being on the import path already.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flir_a70 import paths

# Flat suffix -> the name it takes inside the capture folder.
RENAMES = {
    ".celsius.npy": "celsius.npy",
    ".counts.npy": "counts.npy",
    ".celsius.csv": "celsius.csv",
    ".camweb.jpg": "camweb.jpg",
    ".analysis.png": "analysis.png",
    ".tiff": "thermal.tiff",
    ".png": "thermal.png",
    ".json": "metadata.json",
}

STAMP = re.compile(r"^\d{8}_\d{6}_\d{3}$")


def group(outdir: Path) -> dict[str, dict[str, Path]]:
    """Map each capture timestamp to {destination name: source file}."""
    found: dict[str, dict[str, Path]] = defaultdict(dict)
    for path in sorted(outdir.iterdir()):
        if not path.is_file():
            continue
        # Longest suffix first, so ".celsius.npy" wins over ".npy".
        for suffix in sorted(RENAMES, key=len, reverse=True):
            if path.name.endswith(suffix):
                stamp = path.name[:-len(suffix)]
                if STAMP.match(stamp):
                    found[stamp][RENAMES[suffix]] = path
                break
    return dict(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", default=str(paths.CAPTURES))
    parser.add_argument("--dry-run", action="store_true",
                        help="report the plan without touching anything")
    parser.add_argument("--copy", action="store_true",
                        help="copy instead of move, leaving the flat files alone")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    if not outdir.is_dir():
        raise SystemExit(f"no {outdir} directory here")

    captures = group(outdir)
    if not captures:
        print(f"nothing loose to group in {outdir}")
        return

    verb = "copy" if args.copy else "move"
    moved = skipped = 0
    for stamp, files in sorted(captures.items()):
        folder = outdir / stamp
        clashes = [name for name in files if (folder / name).exists()]
        if clashes:
            print(f"  skip {stamp}: {', '.join(clashes)} already there")
            skipped += 1
            continue

        print(f"  {stamp}/  <- {len(files)} files: {', '.join(sorted(files))}")
        if args.dry_run:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        for name, source in files.items():
            if args.copy:
                shutil.copy2(source, folder / name)
            else:
                shutil.move(str(source), str(folder / name))
        moved += 1

    if args.dry_run:
        print(f"\ndry run: would {verb} {len(captures) - skipped} capture(s), "
              f"skip {skipped}")
    else:
        print(f"\n{verb}d {moved} capture(s), skipped {skipped}")


if __name__ == "__main__":
    main()
