"""Post-process saved thermal captures: temperature map, colour scale, min/max.

Standalone and offline. It never touches the camera, so it runs happily while
webui.py is streaming.

    python analyze.py                          # newest capture
    python analyze.py 20261203_155011_086      # one capture by timestamp
    python analyze.py captures/.../thermal.tiff  # or a file directly
    python analyze.py --all --montage          # every capture as one sheet
    python analyze.py --hist                   # add a temperature histogram
    python analyze.py --save-only              # write the PNG, open no window

The window is interactive: move the pointer for a live temperature readout,
click to pin a marker, press `c` to clear pinned markers.

Reads the 16-bit TIFF by default, which stores centi-degrees Celsius offset by
100 C, so `value / 100 - 100` recovers the temperature. Pass `--source npy` to
read `celsius.npy` instead, which is the same data without that quantisation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

import sys
from pathlib import Path

# Allow the script to be launched directly, or from a .bat, without the
# repository root being on the import path already.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flir_a70 import palettes as flir_palettes
from flir_a70 import paths

TIFF_SCALE = 100.0   # counts per degree
TIFF_OFFSET = 100.0  # degrees added before storing, to keep the value unsigned


def tiff_to_celsius(path: Path) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise SystemExit(f"cannot read {path}")
    if raw.ndim != 2 or raw.dtype != np.uint16:
        raise SystemExit(f"{path.name} is not the 16-bit single-channel TIFF "
                         f"this writes (got {raw.dtype}, {raw.ndim} channels)")
    return raw.astype(np.float32) / TIFF_SCALE - TIFF_OFFSET


def colormap_of(name: str) -> tuple[ListedColormap, str]:
    """A matplotlib colormap built from the camera's own palette table."""
    palettes = flir_palettes.load_all()
    if name not in palettes:
        raise SystemExit(f"unknown palette {name!r}; have {', '.join(palettes)}")
    rgb = np.asarray(palettes[name], dtype=np.float32)[:, ::-1] / 255.0  # BGR to RGB
    return ListedColormap(rgb, name=name), name


class Capture:
    """One saved capture, in either the folder or the older flat layout."""

    def __init__(self, celsius: np.ndarray, name: str, metadata: dict | None):
        self.celsius = celsius
        self.name = name
        self.metadata = metadata or {}

    @property
    def stats(self) -> dict:
        c = self.celsius
        return {"min": float(c.min()), "max": float(c.max()),
                "mean": float(c.mean()), "median": float(np.median(c)),
                "std": float(c.std())}

    @property
    def hottest(self) -> tuple[int, int]:
        return np.unravel_index(int(np.argmax(self.celsius)), self.celsius.shape)

    @property
    def coldest(self) -> tuple[int, int]:
        return np.unravel_index(int(np.argmin(self.celsius)), self.celsius.shape)

    @property
    def outdir(self) -> Path:
        return self._outdir

    @classmethod
    def load(cls, stamp_or_path: Path, source: str) -> "Capture":
        path = Path(stamp_or_path)
        if path.is_file():
            folder, name = path.parent, path.parent.name
            celsius = (tiff_to_celsius(path) if path.suffix.lower() in (".tif", ".tiff")
                       else np.load(path))
            meta = folder / "metadata.json"
            if not meta.exists():
                meta = folder / f"{path.stem.split('.')[0]}.json"
        else:  # a capture directory, or the flat layout's stem
            if path.is_dir():
                folder, name = path, path.name
                tiff, npy = folder / "thermal.tiff", folder / "celsius.npy"
                meta = folder / "metadata.json"
            else:
                folder, name = path.parent, path.name
                tiff = folder / f"{name}.tiff"
                npy = folder / f"{name}.celsius.npy"
                meta = folder / f"{name}.json"
            chosen = npy if source == "npy" else tiff
            if not chosen.exists():
                chosen = tiff if chosen is npy else npy
            if not chosen.exists():
                raise SystemExit(f"no thermal data found for {path}")
            celsius = (tiff_to_celsius(chosen) if chosen.suffix.lower() in (".tif", ".tiff")
                       else np.load(chosen))

        metadata = None
        if meta.exists():
            try:
                metadata = json.loads(meta.read_text())
            except ValueError:
                pass
        capture = cls(np.asarray(celsius, dtype=np.float32), name, metadata)
        capture._outdir = folder
        return capture


def find_captures(outdir: Path) -> list[Path]:
    """Every capture under outdir, newest last, in either layout."""
    folders = [p for p in outdir.iterdir() if p.is_dir() and (p / "thermal.tiff").exists()]
    flat = [outdir / p.name[:-5] for p in outdir.glob("*.tiff")
            if not p.name.startswith("palette_")]
    return sorted(set(folders) | set(flat), key=lambda p: p.name)


def span_of(values: np.ndarray, low: float | None, high: float | None,
            percentile: float, full: bool) -> tuple[float, float, str]:
    """Pick the scale endpoints, and describe how they were chosen.

    The colour mapping is linear in temperature either way; only where the two
    endpoints sit changes. By default the extreme 0.5% at each end is trimmed,
    because a handful of very hot pixels would otherwise compress the whole
    rest of the scene into the bottom of the palette.
    """
    tail = 0.0 if full else max(0.0, min(percentile, 49.0))
    auto_low, auto_high = np.percentile(values, [tail, 100.0 - tail])
    lo = low if low is not None else float(auto_low)
    hi = high if high is not None else float(auto_high)
    hi = max(hi, lo + 0.1)

    if low is not None or high is not None:
        how = "manual" if (low is not None and high is not None) else "part manual"
    elif tail == 0.0:
        how = "full range"
    else:
        how = f"p{tail:g}-p{100 - tail:g}"
    return lo, hi, how


def annotate(axes, capture: Capture, show_extremes: bool) -> None:
    if not show_extremes:
        return
    for (row, col), colour, mark, label in (
        (capture.hottest, "#ffffff", "v", f"max {capture.celsius.max():.1f}°C"),
        (capture.coldest, "#44ddff", "^", f"min {capture.celsius.min():.1f}°C"),
    ):
        axes.plot(col, row, mark, mfc="none", mec=colour, mew=1.6, ms=11)
        axes.annotate(label, (col, row), textcoords="offset points", xytext=(12, 10),
                      color=colour, fontsize=9, fontweight="bold",
                      path_effects=None,
                      bbox=dict(fc="#000000aa", ec=colour, lw=0.6, pad=1.8))


def stat_columns(capture: Capture) -> tuple[list[str], list[str]]:
    s = capture.stats
    return (["min", "max", "mean", "median", "std"],
            [f"{s['min']:.2f} °C", f"{s['max']:.2f} °C", f"{s['mean']:.2f} °C",
             f"{s['median']:.2f} °C", f"{s['std']:.2f} °C"])


def parameter_columns(capture: Capture) -> tuple[list[str], list[str]]:
    headers: list[str] = []
    values: list[str] = []
    params = capture.metadata.get("object_parameters")
    if params:
        headers += ["emissivity", "reflected", "distance", "humidity"]
        values += [f"{params['emissivity']:.2f}", f"{params['reflected_c']:.1f} °C",
                   f"{params['distance_m']:.2f} m", f"{params['humidity'] * 100:.0f} %"]
    if "housing_c" in capture.metadata:
        headers.append("housing")
        values.append(f"{capture.metadata['housing_c']:.1f} °C")
    return headers, values


def draw_table(axes, headers: list[str], values: list[str], title: str) -> None:
    """One compact header/value table on an otherwise blank axes."""
    axes.axis("off")
    if not headers:
        return
    table = axes.table(cellText=[values], colLabels=headers,
                       cellLoc="center", loc="upper center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.55)
    for (row, _col), cell in table.get_celld().items():
        cell.set_edgecolor("#555555")
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("#333333")
            cell.set_text_props(color="#bdbdbd", fontsize=8.5)
        else:
            cell.set_facecolor("#242424")
            cell.set_text_props(color="#e8e8e8", family="monospace",
                                fontweight="bold")
    axes.set_title(title, color="#9a9a9a", fontsize=8.5, loc="left", pad=2)


def plot_single(capture: Capture, args) -> plt.Figure:
    cmap, palette_name = colormap_of(args.palette)
    low, high, how = span_of(capture.celsius, args.low, args.high,
                             args.percentile, args.full)

    # Image on top, readings in tables underneath. Putting them beside the
    # image instead makes the figure far wider than the thermogram needs.
    stat_headers, stat_values = stat_columns(capture)
    param_headers, param_values = parameter_columns(capture)
    table_rows = 1 + (1 if param_headers else 0)

    # Size the figure from the thermogram's own aspect ratio, so the image row
    # is exactly as tall as it needs to be and leaves no dead space.
    height, width = capture.celsius.shape
    image_width_in = 6.2
    image_height_in = image_width_in * height / width
    table_height_in = 0.62
    margin_in, title_in = 0.36, 0.44

    figure_width = (image_width_in + 1.0) * (1.42 if args.hist else 1.0)
    figure_height = (title_in + image_height_in
                     + table_rows * table_height_in + margin_in)
    figure = plt.figure(figsize=(figure_width, figure_height))
    figure.patch.set_facecolor("#1b1b1b")
    grid = figure.add_gridspec(
        1 + table_rows, 2 if args.hist else 1,
        height_ratios=[image_height_in] + [table_height_in] * table_rows,
        width_ratios=[3, 1.15] if args.hist else [1],
        left=0.05, right=0.95,
        top=1 - title_in / figure_height, bottom=margin_in / figure_height,
        hspace=0.22, wspace=0.16)

    axes = figure.add_subplot(grid[0, 0])

    image = axes.imshow(capture.celsius, cmap=cmap, vmin=low, vmax=high,
                        interpolation="nearest")
    axes.set_title(f"{capture.name}   ·   {palette_name}   ·   "
                   f"linear scale {low:.1f}–{high:.1f} °C ({how})",
                   color="#e8e8e8", fontsize=10)
    axes.set_xticks([]); axes.set_yticks([])
    annotate(axes, capture, not args.no_extremes)

    bar = figure.colorbar(image, ax=axes, fraction=0.046, pad=0.02)
    bar.set_label("°C", color="#e8e8e8")
    bar.ax.yaxis.set_tick_params(color="#e8e8e8")
    plt.setp(plt.getp(bar.ax.axes, "yticklabels"), color="#e8e8e8")

    span = slice(None) if args.hist else 0
    draw_table(figure.add_subplot(grid[1, span]),
               stat_headers, stat_values, "temperature")
    if param_headers:
        draw_table(figure.add_subplot(grid[2, span]),
                   param_headers, param_values, "object parameters")

    if args.hist:
        hist_axes = figure.add_subplot(grid[0, 1])
        hist_axes.set_facecolor("#242424")
        counts, edges = np.histogram(capture.celsius, bins=120, range=(low, high))
        centres = (edges[:-1] + edges[1:]) / 2
        hist_axes.barh(centres, counts, height=(edges[1] - edges[0]),
                       color=cmap((centres - low) / max(high - low, 1e-6)))
        hist_axes.set_ylim(low, high)
        hist_axes.set_xlabel("pixels", color="#e8e8e8", fontsize=9)
        hist_axes.set_title("distribution", color="#e8e8e8", fontsize=10)
        hist_axes.tick_params(colors="#9a9a9a", labelsize=8)
        for spine in hist_axes.spines.values():
            spine.set_color("#444444")

    _attach_readout(figure, axes, capture)
    return figure


def _attach_readout(figure, axes, capture: Capture) -> None:
    """Hover for a live temperature, click to pin it, `c` to clear."""
    readout = axes.text(0.01, 0.985, "", transform=axes.transAxes, va="top",
                        color="#00ffd0", fontsize=10, family="monospace",
                        bbox=dict(fc="#000000bb", ec="#00ffd0", lw=0.6, pad=2.5))
    pinned: list = []

    def value_at(event):
        if event.inaxes is not axes or event.xdata is None:
            return None
        col, row = int(round(event.xdata)), int(round(event.ydata))
        height, width = capture.celsius.shape
        if not (0 <= row < height and 0 <= col < width):
            return None
        return col, row, float(capture.celsius[row, col])

    def on_move(event):
        hit = value_at(event)
        readout.set_text("" if hit is None
                         else f"{hit[2]:.1f} °C  ({hit[0]},{hit[1]})")
        figure.canvas.draw_idle()

    def on_click(event):
        hit = value_at(event)
        if hit is None:
            return
        col, row, value = hit
        marker, = axes.plot(col, row, "o", mfc="none", mec="#00ffd0", mew=1.5, ms=9)
        text = axes.annotate(f"{value:.1f}°C", (col, row), textcoords="offset points",
                             xytext=(10, -12), color="#00ffd0", fontsize=9,
                             bbox=dict(fc="#000000aa", ec="#00ffd0", lw=0.6, pad=1.6))
        pinned.extend([marker, text])
        figure.canvas.draw_idle()

    def on_key(event):
        if event.key == "c":
            while pinned:
                pinned.pop().remove()
            figure.canvas.draw_idle()

    figure.canvas.mpl_connect("motion_notify_event", on_move)
    figure.canvas.mpl_connect("button_press_event", on_click)
    figure.canvas.mpl_connect("key_press_event", on_key)


def plot_montage(captures: list[Capture], args) -> plt.Figure:
    cmap, palette_name = colormap_of(args.palette)
    stacked = np.concatenate([c.celsius.ravel() for c in captures])
    low, high, how = span_of(stacked, args.low, args.high,
                             args.percentile, args.full)

    columns = args.columns or int(np.ceil(np.sqrt(len(captures))))
    rows = int(np.ceil(len(captures) / columns))
    figure, grid = plt.subplots(rows, columns,
                                figsize=(2.9 * columns, 2.5 * rows),
                                squeeze=False)
    figure.patch.set_facecolor("#1b1b1b")

    image = None
    for index, axes in enumerate(grid.ravel()):
        axes.set_xticks([]); axes.set_yticks([])
        if index >= len(captures):
            axes.axis("off")
            continue
        capture = captures[index]
        image = axes.imshow(capture.celsius, cmap=cmap, vmin=low, vmax=high,
                            interpolation="nearest")
        axes.set_title(f"{capture.name}\n{capture.celsius.min():.1f} – "
                       f"{capture.celsius.max():.1f} °C",
                       color="#e8e8e8", fontsize=7.5, pad=7)

    figure.suptitle(f"{len(captures)} captures · {palette_name} · "
                    f"common linear scale {low:.1f}–{high:.1f} °C ({how})",
                    color="#e8e8e8", fontsize=11)
    if image is not None:
        bar = figure.colorbar(image, ax=grid.ravel().tolist(),
                              fraction=0.025, pad=0.015)
        bar.set_label("°C", color="#e8e8e8")
        plt.setp(plt.getp(bar.ax.axes, "yticklabels"), color="#e8e8e8")
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", nargs="?", default=None,
                        help="capture timestamp, folder or file; newest if omitted")
    parser.add_argument("--outdir", default=str(paths.CAPTURES))
    parser.add_argument("--all", action="store_true", help="process every capture")
    parser.add_argument("--montage", action="store_true",
                        help="lay all the captures out on one sheet, one shared scale")
    parser.add_argument("--columns", type=int, default=None)
    parser.add_argument("--source", choices=["tiff", "npy"], default="tiff")
    parser.add_argument("--palette", default="Rainbow")
    parser.add_argument("--low", type=float, default=None, help="scale minimum, °C")
    parser.add_argument("--high", type=float, default=None, help="scale maximum, °C")
    parser.add_argument("--percentile", type=float, default=0.5,
                        help="tail percent trimmed when choosing the scale")
    parser.add_argument("--full", action="store_true",
                        help="span the true min to max, trimming nothing")
    parser.add_argument("--hist", action="store_true", help="add a histogram panel")
    parser.add_argument("--no-extremes", action="store_true",
                        help="do not mark the hottest and coldest pixels")
    parser.add_argument("--save-only", action="store_true",
                        help="write the PNG without opening a window")
    parser.add_argument("--dpi", type=int, default=140)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    if not outdir.exists():
        raise SystemExit(f"no {outdir} directory here")

    if args.target:
        target = Path(args.target)
        targets = [target if (target.exists() or target.parent != Path("."))
                   else outdir / args.target]
    else:
        found = find_captures(outdir)
        if not found:
            raise SystemExit(f"no captures found in {outdir}")
        targets = found if (args.all or args.montage) else [found[-1]]

    captures = [Capture.load(t, args.source) for t in targets]
    print(f"loaded {len(captures)} capture(s) from {args.source}")

    if args.montage:
        figure = plot_montage(captures, args)
        output = outdir / "montage.png"
        figure.savefig(output, dpi=args.dpi, facecolor=figure.get_facecolor())
        print(f"  montage  min {min(c.celsius.min() for c in captures):.1f} C  "
              f"max {max(c.celsius.max() for c in captures):.1f} C")
        print(f"saved {output}")
    else:
        for capture in captures:
            figure = plot_single(capture, args)
            output = capture.outdir / (
                "analysis.png" if (capture.outdir / "thermal.tiff").exists()
                else f"{capture.name}.analysis.png")
            figure.savefig(output, dpi=args.dpi, facecolor=figure.get_facecolor())
            s = capture.stats
            print(f"  {capture.name}  min {s['min']:7.2f}  max {s['max']:7.2f}  "
                  f"mean {s['mean']:7.2f}  std {s['std']:6.2f} C")
            print(f"    saved {output}")
            if args.save_only and len(captures) > 1:
                plt.close(figure)

    if args.save_only:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
