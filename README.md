# FLIR A70 thermography

Software for pulling real temperature data off a FLIR A70 thermal camera over
its Ethernet cable.

The camera's own web page gives you a nice picture and nothing else — the JPEG
it hands out is just colours, with no temperatures behind it. This reads the
camera's measurement stream instead, so every pixel you save is a number in
degrees Celsius that you can open in Excel or do maths on later.

Built and tested against A70 serial 89905734, firmware 42.0.0.

---

## Getting started

You need Python installed. If you don't have it, get it from
[python.org](https://www.python.org/downloads/) and tick **"Add Python to
PATH"** on the first screen of the installer — that checkbox matters.

Then:

1. Double-click **`setup.bat`**. It installs the handful of packages this
   needs. You only ever do this once.
2. Plug the camera in and wait maybe twenty seconds for it to boot.
3. Double-click **`run.bat`** and pick a number from the menu.

That's it. Everything below is detail you can read when you need it.

### The menu

| | What it does |
| --- | --- |
| 1 | Live image in your browser. Click the picture to drop a measuring spot, drag to draw a box. |
| 2 | Live image in a plain window. Lighter on the machine than the browser one. |
| 3 | Take one capture and save it. |
| 4 | Take 20 captures, one every half second. |
| 5 | Turn the newest capture into a finished sheet with a temperature scale. |
| 6 | Same, plus a histogram showing how the temperatures are spread. |
| 7 | Put every capture on one sheet, all on the same scale, for comparing. |
| 8 | Tidy old loose capture files into folders. |
| 9 | Copy a colour palette out of the camera. |

---

## If something doesn't work

**"no FLIR camera answered"** — nine times out of ten the cable is out or the
camera is still booting. Check your network adapter has an address starting
`169.254.` (run `ipconfig`). If Windows Firewall ever asked about Python and
you clicked Cancel, that will also do it; allow it on the private network.

**"another application holds the camera's control channel"** — something else
is already talking to the camera. Close any other window running this software.
If one crashed, wait about three seconds and the camera lets go by itself. The
camera's own web page is *not* the problem and can stay open.

**The camera is at a different address every time.** It is, and that's normal.
There's no DHCP server on a direct cable, so the camera picks its own address
and picks a different one whenever it reconnects. The software hunts for it on
every run, so you never have to care. If you'd rather pin it down, give your
Ethernet adapter a fixed address like `192.168.0.10/24` and set a matching one
on the camera under Settings → Network in its web page.

---

## What you get from a capture

Each capture lands in its own folder under `captures/`, named by the time it
was taken:

```
captures/20261203_161921_341/
    celsius.npy      the temperatures, for Python
    celsius.csv      the same numbers, for Excel
    counts.npy       the raw sensor values, before any correction
    thermal.tiff     16-bit image; value / 100 - 100 gives you degrees
    thermal.png      the coloured picture
    camweb.jpg       what the camera's own web page was showing
    metadata.json    the settings used, and the camera's calibration
    analysis.png     the finished sheet, once you've run option 5
```

To read the temperatures back in Python:

```python
import numpy as np
celsius = np.load("captures/20261203_161921_341/celsius.npy")
print(celsius[240, 320])   # the middle pixel
print(celsius.max())
```

---

## Settings that change your readings

These four have to be right **before** you take the shot. They're baked into
the measurement and you can't fix them afterwards.

| Setting | What it means | Default |
| --- | --- | --- |
| Emissivity | How well the surface radiates heat. Dull paint ≈ 0.95, bare shiny metal can be under 0.1 and will read badly wrong. | 0.95 |
| Reflected | Temperature of whatever is reflecting off your target, usually just the room. | 20 °C |
| Distance | How far the camera is from the target. | 1 m |
| Humidity | Relative humidity, as a percentage. | 50 % |

In the browser interface they're the boxes along the bottom. From the command
line they're `--emissivity`, `--reflected`, `--distance`, `--humidity`.

Shiny metal is the one that catches people out. If you must measure it, stick a
patch of matt tape on it and aim at that.

---

## About the colour scale

The colours are spread evenly across whatever temperature range the scale is
set to. By default that range isn't the coldest and hottest pixel in the
picture — it's the 0.5% and 99.5% points, which means the coldest and hottest
half-percent of pixels are allowed to run off the ends.

That sounds fussy but there's a reason. One of the test shots here runs from
21.9 °C to 137.8 °C, except 99.5% of it is below 31.5 °C — it's a wall with a
lamp in the middle. Stretch the colours over the full range and the wall turns
into one flat blue blob while all the detail goes into a lamp that's half a
percent of the image. Trim the ends and you can actually read the wall.

Nothing is lost either way. Pixels past the end of the scale keep their true
value in the saved files; they just run out of colour on screen, and the real
maximum is still printed on the sheet.

If you want the full range anyway, run `tools\analyze.py --full`. To fix the
scale yourself, `--low 20 --high 60`.

---

## Colour palettes

FLIR's palettes live inside the camera and it won't hand them over, so this
works them out by watching: it lines up every pixel of the camera's own JPEG
against the temperature it measured for that same pixel, which tells you what
colour the camera assigns to each point on the scale.

Rainbow is already done. Rendered through it, the output sits within about
3 parts in 255 of the camera's own JPEG — close enough that you can't see the
difference.

To do another one: pick it in the camera's web page, set Colorization to
*linear*, point the camera at something with a decent spread of temperatures,
then use menu option 9.

Palettes that haven't been copied from the camera fall back to a lookalike from
OpenCV. Those are **not** FLIR's colours, and the browser interface puts a `~`
after the name so you can tell.

---

## Two things that will confuse you if nobody says them

**The camera does not send temperatures.** It sends raw sensor counts. The
obvious setting for getting temperatures directly — `TemperatureLinear` — sends
an empty picture on this firmware, every time. So the stream runs in
`Radiometric` and the conversion is done here in software, using the
calibration constants read out of the camera itself. Any guide that tells you
to just set `TemperatureLinear` and read the numbers is going to waste your
afternoon.

**Pixel data and settings disagree about byte order.** Every setting register
on the camera is big-endian; the pixel data is little-endian. Read the pixels
the wrong way round and you get an image that looks almost plausible, with
quietly wrong numbers and strange wrapping where it's hottest.

---

## What's in here

```
run.bat             the menu
setup.bat           one-time install

flir_a70/           the library
    camera.py       talking to the camera, counts to degrees
    palettes.py     colour tables
    paths.py        where things live

tools/              the programs the menu runs
    webui.py        browser interface
    viewer.py       desktop window
    capture.py      take captures
    analyze.py      turn captures into sheets
    extract_palette.py
    tidy_captures.py

palettes/           colour tables copied out of the camera
captures/           everything you've shot
presentation/       slides and PDF
```

You can run any of the tools directly if you'd rather not use the menu, for
example `python tools\capture.py -n 20 --interval 0.5`. Add `--help` to any of
them to see the options.

---

## A note on how this talks to the camera

Most software for these cameras goes through FLIR's Spinnaker SDK and a GenICam
driver, which is a large install and fussy about Python versions. This doesn't.
It speaks the camera's network protocols — GVCP for settings, GVSP for the
image stream — directly over UDP, in plain Python. Nothing to install beyond
the four packages in `requirements.txt`, and it works on Python 3.14, which the
official wheels don't yet.

Default packet size is 1444 bytes, so you don't need jumbo frames configured.
The camera's own web page can stay open while you use this; they don't fight
over the connection.

One caution if you share this on a network: the browser interface listens on
`127.0.0.1` so only your own machine can reach it. You can open it up with
`--bind 0.0.0.0`, but there's no password on it, so only do that on a network
you trust.
