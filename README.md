# FLIR A70 thermography in Python

A local replacement for the MATLAB Image Acquisition Toolbox workflow, built for
a FLIR A70 reached over PoE Ethernet. It gives you the radiometric temperature
field that the camera's web interface will not export, alongside a colorized
picture and the camera's own JPEG.

Verified against camera `169.254.127.30`, FLIR A70 serial 89905734, firmware
42.0.0.

## Why the web JPEG was not enough

`http://<ip>/snapshot.jpg` returns a plain 640x480 colorized JPEG with no FLIR
APP1 / FFF segment, so it carries no per-pixel temperatures. The radiometric
data is only available on the camera's GigE Vision stream, which is the same
source the MATLAB example uses.

## What this does differently from MATLAB

MATLAB reaches the camera through the GenICam/GenTL adaptor, which needs the
Spinnaker SDK and a GenTL producer installed. This package speaks GVCP and GVSP
directly over UDP, so there is no SDK, no `.cti` producer, and no
`harvesters`/`genicam` wheels to install. It therefore also runs on Python 3.14,
which those wheels do not support yet.

## Install

```
pip install numpy opencv-python requests
```

`opencv-python-headless` will not work for `viewer.py`, because it ships without
GUI support. `capture.py` runs fine either way.

## Finding the camera

The camera is on link-local (APIPA) addressing, so it takes a **different
`169.254.x.x` address every time it reconnects**. Do not hard-code one. Every
script finds the camera itself by GVCP broadcast:

```
python -c "import flir_a70; print(flir_a70.discover())"
```

Pass `--ip` only to override, or `--serial 89905734` when more than one camera
answers. To stop the address moving at all, give the PC's Ethernet adapter a
static address such as `192.168.0.10/24` and set a matching persistent IP on
the camera under its web interface, Settings, Network.

## Use

Browser interface laid out like the camera's own CamWeb, but radiometric
throughout — click to drop measurement spots, drag for boxes:

```
python webui.py
```

Then open <http://127.0.0.1:8070/>. Object parameters, palette, span, NUC and
capture are all live. `SAVE RADIOMETRIC` writes the full capture set below.

Native desktop viewer with a temperature readout under the cursor:

```
python viewer.py --emissivity 0.95 --distance 1.0
```

Keys: `s` save, `p` palette, `a` auto/fixed span, `[` `]` shift the span,
`n` NUC, `q` quit.

One-shot or sequence capture, no GUI needed:

```
python capture.py
python capture.py -n 20 --interval 0.5 --emissivity 0.85 --distance 2.5
```

Each capture gets **its own folder**, `captures/<timestamp>/`:

| File | Contents |
| --- | --- |
| `celsius.npy` | float32 640x480 array of degrees Celsius — the thermographic data |
| `celsius.csv` | the same array as text, for Excel |
| `counts.npy` | uint16 raw radiometric counts, before any correction |
| `thermal.tiff` | 16-bit image, `value / 100 - 100` gives degrees Celsius |
| `thermal.png` | colorized rendering |
| `camweb.jpg` | the camera's own web-interface JPEG |
| `metadata.json` | object parameters, calibration constants, palette, min/max/mean |

Reading a capture back:

```python
import numpy as np
celsius = np.load("captures/20261203_151259_130/celsius.npy")
print(celsius[240, 320], celsius.max())
```

## Palettes

FLIR's palettes live inside the camera and are not exposed over GenICam, so
they are *measured* rather than guessed at. `extract_palette.py` pairs each
pixel of the camera's own JPEG with the temperature we measured independently
for that pixel, which gives colour as a function of position along the colour
scale, and stores the result as a 256-entry table in `palettes/`.

Rainbow is already extracted. Rendering through it differs from the camera's
own JPEG by a mean of 3.1/255 per channel, which is inside JPEG noise.

To add the others, select one in CamWeb with Colorization set to *linear*,
point the camera at something with a wide thermal spread, then:

```
python extract_palette.py --name Iron --frames 40
```

Palettes with no extracted table fall back to the nearest stock OpenCV
colormap. Those are **not** FLIR's colours, and the web UI marks them with a
trailing `~` on the palette button so the difference is visible.

## Post-processing saved captures

`analyze.py` is standalone and never touches the camera, so it runs while
`webui.py` is streaming. It reads the 16-bit TIFF back to temperatures and
draws the map with a labelled colour scale, the hottest and coldest pixels
marked, and the object parameters the capture was taken with.

```
python analyze.py                        # newest capture
python analyze.py 20261203_155011_086    # one capture by timestamp
python analyze.py --hist                 # add a temperature histogram
python analyze.py --all --montage        # every capture, one shared scale
python analyze.py --save-only            # write the PNG, open no window
```

The window is interactive, like the MATLAB example's datatips: hover for a live
temperature readout, click to pin a marker, press `c` to clear the pins.

### How the scale is chosen

The colour mapping is linear in temperature, always. What moves is where the
two endpoints sit. By default they are the 0.5th and 99.5th percentiles of the
scene, not its true min and max, and the title says which you are looking at.

That matters when a small very hot object is in frame. One capture here runs
21.9-137.8 C, but 99.5% of its pixels are below 31.5 C, all of it room
temperature wall. Scaled to the true range the room collapses into one flat
blue and the only visible detail is the lamp; scaled to the percentiles you can
read the wall and the lamp just saturates.

| Switch | Scale |
| --- | --- |
| *(default)* | `p0.5` to `p99.5` |
| `--full` | true min to true max, nothing trimmed |
| `--percentile 2` | `p2` to `p98`, trimming harder |
| `--low 20 --high 60` | exactly those limits |

Other switches: `--palette Iron`, and `--source npy` to read `celsius.npy`
instead of the TIFF, which avoids the TIFF's 0.01 degree quantisation.

Output lands next to the capture as `analysis.png`, or `captures/montage.png`.

## Grouping older captures

Early versions wrote every file flat into `captures/`. To regroup them one
folder per capture, matching what the tools write now:

```
python tidy_captures.py --dry-run    # show the plan, change nothing
python tidy_captures.py              # move them
```

It never overwrites: a capture whose destination files already exist is skipped
and reported. `--copy` leaves the flat originals in place. `analyze.py` reads
both layouts either way.

## Object parameters

These must be right *before* capturing, exactly as in the MATLAB example. They
are written to the camera and also used by the software correction.

| Argument | Meaning | Default |
| --- | --- | --- |
| `--emissivity` | object emissivity, 0..1 | 0.95 |
| `--reflected` | reflected apparent temperature, C | 20.0 |
| `--atmospheric` | atmospheric temperature, C | 20.0 |
| `--distance` | object distance, m | 1.0 |
| `--humidity` | relative humidity as a fraction, not a percent | 0.5 |

## Two findings specific to this camera

**TemperatureLinear streams blank.** Firmware 42.0.0 sends an empty buffer in
both `TemperatureLinear10mK` and `TemperatureLinear100mK`, the modes the MATLAB
example relies on. Only `IRFormat=Radiometric` carries real pixels. So the
camera streams raw counts and `flir_a70.counts_to_celsius` applies the FLIR
radiometric equation in software, using the calibration constants
(`R`, `B`, `F`, `J0`, `J1`, `alpha1/2`, `beta1/2`, `X`) read off the device.
Emissivity, reflection, and atmospheric transmission are all compensated.

**Mixed endianness.** Every GenICam register on this device is big-endian, but
the Mono16 pixel data arrives little-endian. Reading the pixels big-endian
produces an image that looks almost plausible but has wrong values and wraps
around at hot spots.

## Notes

- The camera's web interface can stay open; it does not hold the GigE Vision
  control channel, so both work at once.
- `webui.py` binds to `127.0.0.1` by default, so the page is reachable only
  from this machine. Use `--bind 0.0.0.0` to expose it on the network, bearing
  in mind it has no authentication of any kind.
- The web UI deliberately does not reproduce FLIR's branding. It is a separate
  local client for your camera, and it says so, rather than passing itself off
  as the vendor's page.
- If Windows Firewall prompts for Python's inbound UDP access, allow it on the
  private network, or the stream packets will not arrive.
- Default packet size is 1444 bytes, so jumbo frames are not required. If your
  NIC supports them, raising `packet_size` in `start_stream()` lowers CPU use.
- `flir_a70.discover()` finds A-series cameras on the network by broadcast.
- Auto span is damped (`AUTO_SMOOTHING`, `AUTO_DEADBAND` in `webui.py`). Taking
  the raw 1st/99.5th percentiles every frame makes the picture pulse, because
  those jitter frame to frame; chasing them slowly fixes it. Press `Range` and
  type limits for a completely fixed scale.
