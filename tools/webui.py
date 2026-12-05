"""Local web interface for the FLIR A70, laid out like the camera's own CamWeb.

Unlike CamWeb, every frame here is radiometric: each pixel is a real
temperature, measurement spots and boxes read live, and a capture saves the
whole temperature field, not just a picture.

    python webui.py                 # discovers the camera, serves on :8070
    python webui.py --port 9000 --ip 169.254.52.144

Then open http://127.0.0.1:8070/ in a browser.

Only the standard library plus numpy and OpenCV are used; no web framework.
"""

from __future__ import annotations

import argparse
import csv
import json
import socketserver
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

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

PALETTES = flir_palettes.load_all()
EXTRACTED = flir_palettes.extracted_names()


class Station:
    """Owns the camera, the newest frame, and the measurement list."""

    def __init__(self, ip: str, objects: ObjectParameters, outdir: Path):
        self.camera = FlirA70(ip)
        self.ip = ip
        self.outdir = outdir
        self.lock = threading.Lock()

        self.celsius: np.ndarray | None = None
        self.counts: np.ndarray | None = None
        self.jpeg: bytes | None = None
        self.frame_event = threading.Event()

        self.palette = next(iter(PALETTES))
        self.auto_scale = True
        self.span_low = 20.0
        self.span_high = 40.0
        # Damped span used while auto scaling, so the picture does not pulse.
        self.auto_low: float | None = None
        self.auto_high: float | None = None
        self.measurements: list[dict] = []
        self.next_id = 1
        self.fps = 0.0
        self.notification = "ready"
        self.housing_c = 0.0
        self._running = False
        self._worker: threading.Thread | None = None

        self.camera.open()
        self.camera.configure(objects)
        self.housing_c = self.camera.housing_temperature()

    # -- acquisition -------------------------------------------------------

    def start(self) -> None:
        self.camera.start_stream()
        self._running = True
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._running = False
        if self._worker is not None:
            self._worker.join(timeout=3.0)
        self.camera.close()

    def _loop(self) -> None:
        frames, tick = 0, time.time()
        housing_tick = 0.0
        while self._running:
            try:
                frame = self.camera.grab(timeout=5.0)
            except Exception as exc:
                self.notification = f"stream error: {exc}"
                time.sleep(0.5)
                continue

            celsius = np.nan_to_num(self.camera.to_celsius(frame.counts),
                                    nan=-273.15, posinf=2000.0, neginf=-273.15)
            rendered = self.render(celsius, advance=True)
            ok, buffer = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 85])

            with self.lock:
                self.celsius = celsius
                self.counts = frame.counts
                if ok:
                    self.jpeg = buffer.tobytes()
            self.frame_event.set()
            self.frame_event.clear()

            frames += 1
            if time.time() - tick >= 1.0:
                self.fps = frames / (time.time() - tick)
                frames, tick = 0, time.time()
            # The housing sensor is a control-channel read, so poll it rarely
            # rather than once per frame.
            if time.time() - housing_tick > 10.0:
                housing_tick = time.time()
                try:
                    self.housing_c = self.camera.housing_temperature()
                except Exception:
                    pass

    # -- rendering ---------------------------------------------------------

    # How fast the auto span chases the scene. Low values trade response for
    # a steady picture; recomputing it outright every frame is what made the
    # image flicker, because the 1st/99.5th percentiles jitter frame to frame.
    AUTO_SMOOTHING = 0.08
    AUTO_DEADBAND = 0.15  # degrees; ignore wobble smaller than this

    def scale_span(self, celsius: np.ndarray, advance: bool = False) -> tuple[float, float]:
        if not self.auto_scale:
            return self.span_low, self.span_high

        target_low, target_high = np.percentile(celsius, [1.0, 99.5])
        target_high = float(max(target_high, target_low + 1.0))
        target_low = float(target_low)

        if self.auto_low is None or self.auto_high is None:
            self.auto_low, self.auto_high = target_low, target_high
        elif advance:
            for attr, target in (("auto_low", target_low), ("auto_high", target_high)):
                current = getattr(self, attr)
                if abs(target - current) > self.AUTO_DEADBAND:
                    setattr(self, attr, current + self.AUTO_SMOOTHING * (target - current))
        return self.auto_low, self.auto_high

    def render(self, celsius: np.ndarray, advance: bool = False) -> np.ndarray:
        low, high = self.scale_span(celsius, advance=advance)
        return flir_palettes.apply(celsius, low, high, PALETTES[self.palette])

    # -- measurements ------------------------------------------------------

    def measure(self, celsius: np.ndarray) -> list[dict]:
        height, width = celsius.shape
        results = []
        for item in self.measurements:
            if item["kind"] == "spot":
                x = int(np.clip(item["x"], 0, width - 1))
                y = int(np.clip(item["y"], 0, height - 1))
                value = float(celsius[y, x])
                results.append({**item, "value": value, "min": value,
                                "max": value, "avg": value})
            else:
                x1 = int(np.clip(min(item["x"], item["x2"]), 0, width - 1))
                x2 = int(np.clip(max(item["x"], item["x2"]), 0, width - 1))
                y1 = int(np.clip(min(item["y"], item["y2"]), 0, height - 1))
                y2 = int(np.clip(max(item["y"], item["y2"]), 0, height - 1))
                patch = celsius[y1:y2 + 1, x1:x2 + 1]
                if patch.size == 0:
                    continue
                results.append({**item, "value": float(patch.max()),
                                "min": float(patch.min()), "max": float(patch.max()),
                                "avg": float(patch.mean())})
        return results

    # -- capture -----------------------------------------------------------

    def capture(self, want_csv: bool = True) -> dict:
        with self.lock:
            celsius = None if self.celsius is None else self.celsius.copy()
            counts = None if self.counts is None else self.counts.copy()
        if celsius is None or counts is None:
            raise RuntimeError("no frame yet")

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        # Every capture gets its own folder, so one shot is one tidy unit.
        base = self.outdir / stamp
        base.mkdir(parents=True, exist_ok=True)

        np.save(base / "celsius.npy", celsius)
        np.save(base / "counts.npy", counts)
        cv2.imwrite(str(base / "thermal.tiff"),
                    np.clip((celsius + 100.0) * 100.0, 0, 65535).astype(np.uint16))
        cv2.imwrite(str(base / "thermal.png"), self.render(celsius))
        if want_csv:
            with open(base / "celsius.csv", "w", newline="") as handle:
                csv.writer(handle).writerows(np.round(celsius, 2))
        try:
            (base / "camweb.jpg").write_bytes(flir_a70.fetch_jpeg(self.ip))
        except Exception:
            pass

        (base / "metadata.json").write_text(json.dumps({
            "timestamp": stamp,
            "ip": self.ip,
            "min_c": float(celsius.min()),
            "max_c": float(celsius.max()),
            "mean_c": float(celsius.mean()),
            "object_parameters": vars(self.camera.objects),
            "calibration": vars(self.camera.calibration),
            "measurements": self.measure(celsius),
            "housing_c": self.housing_c,
            "palette": self.palette,
        }, indent=2))

        self.notification = f'capture "{stamp}" saved'
        return {"name": stamp, "min_c": float(celsius.min()), "max_c": float(celsius.max())}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>A70 Local Thermography</title>
<style>
:root{
  --bg:#141414; --panel:#242424; --panel2:#2c2c2c; --line:#3a3a3a;
  --text:#e8e8e8; --dim:#9a9a9a; --accent:#5aa9e6; --chip:#d8d8d8;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
     font:13px/1.4 "Segoe UI",Roboto,Helvetica,Arial,sans-serif;overflow:hidden}
header{display:flex;align-items:center;gap:28px;height:52px;padding:0 18px;
       background:#0d0d0d;border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:9px;font-size:17px;letter-spacing:.3px}
.brand .mark{width:17px;height:17px;background:var(--text);
             clip-path:polygon(50% 0,100% 50%,50% 100%,0 50%)}
.brand b{font-weight:700}
nav{display:flex;gap:26px;margin-left:10px}
nav a{color:var(--dim);text-decoration:none;font-size:12.5px;letter-spacing:1.1px;
      padding:17px 2px;border-bottom:2px solid transparent}
nav a.on{color:var(--text);border-bottom-color:var(--text)}
.who{margin-left:auto;text-align:right;font-size:12px}
.who .dim{color:var(--dim);font-size:10.5px;letter-spacing:1px}

.shell{display:flex;height:calc(100vh - 52px)}
.rail{width:46px;background:#0d0d0d;border-right:1px solid var(--line);
      display:flex;flex-direction:column;align-items:center;padding-top:14px;gap:30px}
.rail div{writing-mode:vertical-rl;transform:rotate(180deg);color:var(--dim);
          font-size:11px;cursor:default;white-space:nowrap}

main{flex:1;display:flex;min-width:0}
.stagewrap{flex:1;display:flex;flex-direction:column;min-width:0;padding:14px}
.stagerow{display:flex;gap:12px;flex:1;min-height:0}
.stage{position:relative;background:#000;align-self:flex-start;line-height:0}
#view{display:block;max-width:100%;height:auto;cursor:crosshair}
#overlay{position:absolute;inset:0;width:100%;height:100%}
.wm{position:absolute;right:10px;bottom:6px;color:#fff;opacity:.85;
    font-size:19px;letter-spacing:1px;line-height:1;pointer-events:none}

.coltools{width:92px;display:flex;flex-direction:column;align-items:center;gap:6px}
.coltools .cap{color:var(--dim);font-size:11px;margin-bottom:2px}
.btn{width:76px;padding:5px 0;text-align:center;background:var(--panel2);
     border:1px solid var(--line);color:var(--text);font-size:12px;cursor:pointer}
.btn:hover{border-color:var(--accent)}
.btn.on{background:#3b3b3b;border-color:var(--accent)}
.tempbox{width:76px;padding:5px 0;text-align:center;background:var(--chip);
         color:#111;font-size:12.5px;border:none}
.bar{width:26px;flex:1;min-height:120px;border:1px solid var(--line)}
.barlabels{display:flex;flex-direction:column;justify-content:space-between;
           font-size:10px;color:var(--dim);height:100%}

.side{width:330px;background:var(--panel);border-left:1px solid var(--line);
      display:flex;flex-direction:column;overflow:auto}
.sect{border-bottom:1px solid var(--line)}
.secth{padding:10px 14px;font-size:12.5px;display:flex;justify-content:space-between;
        align-items:center;color:var(--text)}
.secth span{color:var(--dim);font-size:11px}
.cols{display:flex;padding:0 14px 6px;font-size:10.5px;color:var(--dim);gap:8px}
.cols i{font-style:normal}
.cols i:nth-child(1){flex:1}
.cols i:nth-child(2),.cols i:nth-child(3),.cols i:nth-child(4){width:48px;text-align:right}
.row{display:flex;align-items:center;gap:8px;padding:6px 14px;font-size:12px;
     border-top:1px solid #333}
.row .nm{flex:1;display:flex;align-items:center;gap:7px;overflow:hidden;
         text-overflow:ellipsis;white-space:nowrap}
.row .sw{width:9px;height:9px;border-radius:2px;flex:none}
.row b{width:48px;text-align:right;font-weight:600}
.row s{width:48px;text-align:right;text-decoration:none;color:var(--dim)}
.row .x{width:18px;text-align:center;color:var(--dim);cursor:pointer}
.row .x:hover{color:#ff6b6b}
.empty{padding:10px 14px;color:var(--dim);font-size:11.5px}
.pair{display:flex;gap:8px;padding:10px 14px}
.pair .btn{flex:1;width:auto}

footer{display:flex;align-items:flex-end;gap:16px;padding:8px 14px 0;
        border-top:1px solid var(--line);background:var(--bg)}
.status{font-size:11.5px;color:var(--dim);line-height:1.7;flex:1}
.status b{color:var(--text);font-weight:600}
.params{display:flex;gap:8px}
.param{width:86px;text-align:center}
.param input{width:100%;padding:5px 0;text-align:center;background:var(--chip);
             color:#111;border:1px solid transparent;font-size:12.5px}
.param input:focus{outline:none;border-color:var(--accent)}
.param label{display:block;color:var(--dim);font-size:10.5px;margin-top:3px}
.tool{display:flex;gap:6px;padding:8px 14px}
.tool .btn{width:auto;flex:1;padding:5px 8px}
</style></head><body>

<header>
  <div class="brand"><div class="mark"></div><b>A70</b> Local</div>
  <nav><a class="on" href="#">CAMERA</a><a href="#">MEASUREMENTS</a>
       <a href="#">SETTINGS</a><a href="#">LIBRARY</a></nav>
  <div class="who"><div>radiometric</div><div class="dim" id="ipline">-</div></div>
</header>

<div class="shell">
  <div class="rail">
    <div>Measurement tools</div><div>Presentation modes</div>
    <div>Lens operations</div><div>Tools</div><div>View modes</div>
  </div>

  <main>
    <div class="stagewrap">
      <div class="stagerow">
        <div class="stage" id="stage">
          <img id="view" src="/stream.mjpg" alt="thermal stream">
          <svg id="overlay" viewBox="0 0 640 480" preserveAspectRatio="none"></svg>
          <div class="wm">FLIR A70</div>
        </div>

        <div class="coltools">
          <div class="cap">Colorization</div>
          <div class="btn" id="palbtn">Iron</div>
          <div class="btn" id="rangebtn">Range</div>
          <div class="btn" id="autobtn">AUTO</div>
          <input class="tempbox" id="hi" value="-">
          <div style="display:flex;gap:5px;flex:1;width:76px;min-height:120px">
            <div class="bar" id="bar"></div>
            <div class="barlabels"><span id="l0"></span><span id="l1"></span>
              <span id="l2"></span><span id="l3"></span><span id="l4"></span></div>
          </div>
          <input class="tempbox" id="lo" value="-">
        </div>
      </div>

      <footer>
        <div class="status">
          Active alarms: <b>0</b><br>
          Active tool: <b id="tool">SPOT</b><br>
          Notification: <b id="note">ready</b>
        </div>
        <div class="params">
          <div class="param"><input id="emissivity" value="0.95"><label>Emissivity</label></div>
          <div class="param"><input id="reflected" value="20.0"><label>Reflected °C</label></div>
          <div class="param"><input id="distance" value="1.00"><label>Distance m</label></div>
          <div class="param"><input id="humidity" value="50"><label>Humidity %</label></div>
          <div class="param"><input id="atmospheric" value="20.0"><label>Atmospheric °C</label></div>
          <div class="param"><div class="btn" id="resetbtn" style="width:86px">RESET</div>
            <label>Default</label></div>
        </div>
      </footer>
    </div>

    <div class="side">
      <div class="sect">
        <div class="secth">Measurements <span id="frameinfo">-</span></div>
        <div class="tool">
          <div class="btn on" id="spottool">Spot</div>
          <div class="btn" id="boxtool">Box</div>
          <div class="btn" id="clrtool">Clear</div>
        </div>
        <div class="cols"><i>Active measurements</i><i>min</i><i>avg</i><i>max</i></div>
        <div id="mlist"><div class="empty">Click the image to add a spot. Drag for a box.</div></div>
        <div class="row"><div class="nm">Scene min / max</div>
          <b id="scmin">-</b><s id="scmean">-</s><b id="scmax">-</b><div class="x"></div></div>
        <div class="row"><div class="nm">Internal temperature</div>
          <b id="housing">-</b><s></s><b></b><div class="x"></div></div>
      </div>

      <div class="sect">
        <div class="secth">Capture</div>
        <div class="pair">
          <div class="btn" id="capbtn">SAVE RADIOMETRIC</div>
          <div class="btn" id="nucbtn">NUC</div>
        </div>
        <div class="empty" id="caplog">Saves .npy, .csv, 16-bit .tiff, .png and the
          camera JPEG into the captures folder.</div>
      </div>

      <div class="sect">
        <div class="secth">Presets</div>
        <div class="pair"><div class="btn" id="loadbtn">LOAD CONFIG</div>
          <div class="btn" id="savebtn">SAVE CONFIG</div></div>
      </div>
    </div>
  </main>
</div>

<script>
const $ = id => document.getElementById(id);
const PALETTES = %%PALETTES%%;
let state = {}, tool = "spot", palIndex = 0, drag = null;

function post(path, body){
  return fetch(path, {method:"POST", headers:{"Content-Type":"application/json"},
                      body: JSON.stringify(body||{})}).then(r => r.json());
}

// Map a mouse event onto sensor pixel coordinates (the image is 640x480).
function pixelOf(ev){
  const r = $("view").getBoundingClientRect();
  return {x: Math.round((ev.clientX - r.left) / r.width * 640),
          y: Math.round((ev.clientY - r.top) / r.height * 480)};
}

$("view").addEventListener("mousedown", ev => {
  const p = pixelOf(ev);
  if(tool === "box") drag = p; else post("/api/measure", {add:"spot", x:p.x, y:p.y});
});
$("view").addEventListener("mouseup", ev => {
  if(tool === "box" && drag){
    const p = pixelOf(ev);
    if(Math.abs(p.x-drag.x) > 4 && Math.abs(p.y-drag.y) > 4)
      post("/api/measure", {add:"box", x:drag.x, y:drag.y, x2:p.x, y2:p.y});
    drag = null;
  }
});
$("view").addEventListener("mousemove", ev => {
  const p = pixelOf(ev);
  if(state.celsius_at) return;
  $("tool").textContent = tool.toUpperCase() + "  (" + p.x + "," + p.y + ")";
});

$("spottool").onclick = () => {tool="spot"; $("spottool").classList.add("on");
                               $("boxtool").classList.remove("on");};
$("boxtool").onclick  = () => {tool="box";  $("boxtool").classList.add("on");
                               $("spottool").classList.remove("on");};
$("clrtool").onclick  = () => post("/api/measure", {clear:true});

$("palbtn").onclick = () => {
  const at = PALETTES.indexOf(state.palette);
  post("/api/view", {palette: PALETTES[(at + 1) % PALETTES.length]});
};
$("autobtn").onclick  = () => post("/api/view", {auto: true});
$("rangebtn").onclick = () => post("/api/view", {auto: false});

function commitSpan(){
  post("/api/view", {auto:false, low: parseFloat($("lo").value),
                                 high: parseFloat($("hi").value)});
}
$("lo").addEventListener("change", commitSpan);
$("hi").addEventListener("change", commitSpan);

const FIELDS = ["emissivity","reflected","distance","humidity","atmospheric"];
FIELDS.forEach(f => $(f).addEventListener("change", () => {
  post("/api/params", {
    emissivity:   parseFloat($("emissivity").value),
    reflected_c:  parseFloat($("reflected").value),
    distance_m:   parseFloat($("distance").value),
    humidity:     parseFloat($("humidity").value) / 100,
    atmospheric_c:parseFloat($("atmospheric").value),
  });
}));
$("resetbtn").onclick = () => post("/api/params", {reset:true}).then(fillParams);

$("capbtn").onclick = () => post("/api/capture").then(r => {
  $("caplog").textContent = r.error ? r.error
    : `saved ${r.name}  (min ${r.min_c.toFixed(1)}C, max ${r.max_c.toFixed(1)}C)`;
});
$("nucbtn").onclick  = () => post("/api/nuc");
$("savebtn").onclick = () => post("/api/config", {save:true})
  .then(r => $("caplog").textContent = "config saved to " + r.path);
$("loadbtn").onclick = () => post("/api/config", {load:true}).then(() => poll());

let paramsDirty = false;
function fillParams(s){
  if(document.activeElement && FIELDS.includes(document.activeElement.id)) return;
  const p = (s || state).params; if(!p) return;
  $("emissivity").value  = p.emissivity.toFixed(2);
  $("reflected").value   = p.reflected_c.toFixed(1);
  $("distance").value    = p.distance_m.toFixed(2);
  $("humidity").value    = Math.round(p.humidity * 100);
  $("atmospheric").value = p.atmospheric_c.toFixed(1);
}

function drawOverlay(){
  const svg = $("overlay");
  svg.innerHTML = (state.measurements || []).map(m => {
    if(m.kind === "spot")
      return `<g><circle cx="${m.x}" cy="${m.y}" r="7" fill="none"
                 stroke="${m.colour}" stroke-width="2"/>
              <text x="${m.x+11}" y="${m.y-7}" fill="${m.colour}" font-size="15"
                 stroke="#000" stroke-width="3" paint-order="stroke"
                 >${m.value.toFixed(1)}</text></g>`;
    const x = Math.min(m.x, m.x2), y = Math.min(m.y, m.y2);
    const w = Math.abs(m.x2 - m.x), h = Math.abs(m.y2 - m.y);
    return `<g><rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none"
               stroke="${m.colour}" stroke-width="2"/>
            <text x="${x+3}" y="${y-5}" fill="${m.colour}" font-size="15"
               stroke="#000" stroke-width="3" paint-order="stroke"
               >${m.max.toFixed(1)}</text></g>`;
  }).join("");
}

function drawList(){
  const list = state.measurements || [];
  $("mlist").innerHTML = list.length ? list.map(m => `
    <div class="row">
      <div class="nm"><span class="sw" style="background:${m.colour}"></span>
        ${m.kind === "spot" ? "Sp" : "Bx"}${m.id}</div>
      <b>${m.min.toFixed(1)}</b><s>${m.avg.toFixed(1)}</s><b>${m.max.toFixed(1)}</b>
      <div class="x" onclick="removeM(${m.id})">×</div>
    </div>`).join("")
    : `<div class="empty">Click the image to add a spot. Drag for a box.</div>`;
}
function removeM(id){ post("/api/measure", {remove:id}); }

function drawBar(){
  const stops = PALETTE_CSS[state.palette] || PALETTE_CSS.Iron;
  $("bar").style.background = `linear-gradient(to top, ${stops})`;
  const lo = state.span_low, hi = state.span_high;
  for(let i = 0; i < 5; i++)
    $("l" + i).textContent = (hi - (hi - lo) * i / 4).toFixed(1);
  if(document.activeElement !== $("lo")) $("lo").value = lo.toFixed(1);
  if(document.activeElement !== $("hi")) $("hi").value = hi.toFixed(1);
  $("autobtn").classList.toggle("on", state.auto);
  $("rangebtn").classList.toggle("on", !state.auto);
  // "~" marks a palette that is a stock colormap stand-in rather than one
  // measured off the camera with extract_palette.py.
  $("palbtn").textContent = state.palette + (state.palette_extracted ? "" : " ~");
}

// Gradient stops sampled from the same lookup tables the server renders with,
// so the scale bar and the image cannot drift apart.
const PALETTE_CSS = %%PALETTE_CSS%%;

function poll(){
  fetch("/api/state").then(r => r.json()).then(s => {
    state = s;
    $("scmin").textContent  = s.min_c.toFixed(1);
    $("scmax").textContent  = s.max_c.toFixed(1);
    $("scmean").textContent = s.mean_c.toFixed(1);
    $("housing").textContent = s.housing_c.toFixed(1);
    $("note").textContent = s.notification;
    $("ipline").textContent = s.ip + "  ·  " + s.fps.toFixed(1) + " fps";
    $("frameinfo").textContent = s.fps.toFixed(1) + " fps";
    fillParams(s); drawBar(); drawOverlay(); drawList();
  }).catch(() => {}).finally(() => setTimeout(poll, 250));
}
poll();
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    station: Station
    palette_names = list(PALETTES)

    def log_message(self, *_args) -> None:  # keep the console readable
        pass

    # -- helpers -----------------------------------------------------------

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict, status: int = 200) -> None:
        self._send(json.dumps(payload).encode(), "application/json", status)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return {}

    # -- routes ------------------------------------------------------------

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        station = self.station

        if path == "/":
            stops = {name: flir_palettes.css_stops(lut) for name, lut in PALETTES.items()}
            page = (PAGE.replace("%%PALETTES%%", json.dumps(self.palette_names))
                        .replace("%%PALETTE_CSS%%", json.dumps(stops)))
            self._send(page.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/stream.mjpg":
            self._stream()
        elif path == "/snapshot.jpg":
            with station.lock:
                jpeg = station.jpeg
            if jpeg is None:
                self._json({"error": "no frame yet"}, 503)
            else:
                self._send(jpeg, "image/jpeg")
        elif path == "/api/state":
            self._json(self._state())
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        station = self.station
        body = self._body()

        if path == "/api/params":
            objects = station.camera.objects
            if body.get("reset"):
                objects = ObjectParameters()
            else:
                for field in ("emissivity", "reflected_c", "atmospheric_c",
                              "distance_m", "humidity"):
                    if field in body and body[field] is not None:
                        try:
                            setattr(objects, field, float(body[field]))
                        except (TypeError, ValueError):
                            pass
            station.camera.configure(objects)
            station.notification = "object parameters applied"
            self._json(self._state())

        elif path == "/api/view":
            if "palette" in body and body["palette"] in PALETTES:
                station.palette = body["palette"]
            if "auto" in body:
                station.auto_scale = bool(body["auto"])
            for key, attr in (("low", "span_low"), ("high", "span_high")):
                if key in body:
                    try:
                        setattr(station, attr, float(body[key]))
                    except (TypeError, ValueError):
                        pass
            if station.span_high <= station.span_low:
                station.span_high = station.span_low + 1.0
            self._json(self._state())

        elif path == "/api/measure":
            self._measure(body)
            self._json(self._state())

        elif path == "/api/capture":
            try:
                self._json(station.capture())
            except Exception as exc:
                self._json({"error": str(exc)}, 503)

        elif path == "/api/nuc":
            try:
                station.camera.trigger_nuc()
                station.notification = "NUC running"
                self._json({"ok": True})
            except Exception as exc:
                self._json({"error": str(exc)}, 503)

        elif path == "/api/config":
            self._json(self._config(body))

        else:
            self._json({"error": "not found"}, 404)

    # -- route bodies ------------------------------------------------------

    COLOURS = ["#ff4d4d", "#4dd2ff", "#ffe14d", "#7cff4d", "#ff8c1a", "#d24dff"]

    def _measure(self, body: dict) -> None:
        station = self.station
        if body.get("clear"):
            station.measurements.clear()
            station.notification = "measurements cleared"
            return
        if "remove" in body:
            station.measurements = [m for m in station.measurements
                                    if m["id"] != body["remove"]]
            return
        kind = body.get("add")
        if kind not in ("spot", "box"):
            return
        item = {
            "id": station.next_id,
            "kind": kind,
            "colour": self.COLOURS[(station.next_id - 1) % len(self.COLOURS)],
            "x": int(body.get("x", 0)),
            "y": int(body.get("y", 0)),
        }
        if kind == "box":
            item["x2"] = int(body.get("x2", 0))
            item["y2"] = int(body.get("y2", 0))
        station.measurements.append(item)
        station.next_id += 1
        station.notification = f'{kind} {item["id"]} added'

    def _config(self, body: dict) -> dict:
        station = self.station
        path = station.outdir / "config.json"
        if body.get("save"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "object_parameters": vars(station.camera.objects),
                "palette": station.palette,
                "auto_scale": station.auto_scale,
                "span_low": station.span_low,
                "span_high": station.span_high,
                "measurements": station.measurements,
            }, indent=2))
            station.notification = "config saved"
            return {"path": str(path)}
        if body.get("load"):
            if not path.exists():
                return {"error": "no saved config"}
            data = json.loads(path.read_text())
            station.camera.configure(ObjectParameters(**data["object_parameters"]))
            station.palette = data.get("palette", station.palette)
            station.auto_scale = data.get("auto_scale", True)
            station.span_low = data.get("span_low", 20.0)
            station.span_high = data.get("span_high", 40.0)
            station.measurements = data.get("measurements", [])
            station.next_id = max((m["id"] for m in station.measurements), default=0) + 1
            station.notification = "config loaded"
            return {"ok": True}
        return {"error": "nothing to do"}

    def _state(self) -> dict:
        station = self.station
        with station.lock:
            celsius = station.celsius
        if celsius is None:
            return {"ip": station.ip, "fps": 0.0, "min_c": 0.0, "max_c": 0.0,
                    "mean_c": 0.0, "housing_c": station.housing_c,
                    "span_low": station.span_low, "span_high": station.span_high,
                    "palette": station.palette, "auto": station.auto_scale,
                    "palette_extracted": station.palette in EXTRACTED,
                    "measurements": [], "notification": "waiting for first frame",
                    "params": vars(station.camera.objects)}
        low, high = station.scale_span(celsius)
        return {
            "ip": station.ip,
            "fps": station.fps,
            "min_c": float(celsius.min()),
            "max_c": float(celsius.max()),
            "mean_c": float(celsius.mean()),
            "housing_c": station.housing_c,
            "span_low": low,
            "span_high": high,
            "palette": station.palette,
            "palette_extracted": station.palette in EXTRACTED,
            "auto": station.auto_scale,
            "measurements": station.measure(celsius),
            "notification": station.notification,
            "params": vars(station.camera.objects),
        }

    def _stream(self) -> None:
        station = self.station
        boundary = "frameboundary"
        self.send_response(200)
        self.send_header("Content-Type",
                         f"multipart/x-mixed-replace; boundary={boundary}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while True:
                station.frame_event.wait(timeout=2.0)
                with station.lock:
                    jpeg = station.jpeg
                if jpeg is None:
                    time.sleep(0.1)
                    continue
                self.wfile.write(f"--{boundary}\r\n".encode())
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", default=None,
                        help="camera address; omit to discover it on the network")
    parser.add_argument("--serial", default=None)
    parser.add_argument("--port", type=int, default=8070)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--emissivity", type=float, default=0.95)
    parser.add_argument("--reflected", type=float, default=20.0)
    parser.add_argument("--atmospheric", type=float, default=20.0)
    parser.add_argument("--distance", type=float, default=1.0)
    parser.add_argument("--humidity", type=float, default=0.5)
    parser.add_argument("--outdir", default=str(paths.CAPTURES))
    args = parser.parse_args()

    ip = args.ip or flir_a70.find_camera(args.serial)
    station = Station(ip, ObjectParameters(
        emissivity=args.emissivity,
        reflected_c=args.reflected,
        atmospheric_c=args.atmospheric,
        distance_m=args.distance,
        humidity=args.humidity,
    ), Path(args.outdir))
    station.start()

    Handler.station = station
    server = Server((args.bind, args.port), Handler)
    print(f"camera   {ip}")
    print(f"open     http://{args.bind}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        server.shutdown()
        station.stop()


if __name__ == "__main__":
    main()
