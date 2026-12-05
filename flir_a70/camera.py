"""Pure-Python GigE Vision client for the FLIR A70 thermal camera.

Speaks GVCP (control, UDP 3956) and GVSP (stream) directly, so no Spinnaker
SDK, no GenTL producer and no harvesters/genicam wheels are needed. Only numpy
is required; requests is used for the optional JPEG grab.

Register addresses and enum values come from the camera's own GenICam XML
(FlirZ.xml, device version 42.0.0) and are specific to the FLIR A-series.

Two things about this camera are worth knowing before reading further:

* Firmware 42.0.0 streams *blank* frames in both TemperatureLinear IRFormat
  modes. Only IRFormat=Radiometric carries real pixels, so this module streams
  Radiometric counts and applies the FLIR radiometric equation in software.
* Mono16 pixel data arrives little-endian, while every GenICam register on this
  device is big-endian. Mixing the two up yields a plausible-looking but wrong
  image, so the two orders are handled separately and deliberately.
"""

from __future__ import annotations

import socket
import struct
import threading
import time
from dataclasses import dataclass

import numpy as np

GVCP_PORT = 3956

# --- GVCP command codes ---------------------------------------------------
CMD_DISCOVERY = 0x0002
CMD_READREG = 0x0080
CMD_WRITEREG = 0x0082
CMD_READMEM = 0x0084

# --- GigE Vision bootstrap registers --------------------------------------
REG_CCP = 0x0A00  # control channel privilege
REG_SCP0 = 0x0D00  # stream channel host port
REG_SCPS0 = 0x0D04  # stream channel packet size
REG_SCPD0 = 0x0D08  # stream channel packet delay
REG_SCDA0 = 0x0D18  # stream channel destination address
REG_PAYLOAD_SIZE = 0xD30C

CCP_CONTROL_ACCESS = 2

# --- A70 manufacturer registers (from FlirZ.xml) --------------------------
REG_ACQUISITION_MODE = 0x1000404
REG_ACQUISITION_FRAME_RATE = 0x1000408
REG_ACQUISITION_START = 0x1000440
REG_ACQUISITION_STOP = 0x1000444
REG_TRIGGER_MODE = 0x1000450
REG_OFFSET_X = 0x1000108
REG_OFFSET_Y = 0x100010C
REG_WIDTH = 0x1000200
REG_HEIGHT = 0x1000204
REG_PIXEL_FORMAT = 0x1000208
REG_OVERLAY = 0x1000308
REG_VIDEO_SOURCE = 0x1000E34
REG_NUC_ACTION = 0x1000E84
REG_NUC_MODE = 0x1000E88
REG_IMAGE_ADJUST_MODE = 0x1000E8C
REG_CURRENT_CASE = 0x1000E98
REG_TSENS_SELECTOR = 0x1000EB4
REG_TSENS = 0x1000EB8
REG_LENS_CONNECTED = 0x1000EBC
REG_SCALE_LIMIT_LOW = 0x1000ED4
REG_SCALE_LIMIT_UPPER = 0x1000ED8
REG_IR_FORMAT = 0x1000EE0
REG_IR_TEST_PATTERN = 0x1000EE4
REG_IR_FRAME_RATE = 0x1000EE8
REG_IR_WINDOWING = 0x1000EEC
REG_IMAGE_MODE = 0x1000FC0
REG_IMAGE_STATUS = 0x1000FC4

# Object parameters
REG_REFLECTED_TEMPERATURE = 0x1000F00
REG_ATMOSPHERIC_TEMPERATURE = 0x1000F04
REG_OBJECT_DISTANCE = 0x1000F08
REG_OBJECT_EMISSIVITY = 0x1000F0C
REG_RELATIVE_HUMIDITY = 0x1000F10
REG_EXT_OPTICS_TEMPERATURE = 0x1000F14
REG_EXT_OPTICS_TRANSMISSION = 0x1000F18
REG_ESTIMATED_TRANSMISSION = 0x1000F1C

# Radiometric calibration constants
REG_CAL_R = 0x1000F20
REG_CAL_B = 0x1000F24
REG_CAL_F = 0x1000F28
REG_CAL_J1 = 0x1000F2C  # global gain
REG_CAL_J0 = 0x1000F30  # global offset (signed)
REG_CAL_ALPHA1 = 0x1000F34
REG_CAL_ALPHA2 = 0x1000F38
REG_CAL_X = 0x1000F3C
REG_CAL_BETA1 = 0x1000F40
REG_CAL_BETA2 = 0x1000F44

PIXEL_FORMAT_MONO8 = 0x01080001
PIXEL_FORMAT_MONO16 = 0x01100007

IR_RADIOMETRIC = 0
IR_TEMPLINEAR_100MK = 1
IR_TEMPLINEAR_10MK = 2

IMAGE_MODE_THERMAL = 0
VIDEO_SOURCE_IR = 0

IR_FRAME_RATE_60HZ = 0
IR_FRAME_RATE_30HZ = 1

ZERO_CELSIUS_K = 273.15


class GigEError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Radiometry
# ---------------------------------------------------------------------------


@dataclass
class Calibration:
    """The camera's factory radiometric constants, read off the device."""

    R: float
    B: float
    F: float
    J0: float
    J1: float
    alpha1: float
    alpha2: float
    beta1: float
    beta2: float
    X: float

    def signal_of(self, temperature_k: float | np.ndarray) -> float | np.ndarray:
        """Sensor signal a blackbody at the given temperature would produce."""
        return self.R / (np.exp(self.B / temperature_k) - self.F)

    def temperature_of(self, signal: np.ndarray) -> np.ndarray:
        """Invert signal_of: blackbody temperature in kelvin for a signal."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.B / np.log(self.R / signal + self.F)

    def transmission(self, distance_m: float, atmospheric_c: float, humidity: float) -> float:
        """Atmospheric transmission over the path, by FLIR's two-term model."""
        ta = atmospheric_c
        water = humidity * np.exp(
            1.5587 + 0.06939 * ta - 0.00027816 * ta ** 2 + 0.00000068455 * ta ** 3
        )
        root_d = np.sqrt(max(distance_m, 0.0))
        root_w = np.sqrt(water)
        return float(
            self.X * np.exp(-root_d * (self.alpha1 + self.beta1 * root_w))
            + (1.0 - self.X) * np.exp(-root_d * (self.alpha2 + self.beta2 * root_w))
        )


@dataclass
class ObjectParameters:
    """Scene parameters that the radiometric correction depends on."""

    emissivity: float = 0.95
    reflected_c: float = 20.0
    atmospheric_c: float = 20.0
    distance_m: float = 1.0
    humidity: float = 0.5
    ext_optics_transmission: float = 1.0
    ext_optics_c: float = 20.0


def counts_to_celsius(
    counts: np.ndarray, cal: Calibration, obj: ObjectParameters
) -> np.ndarray:
    """Convert raw Radiometric Mono16 counts to degrees Celsius.

    Undoes, in order, the global gain/offset, the external optics, the
    atmosphere along the path, and the reflected ambient radiation, leaving the
    radiation the object itself emitted. That is then inverted through the
    Planck-like calibration curve.
    """
    tau_atm = cal.transmission(obj.distance_m, obj.atmospheric_c, obj.humidity)
    tau_optics = obj.ext_optics_transmission
    emiss = obj.emissivity

    measured = (counts.astype(np.float64) - cal.J0) / cal.J1

    s_reflected = cal.signal_of(obj.reflected_c + ZERO_CELSIUS_K)
    s_atmosphere = cal.signal_of(obj.atmospheric_c + ZERO_CELSIUS_K)
    s_optics = cal.signal_of(obj.ext_optics_c + ZERO_CELSIUS_K)

    denominator = emiss * tau_atm * tau_optics
    if denominator <= 0:
        raise ValueError("emissivity and transmission must be positive")

    object_signal = (
        measured
        - (1.0 - emiss) * tau_atm * tau_optics * s_reflected
        - (1.0 - tau_atm) * tau_optics * s_atmosphere
        - (1.0 - tau_optics) * s_optics
    ) / denominator

    with np.errstate(divide="ignore", invalid="ignore"):
        kelvin = cal.temperature_of(object_signal)
    return (kelvin - ZERO_CELSIUS_K).astype(np.float32)


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


def local_addresses() -> list[str]:
    """Every IPv4 address this host holds, so we can broadcast out of each."""
    addresses = set()
    try:
        addresses.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    for family, _type, _proto, _canon, sockaddr in socket.getaddrinfo(
        socket.gethostname(), None, socket.AF_INET
    ):
        addresses.add(sockaddr[0])
    addresses.discard("127.0.0.1")
    return sorted(addresses)


def discover(timeout: float = 1.0, broadcast: str = "255.255.255.255") -> list[dict]:
    """Broadcast a GVCP discovery and return every camera that answers.

    The broadcast goes out of each local interface in turn. On a link-local
    (169.254.x.x) setup the camera has no fixed address, so this is the only
    reliable way to find it.
    """
    probe = struct.pack(">BBHHH", 0x42, 0x11, CMD_DISCOVERY, 0, 1)
    sockets = []
    for address in [*local_addresses(), "0.0.0.0"]:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(0.2)
        try:
            sock.bind((address, 0))
            sock.sendto(probe, (broadcast, GVCP_PORT))
        except OSError:
            sock.close()
            continue
        sockets.append(sock)

    found: dict[str, dict] = {}
    deadline = time.time() + timeout
    while time.time() < deadline:
        for sock in sockets:
            try:
                data, addr = sock.recvfrom(1024)
            except (socket.timeout, OSError):
                continue
            if len(data) < 0xF8:
                continue
            p = data[8:]
            text = lambda off, n: p[off:off + n].split(b"\0")[0].decode("ascii", "replace")
            serial = text(0xD8, 16)
            found.setdefault(serial or addr[0], {
                "ip": addr[0],
                "manufacturer": text(0x48, 32),
                "model": text(0x68, 32),
                "version": text(0x88, 32),
                "serial": serial,
                "user_name": text(0xE8, 16),
            })
    for sock in sockets:
        sock.close()
    return list(found.values())


def find_camera(serial: str | None = None, timeout: float = 2.0, retries: int = 3) -> str:
    """Return the IP of the camera to use, discovering it on the network.

    Link-local addressing hands the camera a different 169.254.x.x address every
    time it reconnects, so resolve it fresh rather than hard-coding one.
    """
    cameras: list[dict] = []
    for attempt in range(retries):
        cameras = discover(timeout=timeout)
        if serial is not None:
            cameras = [c for c in cameras if c["serial"] == serial]
        if cameras:
            break
        if attempt + 1 < retries:
            time.sleep(0.5)

    if not cameras:
        raise GigEError(
            "no FLIR camera answered a GVCP discovery. Check the Ethernet cable "
            "and PoE, allow Python through Windows Firewall on the private "
            "network, and confirm the adapter has a 169.254.x.x address."
        )
    if len(cameras) > 1:
        listing = ", ".join(f"{c['model']} {c['serial']} at {c['ip']}" for c in cameras)
        raise GigEError(f"several cameras answered; pass --serial to choose: {listing}")

    camera = cameras[0]
    print(f"found {camera['model']} serial {camera['serial']} at {camera['ip']}")
    return camera["ip"]


@dataclass
class Frame:
    """One image block off the stream channel, as raw sensor counts."""

    block_id: int
    timestamp: int
    width: int
    height: int
    counts: np.ndarray
    complete: bool
    packets_received: int
    packets_expected: int


class FlirA70:
    """Control and stream a FLIR A70 over GigE Vision."""

    def __init__(self, ip: str, timeout: float = 2.0):
        self.ip = ip
        self.timeout = timeout
        self.calibration: Calibration | None = None
        self.objects = ObjectParameters()

        self._req_id = 0
        self._lock = threading.Lock()
        self._ctrl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._ctrl.settimeout(timeout)

        self._stream: socket.socket | None = None
        self._reader: threading.Thread | None = None
        self._heartbeat: threading.Thread | None = None
        self._shutdown = threading.Event()
        self._new_frame = threading.Condition()
        self._latest: Frame | None = None
        self._streaming = False
        self.frames_dropped = 0

    # -- GVCP primitives ---------------------------------------------------

    def _command(self, code: int, payload: bytes = b"") -> bytes:
        with self._lock:
            self._req_id = self._req_id % 60000 + 1
            req_id = self._req_id
            header = struct.pack(">BBHHH", 0x42, 0x01, code, len(payload), req_id)
            for _ in range(3):
                self._ctrl.sendto(header + payload, (self.ip, GVCP_PORT))
                try:
                    data, _ = self._ctrl.recvfrom(2048)
                except socket.timeout:
                    continue
                status, _ack, _length, ack_id = struct.unpack(">HHHH", data[:8])
                if ack_id != req_id:
                    continue  # stale ack from an earlier attempt
                if status != 0:
                    raise GigEError(f"GVCP command 0x{code:04X} failed, status 0x{status:04X}")
                return data[8:]
            raise GigEError(f"no GVCP reply for command 0x{code:04X}")

    def read_reg(self, address: int) -> int:
        return struct.unpack(">I", self._command(CMD_READREG, struct.pack(">I", address))[:4])[0]

    def read_reg_signed(self, address: int) -> int:
        return struct.unpack(">i", self._command(CMD_READREG, struct.pack(">I", address))[:4])[0]

    def write_reg(self, address: int, value: int) -> None:
        self._command(CMD_WRITEREG, struct.pack(">II", address, value & 0xFFFFFFFF))

    def read_float(self, address: int) -> float:
        return struct.unpack(">f", struct.pack(">I", self.read_reg(address)))[0]

    def write_float(self, address: int, value: float) -> None:
        self.write_reg(address, struct.unpack(">I", struct.pack(">f", float(value)))[0])

    def read_mem(self, address: int, length: int) -> bytes:
        out = b""
        while len(out) < length:
            chunk = min(536, length - len(out))
            chunk -= chunk % 4
            out += self._command(CMD_READMEM, struct.pack(">IHH", address + len(out), 0, chunk or 4))[4:]
        return out[:length]

    # -- control channel ---------------------------------------------------

    def open(self, wait: float = 6.0) -> None:
        """Take the control channel and start the heartbeat.

        Only one application may hold the channel at a time. If a previous run
        exited without releasing it, the camera frees it by itself once the
        heartbeat times out, so wait that out rather than failing immediately.
        """
        deadline = time.time() + max(wait, 0.0)
        while self.read_reg(REG_CCP) != 0:
            if time.time() >= deadline:
                raise GigEError(
                    "another application holds the camera's GigE Vision control "
                    "channel. Close any other viewer.py / capture.py / webui.py "
                    "still running (the camera releases a crashed one by itself "
                    "after about 3 seconds). The CamWeb page in a browser is not "
                    "the cause and can stay open."
                )
            time.sleep(0.5)
        self.write_reg(REG_CCP, CCP_CONTROL_ACCESS)
        self._shutdown.clear()
        self._heartbeat = threading.Thread(target=self._beat, daemon=True)
        self._heartbeat.start()
        self.calibration = self.read_calibration()

    def _beat(self) -> None:
        # The camera revokes our privilege if it hears nothing for the heartbeat
        # timeout (3000 ms by default), so poll well inside that window.
        while not self._shutdown.wait(1.0):
            try:
                self.read_reg(REG_CCP)
            except Exception:
                pass

    def close(self) -> None:
        self.stop_stream()
        self._shutdown.set()
        if self._heartbeat is not None:
            self._heartbeat.join(timeout=2.0)
            self._heartbeat = None
        try:
            self.write_reg(REG_CCP, 0)
        except Exception:
            pass
        self._ctrl.close()

    def __enter__(self) -> "FlirA70":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- configuration -----------------------------------------------------

    def read_calibration(self) -> Calibration:
        return Calibration(
            R=self.read_float(REG_CAL_R),
            B=self.read_float(REG_CAL_B),
            F=self.read_float(REG_CAL_F),
            J0=float(self.read_reg_signed(REG_CAL_J0)),
            J1=self.read_float(REG_CAL_J1),
            alpha1=self.read_float(REG_CAL_ALPHA1),
            alpha2=self.read_float(REG_CAL_ALPHA2),
            beta1=self.read_float(REG_CAL_BETA1),
            beta2=self.read_float(REG_CAL_BETA2),
            X=self.read_float(REG_CAL_X),
        )

    def configure(self, objects: ObjectParameters | None = None, frame_rate_30hz: bool = True) -> None:
        """Put the camera into radiometric Mono16 IR streaming and set the scene.

        The object parameters are kept locally for the software correction and
        also written to the camera, so the web interface agrees with us.
        """
        if objects is not None:
            self.objects = objects
        obj = self.objects

        self.write_reg(REG_VIDEO_SOURCE, VIDEO_SOURCE_IR)
        self.write_reg(REG_IMAGE_MODE, IMAGE_MODE_THERMAL)
        self.write_reg(REG_ACQUISITION_MODE, 0)  # Continuous
        self.write_reg(REG_TRIGGER_MODE, 0)
        self.write_reg(REG_IR_TEST_PATTERN, 0)
        self.write_reg(REG_OVERLAY, 0)
        self.write_reg(REG_IR_WINDOWING, 0)
        self.write_reg(REG_PIXEL_FORMAT, PIXEL_FORMAT_MONO16)
        # Only Radiometric carries real pixels on firmware 42.0.0; the
        # TemperatureLinear modes stream an empty buffer.
        self.write_reg(REG_IR_FORMAT, IR_RADIOMETRIC)
        self.write_reg(REG_IR_FRAME_RATE, IR_FRAME_RATE_30HZ if frame_rate_30hz else IR_FRAME_RATE_60HZ)

        self.write_float(REG_OBJECT_EMISSIVITY, obj.emissivity)
        self.write_float(REG_REFLECTED_TEMPERATURE, obj.reflected_c + ZERO_CELSIUS_K)
        self.write_float(REG_ATMOSPHERIC_TEMPERATURE, obj.atmospheric_c + ZERO_CELSIUS_K)
        self.write_float(REG_OBJECT_DISTANCE, obj.distance_m)
        self.write_float(REG_RELATIVE_HUMIDITY, obj.humidity)

        self.calibration = self.read_calibration()

    def status(self) -> dict:
        return {
            "width": self.read_reg(REG_WIDTH),
            "height": self.read_reg(REG_HEIGHT),
            "pixel_format": hex(self.read_reg(REG_PIXEL_FORMAT)),
            "ir_format": self.read_reg(REG_IR_FORMAT),
            "image_mode": self.read_reg(REG_IMAGE_MODE),
            "payload_size": self.read_reg(REG_PAYLOAD_SIZE),
            "lens_connected": bool(self.read_reg(REG_LENS_CONNECTED)),
            "emissivity": self.read_float(REG_OBJECT_EMISSIVITY),
            "reflected_c": self.read_float(REG_REFLECTED_TEMPERATURE) - ZERO_CELSIUS_K,
            "atmospheric_c": self.read_float(REG_ATMOSPHERIC_TEMPERATURE) - ZERO_CELSIUS_K,
            "distance_m": self.read_float(REG_OBJECT_DISTANCE),
            "humidity": self.read_float(REG_RELATIVE_HUMIDITY),
            "housing_c": self.housing_temperature(),
        }

    def housing_temperature(self) -> float:
        self.write_reg(REG_TSENS_SELECTOR, 2)  # House
        return self.read_float(REG_TSENS) - ZERO_CELSIUS_K

    def trigger_nuc(self) -> None:
        """Run a non-uniformity correction (the audible shutter click)."""
        self.write_reg(REG_NUC_ACTION, 1)

    def to_celsius(self, counts: np.ndarray) -> np.ndarray:
        if self.calibration is None:
            raise GigEError("calibration not read; call open() first")
        return counts_to_celsius(counts, self.calibration, self.objects)

    # -- stream channel ----------------------------------------------------

    def start_stream(self, packet_size: int = 1444, packet_delay: int = 0) -> None:
        """Point the camera's stream channel at a local socket and acquire.

        A background thread drains the socket and reassembles frames, which
        keeps the kernel receive buffer from overflowing while the caller is
        busy displaying or saving the previous frame.
        """
        if self._streaming:
            return

        self._stream = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._stream.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32 * 1024 * 1024)
        self._stream.bind(("0.0.0.0", 0))
        self._stream.settimeout(1.0)
        local_port = self._stream.getsockname()[1]

        # Ask the OS which of our addresses reaches the camera; that is what the
        # camera must send the stream to.
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect((self.ip, GVCP_PORT))
        local_ip = probe.getsockname()[0]
        probe.close()

        self.write_reg(REG_SCPS0, 0x40000000 | packet_size)  # bit 30 = do not fragment
        self.write_reg(REG_SCPD0, packet_delay)
        self.write_reg(REG_SCDA0, struct.unpack(">I", socket.inet_aton(local_ip))[0])
        self.write_reg(REG_SCP0, local_port)

        self._streaming = True
        self._latest = None
        self.frames_dropped = 0
        self._reader = threading.Thread(target=self._receive_loop, daemon=True)
        self._reader.start()
        self.write_reg(REG_ACQUISITION_START, 1)

    def stop_stream(self) -> None:
        if not self._streaming:
            return
        self._streaming = False
        try:
            self.write_reg(REG_ACQUISITION_STOP, 1)
            self.write_reg(REG_SCP0, 0)
        except Exception:
            pass
        if self._reader is not None:
            self._reader.join(timeout=3.0)
            self._reader = None
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def _receive_loop(self) -> None:
        leader: dict | None = None
        chunks: dict[int, bytes] = {}
        current_block: int | None = None

        while self._streaming and self._stream is not None:
            try:
                packet, _ = self._stream.recvfrom(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if len(packet) < 8:
                continue

            _status, block_id = struct.unpack(">HH", packet[:4])
            fmt = packet[4] & 0x0F
            packet_id = int.from_bytes(packet[5:8], "big")
            body = packet[8:]

            if fmt == 1:  # leader: a new block starts, abandon any partial one
                if current_block is not None and leader is not None:
                    self.frames_dropped += 1
                current_block, leader, chunks = block_id, _parse_leader(body), {}
            elif block_id != current_block or leader is None:
                continue
            elif fmt == 3:  # payload
                chunks[packet_id] = body
            elif fmt == 2:  # trailer: block is done
                frame = _assemble(block_id, leader, chunks)
                if frame is not None:
                    with self._new_frame:
                        self._latest = frame
                        self._new_frame.notify_all()
                current_block, leader, chunks = None, None, {}

    def grab(self, timeout: float = 5.0) -> Frame:
        """Wait for and return the next freshly completed frame."""
        if not self._streaming:
            raise GigEError("stream not started")
        with self._new_frame:
            previous = self._latest
            if not self._new_frame.wait_for(
                lambda: self._latest is not None and self._latest is not previous, timeout
            ):
                raise GigEError("timed out waiting for a frame")
            return self._latest

    def latest(self) -> Frame | None:
        """Return the most recent frame without waiting, or None."""
        with self._new_frame:
            return self._latest


def _parse_leader(body: bytes) -> dict:
    (_reserved, payload_type, timestamp, pixel_format,
     size_x, size_y, offset_x, offset_y, _pad_x, _pad_y) = struct.unpack(">HHQIIIIIHH", body[:36])
    return {
        "payload_type": payload_type,
        "timestamp": timestamp,
        "pixel_format": pixel_format,
        "width": size_x,
        "height": size_y,
        "offset_x": offset_x,
        "offset_y": offset_y,
    }


def _assemble(block_id: int, leader: dict, chunks: dict[int, bytes]) -> Frame | None:
    width, height = leader["width"], leader["height"]
    if width == 0 or height == 0:
        return None
    bytes_per_pixel = 2 if leader["pixel_format"] == PIXEL_FORMAT_MONO16 else 1
    expected = width * height * bytes_per_pixel

    raw = b"".join(chunks[k] for k in sorted(chunks))
    complete = len(raw) >= expected
    if not complete:
        # Keep a torn frame rather than dropping it, so a few lost UDP packets
        # degrade the image instead of stalling the stream.
        raw = raw.ljust(expected, b"\0")

    # Pixel data is little-endian on the wire even though the registers are not.
    dtype = np.dtype("<u2") if bytes_per_pixel == 2 else np.dtype(np.uint8)
    counts = np.frombuffer(raw[:expected], dtype=dtype).reshape(height, width)

    return Frame(
        block_id=block_id,
        timestamp=leader["timestamp"],
        width=width,
        height=height,
        counts=counts.copy(),
        complete=complete,
        packets_received=len(chunks),
        packets_expected=-(-expected // (len(next(iter(chunks.values()))) if chunks else 1)),
    )


def fetch_jpeg(ip: str, timeout: float = 5.0) -> bytes:
    """Grab the colorized JPEG that the camera's own web interface serves.

    This image carries no radiometric data: it is the camera's own rendering
    with whatever palette and scale limits the web UI currently has set.
    """
    import requests

    response = requests.get(f"http://{ip}/snapshot.jpg", timeout=timeout)
    response.raise_for_status()
    return response.content
