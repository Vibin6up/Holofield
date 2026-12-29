# Copyright 2026 Michael Rainwater
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Stage S1 decoupled 3D Sanctuary transport (local SHM + LAN TCP) & circadian weather sim.

Isolates Holofield's Python 3.14 neural brains from external hyperrealistic 3D simulators
(NVIDIA Isaac Sim 5.1 / Godot / Warp) using ONE identical lossless RGB + sensor protocol:
  - Local 1-GPU: double-buffered `/dev/shm` ring (`ShmRingTransport`, < 0.2 ms, zero pickle)
  - Remote 2-GPU LAN: length-prefixed `TCP_NODELAY` socket (`TcpSanctuaryServer/Client`)
  - Strictly lossless `uint8` RGB eye frames (`(n_agents, 2, H, W, 3)`) so log-chromaticity
    and temporal `E_dt` in `BiologicalRetinaFrontEnd` are never corrupted by lossy codecs.
"""

from __future__ import annotations

import json
import math
import socket
import struct
import threading
import uuid
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

SANCTUARY_MAGIC = b"HLFS0001"
HEADER_FMT = "<8sQHHHHII"  # magic, tick_id, n_agents, eye_h, eye_w, flags, eye_nbytes, meta_nbytes
HEADER_SIZE = struct.calcsize(HEADER_FMT)

SHM_HDR_FMT = "<QQQI"  # seq_u64, tick_id_u64, nbytes_u64, slot_u32
SHM_HDR_SIZE = struct.calcsize(SHM_HDR_FMT)


class CircadianWeatherSim:
    """Configurable compressed day/night sky, sun/moon/stars, temperature & weather model."""

    def __init__(
        self,
        day_length_sec: float = 900.0,
        *,
        indoor_hearth_temp_c: float = 25.5,
        initial_phase: float = 0.35,  # morning daylight
        seed: int = 2026,
    ) -> None:
        self.day_length_sec = max(10.0, float(day_length_sec))
        self.indoor_hearth_temp_c = float(indoor_hearth_temp_c)
        self.sim_time_s: float = float(initial_phase) * self.day_length_sec
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._front_phase: float = float(self._rng.uniform(0.0, 2.0 * math.pi))
        self._front_temp_offset_c: float = float(self._rng.uniform(-4.0, 4.0))
        self.weather: str = "clear"
        self.precip_intensity: float = 0.0
        self.wind_speed: float = 0.2
        self._recompute()

    def _recompute(self) -> None:
        cycle_pos = self.sim_time_s / self.day_length_sec
        self.day_index: int = int(cycle_pos)
        self.phase: float = float(cycle_pos % 1.0)
        # phase=0.0 midnight (-1), 0.25 dawn (0), 0.50 noon (+1), 0.75 dusk (0)
        self.sun_elev: float = float(-math.cos(2.0 * math.pi * self.phase))
        self.sun_azim: float = float((2.0 * math.pi * self.phase) - math.pi)
        self.moon_elev: float = float(-self.sun_elev)
        self.star_alpha: float = float(max(0.0, min(1.0, (-self.sun_elev - 0.10) / 0.50)))

        # Slow multi-day front drives weather & temperature variance from day to day
        front_val = math.sin(0.37 * cycle_pos * 2.0 * math.pi + self._front_phase)
        self.outdoor_temp_c: float = float(14.0 + 7.5 * self.sun_elev + 4.5 * front_val + self._front_temp_offset_c)

        wet_drive = math.sin(0.53 * cycle_pos * 2.0 * math.pi + self._front_phase * 1.7)
        if wet_drive > 0.55:
            self.precip_intensity = float(min(1.0, (wet_drive - 0.55) / 0.45))
            self.weather = "snow" if self.outdoor_temp_c <= 3.5 else "rain"
            self.wind_speed = 0.45 + 0.45 * self.precip_intensity
        elif wet_drive > 0.15:
            self.precip_intensity = 0.0
            self.weather = "cloudy"
            self.wind_speed = 0.30
        else:
            self.precip_intensity = 0.0
            self.weather = "clear"
            self.wind_speed = 0.15

        # Planckian CCT tracks dawn/dusk reddening, crisp noon, overcast/moonlit blue shift
        if self.sun_elev < -0.10:
            self.cct_kelvin = 7400.0
        elif self.sun_elev < 0.25:
            t = (self.sun_elev + 0.10) / 0.35
            self.cct_kelvin = 2400.0 + (5600.0 - 2400.0) * t
        else:
            self.cct_kelvin = 6000.0 if self.weather == "clear" else 6900.0

    def step(self, dt: float = 0.08) -> Dict[str, object]:
        self.sim_time_s += max(0.0, float(dt))
        self._recompute()
        return self.state_dict()

    @property
    def raining(self) -> bool:
        return self.weather == "rain"

    @property
    def snowing(self) -> bool:
        return self.weather == "snow"

    def ambient_temp_for(self, under_roof: bool) -> float:
        return self.indoor_hearth_temp_c if under_roof else self.outdoor_temp_c

    def state_dict(self) -> Dict[str, object]:
        is_day = self.sun_elev >= 0.0
        return {
            "day_index": int(self.day_index),
            "day_length_sec": round(self.day_length_sec, 1),
            "phase": round(self.phase, 4),
            "is_day": bool(is_day),
            "sun_elev": round(self.sun_elev, 4),
            "moon_elev": round(self.moon_elev, 4),
            "star_alpha": round(self.star_alpha, 4),
            "cct_kelvin": round(self.cct_kelvin, 0),
            "outdoor_temp_c": round(self.outdoor_temp_c, 1),
            "indoor_hearth_temp_c": round(self.indoor_hearth_temp_c, 1),
            "weather": self.weather,
            "raining": bool(self.raining),
            "snowing": bool(self.snowing),
            "precip_intensity": round(self.precip_intensity, 3),
            "wind_speed": round(self.wind_speed, 3),
        }


@dataclass
class SanctuaryObservation:
    """Lossless binocular RGB frames + strictly egocentric physical sensor scalars."""

    tick_id: int
    eyes_rgb: np.ndarray  # uint8 shape (n_agents, 2, H, W, 3)
    sensors: List[Dict[str, object]] = field(default_factory=list)
    weather: Dict[str, object] = field(default_factory=dict)
    callosum_watch: Dict[str, object] = field(default_factory=dict)
    flags: int = 0


@dataclass
class SanctuaryMotorPacket:
    """Compact motor + gaze commands from Holofield brains to the 3D simulator."""

    tick_id: int
    commands: List[Dict[str, float]] = field(default_factory=list)
    visitor_cmd: Optional[Dict[str, object]] = None


def pack_observation(obs: SanctuaryObservation) -> bytes:
    """Serialize a SanctuaryObservation into a single contiguous binary frame."""
    eyes = np.ascontiguousarray(obs.eyes_rgb, dtype=np.uint8)
    if eyes.ndim != 5 or eyes.shape[1] != 2 or eyes.shape[4] != 3:
        raise ValueError(f"Expected eyes_rgb shape (N, 2, H, W, 3), got {eyes.shape}")
    n_agents, _, eye_h, eye_w, _ = eyes.shape
    eye_bytes = eyes.tobytes()
    meta_dict: Dict[str, object] = {"sensors": obs.sensors, "weather": obs.weather}
    if obs.callosum_watch:
        meta_dict["callosum_watch"] = obs.callosum_watch
    meta_bytes = json.dumps(meta_dict, separators=(",", ":")).encode("utf-8")
    hdr = struct.pack(
        HEADER_FMT,
        SANCTUARY_MAGIC,
        int(obs.tick_id) & 0xFFFFFFFFFFFFFFFF,
        int(n_agents),
        int(eye_h),
        int(eye_w),
        int(obs.flags),
        len(eye_bytes),
        len(meta_bytes),
    )
    return hdr + eye_bytes + meta_bytes


def unpack_observation(payload: bytes | memoryview) -> SanctuaryObservation:
    """Deserialize a binary frame back into a lossless SanctuaryObservation."""
    if len(payload) < HEADER_SIZE:
        raise ValueError(f"Truncated SanctuaryObservation header: {len(payload)} B")
    magic, tick_id, n_agents, eye_h, eye_w, flags, eye_nbytes, meta_nbytes = struct.unpack_from(HEADER_FMT, payload, 0)
    if magic != SANCTUARY_MAGIC:
        raise ValueError(f"Invalid SanctuaryObservation magic: {magic!r}")
    expected_eye = int(n_agents) * 2 * int(eye_h) * int(eye_w) * 3
    if int(eye_nbytes) != expected_eye:
        raise ValueError(f"Eye byte count mismatch: header={eye_nbytes} vs expected={expected_eye}")
    total_need = HEADER_SIZE + int(eye_nbytes) + int(meta_nbytes)
    if len(payload) < total_need:
        raise ValueError(f"Truncated SanctuaryObservation payload: {len(payload)} < {total_need}")
    eyes = np.frombuffer(payload, dtype=np.uint8, count=expected_eye, offset=HEADER_SIZE).reshape(
        int(n_agents), 2, int(eye_h), int(eye_w), 3
    ).copy()
    meta_raw = bytes(payload[HEADER_SIZE + int(eye_nbytes) : total_need])
    meta = json.loads(meta_raw.decode("utf-8")) if meta_nbytes > 0 else {}
    return SanctuaryObservation(
        tick_id=int(tick_id),
        eyes_rgb=eyes,
        sensors=list(meta.get("sensors", [])),
        weather=dict(meta.get("weather", {})),
        callosum_watch=dict(meta.get("callosum_watch", {})),
        flags=int(flags),
    )


class ShmRingTransport:
    """Double-buffered `/dev/shm` ring for zero-pickle cross-Python local IPC (< 0.2 ms)."""

    def __init__(self, name: str | None = None, *, max_payload_bytes: int = 1024 * 1024, create: bool = True) -> None:
        self.name = name or f"holofield_sanc_{uuid.uuid4().hex[:10]}"
        self.slot_size = int(max_payload_bytes)
        self._total_size = SHM_HDR_SIZE + 2 * self.slot_size
        self._owner = bool(create)
        self._shm = shared_memory.SharedMemory(name=self.name, create=self._owner, size=self._total_size if self._owner else 0)
        if not self._owner:
            self.slot_size = (self._shm.size - SHM_HDR_SIZE) // 2
            self._total_size = self._shm.size
        self._seq: int = 0
        self._callosum_daemon: Optional[object] = None
        if self._owner:
            struct.pack_into(SHM_HDR_FMT, self._shm.buf, 0, 0, 0, 0, 0)

    def attach_callosum_daemon(self, daemon: Optional[object]) -> None:
        """Attach an optional AsyncCallosumWaveDaemon for lock-free read_watch() tagging."""
        self._callosum_daemon = daemon

    def poll_callosum_watch(self) -> Optional[Dict[str, object]]:
        if self._callosum_daemon is None or not hasattr(self._callosum_daemon, "read_watch"):
            return None
        snap = self._callosum_daemon.read_watch()  # type: ignore[attr-defined]
        return snap.to_dict() if snap is not None else None

    def write(self, obs: SanctuaryObservation) -> int:
        if (not obs.callosum_watch) and self._callosum_daemon is not None:
            cw = self.poll_callosum_watch()
            if cw is not None:
                obs = SanctuaryObservation(
                    tick_id=obs.tick_id,
                    eyes_rgb=obs.eyes_rgb,
                    sensors=obs.sensors,
                    weather=obs.weather,
                    callosum_watch=cw,
                    flags=obs.flags,
                )
        raw = pack_observation(obs)
        if len(raw) > self.slot_size:
            raise ValueError(f"Observation ({len(raw)} B) exceeds SHM slot size ({self.slot_size} B)")
        self._seq += 1
        slot = self._seq & 1
        off = SHM_HDR_SIZE + slot * self.slot_size
        self._shm.buf[off : off + len(raw)] = raw
        struct.pack_into(SHM_HDR_FMT, self._shm.buf, 0, self._seq, int(obs.tick_id), len(raw), slot)
        return self._seq

    def read_latest(self) -> Optional[SanctuaryObservation]:
        seq, _tick_id, nbytes, slot = struct.unpack_from(SHM_HDR_FMT, self._shm.buf, 0)
        if seq == 0 or nbytes == 0:
            return None
        off = SHM_HDR_SIZE + int(slot & 1) * self.slot_size
        data = bytes(self._shm.buf[off : off + int(nbytes)])
        return unpack_observation(data)

    def close(self) -> None:
        if hasattr(self, "_shm") and self._shm is not None:
            try:
                self._shm.close()
            finally:
                if self._owner:
                    try:
                        self._shm.unlink()
                    except FileNotFoundError:
                        pass
                self._shm = None  # type: ignore[assignment]

    def __enter__(self) -> "ShmRingTransport":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Sanctuary TCP peer disconnected")
        buf.extend(chunk)
    return bytes(buf)


def _send_frame(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack("<I", len(payload)) + payload)


def _recv_frame(sock: socket.socket) -> bytes:
    (n,) = struct.unpack("<I", _recv_exact(sock, 4))
    if n > 64 * 1024 * 1024:
        raise ValueError(f"Oversized sanctuary frame: {n} B")
    return _recv_exact(sock, n)


class TcpSanctuaryServer:
    """TCP_NODELAY framed request/reply server (works identically on loopback or 10.10.10.x)."""

    def __init__(
        self,
        step_fn: Callable[[SanctuaryMotorPacket], SanctuaryObservation],
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.step_fn = step_fn
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, int(port)))
        self._sock.listen(4)
        self._sock.settimeout(0.2)
        self.host, self.port = self._sock.getsockname()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with conn:
                while not self._stop.is_set():
                    try:
                        req_raw = _recv_frame(conn)
                    except (ConnectionError, OSError):
                        break
                    req = json.loads(req_raw.decode("utf-8"))
                    pkt = SanctuaryMotorPacket(
                        tick_id=int(req.get("tick_id", 0)),
                        commands=list(req.get("commands", [])),
                        visitor_cmd=req.get("visitor_cmd"),
                    )
                    obs = self.step_fn(pkt)
                    _send_frame(conn, pack_observation(obs))

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=1.5)


class TcpSanctuaryClient:
    """TCP_NODELAY client talking to either local or remote-GPU Sanctuary simulator."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5555, timeout_s: float = 5.0) -> None:
        self._sock = socket.create_connection((host, int(port)), timeout=float(timeout_s))
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def step(self, pkt: SanctuaryMotorPacket) -> SanctuaryObservation:
        payload = json.dumps(
            {"tick_id": int(pkt.tick_id), "commands": pkt.commands, "visitor_cmd": pkt.visitor_cmd},
            separators=(",", ":"),
        ).encode("utf-8")
        _send_frame(self._sock, payload)
        return unpack_observation(_recv_frame(self._sock))

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def __enter__(self) -> "TcpSanctuaryClient":
        return self

    def __exit__(self, *args) -> None:
        self.close()


__all__ = [
    "SANCTUARY_MAGIC",
    "CircadianWeatherSim",
    "SanctuaryObservation",
    "SanctuaryMotorPacket",
    "pack_observation",
    "unpack_observation",
    "ShmRingTransport",
    "TcpSanctuaryServer",
    "TcpSanctuaryClient",
]
