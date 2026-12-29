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
"""Phase 2C articulated analytical 3D body models for marmosets & human visitors.

All avatars compile into lightweight analytical primitives inside `WarpWorld3D`
(`prim_data`: `(B, 32, 16)`) so GPU stereo raycasting keeps full speed with zero
mesh refits or asset bloat.
  - `MarmosetAvatar3D`: 7 primitives (torso, head w/ gaze eyes, L/R white ear-tufts,
    L/R reaching hands with `owner_group=0` for P0 self-hand agency, banded tail).
  - `HumanVisitorAvatar3D`: 5 primitives (caregiver torso, gaze head, left hand,
    waving/pointing right hand, emissive held/pointer marker).
  - `encode_rgb_png`: zero-dependency stdlib zlib+struct 24-bit PNG encoder.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from torch import Tensor

from holofield.warp_world3d import (
    FLAG_EMISSIVE,
    FLAG_SOLID,
    FLAG_VISIBLE,
    PRIM_CYLINDER,
    PRIM_NONE,
    PRIM_PARTNER_HEAD,
    PRIM_SPHERE,
)

MARMOSET_PRIM_COUNT: int = 7
VISITOR_PRIM_COUNT: int = 5


def _local_to_world(
    origin: Tuple[float, float, float],
    yaw: float,
    local_xyz: Tuple[float, float, float],
    pitch: float = 0.0,
) -> Tuple[float, float, float]:
    """Rotate `(side_x, up_y, fwd_z)` by `(yaw, pitch)` and translate by `origin`."""
    lx, ly, lz = local_xyz
    cp, sp = math.cos(pitch), math.sin(pitch)
    # Pitch around X
    y1 = ly * cp - lz * sp
    z1 = ly * sp + lz * cp
    # Yaw around Y (+Z forward, +X right)
    cy, sy = math.cos(yaw), math.sin(yaw)
    wx = lx * cy + z1 * sy
    wz = -lx * sy + z1 * cy
    return (origin[0] + wx, origin[1] + y1, origin[2] + wz)


def _clear_slots(prim_data: Tensor, batch_idx: int, start_slot: int, count: int) -> None:
    prim_data[batch_idx, start_slot : start_slot + count, :].zero_()


def _set_prim(
    prim_data: Tensor,
    b: int,
    slot: int,
    kind: int,
    pos: Tuple[float, float, float],
    he: Tuple[float, float, float],
    rgb: Tuple[float, float, float],
    *,
    tex_id: int = 0,
    flags: int = FLAG_SOLID | FLAG_VISIBLE,
    yaw: float = 0.0,
    pitch: float = 0.0,
    aux14: float = 0.0,
    owner_group: int = 0,
) -> None:
    row = prim_data[b, slot]
    row.zero_()
    row[0] = float(kind)
    row[1], row[2], row[3] = float(pos[0]), float(pos[1]), float(pos[2])
    row[4], row[5], row[6] = float(he[0]), float(he[1]), float(he[2])
    row[7], row[8], row[9] = float(rgb[0]), float(rgb[1]), float(rgb[2])
    row[10] = float(tex_id)
    row[11] = float(flags)
    row[12] = float(yaw)
    row[13] = float(pitch)
    row[14] = float(aux14)
    row[15] = float(owner_group)


@dataclass
class MarmosetAvatar3D:
    """Articulated common-marmoset body model (7 analytical primitives)."""

    name: str = "Marmoset-A"
    owner_group: int = 1
    pos: Tuple[float, float, float] = (-0.75, 0.0, 0.65)
    body_yaw: float = 0.25
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    vergence: float = 0.08
    left_hand_reach: Tuple[float, float, float] = (0.28, 0.30, -0.18)
    right_hand_reach: Tuple[float, float, float] = (0.28, 0.30, 0.18)
    tail_phase: float = 0.0
    fur_rgb: Tuple[float, float, float] = (0.64, 0.46, 0.30)
    face_rgb: Tuple[float, float, float] = (0.78, 0.64, 0.52)
    tuft_rgb: Tuple[float, float, float] = (0.95, 0.94, 0.92)
    tail_rgb: Tuple[float, float, float] = (0.42, 0.34, 0.28)

    def eye_pose(self) -> Tuple[Tuple[float, float, float], float, float, float]:
        """Return `(eye_center_xyz, world_yaw, head_pitch, vergence)` for stereo rendering."""
        world_yaw = self.body_yaw + self.head_yaw
        head_c = (self.pos[0], self.pos[1] + 0.52, self.pos[2])
        eye_c = _local_to_world(head_c, world_yaw, (0.0, 0.02, 0.13), pitch=self.head_pitch)
        return eye_c, world_yaw, self.head_pitch, self.vergence

    def write_to_prim_data(self, prim_data: Tensor, batch_idx: int, start_slot: int) -> int:
        """Write 7 primitives into `prim_data[batch_idx, start_slot:start_slot+7]`."""
        s = int(start_slot)
        b = int(batch_idx)
        grp = int(self.owner_group)
        world_yaw = self.body_yaw + self.head_yaw

        # 1. Torso (sleek fur-textured cylinder, owner_group masked in self-view)
        torso_c = (self.pos[0], self.pos[1] + 0.20, self.pos[2])
        _set_prim(
            prim_data, b, s + 0, PRIM_CYLINDER,
            torso_c, (0.125, 0.18, 0.0), self.fur_rgb,
            tex_id=5, flags=FLAG_SOLID | FLAG_VISIBLE, owner_group=grp,
        )

        # 2. Head + two-eye face shader (PRIM_PARTNER_HEAD oriented by body_yaw + head_yaw, head_pitch)
        head_c = (self.pos[0], self.pos[1] + 0.50, self.pos[2])
        _set_prim(
            prim_data, b, s + 1, PRIM_PARTNER_HEAD,
            head_c, (0.155, 0.155, 0.155), self.face_rgb,
            tex_id=0, flags=FLAG_SOLID | FLAG_VISIBLE,
            yaw=world_yaw, pitch=self.head_pitch, owner_group=grp,
        )

        # 3 & 4. Wider iconic white marmoset ear-tufts (improve pixel-level head-pose readability)
        tuft_l = _local_to_world(head_c, world_yaw, (-0.155, 0.035, -0.01), pitch=self.head_pitch)
        tuft_r = _local_to_world(head_c, world_yaw, (0.155, 0.035, -0.01), pitch=self.head_pitch)
        _set_prim(
            prim_data, b, s + 2, PRIM_SPHERE,
            tuft_l, (0.072, 0.072, 0.072), self.tuft_rgb,
            tex_id=0, flags=FLAG_VISIBLE, owner_group=grp,
        )
        _set_prim(
            prim_data, b, s + 3, PRIM_SPHERE,
            tuft_r, (0.072, 0.072, 0.072), self.tuft_rgb,
            tex_id=0, flags=FLAG_VISIBLE, owner_group=grp,
        )

        # 5 & 6. Reaching hands (owner_group=0 so each marmoset SEES its own hands for P0 agency!)
        lh_fwd, lh_up, lh_side = self.left_hand_reach
        rh_fwd, rh_up, rh_side = self.right_hand_reach
        hand_l = _local_to_world(self.pos, self.body_yaw, (lh_side, lh_up, lh_fwd))
        hand_r = _local_to_world(self.pos, self.body_yaw, (rh_side, rh_up, rh_fwd))
        hand_rgb = (
            min(1.0, self.face_rgb[0] * 0.94),
            min(1.0, self.face_rgb[1] * 0.90),
            min(1.0, self.face_rgb[2] * 0.88),
        )
        _set_prim(
            prim_data, b, s + 4, PRIM_SPHERE,
            hand_l, (0.055, 0.055, 0.055), hand_rgb,
            tex_id=0, flags=FLAG_VISIBLE, owner_group=0,
        )
        _set_prim(
            prim_data, b, s + 5, PRIM_SPHERE,
            hand_r, (0.055, 0.055, 0.055), hand_rgb,
            tex_id=0, flags=FLAG_VISIBLE, owner_group=0,
        )

        # 7. Banded marmoset tail with subtle sinusoidal sway behind torso
        sway = 0.09 * math.sin(self.tail_phase)
        tail_c = _local_to_world(self.pos, self.body_yaw, (sway, 0.15, -0.21))
        _set_prim(
            prim_data, b, s + 6, PRIM_CYLINDER,
            tail_c, (0.040, 0.15, 0.0), self.tail_rgb,
            tex_id=4, flags=FLAG_VISIBLE, owner_group=grp,
        )
        return s + MARMOSET_PRIM_COUNT


@dataclass
class HumanVisitorAvatar3D:
    """Controllable Human Visitor / Caregiver avatar injected into WarpWorld3D (5 primitives)."""

    present: bool = False
    owner_group: int = 3
    pos: Tuple[float, float, float] = (0.0, 0.85, -1.75)
    yaw: float = 0.0
    pitch: float = -0.18
    wave_timer: float = 0.0
    pointing: bool = False
    held_kind: str = ""
    held_timer: float = 0.0
    tunic_rgb: Tuple[float, float, float] = (0.20, 0.56, 0.78)
    head_rgb: Tuple[float, float, float] = (0.86, 0.70, 0.58)

    def write_to_prim_data(self, prim_data: Tensor, batch_idx: int, start_slot: int) -> int:
        """Write 5 visitor primitives when present=True, else clear those 5 slots to PRIM_NONE."""
        s = int(start_slot)
        b = int(batch_idx)
        if not self.present:
            _clear_slots(prim_data, b, s, VISITOR_PRIM_COUNT)
            return s + VISITOR_PRIM_COUNT

        grp = int(self.owner_group)
        px, py, pz = self.pos
        # 1. Recognizable teal-blue caregiver tunic torso
        torso_c = (px, max(0.32, py - 0.38), pz)
        _set_prim(
            prim_data, b, s + 0, PRIM_CYLINDER,
            torso_c, (0.21, 0.34, 0.0), self.tunic_rgb,
            tex_id=0, flags=FLAG_SOLID | FLAG_VISIBLE, owner_group=grp,
        )

        # 2. Gaze-oriented visitor head
        head_c = (px, py, pz)
        _set_prim(
            prim_data, b, s + 1, PRIM_PARTNER_HEAD,
            head_c, (0.18, 0.18, 0.18), self.head_rgb,
            tex_id=0, flags=FLAG_SOLID | FLAG_VISIBLE,
            yaw=self.yaw, pitch=self.pitch, owner_group=grp,
        )

        # 3. Left hand (visible to self & marmosets)
        lh = _local_to_world((px, py - 0.24, pz), self.yaw, (-0.28, -0.06, 0.26))
        _set_prim(
            prim_data, b, s + 2, PRIM_SPHERE,
            lh, (0.072, 0.072, 0.072), self.head_rgb,
            tex_id=0, flags=FLAG_VISIBLE, owner_group=0,
        )

        # 4. Right pointing / waving hand
        if self.wave_timer > 0.0:
            wave_dx = 0.10 * math.sin(self.wave_timer * 14.0)
            wave_up = 0.22 + 0.08 * math.cos(self.wave_timer * 14.0)
            rh = _local_to_world((px, py - 0.12, pz), self.yaw, (0.30 + wave_dx, wave_up, 0.42))
        elif self.pointing:
            rh = _local_to_world((px, py - 0.12, pz), self.yaw, (0.18, -0.04, 0.62), pitch=self.pitch)
        else:
            rh = _local_to_world((px, py - 0.24, pz), self.yaw, (0.28, -0.06, 0.28))
        _set_prim(
            prim_data, b, s + 3, PRIM_SPHERE,
            rh, (0.075, 0.075, 0.075), self.head_rgb,
            tex_id=0, flags=FLAG_VISIBLE, owner_group=0,
        )

        # 5. Emissive pointer / held item marker when waving, pointing, or holding
        if self.wave_timer > 0.0 or self.pointing or self.held_kind:
            if self.held_kind == "fruit":
                m_rgb = (0.96, 0.22, 0.18)
            elif self.held_kind == "drink":
                m_rgb = (0.20, 0.50, 0.98)
            else:
                m_rgb = (0.98, 0.78, 0.22)
            mk = (rh[0], rh[1] + 0.11, rh[2])
            _set_prim(
                prim_data, b, s + 4, PRIM_SPHERE,
                mk, (0.065, 0.065, 0.065), m_rgb,
                tex_id=0, flags=FLAG_VISIBLE | FLAG_EMISSIVE, owner_group=0,
            )
        else:
            _set_prim(
                prim_data, b, s + 4, PRIM_NONE,
                (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                flags=0, owner_group=0,
            )
        return s + VISITOR_PRIM_COUNT


def encode_rgb_png(rgb_hwc: Tensor | np.ndarray, compress_level: int = 1) -> bytes:
    """Zero-dependency stdlib zlib+struct 24-bit RGB PNG encoder (`< 2 ms` @ 320x200)."""
    if isinstance(rgb_hwc, Tensor):
        arr = (rgb_hwc.detach().clamp(0.0, 1.0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    else:
        arr = np.asarray(rgb_hwc)
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {tuple(arr.shape)}")
    h, w, _ = arr.shape
    raw_rows = np.concatenate([np.zeros((h, 1), dtype=np.uint8), arr.reshape(h, w * 3)], axis=1)
    compressed = zlib.compress(raw_rows.tobytes(), level=int(compress_level))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", compressed) + _chunk(b"IEND", b"")


__all__ = [
    "MARMOSET_PRIM_COUNT",
    "VISITOR_PRIM_COUNT",
    "MarmosetAvatar3D",
    "HumanVisitorAvatar3D",
    "encode_rgb_png",
]
