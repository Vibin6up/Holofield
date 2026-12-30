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
"""Phase 2C interactive 3D Observatory Portal for visiting & talking to marmosets.

Launch:
  python3 -m holofield.observatory --web --world 3d --lan --port 8766
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple
from urllib.parse import urlparse

import torch
from torch import Tensor

from holofield.avatars3d import (
    MARMOSET_PRIM_COUNT,
    VISITOR_PRIM_COUNT,
    HumanVisitorAvatar3D,
    MarmosetAvatar3D,
    _set_prim,
    encode_rgb_png,
)
from holofield.brain3d import EmbodiedMarmoset3D
from holofield.induction_cache import BitwiseXORInductionCache
from holofield.locomotion3d import MarmosetMotorPolicy3D
from holofield.marmoset_world import DualMarmosetWorld
from holofield.moram import ProductKeyMoRAM
from holofield.recursive_language import (
    RecursiveGHRRCodec,
    ResonatorListener,
    SequentialResonatorSpeaker,
    ground_3d_telemetry_to_utterance,
)
from holofield.schema_compiler import SchemaCompiler, encode_relational_situation_key
from holofield.sanctuary_transport import CircadianWeatherSim
from holofield.vision3d import BinocularS2VisualCortex3D
from holofield.warp_world3d import (
    FLAG_CLIMBABLE,
    FLAG_EMISSIVE,
    FLAG_SOLID,
    FLAG_VISIBLE,
    MAX_PRIMS,
    PRIM_BOX,
    PRIM_CYLINDER,
    PRIM_RAMP,
    PRIM_SLATTED_FENCE,
    PRIM_SPHERE,
    WarpWorld3D,
    has_warp_cuda,
)

CameraMode = Literal["spectator", "visitor", "eye_a", "eye_b"]

SLOT_MARM_A = 0
SLOT_MARM_B = SLOT_MARM_A + MARMOSET_PRIM_COUNT  # 7
SLOT_VISITOR = SLOT_MARM_B + MARMOSET_PRIM_COUNT  # 14
SLOT_OBJECTS = SLOT_VISITOR + VISITOR_PRIM_COUNT  # 19 (legacy 2-agent default)

# Canonical troop roster (owner_group=3 reserved for HumanVisitorAvatar3D)
TROOP_ROSTER: Tuple[Dict[str, object], ...] = (
    {
        "name": "Momo",
        "owner_group": 1,
        "pos": (-0.90, 0.0, 0.72),
        "yaw": math.pi * 0.85,
        "fur_rgb": (0.64, 0.46, 0.30),
        "face_rgb": (0.79, 0.65, 0.53),
        "tail_rgb": (0.42, 0.34, 0.28),
        "accent": "#f0b429",
    },
    {
        "name": "Pip",
        "owner_group": 2,
        "pos": (0.90, 0.0, 0.78),
        "yaw": -math.pi * 0.85,
        "fur_rgb": (0.58, 0.54, 0.64),
        "face_rgb": (0.80, 0.70, 0.66),
        "tail_rgb": (0.40, 0.36, 0.46),
        "accent": "#b388ff",
    },
    {
        "name": "Kiki",
        "owner_group": 4,
        "pos": (-0.30, 0.0, 1.55),
        "yaw": math.pi,
        "fur_rgb": (0.76, 0.60, 0.34),
        "face_rgb": (0.86, 0.74, 0.58),
        "tail_rgb": (0.46, 0.38, 0.24),
        "accent": "#39c5cf",
    },
    {
        "name": "Luna",
        "owner_group": 5,
        "pos": (0.42, 0.0, 1.62),
        "yaw": -math.pi * 0.92,
        "fur_rgb": (0.48, 0.38, 0.36),
        "face_rgb": (0.84, 0.78, 0.74),
        "tail_rgb": (0.30, 0.24, 0.24),
        "accent": "#f778ba",
    },
    {
        "name": "Taro",
        "owner_group": 6,
        "pos": (-1.55, 0.0, 1.45),
        "yaw": math.pi * 0.7,
        "fur_rgb": (0.46, 0.40, 0.56),
        "face_rgb": (0.78, 0.70, 0.72),
        "tail_rgb": (0.32, 0.28, 0.40),
        "accent": "#56d364",
    },
    {
        "name": "Yuzu",
        "owner_group": 7,
        "pos": (1.55, 0.0, 1.45),
        "yaw": -math.pi * 0.7,
        "fur_rgb": (0.80, 0.68, 0.28),
        "face_rgb": (0.88, 0.80, 0.62),
        "tail_rgb": (0.50, 0.42, 0.18),
        "accent": "#ffa657",
    },
)


def _is_private_client(ip_str: str) -> bool:
    raw = ip_str.strip()
    if raw.startswith("::ffff:"):
        raw = raw[7:]
    try:
        addr = ipaddress.ip_address(raw)
    except ValueError:
        return False
    return bool(addr.is_loopback or addr.is_private)


def _clamp_angle_diff(target: float, current: float) -> float:
    return (target - current + math.pi) % (2.0 * math.pi) - math.pi


def _upscale_nearest(img_hwc: Tensor, scale: int) -> Tensor:
    s = max(1, int(scale))
    return img_hwc.repeat_interleave(s, dim=0).repeat_interleave(s, dim=1)


class InteractiveWorld3D:
    """Live 3D room hosting two articulated marmosets, a Human Visitor avatar & chat."""

    def __init__(
        self,
        seed: int = 20261227,
        device: str | None = None,
        checkpoint_dir: str | Path | None = None,
        llm_config: object | None = None,
        enable_rule_flips: bool = False,
        pragmatic_only: bool = False,
        closed_loop_3d: bool = True,
        prelinguistic_only: bool = False,
        vision3d_weights_path: str | Path | None = None,
        troop_size: int = 2,
        eye_size: int = 32,
        day_length_sec: float = 900.0,
        bilateral_v4: bool = True,
        ecological_v45: bool | None = None,
    ) -> None:
        self.seed = int(seed)
        self.bilateral_v4 = bool(bilateral_v4)
        if device is None:
            dev = "cuda" if has_warp_cuda() else "cpu"
        else:
            dev = device
        self.device = dev
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.closed_loop_3d = bool(closed_loop_3d)
        self.prelinguistic_only = bool(prelinguistic_only)
        self.troop_size = max(2, min(len(TROOP_ROSTER), int(troop_size)))
        self.ecological_v45: bool = (self.troop_size >= 4) if ecological_v45 is None else bool(ecological_v45)
        self.eye_size = int(eye_size)
        self.day_length_sec = max(10.0, float(day_length_sec))
        self.slot_marm_base = 0
        self.slot_visitor = self.troop_size * MARMOSET_PRIM_COUNT
        self.slot_objects = self.slot_visitor + VISITOR_PRIM_COUNT
        self.selected_eye_idx: int = 0
        self.weather_sim = CircadianWeatherSim(day_length_sec=self.day_length_sec, seed=self.seed)
        self._manual_cct: bool = False
        rhw = 4.6 if self.ecological_v45 else 3.2
        rhd = 4.6 if self.ecological_v45 else 3.2
        rhh = 3.2 if self.ecological_v45 else 2.7
        self.world = WarpWorld3D(
            batch_size=1,
            height=self.eye_size,
            width=self.eye_size,
            gamma_fov=1.6,
            room_half_w=rhw,
            room_half_d=rhd,
            room_h=rhh,
            device=dev,
            use_warp=(dev == "cuda" and has_warp_cuda()),
            seed=self.seed,
        )
        self.brain_world = DualMarmosetWorld(
            seed=self.seed,
            checkpoint_dir=checkpoint_dir,
            enable_rule_flips=enable_rule_flips,
            pragmatic_only=pragmatic_only,
            llm_config=llm_config,  # type: ignore[arg-type]
            bilateral_v4=self.bilateral_v4,
        )
        # Shared eval BinocularS2VisualCortex3D (keeps VRAM low); independent brains/memory per agent
        self.vision3d_weights_loaded: bool = False
        self.vision3d = BinocularS2VisualCortex3D(
            img_size=self.eye_size,
            use_fused_cuda=(dev == "cuda"),
            use_mono_kernel=(dev == "cuda"),
            bilateral_v4=self.bilateral_v4,
            seed=self.seed,
        ).to(dev)
        if vision3d_weights_path is not None:
            wpath: Optional[Path] = Path(vision3d_weights_path)
        elif self.checkpoint_dir is not None:
            w64 = self.checkpoint_dir / f"vision3d_{self.eye_size}.pt"
            wpath = w64 if w64.exists() else (self.checkpoint_dir / "vision3d.pt" if self.eye_size == 32 else None)
        else:
            wpath = None
        if wpath is not None and wpath.exists():
            state = torch.load(str(wpath), map_location=dev, weights_only=True)
            self.vision3d.load_state_dict(state)
            self.vision3d_weights_loaded = True
        self.vision3d.eval()
        self.motor3d_weights_loaded: bool = False
        self.motor_policy: Optional[MarmosetMotorPolicy3D] = None
        mpath = (self.checkpoint_dir / "motor3d.pt") if self.checkpoint_dir is not None else None
        if mpath is not None and mpath.exists():
            mp = MarmosetMotorPolicy3D().to(dev)
            mp.load_state_dict(torch.load(str(mpath), map_location=dev, weights_only=True))
            mp.eval()
            self.motor_policy = mp
            self.motor3d_weights_loaded = True

        self.troop_accents: List[str] = []
        self.brains_3d: List[EmbodiedMarmoset3D] = []
        self.marmosets: List[MarmosetAvatar3D] = []
        self.word_caches: List[BitwiseXORInductionCache] = []
        self._vels: List[Tuple[float, float, float]] = []
        self._dyaws: List[float] = []
        self._bumpeds: List[bool] = []
        self._rewards: List[float] = []
        self._fall_impulses: List[float] = []
        self._on_climbables: List[bool] = []
        self._event_tags: List[str] = []
        self._drink_cooldowns: List[int] = []
        self._last_actions: List[str] = []
        self._eyes_l: List[Tensor] = []
        self._eyes_r: List[Tensor] = []
        for idx in range(self.troop_size):
            spec = TROOP_ROSTER[idx]
            name = str(spec["name"])
            self.troop_accents.append(str(spec["accent"]))
            br = EmbodiedMarmoset3D(
                name,
                vision3d=self.vision3d,
                motor_policy=self.motor_policy,
                seed=self.seed + idx * 17,
                img_size=self.eye_size,
                bilateral_v4=self.bilateral_v4,
                ecological_v45=self.ecological_v45,
                device=dev,
            )
            if self.checkpoint_dir is not None:
                ckpt_file = self.checkpoint_dir / (
                    "brain_3d_a.json" if idx == 0 else ("brain_3d_b.json" if idx == 1 else f"brain_3d_{name.lower()}.json")
                )
                br.load_checkpoint(ckpt_file)
                mp_file = self.checkpoint_dir / (
                    "moram_a.pbkc" if idx == 0 else ("moram_b.pbkc" if idx == 1 else f"moram_{name.lower()}.pbkc")
                )
                if mp_file.exists():
                    try:
                        br.moram.import_pbkc(mp_file)
                    except Exception:
                        pass
            self.brains_3d.append(br)
            self.marmosets.append(
                MarmosetAvatar3D(
                    name=name,
                    owner_group=int(spec["owner_group"]),  # type: ignore[arg-type]
                    pos=spec["pos"],  # type: ignore[arg-type]
                    body_yaw=float(spec["yaw"]),  # type: ignore[arg-type]
                    fur_rgb=spec["fur_rgb"],  # type: ignore[arg-type]
                    face_rgb=spec["face_rgb"],  # type: ignore[arg-type]
                    tail_rgb=spec["tail_rgb"],  # type: ignore[arg-type]
                )
            )
            self.word_caches.append(BitwiseXORInductionCache(window_size=256, n_symbols=8))
            self._vels.append((0.0, 0.0, 0.0))
            self._dyaws.append(0.0)
            self._bumpeds.append(False)
            self._rewards.append(0.0)
            self._fall_impulses.append(0.0)
            self._on_climbables.append(False)
            self._event_tags.append("")
            self._drink_cooldowns.append(0)
            self._last_actions.append("")
            self._eyes_l.append(torch.zeros((self.eye_size, self.eye_size, 3), dtype=torch.float32))
            self._eyes_r.append(torch.zeros((self.eye_size, self.eye_size, 3), dtype=torch.float32))

        # Backward-compat aliases for Momo (index 0) and Pip (index 1)
        self.brain_3d_a = self.brains_3d[0]
        self.brain_3d_b = self.brains_3d[1]
        self.marm_a = self.marmosets[0]
        self.marm_b = self.marmosets[1]
        self.word_cache_a = self.word_caches[0]
        self.word_cache_b = self.word_caches[1]
        self._spawn_rng = __import__("random").Random(self.seed + 707)
        self.codec_3d = RecursiveGHRRCodec(n_blocks=512, seed=self.seed)
        self._res_listener_3d = ResonatorListener(self.codec_3d)
        self._res_speaker_3d = SequentialResonatorSpeaker(codec=self.codec_3d)
        self._switch_latched: bool = False
        self._last_day_index: int = -1
        self._daily_fruits_meta: List[Dict[str, object]] = []
        self._recent_calls: List[Dict[str, object]] = []
        self.switches_triggered: int = 0
        self.tree_climbs: int = 0
        self.drinks_count: int = 0
        self.falls_count: int = 0
        self.acoustic_calls_emitted: int = 0
        self.acoustic_coop_hits: int = 0
        self.moram = ProductKeyMoRAM(n_half=128, slot_dim=32, max_slots_per_bucket=4, seed=self.seed)
        self.schema_compiler = SchemaCompiler(self.moram, d_k=32)
        self._dialogue_3d: List[Dict[str, object]] = []
        self._attention_log: List[Dict[str, object]] = []
        self._tick_snapshots: Dict[int, Dict[str, object]] = {}
        self._custom_aliases_3d: Dict[str, Tuple[str, ...]] = {}
        if self.checkpoint_dir is not None:
            pbkc_path = self.checkpoint_dir / "moram.pbkc"
            if pbkc_path.exists():
                try:
                    self.moram.import_pbkc(pbkc_path)
                except Exception:
                    pass
            aliases_path = self.checkpoint_dir / "aliases_3d.json"
            if aliases_path.exists():
                try:
                    loaded_aliases = json.loads(aliases_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_aliases, dict):
                        for aw, toks in loaded_aliases.items():
                            if isinstance(toks, list) and toks:
                                clean_toks = tuple(str(t).strip().lower() for t in toks if str(t).strip())
                                if clean_toks:
                                    self.codec_3d.register_alias_geodesic(str(aw), clean_toks)
                                    self._custom_aliases_3d[str(aw)] = clean_toks
                except Exception:
                    pass
        self.cct_kelvin: float = 5500.0
        self.camera_mode: CameraMode = "spectator"
        self.cam_pos: Tuple[float, float, float] = (0.0, 1.45, -2.70)
        self.cam_yaw: float = 0.0
        self.cam_pitch: float = -0.28

        self.visitor = HumanVisitorAvatar3D(
            present=False,
            owner_group=3,
            pos=(0.0, 0.88, -1.75),
            yaw=0.0,
            pitch=-0.16,
        )

        self._next_obj_slot: int = self.slot_objects + 6
        self._tick: int = 0
        self._eye_a_l = self._eyes_l[0]
        self._eye_a_r = self._eyes_r[0]
        self._eye_b_l = self._eyes_l[1]
        self._eye_b_r = self._eyes_r[1]
        self._dropped_count: int = 0
        self._last_object_kind: str = "fruit"
        self.reset()

    def reset(self) -> None:
        self._tick = 0
        self._manual_cct = False
        self.cct_kelvin = 5500.0
        self.world.prim_data.zero_()
        self.world.set_illuminant_cct(self.cct_kelvin, light_pos=(0.6, 2.3, -0.4), ambient=0.34)
        for idx, marm in enumerate(self.marmosets):
            spec = TROOP_ROSTER[idx]
            marm.pos = spec["pos"]  # type: ignore[assignment]
            marm.body_yaw = float(spec["yaw"])  # type: ignore[arg-type]
            marm.head_yaw = 0.0
            marm.head_pitch = 0.0
        self.visitor.present = (self.camera_mode == "visitor")
        self.visitor.pos = (0.0, 0.88, -1.75)
        self.visitor.yaw = 0.0
        self.visitor.pitch = -0.16
        self.visitor.wave_timer = 0.0
        self.visitor.pointing = False
        self.visitor.held_kind = ""
        self.visitor.held_timer = 0.0

        # Default interactive sanctuary objects (slots self.slot_objects + ...)
        so = self.slot_objects
        if self.ecological_v45:
            # 1. Permanent East water stream (2 blue cylinder segments — never teleports!)
            _set_prim(
                self.world.prim_data, 0, so + 0, PRIM_CYLINDER,
                (3.35, 0.30, -0.85), (0.22, 0.30, 0.0), (0.18, 0.48, 0.94),
                tex_id=3, flags=FLAG_SOLID | FLAG_VISIBLE, owner_group=0,
            )
            _set_prim(
                self.world.prim_data, 0, so + 1, PRIM_CYLINDER,
                (3.35, 0.30, 0.45), (0.22, 0.30, 0.0), (0.18, 0.48, 0.94),
                tex_id=3, flags=FLAG_SOLID | FLAG_VISIBLE, owner_group=0,
            )
            # 2. NW slatted fence (detour puzzle)
            _set_prim(
                self.world.prim_data, 0, so + 2, PRIM_SLATTED_FENCE,
                (-1.95, 0.38, 1.55), (1.15, 0.38, 0.05), (0.64, 0.46, 0.28),
                tex_id=2, flags=FLAG_SOLID | FLAG_VISIBLE, aux14=0.22, owner_group=0,
            )
            # 3. NE climbable tree branch ramp (z=0.85, y=0.0 -> z=2.55, y=1.04), vivid mossy-lime cue
            _set_prim(
                self.world.prim_data, 0, so + 3, PRIM_RAMP,
                (1.85, 0.52, 1.70), (0.46, 0.52, 0.85), (0.22, 0.78, 0.24),
                tex_id=3, flags=FLAG_CLIMBABLE | FLAG_VISIBLE, owner_group=0,
            )
            # 4. SE emissive amber lever/switch (drops hanging fruit y=1.62 -> 0.24)
            _set_prim(
                self.world.prim_data, 0, so + 4, PRIM_BOX,
                (2.10, 0.22, -2.15), (0.18, 0.22, 0.18), (0.98, 0.78, 0.18),
                tex_id=0, flags=FLAG_SOLID | FLAG_VISIBLE | FLAG_EMISSIVE, owner_group=0,
            )
            # 5. SW warm dry shelter hearth beacon (under_roof: x < -1.5 and z < -1.5)
            _set_prim(
                self.world.prim_data, 0, so + 5, PRIM_SPHERE,
                (-3.10, 0.22, -3.10), (0.24, 0.24, 0.24), (1.00, 0.48, 0.12),
                tex_id=0, flags=FLAG_VISIBLE | FLAG_EMISSIVE, owner_group=0,
            )
            # 6. NE tree trunk + 7. elevated canopy platform (top y = 1.04 m)
            _set_prim(
                self.world.prim_data, 0, so + 6, PRIM_CYLINDER,
                (1.85, 0.72, 3.05), (0.24, 0.72, 0.0), (0.48, 0.34, 0.22),
                tex_id=2, flags=FLAG_SOLID | FLAG_VISIBLE, owner_group=0,
            )
            _set_prim(
                self.world.prim_data, 0, so + 7, PRIM_BOX,
                (1.85, 0.96, 2.95), (0.62, 0.08, 0.55), (0.26, 0.54, 0.24),
                tex_id=3, flags=FLAG_CLIMBABLE | FLAG_VISIBLE, owner_group=0,
            )
            self._switch_latched = False
            self._recent_calls = []
            # Start cleanly at sunrise (phase=0.25, warming daytime) rather than midnight
            self.weather_sim.sim_time_s = 0.25 * self.day_length_sec
            self.weather_sim._recompute()
            self._last_day_index = self._dawn_day_index()
            self._spawn_daily_fruits(max(0, self._last_day_index))
            self._next_obj_slot = so + 13
        else:
            _set_prim(
                self.world.prim_data, 0, so + 0, PRIM_SPHERE,
                (-0.12, 0.22, 1.05), (0.22, 0.22, 0.22), (0.94, 0.22, 0.18),
                tex_id=0, flags=FLAG_SOLID | FLAG_VISIBLE, owner_group=0,
            )
            _set_prim(
                self.world.prim_data, 0, so + 1, PRIM_CYLINDER,
                (1.18, 0.28, 1.25), (0.16, 0.28, 0.0), (0.18, 0.48, 0.94),
                tex_id=3, flags=FLAG_SOLID | FLAG_VISIBLE, owner_group=0,
            )
            _set_prim(
                self.world.prim_data, 0, so + 2, PRIM_SLATTED_FENCE,
                (-1.15, 0.36, -0.15), (0.68, 0.36, 0.04), (0.64, 0.46, 0.28),
                tex_id=2, flags=FLAG_SOLID | FLAG_VISIBLE, aux14=0.22, owner_group=0,
            )
            _set_prim(
                self.world.prim_data, 0, so + 3, PRIM_RAMP,
                (-1.85, 0.14, 1.15), (0.48, 0.14, 0.65), (0.56, 0.58, 0.62),
                tex_id=3, flags=FLAG_CLIMBABLE | FLAG_VISIBLE, owner_group=0,
            )
            _set_prim(
                self.world.prim_data, 0, so + 4, PRIM_BOX,
                (1.65, 0.22, -0.35), (0.16, 0.22, 0.16), (0.96, 0.74, 0.18),
                tex_id=0, flags=FLAG_SOLID | FLAG_VISIBLE | FLAG_EMISSIVE, owner_group=0,
            )
            # Cozy warm hearth / shelter beacon in indoor corner (x < -0.5, z < -0.5)
            _set_prim(
                self.world.prim_data, 0, so + 5, PRIM_SPHERE,
                (-2.15, 0.18, -1.75), (0.20, 0.20, 0.20), (1.00, 0.48, 0.12),
                tex_id=0, flags=FLAG_VISIBLE | FLAG_EMISSIVE, owner_group=0,
            )
            self._next_obj_slot = so + 6
        self._sync_avatars()
        self._render_marmoset_eyes()

    def _spawn_daily_fruits(self, day_idx: int) -> List[Dict[str, object]]:
        """Spawn 1-5 scarce fruits once per circadian dawn across 3 puzzle tiers (0 mid-day respawns)."""
        so = self.slot_objects
        self._switch_latched = False
        counts_sched = (2, 1, 3, 2, 4, 1, 5, 3)
        n_fruits = counts_sched[(int(day_idx) + int(self.seed)) % len(counts_sched)]
        tier_sites: List[Tuple[str, Tuple[float, float, float]]] = [
            ("tree", (1.85, 1.26, 2.95)),
            ("switch", (2.10, 1.62, -3.15)),
            ("fenced", (-2.15, 0.24, 2.85)),
            ("far_ground_sw", (-3.25, 0.24, 2.35)),
            ("far_ground_s", (0.35, 0.24, -3.45)),
        ]
        # Rotate primary puzzle tier so 1-fruit lean days cover tree, switch, and fenced puzzles
        rot = (int(day_idx) + int(self.seed)) % 3
        order = [tier_sites[rot]] + [tier_sites[i] for i in range(3) if i != rot] + tier_sites[3:]
        chosen = order[:n_fruits]
        self._daily_fruits_meta = []
        for k in range(5):
            slot = so + 8 + k
            if k < len(chosen):
                tier, pos = chosen[k]
                _set_prim(
                    self.world.prim_data, 0, slot, PRIM_SPHERE,
                    pos, (0.24, 0.24, 0.24), (0.94, 0.20, 0.18),
                    tex_id=0, flags=FLAG_SOLID | FLAG_VISIBLE, owner_group=0,
                )
                self._daily_fruits_meta.append(
                    {"slot": slot, "tier": tier, "eaten": False, "eaten_by": "", "eaten_tick": -1}
                )
            else:
                self.world.prim_data[0, slot].zero_()
        return list(self._daily_fruits_meta)

    def _active_fruits_remaining(self) -> int:
        if not self.ecological_v45:
            return 1
        return sum(1 for f in self._daily_fruits_meta if not bool(f.get("eaten", True)))

    def _dawn_day_index(self) -> int:
        return int(math.floor(self.weather_sim.sim_time_s / max(10.0, self.day_length_sec) - 0.25 + 1e-6))

    def _compute_surface_elevation(self, nx: float, nz: float, old_y: float) -> Tuple[float, bool, float]:
        """Compute true 3D surface y on NE climbable branch ramp & canopy platform + fall impulse."""
        ny = 0.0
        on_climb = False
        if abs(nx - 1.85) <= 0.64 and 2.38 <= nz <= 3.52 and old_y >= 0.55:
            ny = 1.04
            on_climb = True
        elif abs(nx - 1.85) <= 0.66 and 0.70 <= nz <= 2.58:
            frac = max(0.0, min(1.0, (nz - 0.75) / 1.80))
            ramp_y = 1.04 * frac
            if old_y <= ramp_y + 0.35:
                ny = ramp_y
                on_climb = True
        fall_imp = 0.0
        drop = float(old_y) - float(ny)
        if drop >= 0.42:
            fall_imp = 0.55 + 0.90 * drop
        return (ny, on_climb, fall_imp)

    def _sync_avatars(self) -> None:
        for idx, marm in enumerate(self.marmosets):
            marm.write_to_prim_data(self.world.prim_data, 0, self.slot_marm_base + idx * MARMOSET_PRIM_COUNT)
        self.visitor.write_to_prim_data(self.world.prim_data, 0, self.slot_visitor)

    def _render_marmoset_eyes(self) -> None:
        for idx, marm in enumerate(self.marmosets):
            eye_c, wyaw, wpitch, verg = marm.eye_pose()
            self.world.agent_state[0, 0] = eye_c[0]
            self.world.agent_state[0, 1] = eye_c[1]
            self.world.agent_state[0, 2] = eye_c[2]
            self.world.agent_state[0, 6] = wyaw
            self.world.agent_state[0, 7] = wpitch
            self.world.agent_state[0, 8] = verg
            el, er = self.world.render_binocular(ignore_group=marm.owner_group)
            self._eyes_l[idx] = el[0].detach().cpu().clone()
            self._eyes_r[idx] = er[0].detach().cpu().clone()
        self._eye_a_l = self._eyes_l[0]
        self._eye_a_r = self._eyes_r[0]
        self._eye_b_l = self._eyes_l[1]
        self._eye_b_r = self._eyes_r[1]

    def _aim_marmoset_at(self, marm: MarmosetAvatar3D, target: Tuple[float, float, float], dt: float) -> None:
        dx = target[0] - marm.pos[0]
        dy = target[1] - (marm.pos[1] + 0.52)
        dz = target[2] - marm.pos[2]
        dist_xz = max(1e-4, math.hypot(dx, dz))
        desired_yaw = math.atan2(dx, dz)
        desired_pitch = max(-0.55, min(0.55, math.atan2(dy, dist_xz)))
        rel_yaw = _clamp_angle_diff(desired_yaw, marm.body_yaw)
        # Smooth body turn if target lies past comfortable neck range
        if abs(rel_yaw) > 0.75:
            marm.body_yaw += 0.20 * _clamp_angle_diff(desired_yaw, marm.body_yaw)
            rel_yaw = _clamp_angle_diff(desired_yaw, marm.body_yaw)
        clamped_head = max(-0.85, min(0.85, rel_yaw))
        marm.head_yaw += min(1.0, 4.0 * dt) * (clamped_head - marm.head_yaw)
        marm.head_pitch += min(1.0, 4.0 * dt) * (desired_pitch - marm.head_pitch)
        # Vergence reflex tracks target distance gently
        marm.vergence = max(0.03, min(0.50, 2.0 * math.atan2(0.0325, max(0.25, dist_xz))))

    def save_checkpoint(self) -> Dict[str, object]:
        if self.checkpoint_dir is None:
            return {"ok": False, "reason": "NO_CHECKPOINT_DIR"}
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for idx, br in enumerate(self.brains_3d):
            fname = "brain_3d_a.json" if idx == 0 else ("brain_3d_b.json" if idx == 1 else f"brain_3d_{br.name.lower()}.json")
            br.save_checkpoint(self.checkpoint_dir / fname)
            mp_name = "moram_a.pbkc" if idx == 0 else ("moram_b.pbkc" if idx == 1 else f"moram_{br.name.lower()}.pbkc")
            br.moram.export_pbkc(self.checkpoint_dir / mp_name)
        self.moram.export_pbkc(self.checkpoint_dir / "moram.pbkc")
        aliases_path = self.checkpoint_dir / "aliases_3d.json"
        tmp_a = aliases_path.with_suffix(".tmp")
        with open(tmp_a, "w", encoding="utf-8") as fh:
            json.dump({k: list(v) for k, v in self._custom_aliases_3d.items()}, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_a, 0o600)
        os.replace(tmp_a, aliases_path)
        if self.ecological_v45:
            eco_path = self.checkpoint_dir / "ecological_world_state.json"
            eco_payload = {
                "tick": int(self._tick),
                "sim_time_s": float(self.weather_sim.sim_time_s),
                "day_index": int(self.weather_sim.day_index),
                "switch_latched": bool(self._switch_latched),
                "switches_triggered": int(self.switches_triggered),
                "tree_climbs": int(self.tree_climbs),
                "drinks_count": int(self.drinks_count),
                "falls_count": int(self.falls_count),
                "acoustic_calls_emitted": int(self.acoustic_calls_emitted),
                "acoustic_coop_hits": int(self.acoustic_coop_hits),
                "daily_fruits_meta": list(self._daily_fruits_meta),
                "marmosets": [
                    {
                        "name": m.name,
                        "pos": [float(c) for c in m.pos],
                        "body_yaw": float(m.body_yaw),
                        "head_yaw": float(m.head_yaw),
                        "head_pitch": float(m.head_pitch),
                    }
                    for m in self.marmosets
                ],
            }
            tmp_e = eco_path.with_suffix(".tmp")
            with open(tmp_e, "w", encoding="utf-8") as fh:
                json.dump(eco_payload, fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp_e, 0o600)
            os.replace(tmp_e, eco_path)
        self.brain_world.save_checkpoint()
        return {"ok": True, "dir": str(self.checkpoint_dir), "moram_facts": int(self.moram.fact_count)}

    def load_ecological_world_state(self) -> bool:
        """Restore ecological sanctuary state (weather clock, positions, daily fruits, counters)."""
        if self.checkpoint_dir is None or not self.ecological_v45:
            return False
        eco_path = self.checkpoint_dir / "ecological_world_state.json"
        if not eco_path.exists():
            return False
        data = json.loads(eco_path.read_text(encoding="utf-8"))
        self._tick = int(data.get("tick", self._tick))
        self.weather_sim.sim_time_s = float(data.get("sim_time_s", self.weather_sim.sim_time_s))
        self.weather_sim._recompute()
        self._last_day_index = int(self.weather_sim.day_index)
        self._switch_latched = bool(data.get("switch_latched", False))
        self.switches_triggered = int(data.get("switches_triggered", 0))
        self.tree_climbs = int(data.get("tree_climbs", 0))
        self.drinks_count = int(data.get("drinks_count", 0))
        self.falls_count = int(data.get("falls_count", 0))
        self.acoustic_calls_emitted = int(data.get("acoustic_calls_emitted", 0))
        self.acoustic_coop_hits = int(data.get("acoustic_coop_hits", 0))
        self._spawn_daily_fruits(self._last_day_index)
        meta_loaded = data.get("daily_fruits_meta")
        if isinstance(meta_loaded, list) and meta_loaded:
            self._daily_fruits_meta = [dict(x) for x in meta_loaded]
            for fm in self._daily_fruits_meta:
                slot = int(fm.get("slot", -1))
                if 0 <= slot < MAX_PRIMS:
                    if bool(fm.get("eaten", False)):
                        self.world.prim_data[0, slot, 11] = 0.0
                    elif self._switch_latched and fm.get("tier") == "switch":
                        self.world.prim_data[0, slot, 2] = 0.24
        m_list = data.get("marmosets")
        if isinstance(m_list, list):
            for idx, md in enumerate(m_list[: len(self.marmosets)]):
                if isinstance(md, dict) and isinstance(md.get("pos"), list) and len(md["pos"]) == 3:
                    p = md["pos"]
                    self.marmosets[idx].pos = (float(p[0]), float(p[1]), float(p[2]))
                    self.marmosets[idx].body_yaw = float(md.get("body_yaw", self.marmosets[idx].body_yaw))
                    self.marmosets[idx].head_yaw = float(md.get("head_yaw", 0.0))
                    self.marmosets[idx].head_pitch = float(md.get("head_pitch", 0.0))
        self._sync_avatars()
        self._render_marmoset_eyes()
        return True

    def _apply_motor(
        self,
        marm: MarmosetAvatar3D,
        other_marm: MarmosetAvatar3D,
        motor: Dict[str, float],
        dt: float,
    ) -> Tuple[float, float, float, bool]:
        fwd = float(motor.get("fwd", 0.0))
        strafe = float(motor.get("strafe", 0.0))
        body_dyaw = float(motor.get("body_dyaw", 0.0))
        head_dyaw = float(motor.get("head_dyaw", 0.0))
        head_dpitch = float(motor.get("head_dpitch", 0.0))
        reach = float(motor.get("hand_reach", 0.28))

        old_yaw = float(marm.body_yaw)
        marm.body_yaw = (marm.body_yaw + body_dyaw * dt * 5.0 + math.pi) % (2.0 * math.pi) - math.pi
        act_dyaw = _clamp_angle_diff(marm.body_yaw, old_yaw) / max(1e-4, dt)
        marm.head_yaw = max(-0.85, min(0.85, marm.head_yaw + head_dyaw * dt * 4.0))
        marm.head_pitch = max(-0.55, min(0.55, marm.head_pitch + head_dpitch * dt * 4.0))
        sy, cy = math.sin(marm.body_yaw), math.cos(marm.body_yaw)
        cmd_vx = fwd * sy + strafe * cy
        cmd_vz = fwd * cy - strafe * sy
        old_x, old_y, old_z = marm.pos[0], marm.pos[1], marm.pos[2]
        bx = self.world.room_half_w - 0.45
        bz = self.world.room_half_d - 0.45
        nx = max(-bx, min(bx, old_x + cmd_vx * dt))
        nz = max(-bz, min(bz, old_z + cmd_vz * dt))
        hit_obs = False
        ny = 0.0
        on_climb = False
        fall_imp = 0.0

        # Collide gently against slatted fence (slot self.slot_objects + 2)
        f_row = self.world.prim_data[0, self.slot_objects + 2]
        if int(f_row[0].item() + 0.5) == PRIM_SLATTED_FENCE and (int(f_row[11].item() + 0.5) & FLAG_VISIBLE) != 0:
            fx, fz = float(f_row[1].item()), float(f_row[3].item())
            ex, ez = float(f_row[4].item()) + 0.24, float(f_row[6].item()) + 0.24
            dx, dz = nx - fx, nz - fz
            if abs(dx) < ex and abs(dz) < ez:
                hit_obs = True
                if (ex - abs(dx)) < (ez - abs(dz)):
                    nx = fx + (ex if dx >= 0.0 else -ex)
                else:
                    nz = fz + (ez if dz >= 0.0 else -ez)

        if self.ecological_v45:
            ny, on_climb, fall_imp = self._compute_surface_elevation(nx, nz, old_y)
            # Collide against NE tree trunk cylinder when below canopy
            if ny < 1.0:
                tx, tz = nx - 1.85, nz - 3.05
                td = math.hypot(tx, tz)
                if 1e-4 < td < 0.44:
                    hit_obs = True
                    nx = 1.85 + tx * (0.44 / td)
                    nz = 3.05 + tz * (0.44 / td)

        # Keep marmosets from clipping through each other
        for peer in self.marmosets:
            if peer is marm:
                continue
            if self.ecological_v45 and abs(ny - peer.pos[1]) >= 0.45:
                continue
            pdx, pdz = nx - peer.pos[0], nz - peer.pos[2]
            pd = math.hypot(pdx, pdz)
            if 1e-4 < pd < 0.48:
                hit_obs = True
                nx = peer.pos[0] + pdx * (0.48 / pd)
                nz = peer.pos[2] + pdz * (0.48 / pd)

        nx = max(-bx, min(bx, nx))
        nz = max(-bz, min(bz, nz))
        marm.pos = (nx, ny, nz)
        marm.right_hand_reach = (reach, 0.31 + 0.03 * math.sin(self._tick * 0.4), 0.18)
        marm.left_hand_reach = (max(0.24, reach - 0.04), 0.30, -0.18)

        act_vx = (nx - old_x) / max(1e-4, dt)
        act_vy = (ny - old_y) / max(1e-4, dt)
        act_vz = (nz - old_z) / max(1e-4, dt)
        cmd_spd = math.hypot(cmd_vx, cmd_vz)
        act_spd = math.hypot(act_vx, act_vz)
        bumped = bool(hit_obs or (cmd_spd > 0.05 and act_spd < 0.35 * cmd_spd))
        if self.ecological_v45:
            idx_m = self.marmosets.index(marm)
            self._dyaws[idx_m] = act_dyaw
            self._fall_impulses[idx_m] = fall_imp
            self._on_climbables[idx_m] = on_climb
            if fall_imp > 0.35:
                self.falls_count += 1
            if on_climb and old_y < 0.55 <= ny:
                self.tree_climbs += 1
        return (act_vx, act_vy, act_vz, bumped)

    def _check_consume_reward(self, marm: MarmosetAvatar3D, brain_3d: EmbodiedMarmoset3D) -> float:
        reward = 0.0
        if self.ecological_v45:
            so = self.slot_objects
            idx_m = self.marmosets.index(marm)
            hand_y = float(marm.pos[1]) + 0.36
            self._event_tags[idx_m] = ""
            # Switch check (SE lever drops high hanging fruit y=1.62 -> 0.24)
            if not self._switch_latched:
                sw = self.world.prim_data[0, so + 4]
                d_sw = math.sqrt(
                    (marm.pos[0] - float(sw[1].item())) ** 2
                    + (hand_y - float(sw[2].item())) ** 2
                    + (marm.pos[2] - float(sw[3].item())) ** 2
                )
                if d_sw < 0.68:
                    self._switch_latched = True
                    self.switches_triggered += 1
                    reward += 0.25
                    self._event_tags[idx_m] = "hit_switch"
                    for fm in self._daily_fruits_meta:
                        if fm.get("tier") == "switch" and not bool(fm.get("eaten", True)):
                            self.world.prim_data[0, int(fm["slot"]), 2] = 0.24
            # Scarce daily fruit check — true 3D Euclidean reach (0 mid-day respawns!)
            for fm in self._daily_fruits_meta:
                if bool(fm.get("eaten", True)):
                    continue
                slot = int(fm["slot"])
                fr = self.world.prim_data[0, slot]
                if (int(fr[11].item() + 0.5) & FLAG_VISIBLE) == 0:
                    continue
                d3 = math.sqrt(
                    (marm.pos[0] - float(fr[1].item())) ** 2
                    + (hand_y - float(fr[2].item())) ** 2
                    + (marm.pos[2] - float(fr[3].item())) ** 2
                )
                if d3 < 0.66:
                    h_prev = float(brain_3d.brain.drives.hunger)
                    brain_3d.brain.drives.hunger = max(0.0, h_prev - 0.78)
                    reward += 0.75 + 0.55 * (h_prev * h_prev)
                    fr[11] = 0.0
                    fm["eaten"] = True
                    fm["eaten_by"] = marm.name
                    fm["eaten_tick"] = int(self._tick)
                    self._event_tags[idx_m] = "ate_food"
                    self._credit_prosocial_call(idx_m, "food")
                    break
            # Permanent East water stream (never teleports!)
            if self._drink_cooldowns[idx_m] > 0:
                self._drink_cooldowns[idx_m] -= 1
            elif marm.pos[1] < 0.35:
                for seg in (so + 0, so + 1):
                    dr = self.world.prim_data[0, seg]
                    if math.hypot(marm.pos[0] - float(dr[1].item()), marm.pos[2] - float(dr[3].item())) < 0.68:
                        t_prev = float(brain_3d.brain.drives.thirst)
                        brain_3d.brain.drives.thirst = max(0.0, t_prev - 0.58)
                        reward += 0.40 * max(0.25, t_prev)
                        self._drink_cooldowns[idx_m] = 20
                        self.drinks_count += 1
                        if not self._event_tags[idx_m]:
                            self._event_tags[idx_m] = "drank_water"
                        self._credit_prosocial_call(idx_m, "drink")
                        break
            return reward
        # Fruit (slot 0)
        fr = self.world.prim_data[0, self.slot_objects + 0]
        if math.hypot(marm.pos[0] - float(fr[1].item()), marm.pos[2] - float(fr[3].item())) < 0.58:
            brain_3d.brain.drives.hunger = max(0.0, brain_3d.brain.drives.hunger - 0.45)
            reward += 0.50
            fr[1] = self._spawn_rng.uniform(-1.6, 1.6)
            fr[3] = self._spawn_rng.uniform(0.35, 1.8)
        # Drink (slot 1)
        dr = self.world.prim_data[0, self.slot_objects + 1]
        if math.hypot(marm.pos[0] - float(dr[1].item()), marm.pos[2] - float(dr[3].item())) < 0.58:
            brain_3d.brain.drives.thirst = max(0.0, brain_3d.brain.drives.thirst - 0.45)
            reward += 0.50
            dr[1] = self._spawn_rng.uniform(-1.6, 1.6)
            dr[3] = self._spawn_rng.uniform(0.35, 1.8)
        return reward

    def _credit_prosocial_call(self, listener_idx: int, topic: str) -> None:
        """Award oxytocin-VTA prosocial +RPE to both caller & listener on matching arrival."""
        for c in list(self._recent_calls):
            if int(c.get("caller_idx", -1)) == listener_idx:
                continue
            if str(c.get("topic", "")) == topic and (self._tick - int(c.get("tick", -999))) <= 55:
                caller_idx = int(c["caller_idx"])
                self._rewards[caller_idx] += 0.30
                self._rewards[listener_idx] += 0.30
                self.acoustic_coop_hits += 1
                self._recent_calls.remove(c)
                break

    def _record_dialogue_3d(
        self,
        speaker: str,
        text: str,
        *,
        tick: int | None = None,
        roles: Optional[Dict[str, str]] = None,
        seen: str = "",
    ) -> None:
        entry: Dict[str, object] = {
            "tick": int(self._tick if tick is None else tick),
            "speaker": str(speaker),
            "text": str(text),
        }
        if roles:
            entry["roles"] = dict(roles)
        if seen:
            entry["seen"] = str(seen)
        self._dialogue_3d.append(entry)
        if len(self._dialogue_3d) > 80:
            self._dialogue_3d = self._dialogue_3d[-80:]

    def _log_attention(self, telem: Dict[str, object], *, event: str = "") -> None:
        top = telem.get("top_classes", [])
        seen_list = []
        if isinstance(top, list):
            for c in top[:4]:
                if isinstance(c, dict):
                    nm = str(c.get("name", ""))
                    if nm == "door":
                        nm = "fence"
                    seen_list.append(f"{nm}:{int(round(float(c.get('prob', 0.0)) * 100))}%")
        entry: Dict[str, object] = {
            "tick": int(self._tick),
            "speaker": str(telem.get("name", "Marmoset")),
            "action": str(telem.get("action", "")),
            "seen": ", ".join(seen_list) if seen_list else "none",
            "z_fix": float(telem.get("z_fix", 0.0)),
            "ach": float(telem.get("ach", 0.0)),
            "ne": float(telem.get("ne", 0.0)),
            "serotonin": float(telem.get("serotonin", 0.0)),
            "slots": int(telem.get("active_slots", 0)),
            "cache_depth": int(telem.get("cache_depth", 0)),
            "cache_w": float(telem.get("cache_w", 0.0)),
            "bumped": bool(telem.get("bumped", False)),
            "reward": float(telem.get("reward", 0.0)),
            "event": str(event),
        }
        self._attention_log.append(entry)
        if len(self._attention_log) > 80:
            self._attention_log = self._attention_log[-80:]

    def _emit_grounded_utterance(
        self,
        telem: Dict[str, object],
        word_cache: BitwiseXORInductionCache,
        *,
        speaker_idx: int = -1,
    ) -> None:
        if self.bilateral_v4:
            if not hasattr(self, "_res_speaker_3d"):
                self._res_speaker_3d = SequentialResonatorSpeaker(codec=self.codec_3d)
            if not hasattr(self, "_res_listener_3d"):
                self._res_listener_3d = ResonatorListener(self.codec_3d)
            items: List[Tuple[str, str, float]] = [("WHO", "me", 0.7), ("ACT", "see", 0.9)]
            topic_emit = ""
            # Scarce lean-day competition: suppress food call when starving & <= 1 fruit left
            suppress_food = (
                self.ecological_v45
                and float(telem.get("hunger", 0.0)) > 0.76
                and self._active_fruits_remaining() <= 1
            )
            top = telem.get("top_classes", [])
            if isinstance(top, list):
                for d in top[:3]:
                    if isinstance(d, dict):
                        nm = str(d.get("name", ""))
                        prob = float(d.get("prob", 0.0))
                        if nm == "food" and not suppress_food:
                            items.append(("ATTR", "red", max(0.5, prob)))
                            items.append(("OBJ", "food", max(0.6, prob)))
                            topic_emit = topic_emit or "food"
                        elif nm == "drink":
                            items.append(("ATTR", "blue", max(0.5, prob)))
                            items.append(("OBJ", "drink", max(0.6, prob)))
                            topic_emit = topic_emit or "drink"
                        elif nm == "switch":
                            items.append(("OBJ", "switch", max(0.6, prob)))
                            topic_emit = topic_emit or "switch"
                        elif nm == "door":
                            items.append(("ATTR", "locked", max(0.5, prob)))
                            items.append(("OBJ", "door", max(0.6, prob)))
                        elif nm == "partner":
                            items.append(("WHO", "you", max(0.6, prob)))
            if self.ecological_v45 and float(telem.get("thermal_discomfort", 0.0)) > 0.25 and bool(telem.get("under_roof", False)):
                items.append(("WHERE", "inside", 0.7))
                items.append(("OBJ", "fire", 0.65))
                topic_emit = topic_emit or "shelter"
            res = self._res_speaker_3d.speak(items, max_tokens=5, lambda_cost=0.10)
            wave = res.get("wave")
            if self.ecological_v45 and speaker_idx >= 0 and isinstance(wave, Tensor):
                self.acoustic_calls_emitted += 1
                sp_marm = self.marmosets[speaker_idx]
                if topic_emit:
                    self._recent_calls.append({"caller_idx": speaker_idx, "topic": topic_emit, "tick": self._tick})
                    if len(self._recent_calls) > 24:
                        self._recent_calls = self._recent_calls[-24:]
                for p_idx, (peer_marm, peer_br) in enumerate(zip(self.marmosets, self.brains_3d)):
                    if p_idx == speaker_idx or peer_br._is_sleeping:
                        continue
                    dx = sp_marm.pos[0] - peer_marm.pos[0]
                    dz = sp_marm.pos[2] - peer_marm.pos[2]
                    dist = math.hypot(dx, dz)
                    aud = math.exp(-0.18 * dist)
                    ang_to = math.atan2(dx, dz)
                    rel_bx = math.sin(ang_to - peer_marm.body_yaw)
                    peer_br.receive_peer_call(
                        wave,
                        speaker_name=sp_marm.name,
                        rel_bearing_x=rel_bx,
                        audibility=aud,
                        listener=self._res_listener_3d,
                    )
            self._record_dialogue_3d(
                str(telem.get("name", "Marmoset")),
                str(res["text"]),
                tick=self._tick,
                seen=str(telem.get("action", "")),
            )
            self._log_attention(telem, event="say")
            return
        utt = ground_3d_telemetry_to_utterance(
            telem,
            self.codec_3d,
            word_cache=word_cache,
            custom_aliases=self._custom_aliases_3d,
            tick=self._tick,
        )
        self._record_dialogue_3d(
            str(utt["speaker"]),
            str(utt["text"]),
            tick=self._tick,
            roles=utt.get("roles"),  # type: ignore[arg-type]
            seen=str(utt.get("seen_summary", "")),
        )
        # Ensure matching tick entry exists in attention log for direct cross-reference
        self._log_attention(telem, event="say")

    @staticmethod
    def _compact_snapshot(telem: Dict[str, object]) -> Dict[str, object]:
        top_raw = telem.get("top_classes", [])
        top_clean: List[Dict[str, object]] = []
        if isinstance(top_raw, list):
            for c in top_raw[:5]:
                if isinstance(c, dict):
                    top_clean.append(
                        {
                            "name": str(c.get("name", "")),
                            "prob": round(float(c.get("prob", 0.0)), 3),
                            "bx": round(float(c.get("bx", 0.0)), 3),
                            "by": round(float(c.get("by", 0.0)), 3),
                        }
                    )
        return {
            "name": str(telem.get("name", "")),
            "action": str(telem.get("action", "")),
            "top_classes": top_clean,
            "z_fix": round(float(telem.get("z_fix", 0.0)), 3),
            "ach": round(float(telem.get("ach", 0.0)), 3),
            "ne": round(float(telem.get("ne", 0.0)), 3),
            "serotonin": round(float(telem.get("serotonin", 0.0)), 3),
            "hunger": round(float(telem.get("hunger", 0.0)), 3),
            "thirst": round(float(telem.get("thirst", 0.0)), 3),
            "bumped": bool(telem.get("bumped", False)),
            "reward": round(float(telem.get("reward", 0.0)), 3),
            "active_slots": int(telem.get("active_slots", 0)),
            "cache_depth": int(telem.get("cache_depth", 0)),
            "cache_w": round(float(telem.get("cache_w", 0.0)), 3),
        }

    def _record_tick_snapshot(self, ta: Dict[str, object], tb: Dict[str, object], tick: int | None = None) -> None:
        tk = int(self._tick if tick is None else tick)
        self._tick_snapshots[tk] = {
            "tick": tk,
            "a": self._compact_snapshot(ta),
            "b": self._compact_snapshot(tb),
        }
        if len(self._tick_snapshots) > 120:
            drop_keys = sorted(self._tick_snapshots.keys())[: len(self._tick_snapshots) - 120]
            for dk in drop_keys:
                self._tick_snapshots.pop(dk, None)

    @staticmethod
    def _project_world_point(
        pt_xyz: Tuple[float, float, float],
        cam_pos: Tuple[float, float, float],
        cam_yaw: float,
        cam_pitch: float,
        width: int = 512,
        height: int = 320,
        tan_half_fov: float = 0.72,
    ) -> Optional[Tuple[float, float]]:
        dx = float(pt_xyz[0]) - float(cam_pos[0])
        dy = float(pt_xyz[1]) - float(cam_pos[1])
        dz = float(pt_xyz[2]) - float(cam_pos[2])
        sy, cy = math.sin(float(cam_yaw)), math.cos(float(cam_yaw))
        x1 = dx * cy - dz * sy
        y1 = dy
        z1 = dx * sy + dz * cy
        sp, cp = math.sin(float(cam_pitch)), math.cos(float(cam_pitch))
        x_cam = x1
        y_cam = y1 * cp + z1 * sp
        z_cam = -y1 * sp + z1 * cp
        if not math.isfinite(z_cam) or z_cam <= 0.08:
            return None
        aspect = float(width) / max(1.0, float(height))
        u = (x_cam / z_cam) / (float(tan_half_fov) * aspect)
        v = -(y_cam / z_cam) / float(tan_half_fov)
        ux, vy = 0.5 * (u + 1.0), 0.5 * (v + 1.0)
        if not (math.isfinite(ux) and math.isfinite(vy)):
            return None
        return (round(ux, 4), round(vy, 4))

    def _compute_gaze_overlay(self) -> List[Dict[str, object]]:
        if self.camera_mode in ("eye_a", "eye_b") or not self.closed_loop_3d:
            return []
        if self.camera_mode == "visitor":
            cam_pos, cam_yaw, cam_pitch = self.visitor.pos, self.visitor.yaw, self.visitor.pitch
        else:
            cam_pos, cam_yaw, cam_pitch = self.cam_pos, self.cam_yaw, self.cam_pitch

        act_to_cls = {
            "APPROACH_FOOD": "food",
            "APPROACH_DRINK": "drink",
            "TRACK_PARTNER": "partner",
            "DETOUR_OBSTACLE": "door",
        }
        gamma_fov = float(self.world.gamma_fov)
        tan_hf = float(self.world.tan_half_fov)
        inv_sinh = (1.0 / math.sinh(gamma_fov)) if gamma_fov > 1e-4 else 0.0
        out: List[Dict[str, object]] = []
        for idx, (marm, br) in enumerate(zip(self.marmosets, self.brains_3d)):
            telem = br.last_telemetry
            if not telem:
                continue
            cid = "A" if idx == 0 else ("B" if idx == 1 else str(idx))
            accent = self.troop_accents[idx] if idx < len(self.troop_accents) else "#f0b429"
            eye_c, wyaw, wpitch, _ = marm.eye_pose()
            action = str(telem.get("action", "EXPLORE_SCAN"))
            top_raw = telem.get("top_classes", [])
            top_list = [c for c in top_raw if isinstance(c, dict)] if isinstance(top_raw, list) else []
            want_cls = act_to_cls.get(action, "")
            focus = next((c for c in top_list if str(c.get("name", "")) == want_cls), None)
            if focus is None and top_list:
                focus = top_list[0]

            if focus is not None:
                bx = max(-1.0, min(1.0, float(focus.get("bx", 0.0))))
                by = max(-1.0, min(1.0, float(focus.get("by", 0.0))))
                if gamma_fov > 1e-4:
                    uf = math.sinh(gamma_fov * bx) * inv_sinh
                    vf = math.sinh(gamma_fov * by) * inv_sinh
                else:
                    uf, vf = bx, by
                rx, ry, rz = uf * tan_hf, -vf * tan_hf, 1.0
                rn = math.sqrt(rx * rx + ry * ry + rz * rz)
                rx, ry, rz = rx / max(1e-8, rn), ry / max(1e-8, rn), rz / max(1e-8, rn)
                raw_name = str(focus.get("name", ""))
                focus_label = "fence" if raw_name == "door" else raw_name
                focus_prob = round(float(focus.get("prob", 0.0)), 3)
            else:
                rx, ry, rz = 0.0, 0.0, 1.0
                focus_label = ""
                focus_prob = 0.0

            sp, cp = math.sin(float(wpitch)), math.cos(float(wpitch))
            x1 = rx
            y1 = ry * cp - rz * sp
            z1 = ry * sp + rz * cp
            sy, cy = math.sin(float(wyaw)), math.cos(float(wyaw))
            wx = x1 * cy + z1 * sy
            wy = y1
            wz = -x1 * sy + z1 * cy

            z_fix = float(telem.get("z_fix", 1.2))
            if not math.isfinite(z_fix):
                z_fix = 1.2
            z_dist = max(0.35, min(2.6, z_fix))
            focus_xyz = (eye_c[0] + z_dist * wx, eye_c[1] + z_dist * wy, eye_c[2] + z_dist * wz)
            eye_uv = self._project_world_point(eye_c, cam_pos, cam_yaw, cam_pitch)
            target_uv = self._project_world_point(focus_xyz, cam_pos, cam_yaw, cam_pitch)
            out.append(
                {
                    "id": cid,
                    "name": marm.name,
                    "color": accent,
                    "action": action,
                    "focus_label": focus_label,
                    "focus_prob": focus_prob,
                    "eye_uv": list(eye_uv) if eye_uv is not None else None,
                    "target_uv": list(target_uv) if target_uv is not None else None,
                    "z_fix": round(z_fix, 3),
                    "bumped": bool(telem.get("bumped", False)),
                }
            )
        return out

    def _query_schema_hint(self, brain_3d: EmbodiedMarmoset3D) -> Optional[str]:
        telem = brain_3d.last_telemetry
        if not telem or self.moram.fact_count == 0:
            return None
        goal = "drink" if float(telem.get("thirst", 0.0)) > float(telem.get("hunger", 0.0)) else "food"
        top = telem.get("top_classes", [])
        rel_b = "center"
        obs_ahead = False
        if isinstance(top, list):
            for c in top:
                if isinstance(c, dict):
                    nm = str(c.get("name", ""))
                    if nm == "door" and abs(float(c.get("bx", 0.0))) < 0.35:
                        obs_ahead = True
                    if nm == goal:
                        bx = float(c.get("bx", 0.0))
                        rel_b = "left" if bx < -0.22 else ("right" if bx > 0.22 else "center")
        hit = self.schema_compiler.query_action(goal, rel_b, obs_ahead, "normal")
        return hit[0] if hit is not None else None

    def step(self, dt: float = 0.08, step_brain: bool = True) -> Dict[str, object]:
        self._tick += 1
        t = self._tick * dt

        ws = self.weather_sim.step(dt=dt)
        if self.ecological_v45:
            cur_day = self._dawn_day_index()
            if cur_day != self._last_day_index:
                self._last_day_index = cur_day
                self._spawn_daily_fruits(max(0, cur_day))
            if self._recent_calls:
                self._recent_calls = [c for c in self._recent_calls if (self._tick - int(c.get("tick", -999))) <= 55]
        if not self._manual_cct:
            self.cct_kelvin = float(ws["cct_kelvin"])  # type: ignore[arg-type]
            sun_e = float(ws["sun_elev"])  # type: ignore[arg-type]
            amb = 0.20 + 0.20 * max(0.0, sun_e)
            lx = 1.8 * math.sin(float(ws["phase"]) * 2.0 * math.pi)  # type: ignore[arg-type]
            ly = 1.6 + 1.1 * max(0.0, sun_e)
            self.world.set_illuminant_cct(self.cct_kelvin, light_pos=(lx, ly, -0.4), ambient=amb)

        for idx, marm in enumerate(self.marmosets):
            marm.tail_phase = t * (2.1 + 0.2 * idx) + idx * 0.9
        if self.visitor.wave_timer > 0.0:
            self.visitor.wave_timer = max(0.0, self.visitor.wave_timer - dt)
            if self.visitor.wave_timer == 0.0:
                self.visitor.pointing = False
        if self.visitor.held_timer > 0.0:
            self.visitor.held_timer = max(0.0, self.visitor.held_timer - dt)
            if self.visitor.held_timer == 0.0:
                self.visitor.held_kind = ""

        if self.closed_loop_3d:
            # Strict pixel-only closed loop + Sanctuary thermal/wet/pain interoception + live MoRAM schema hint
            telems: List[Dict[str, object]] = []
            logged_event = False
            for idx, (marm, br) in enumerate(zip(self.marmosets, self.brains_3d)):
                if self.ecological_v45:
                    under_roof = bool(marm.pos[0] < -1.5 and marm.pos[2] < -1.5)
                    # Egocentric skin IR radiant warmth gradient from SW hearth (-3.10, -3.10)
                    hx_d = -3.10 - marm.pos[0]
                    hz_d = -3.10 - marm.pos[2]
                    d2_h = hx_d * hx_d + hz_d * hz_d
                    flux = 1.0 / (1.0 + 0.35 * d2_h)
                    sy_m, cy_m = math.sin(marm.body_yaw), math.cos(marm.body_yaw)
                    # Body-frame (right, fwd)
                    ir_right = (hx_d * cy_m - hz_d * sy_m) * flux
                    ir_fwd = (hx_d * sy_m + hz_d * cy_m) * flux
                    huddle_n = sum(
                        1
                        for p_i, peer in enumerate(self.marmosets)
                        if p_i != idx
                        and (under_roof or br._is_sleeping)
                        and math.sqrt(
                            (marm.pos[0] - peer.pos[0]) ** 2
                            + (marm.pos[1] - peer.pos[1]) ** 2
                            + (marm.pos[2] - peer.pos[2]) ** 2
                        )
                        < 0.82
                    )
                    imp = max(0.45 if self._bumpeds[idx] else 0.0, float(self._fall_impulses[idx]))
                    on_cl = bool(self._on_climbables[idx])
                    ev_tag = str(self._event_tags[idx])
                    th_grad = (ir_right, ir_fwd)
                else:
                    under_roof = bool(marm.pos[0] < -0.4 and marm.pos[2] < -0.2)
                    imp = 0.45 if self._bumpeds[idx] else 0.0
                    huddle_n = 0
                    on_cl = False
                    ev_tag = ""
                    th_grad = (0.0, 0.0)
                amb_t = self.weather_sim.ambient_temp_for(under_roof)
                hint = self._query_schema_hint(br)
                tx = br.perceive_and_act(
                    self._eyes_l[idx], self._eyes_r[idx], self._vels[idx],
                    dt=dt, prelinguistic_only=self.prelinguistic_only,
                    bumped=self._bumpeds[idx], reward_signal=self._rewards[idx],
                    head_pitch_curr=marm.head_pitch, head_yaw_curr=marm.head_yaw,
                    schema_hint=hint,
                    ambient_temp_c=amb_t,
                    raining=self.weather_sim.raining,
                    snowing=self.weather_sim.snowing,
                    under_roof=under_roof,
                    impact_impulse=imp,
                    day_length_sec=self.day_length_sec,
                    thermo_grad_ego=th_grad,
                    on_climbable=on_cl,
                    vestibular_elev=float(marm.pos[1]),
                    huddle_neighbors=huddle_n,
                    event_tag=ev_tag,
                    proprio_dyaw=float(self._dyaws[idx]),
                )
                telems.append(tx)
                peer = self.marmosets[(idx + 1) % self.troop_size]
                vx, vy, vz, bmp = self._apply_motor(marm, peer, tx["motor"], dt)  # type: ignore[arg-type]
                self._vels[idx] = (vx, vy, vz)
                self._bumpeds[idx] = bmp
                self._rewards[idx] = self._check_consume_reward(marm, br)
                marm.vergence = br.oculomotor.vergence
                if self._rewards[idx] > 0.1:
                    act_x = str(tx.get("action", "APPROACH_FOOD"))
                    goal_x = "drink" if "DRINK" in act_x else "food"
                    self.schema_compiler.compile_episode(goal_x, "center", False, "normal", act_x, True)
                    if self.ecological_v45:
                        br.personal_schemas.compile_episode(goal_x, "center", False, "normal", act_x, True)
                act_s = str(tx.get("action", ""))
                if act_s != self._last_actions[idx] or self._bumpeds[idx] or self._rewards[idx] > 0.1 or (self._tick % 6 == 0):
                    ev = "eat" if self._rewards[idx] > 0.1 else ("bump" if self._bumpeds[idx] else ("switch" if act_s != self._last_actions[idx] else ""))
                    self._log_attention(tx, event=ev)
                    logged_event = True
                self._last_actions[idx] = act_s

            emitted_utt = False
            if step_brain and not self.prelinguistic_only:
                slot_mod = self.troop_size * 12
                for idx in range(self.troop_size):
                    if self._rewards[idx] > 0.1 or (self._tick % slot_mod == idx * 12 + 1):
                        self._emit_grounded_utterance(telems[idx], self.word_caches[idx], speaker_idx=idx)
                        emitted_utt = True
                        break
            if logged_event or emitted_utt:
                self._record_tick_snapshot(telems[0], telems[1], tick=self._tick)
        else:
            # Legacy scripted sway/gaze mode (kept for backward-compat Phase 2C tests)
            self.marm_a.pos = (-0.78 + 0.14 * math.sin(t * 0.45), 0.0, 0.72 + 0.10 * math.cos(t * 0.35))
            self.marm_b.pos = (0.82 + 0.12 * math.cos(t * 0.40), 0.0, 0.78 + 0.12 * math.sin(t * 0.32))
            if self.visitor.present:
                target_a = self.visitor.pos
                target_b = self.visitor.pos
                reach_boost = 0.38 if self.visitor.wave_timer > 0.0 else 0.31
                self.marm_a.right_hand_reach = (reach_boost, 0.34 + 0.06 * math.sin(t * 5.0), 0.18)
                self.marm_b.left_hand_reach = (reach_boost, 0.34 + 0.06 * math.cos(t * 5.0), -0.18)
            else:
                so = self.slot_objects
                fruit = (
                    float(self.world.prim_data[0, so, 1].item()),
                    float(self.world.prim_data[0, so, 2].item()),
                    float(self.world.prim_data[0, so, 3].item()),
                )
                target_a = fruit if (self._tick // 18) % 2 == 0 else (self.marm_b.pos[0], 0.52, self.marm_b.pos[2])
                target_b = fruit if (self._tick // 18) % 2 == 1 else (self.marm_a.pos[0], 0.52, self.marm_a.pos[2])
                self.marm_a.right_hand_reach = (0.28, 0.30 + 0.03 * math.sin(t * 2.0), 0.18)
                self.marm_b.left_hand_reach = (0.28, 0.30 + 0.03 * math.cos(t * 2.0), -0.18)
            self._aim_marmoset_at(self.marm_a, target_a, dt)
            self._aim_marmoset_at(self.marm_b, target_b, dt)

        self._sync_avatars()
        self._render_marmoset_eyes()
        if step_brain and not self.prelinguistic_only and not self.closed_loop_3d:
            self.brain_world.step()
        return self.state_dict()

    def set_camera_mode(self, mode: str) -> CameraMode:
        m = str(mode).strip().lower()
        if m not in ("spectator", "visitor", "eye_a", "eye_b"):
            raise ValueError(f"Unknown camera mode: {mode!r}")
        self.camera_mode = m  # type: ignore[assignment]
        if m == "visitor":
            self.visitor.present = True
        elif m == "spectator":
            self.visitor.present = False
        self._sync_avatars()
        self._render_marmoset_eyes()
        return self.camera_mode

    def move_camera(
        self,
        fwd: float = 0.0,
        strafe: float = 0.0,
        up: float = 0.0,
        dyaw: float = 0.0,
        dpitch: float = 0.0,
    ) -> None:
        bound_x = self.world.room_half_w - 0.38
        bound_z = self.world.room_half_d - 0.38
        if self.camera_mode == "visitor":
            self.visitor.present = True
            self.visitor.yaw += float(dyaw)
            self.visitor.pitch = max(-1.05, min(0.95, self.visitor.pitch + float(dpitch)))
            sy, cy = math.sin(self.visitor.yaw), math.cos(self.visitor.yaw)
            vx, vy, vz = self.visitor.pos
            nx = max(-bound_x, min(bound_x, vx + float(fwd) * sy + float(strafe) * cy))
            nz = max(-bound_z, min(bound_z, vz + float(fwd) * cy - float(strafe) * sy))
            self.visitor.pos = (nx, 0.88, nz)
        else:
            self.cam_yaw += float(dyaw)
            self.cam_pitch = max(-1.20, min(1.00, self.cam_pitch + float(dpitch)))
            sy, cy = math.sin(self.cam_yaw), math.cos(self.cam_yaw)
            cx, cy_p, cz = self.cam_pos
            nx = max(-bound_x, min(bound_x, cx + float(fwd) * sy + float(strafe) * cy))
            ny = max(0.28, min(self.world.room_h - 0.28, cy_p + float(up)))
            nz = max(-bound_z, min(bound_z, cz + float(fwd) * cy - float(strafe) * sy))
            self.cam_pos = (nx, ny, nz)
        self._sync_avatars()
        self._render_marmoset_eyes()

    def trigger_wave(self, duration: float = 2.5) -> None:
        self.visitor.wave_timer = float(duration)
        self.visitor.pointing = True
        self._sync_avatars()
        self._render_marmoset_eyes()

    def set_cct(self, kelvin: float) -> float:
        self._manual_cct = True
        self.cct_kelvin = max(2200.0, min(7500.0, float(kelvin)))
        self.world.set_illuminant_cct(self.cct_kelvin, light_pos=(0.6, 2.3, -0.4), ambient=0.34)
        self._render_marmoset_eyes()
        return self.cct_kelvin

    def select_eye(self, idx: int) -> int:
        self.selected_eye_idx = max(0, min(self.troop_size - 1, int(idx)))
        return self.selected_eye_idx

    def drop_object(self, kind: str = "fruit") -> Dict[str, object]:
        k = str(kind).strip().lower()
        if self.camera_mode == "visitor":
            ox, _, oz = self.visitor.pos
            yaw = self.visitor.yaw
        else:
            ox, _, oz = self.cam_pos
            yaw = self.cam_yaw
        dist = 1.15
        bx = max(-self.world.room_half_w + 0.35, min(self.world.room_half_w - 0.35, ox + dist * math.sin(yaw)))
        bz = max(-self.world.room_half_d + 0.35, min(self.world.room_half_d - 0.35, oz + dist * math.cos(yaw)))

        slot = self._next_obj_slot
        self._next_obj_slot = self.slot_objects + ((slot - self.slot_objects + 1) % max(1, MAX_PRIMS - self.slot_objects))
        if k == "drink":
            _set_prim(self.world.prim_data, 0, slot, PRIM_CYLINDER, (bx, 0.26, bz), (0.15, 0.26, 0.0), (0.18, 0.50, 0.96), tex_id=3, flags=FLAG_SOLID | FLAG_VISIBLE)
        elif k == "cube":
            _set_prim(self.world.prim_data, 0, slot, PRIM_BOX, (bx, 0.20, bz), (0.18, 0.20, 0.18), (0.28, 0.80, 0.44), tex_id=1, flags=FLAG_SOLID | FLAG_VISIBLE)
        elif k == "fence":
            _set_prim(self.world.prim_data, 0, slot, PRIM_SLATTED_FENCE, (bx, 0.34, bz), (0.55, 0.34, 0.04), (0.64, 0.46, 0.28), tex_id=2, flags=FLAG_SOLID | FLAG_VISIBLE, aux14=0.18)
        elif k == "switch":
            _set_prim(self.world.prim_data, 0, slot, PRIM_BOX, (bx, 0.22, bz), (0.16, 0.22, 0.16), (0.98, 0.78, 0.18), tex_id=0, flags=FLAG_SOLID | FLAG_VISIBLE | FLAG_EMISSIVE)
        else:
            k = "fruit"
            _set_prim(self.world.prim_data, 0, slot, PRIM_SPHERE, (bx, 0.20, bz), (0.20, 0.20, 0.20), (0.95, 0.22, 0.18), tex_id=0, flags=FLAG_SOLID | FLAG_VISIBLE)
        self.visitor.held_kind = k
        self.visitor.held_timer = 1.2
        self._dropped_count += 1
        self._last_object_kind = k
        self._sync_avatars()
        self._render_marmoset_eyes()
        self._attention_log.append({
            "tick": int(self._tick),
            "speaker": "Visitor",
            "action": "DROP",
            "seen": k,
            "z_fix": 1.15,
            "ach": 0.0,
            "ne": 0.0,
            "serotonin": 0.0,
            "slots": 0,
            "cache_depth": 0,
            "cache_w": 0.0,
            "bumped": False,
            "reward": 0.0,
            "event": f"drop:{k}",
        })
        if len(self._attention_log) > 80:
            self._attention_log = self._attention_log[-80:]
        return {"ok": True, "kind": k, "slot": slot, "pos": [round(bx, 3), 0.20, round(bz, 3)]}

    def human_say(self, text: str, target: str = "both") -> Dict[str, object]:
        if self.prelinguistic_only:
            return {"ok": False, "reason": "PRELINGUISTIC_MUTED"}
        raw = str(text).strip()
        if not raw:
            return {"ok": False, "reason": "EMPTY"}
        tgt = target if target in ("both", "A", "B") else "both"
        if self.closed_loop_3d:
            # Handle live alias teaching: `word := def1 def2`
            if ":=" in raw:
                lhs, rhs = raw.split(":=", 1)
                word = lhs.strip().lower().split()[0] if lhs.strip() else ""
                defn = tuple(t.strip().lower() for t in rhs.strip().split() if t.strip())
                if not word or not defn:
                    return {"ok": False, "reason": "BAD_ALIAS_SYNTAX"}
                self.codec_3d.register_alias_geodesic(word, defn)
                self._custom_aliases_3d[word] = defn
                k_alias = encode_relational_situation_key("alias", word, False, "lex", d_k=32)
                v_alias = encode_relational_situation_key("def", "_".join(defn), False, "lex", d_k=32)
                self.moram.write(k_alias, v_alias, label=f"ALIAS:{word}:={' '.join(defn)}")
                self._record_dialogue_3d("Human", raw, tick=self._tick)
                if self.visitor.present:
                    self.trigger_wave(duration=1.6)
                return {
                    "ok": True,
                    "alias": word,
                    "definition": list(defn),
                    "moram_facts": self.moram.fact_count,
                }
            # Normal chat: log Human line + elicit immediate grounded reply from target marmoset(s)
            self._record_dialogue_3d("Human", raw, tick=self._tick)
            if tgt in ("both", "A") and self.brain_3d_a.last_telemetry:
                self._emit_grounded_utterance(self.brain_3d_a.last_telemetry, self.word_cache_a)
            if tgt in ("both", "B") and self.brain_3d_b.last_telemetry:
                self._emit_grounded_utterance(self.brain_3d_b.last_telemetry, self.word_cache_b)
            if self.visitor.present:
                self.trigger_wave(duration=1.6)
            return {"ok": True, "target": tgt, "tick": self._tick}
        res = self.brain_world.human_say(raw, target=tgt)  # type: ignore[arg-type]
        if res.get("ok") and self.visitor.present:
            self.trigger_wave(duration=1.6)
        return res

    def render_view_png(self, width: int = 512, height: int = 320) -> bytes:
        scale_e = max(2, 128 // max(16, self.eye_size))
        if self.camera_mode == "eye_a":
            bar = torch.full((self.eye_size, 2, 3), 0.12, dtype=torch.float32)
            pair = torch.cat([self._eyes_l[0], bar, self._eyes_r[0]], dim=1)
            return encode_rgb_png(_upscale_nearest(pair, scale=scale_e))
        if self.camera_mode == "eye_b":
            bar = torch.full((self.eye_size, 2, 3), 0.12, dtype=torch.float32)
            pair = torch.cat([self._eyes_l[1], bar, self._eyes_r[1]], dim=1)
            return encode_rgb_png(_upscale_nearest(pair, scale=scale_e))
        if self.camera_mode == "visitor":
            rgb = self.world.render_camera(
                self.visitor.pos,
                self.visitor.yaw,
                self.visitor.pitch,
                width=width,
                height=height,
                ignore_group=self.visitor.owner_group,
            )
            return encode_rgb_png(rgb)
        rgb = self.world.render_camera(
            self.cam_pos,
            self.cam_yaw,
            self.cam_pitch,
            width=width,
            height=height,
            ignore_group=0,
        )
        return encode_rgb_png(rgb)

    def render_eyes_png(self) -> bytes:
        scale_e = max(2, 128 // max(16, self.eye_size))
        bar = torch.full((self.eye_size, 2, 3), 0.16, dtype=torch.float32)
        if self.troop_size > 2:
            # Stream ONLY the selected marmoset's L|R stereo eyes (saves browser & LAN bandwidth!)
            idx = max(0, min(self.troop_size - 1, int(self.selected_eye_idx)))
            pair = torch.cat([self._eyes_l[idx], bar, self._eyes_r[idx]], dim=1)
            return encode_rgb_png(_upscale_nearest(pair, scale=scale_e))
        mid = torch.full((self.eye_size, 6, 3), 0.08, dtype=torch.float32)
        strip = torch.cat(
            [self._eyes_l[0], bar, self._eyes_r[0], mid, self._eyes_l[1], bar, self._eyes_r[1]], dim=1
        )
        return encode_rgb_png(_upscale_nearest(strip, scale=scale_e))

    def state_dict(self) -> Dict[str, object]:
        troop_list = [
            {
                "idx": idx,
                "name": marm.name,
                "color": self.troop_accents[idx],
                "pos": [round(x, 3) for x in marm.pos],
                "yaw": round(marm.body_yaw + marm.head_yaw, 3),
                "pitch": round(marm.head_pitch, 3),
                "telemetry": br.last_telemetry,
            }
            for idx, (marm, br) in enumerate(zip(self.marmosets, self.brains_3d))
        ]
        return {
            "tick": self._tick,
            "step": self.brain_world.step_num,
            "stage": self.brain_world.stage,
            "camera_mode": self.camera_mode,
            "cct_kelvin": round(self.cct_kelvin, 0),
            "warp_enabled": self.world.use_warp,
            "closed_loop_3d": self.closed_loop_3d,
            "prelinguistic_only": self.prelinguistic_only,
            "vision3d_trained": self.vision3d_weights_loaded,
            "motor3d_trained": self.motor3d_weights_loaded,
            "troop_size": self.troop_size,
            "ecological_v45": self.ecological_v45,
            "eye_size": self.eye_size,
            "selected_eye_idx": self.selected_eye_idx,
            "active_fruits_remaining": self._active_fruits_remaining(),
            "switches_triggered": self.switches_triggered,
            "tree_climbs": self.tree_climbs,
            "drinks_count": self.drinks_count,
            "falls_count": self.falls_count,
            "acoustic_calls_emitted": self.acoustic_calls_emitted,
            "acoustic_coop_hits": self.acoustic_coop_hits,
            "troop": troop_list,
            "weather": self.weather_sim.state_dict(),
            "brain_3d_a": self.brain_3d_a.last_telemetry,
            "brain_3d_b": self.brain_3d_b.last_telemetry,
            "dropped_count": self._dropped_count,
            "last_object_kind": self._last_object_kind,
            "marm_a": {
                "pos": [round(x, 3) for x in self.marm_a.pos],
                "yaw": round(self.marm_a.body_yaw + self.marm_a.head_yaw, 3),
                "pitch": round(self.marm_a.head_pitch, 3),
            },
            "marm_b": {
                "pos": [round(x, 3) for x in self.marm_b.pos],
                "yaw": round(self.marm_b.body_yaw + self.marm_b.head_yaw, 3),
                "pitch": round(self.marm_b.head_pitch, 3),
            },
            "visitor": {
                "present": self.visitor.present,
                "pos": [round(x, 3) for x in self.visitor.pos],
                "yaw": round(self.visitor.yaw, 3),
                "pitch": round(self.visitor.pitch, 3),
                "waving": self.visitor.wave_timer > 0.0,
            },
            "dialogue": list(self._dialogue_3d[-40:]) if self.closed_loop_3d else list(self.brain_world.dialogue_log[-18:]),
            "attention_log": list(self._attention_log[-50:]),
            "gaze_overlay": self._compute_gaze_overlay(),
            "tick_snapshots": {str(k): v for k, v in sorted(self._tick_snapshots.items())[-60:]},
            "moram_facts": int(self.moram.fact_count),
            "aliases_3d": {k: list(v) for k, v in self._custom_aliases_3d.items()},
            "milestones": list(self.brain_world.milestones[-6:]),
        }


_PORTAL3D_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Holofield 3D Observatory Portal</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --bd:#30363d; --tx:#e6edf3; --mut:#8b949e; --ac:#58a6ff; --gr:#3fb950; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:ui-sans-serif,system-ui,sans-serif; background:var(--bg); color:var(--tx); }
  header { display:flex; align-items:center; justify-content:space-between; padding:10px 16px; border-bottom:1px solid var(--bd); background:#0b0f14; flex-wrap:wrap; gap:8px; }
  h1 { font-size:16px; margin:0; }
  .pill { font-size:12px; padding:3px 8px; border-radius:999px; border:1px solid var(--bd); color:var(--mut); }
  main { display:grid; grid-template-columns:minmax(320px,1.5fr) minmax(290px,1fr); gap:12px; padding:12px; max-width:1280px; margin:0 auto; }
  @media (max-width:860px) { main { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:12px; display:flex; flex-direction:column; gap:10px; }
  .view-wrap { position:relative; width:100%; border-radius:8px; overflow:hidden; border:1px solid var(--bd); background:#000; user-select:none; -webkit-user-select:none; -webkit-user-drag:none; }
  #view { display:block; width:100%; background:#000; image-rendering:auto; cursor:grab; touch-action:none; user-select:none; -webkit-user-select:none; -webkit-user-drag:none; }
  #gaze-svg { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }
  @keyframes gazePulse { 0%,100% { opacity:0.95; } 50% { opacity:0.45; } }
  .gaze-pulse { animation:gazePulse 1.4s ease-in-out infinite; }
  #eyes { width:100%; border-radius:6px; border:1px solid var(--bd); background:#000; image-rendering:pixelated; }
  .row { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
  button, select, input[type=text] { background:#21262d; color:var(--tx); border:1px solid var(--bd); border-radius:6px; padding:6px 10px; font-size:13px; cursor:pointer; }
  button:hover { border-color:var(--ac); }
  button.active { background:#1f6feb; border-color:#388bfd; }
  input[type=text] { flex:1; cursor:text; min-width:120px; }
  .chat-log { height:250px; overflow-y:auto; background:#0d1117; border:1px solid var(--bd); border-radius:8px; padding:8px; font-size:13px; display:flex; flex-direction:column; gap:6px; }
  .brain-log { height:220px; overflow-y:auto; background:#0d1117; border:1px solid var(--bd); border-radius:8px; padding:8px; font-size:12px; display:flex; flex-direction:column; gap:5px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
  .msg { padding:5px 8px; border-radius:6px; background:#1c2128; }
  .chat-log .msg { cursor:pointer; transition:background 0.15s, box-shadow 0.15s; }
  .chat-log .msg:hover { background:#252c36; }
  .chat-log .msg.pinned { background:#2a2618; box-shadow:inset 0 0 0 1px #d29922; }
  .msg.human { border-left:3px solid var(--gr); }
  .msg.visitor { border-left:3px solid var(--ac); }
  .msg.a { border-left:3px solid #d29922; }
  .msg.b { border-left:3px solid #a371f7; }
  .tk { color:var(--mut); font-size:11px; margin-right:6px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
  .mut { color:var(--mut); font-size:12px; }
  .attn-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
  @media (max-width:520px) { .attn-grid { grid-template-columns:1fr; } }
  .attn-card { background:#0d1117; border:1px solid var(--bd); border-radius:8px; padding:8px; display:flex; flex-direction:column; gap:6px; }
  .attn-card.a { border-top:3px solid #f0b429; }
  .attn-card.b { border-top:3px solid #b388ff; }
  .attn-top { display:flex; align-items:center; justify-content:space-between; gap:4px; flex-wrap:wrap; }
  .attn-name { font-size:12px; font-weight:700; }
  .attn-act { font-size:10px; padding:2px 6px; border-radius:999px; background:#21262d; border:1px solid var(--bd); font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
  .ev-pill { font-size:10px; padding:1px 5px; border-radius:999px; font-weight:700; }
  .ev-pill.bump { background:#5a1e1e; color:#ff9492; border:1px solid #f85149; }
  .ev-pill.eat { background:#183a24; color:#7ee787; border:1px solid #3fb950; }
  .chip-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:4px; }
  .chip { display:flex; flex-direction:column; align-items:center; justify-content:center; border-radius:6px; padding:4px 3px; font-size:10px; border:1px solid #30363d; background:#161b22; color:#c9d1d9; transition:opacity 0.12s, box-shadow 0.12s, border-color 0.12s, background 0.12s; min-height:36px; }
  .chip .c-lbl { font-weight:600; line-height:1.1; }
  .chip .c-val { font-size:9px; color:#8b949e; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; line-height:1.15; }
  .chip.lit { color:#f0f6fc; }
  .chip.lit .c-val { color:#e6edf3; }
  .radar-wrap { display:flex; align-items:center; justify-content:center; background:#090d12; border:1px solid #21262d; border-radius:6px; padding:2px 0; }
  .bars { display:flex; flex-direction:column; gap:3px; }
  .bar-row { display:grid; grid-template-columns:30px 1fr 28px; align-items:center; gap:5px; font-size:10px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; color:var(--mut); }
  .bar-track { height:5px; background:#21262d; border-radius:999px; overflow:hidden; }
  .bar-fill { height:100%; border-radius:999px; transition:width 0.12s linear; }
  .pin-pill { font-size:11px; padding:2px 8px; border-radius:999px; background:#3b2f0b; color:#f0b429; border:1px solid #d29922; cursor:pointer; }
  .dpad { display:grid; grid-template-columns:repeat(3,44px); gap:4px; }
</style>
</head>
<body>
<header>
  <h1>Holofield 3D Observatory Portal</h1>
  <div class="row">
    <span class="pill" id="stat-mode">mode: spectator</span>
    <span class="pill" id="stat-tick">tick: 0</span>
    <span class="pill" id="stat-weather">sky: -</span>
    <span class="pill" id="stat-warp">warp: -</span>
  </div>
</header>
<main>
  <section class="card">
    <div class="row">
      <button onclick="setMode('spectator')" id="m-spectator" class="active">Spectator Fly-Cam</button>
      <button onclick="setMode('visitor')" id="m-visitor">Enter as Visitor</button>
      <button onclick="setMode('eye_a')" id="m-eye_a">Momo Eyes</button>
      <button onclick="setMode('eye_b')" id="m-eye_b">Pip Eyes</button>
      <button onclick="doControl('toggle')" id="btn-pause">Pause</button>
      <button onclick="doControl('speed')" id="btn-speed">Speed: 1×</button>
      <button onclick="doControl('toggle_prelinguistic')" id="btn-pre">Mode: Language</button>
      <button onclick="toggleGaze()" id="btn-gaze" class="active">Gaze: ON</button>
      <button onclick="doControl('save')">Save</button>
      <button onclick="doControl('reset')">Reset Room</button>
    </div>
    <div class="view-wrap">
      <img id="view" draggable="false" alt="3D World View" src="/api/3d/frame" />
      <svg id="gaze-svg" viewBox="0 0 512 320" preserveAspectRatio="none"></svg>
    </div>
    <div>
      <div class="row" style="justify-content:space-between; margin-bottom:4px;">
        <span class="mut" id="eyes-lbl">Live Stereo Retina (selected): Momo (L|R)</span>
        <div class="row" id="eye-pills" style="gap:4px;"></div>
      </div>
      <img id="eyes" alt="Marmoset Stereo Eyes" src="/api/3d/eyes" />
    </div>
    <div class="row" style="justify-content:space-between;">
      <div class="dpad">
        <div></div><button onclick="mv(0.35,0,0,0,0)">W</button><div></div>
        <button onclick="mv(0,-0.35,0,0,0)">A</button>
        <button onclick="mv(-0.35,0,0,0,0)">S</button>
        <button onclick="mv(0,0.35,0,0,0)">D</button>
      </div>
      <div class="row">
        <button onclick="mv(0,0,0,-0.2,0)">Turn L</button>
        <button onclick="mv(0,0,0,0.2,0)">Turn R</button>
        <button onclick="post('/api/3d/wave',{})">Wave / Point</button>
      </div>
    </div>
    <div class="row">
      <span class="mut">Drop:</span>
      <button onclick="post('/api/3d/drop',{kind:'fruit'})">Fruit</button>
      <button onclick="post('/api/3d/drop',{kind:'drink'})">Drink</button>
      <button onclick="post('/api/3d/drop',{kind:'cube'})">Cube</button>
      <button onclick="post('/api/3d/drop',{kind:'fence'})">Fence</button>
      <button onclick="post('/api/3d/drop',{kind:'switch'})">Switch</button>
    </div>
    <div class="row">
      <span class="mut">Illuminant CCT (Von Kries):</span>
      <input type="range" id="cct" min="2200" max="7500" step="100" value="5500" oninput="setCct(this.value)" />
      <span class="pill" id="cct-val">5500K</span>
    </div>
  </section>
  <section class="card">
    <div class="row" style="justify-content:space-between;">
      <strong>SharedTextChannel · Micro-English Chat</strong>
      <span class="mut">WASD move · Drag to look</span>
    </div>
    <div class="chat-log" id="chat-log"></div>
    <div class="row">
      <select id="chat-tgt">
        <option value="both">Both</option>
        <option value="A">Momo</option>
        <option value="B">Pip</option>
      </select>
      <input type="text" id="chat-in" placeholder="hello / go food / word := red fruit" onkeydown="if(event.key==='Enter')sendChat()" />
      <button onclick="sendChat()">Send</button>
    </div>
    <div class="mut" id="pose-info"></div>
    <div style="border-top:1px solid var(--bd); padding-top:8px; display:flex; flex-direction:column; gap:6px;">
      <div class="row" style="justify-content:space-between;">
        <span style="font-size:12px; color:var(--ac);" id="brain-hdr">3D Visual Attention</span>
        <div class="row" style="gap:4px;">
          <button id="btn-unpin" class="pin-pill" style="display:none;" onclick="pinTick(null)"></button>
          <button id="btn-brain-view" style="font-size:11px; padding:3px 8px;" onclick="toggleBrainView()">View: Visual</button>
          <button id="btn-brain-scroll" style="font-size:11px; padding:3px 8px; display:none;" onclick="toggleBrainScroll()">Auto-scroll: ON</button>
        </div>
      </div>
      <div id="attention-board" class="attn-grid"></div>
      <div class="brain-log" id="brain-log" style="display:none;"></div>
    </div>
  </section>
</main>
<script>
const CSRF = "__HOLOFIELD_CSRF__";
async function post(url, body) {
  const r = await fetch(url, {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Holofield-CSRF": CSRF},
    body: JSON.stringify(body || {})
  });
  return r.json();
}
function mv(fwd, strafe, up, dyaw, dpitch) {
  post("/api/3d/move", {fwd, strafe, up, dyaw, dpitch});
}
async function setMode(mode) {
  await post("/api/3d/mode", {mode});
  for (const m of ["spectator","visitor","eye_a","eye_b"]) {
    document.getElementById("m-"+m).classList.toggle("active", m === mode);
  }
}
async function doControl(cmd) {
  const r = await post("/api/3d/control", {cmd});
  if (cmd === "toggle") document.getElementById("btn-pause").textContent = r.paused ? "Resume" : "Pause";
  if (cmd === "speed") document.getElementById("btn-speed").textContent = r.slow_mode ? "Speed: 0.5×" : "Speed: 1×";
  if (cmd === "toggle_prelinguistic") document.getElementById("btn-pre").textContent = r.prelinguistic_only ? "Mode: Pre-Ling (P0-P5)" : "Mode: Language";
}
function setCct(v) {
  document.getElementById("cct-val").textContent = v + "K";
  post("/api/3d/cct", {kelvin: Number(v)});
}
async function sendChat() {
  const inp = document.getElementById("chat-in");
  const txt = inp.value.trim();
  if (!txt) return;
  const tgt = document.getElementById("chat-tgt").value;
  await post("/api/3d/chat", {text: txt, target: tgt});
  inp.value = "";
}
window.addEventListener("keydown", (e) => {
  if (document.activeElement && document.activeElement.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (k === "w" || k === "arrowup") mv(0.28, 0, 0, 0, 0);
  else if (k === "s" || k === "arrowdown") mv(-0.28, 0, 0, 0, 0);
  else if (k === "a" || k === "arrowleft") mv(0, -0.28, 0, 0, 0);
  else if (k === "d" || k === "arrowright") mv(0, 0.28, 0, 0, 0);
  else if (k === "q") mv(0, 0, 0, -0.16, 0);
  else if (k === "e") mv(0, 0, 0, 0.16, 0);
});
let drag = null;
let pendingYaw = 0;
let pendingPitch = 0;
let dragRaf = null;
const view = document.getElementById("view");
function endDrag() {
  drag = null;
  view.style.cursor = "grab";
}
function flushDragMove() {
  dragRaf = null;
  if (pendingYaw === 0 && pendingPitch === 0) return;
  const dy = pendingYaw, dp = pendingPitch;
  pendingYaw = 0;
  pendingPitch = 0;
  mv(0, 0, 0, dy, dp);
}
view.addEventListener("dragstart", (e) => e.preventDefault());
view.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  drag = {x: e.clientX, y: e.clientY, pid: e.pointerId};
  view.style.cursor = "grabbing";
  try { view.setPointerCapture(e.pointerId); } catch (_) {}
});
view.addEventListener("pointerup", endDrag);
view.addEventListener("pointercancel", endDrag);
view.addEventListener("lostpointercapture", endDrag);
window.addEventListener("blur", endDrag);
view.addEventListener("pointermove", (e) => {
  if (!drag) return;
  e.preventDefault();
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX;
  drag.y = e.clientY;
  pendingYaw += dx * 0.008;
  pendingPitch += -dy * 0.006;
  if (dragRaf === null) dragRaf = requestAnimationFrame(flushDragMove);
});
let brainAutoScroll = true;
let brainViewMode = "visual";
let gazeEnabled = true;
let pinnedTick = null;
let lastState = null;

function toggleBrainScroll() {
  brainAutoScroll = !brainAutoScroll;
  document.getElementById("btn-brain-scroll").textContent = "Auto-scroll: " + (brainAutoScroll ? "ON" : "OFF");
}
function toggleBrainView() {
  brainViewMode = (brainViewMode === "visual") ? "log" : "visual";
  document.getElementById("btn-brain-view").textContent = "View: " + (brainViewMode === "visual" ? "Visual" : "Log");
  document.getElementById("attention-board").style.display = (brainViewMode === "visual") ? "grid" : "none";
  document.getElementById("brain-log").style.display = (brainViewMode === "log") ? "flex" : "none";
  document.getElementById("btn-brain-scroll").style.display = (brainViewMode === "log") ? "inline-block" : "none";
}
function toggleGaze() {
  gazeEnabled = !gazeEnabled;
  const btn = document.getElementById("btn-gaze");
  btn.textContent = "Gaze: " + (gazeEnabled ? "ON" : "OFF");
  btn.classList.toggle("active", gazeEnabled);
  if (!gazeEnabled) document.getElementById("gaze-svg").innerHTML = "";
}
function pinTick(tk) {
  if (tk === null || tk === pinnedTick) {
    pinnedTick = null;
  } else {
    pinnedTick = Number(tk);
  }
  if (lastState) renderPortalUI(lastState);
}
function esc(x) { return String(x || "").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }

const OBJ_META = [
  { key: "food", label: "Food", color: "#f85149" },
  { key: "drink", label: "Drink", color: "#58a6ff" },
  { key: "door", label: "Fence", color: "#c99768" },
  { key: "switch", label: "Switch", color: "#e3b341" },
  { key: "partner", label: "Partner", color: "#e6edf3" }
];
const ACT_FOCUS = {
  APPROACH_FOOD: "food",
  APPROACH_DRINK: "drink",
  DETOUR_OBSTACLE: "door",
  TRACK_PARTNER: "partner"
};

function renderGazeOverlay(s) {
  const svg = document.getElementById("gaze-svg");
  if (!gazeEnabled || s.camera_mode === "eye_a" || s.camera_mode === "eye_b" || !s.gaze_overlay || !s.gaze_overlay.length) {
    svg.innerHTML = "";
    return;
  }
  const parts = [];
  for (const g of s.gaze_overlay) {
    if (!g.target_uv) continue;
    const col = g.color || (g.id === "A" ? "#f0b429" : "#b388ff");
    const tx = Math.max(12, Math.min(500, g.target_uv[0] * 512));
    const ty = Math.max(14, Math.min(306, g.target_uv[1] * 320));
    if (g.eye_uv) {
      const ex = g.eye_uv[0] * 512;
      const ey = g.eye_uv[1] * 320;
      parts.push(`<line x1="${ex.toFixed(1)}" y1="${ey.toFixed(1)}" x2="${tx.toFixed(1)}" y2="${ty.toFixed(1)}" stroke="${col}" stroke-width="2" stroke-dasharray="5,4" stroke-opacity="0.85" />`);
      parts.push(`<circle cx="${ex.toFixed(1)}" cy="${ey.toFixed(1)}" r="3.5" fill="${col}" />`);
    }
    const rMain = g.focus_label ? 12 : 8;
    parts.push(`<circle class="gaze-pulse" cx="${tx.toFixed(1)}" cy="${ty.toFixed(1)}" r="${rMain}" fill="none" stroke="${col}" stroke-width="2" />`);
    parts.push(`<circle cx="${tx.toFixed(1)}" cy="${ty.toFixed(1)}" r="3" fill="${col}" />`);
    const lbl = g.name || g.id;
    const txt = g.focus_label ? `${lbl} · ${g.focus_label} ${Math.round(g.focus_prob * 100)}%` : `${lbl} · scan`;
    const pw = Math.max(54, txt.length * 6.4 + 10);
    const lx = Math.max(6, Math.min(506 - pw, tx - pw / 2));
    const ly = ty > 28 ? ty - 30 : ty + 16;
    parts.push(`<rect x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" width="${pw.toFixed(1)}" height="16" rx="8" fill="#0d1117" fill-opacity="0.82" stroke="${col}" stroke-width="1" />`);
    parts.push(`<text x="${(lx + pw / 2).toFixed(1)}" y="${(ly + 11.5).toFixed(1)}" text-anchor="middle" fill="#f0f6fc" font-size="10" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">${esc(txt)}</text>`);
  }
  svg.innerHTML = parts.join("");
}

function buildRadarSvg(b, focusKey, accentCol) {
  const z = (b && isFinite(Number(b.z_fix))) ? Number(b.z_fix) : 1.2;
  const cx = 70, cy = 66, rMax = 56;
  const parts = [
    `<path d="M ${cx} ${cy} L ${cx - rMax} ${cy - 4} A ${rMax} ${rMax} 0 0 1 ${cx + rMax} ${cy - 4} Z" fill="#111924" stroke="#30363d" stroke-width="1" />`,
    `<path d="M ${cx - 28} ${cy - 2} A 28 28 0 0 1 ${cx + 28} ${cy - 2}" fill="none" stroke="#21262d" stroke-width="1" stroke-dasharray="2,2" />`,
    `<path d="M ${cx - 46} ${cy - 3} A 46 46 0 0 1 ${cx + 46} ${cy - 3}" fill="none" stroke="#21262d" stroke-width="1" stroke-dasharray="2,2" />`,
    `<circle cx="${cx}" cy="${cy - 1}" r="2.5" fill="${accentCol}" />`
  ];
  const detMap = {};
  for (const c of (b && b.top_classes) || []) detMap[String(c.name)] = c;
  for (const m of OBJ_META) {
    const d = detMap[m.key];
    if (!d) continue;
    const bx = Math.max(-1, Math.min(1, Number(d.bx || 0)));
    const p = Math.max(0, Math.min(1, Number(d.prob || 0)));
    const ang = bx * 1.15;
    const dist = Math.max(12, Math.min(rMax - 6, (z / 2.6) * (rMax - 8)));
    const px = cx + Math.sin(ang) * dist;
    const py = cy - Math.cos(ang) * dist;
    const isF = (m.key === focusKey);
    const rr = isF ? 4.8 : (2.6 + 1.8 * p);
    if (isF) parts.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${(rr + 3).toFixed(1)}" fill="none" stroke="${accentCol}" stroke-width="1.3" />`);
    parts.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${rr.toFixed(1)}" fill="${m.color}" fill-opacity="${(0.45 + 0.55 * p).toFixed(2)}" />`);
  }
  parts.push(`<text x="135" y="12" text-anchor="end" fill="#8b949e" font-size="9" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">Z ${z.toFixed(2)}m</text>`);
  return `<svg width="140" height="72" viewBox="0 0 140 72">${parts.join("")}</svg>`;
}

function buildBar(label, val, color) {
  const v = Math.max(0, Math.min(1, Number(val || 0)));
  return `<div class="bar-row"><span>${label}</span><div class="bar-track"><div class="bar-fill" style="width:${(v * 100).toFixed(0)}%;background:${color};"></div></div><span>${v.toFixed(2)}</span></div>`;
}

function buildAttnCard(side, b, accentOverride) {
  const isA = side === "A" || side === 0;
  const accent = accentOverride || (isA ? "#f0b429" : "#b388ff");
  const name = (b && b.name) ? b.name : (isA ? "Momo" : "Pip");
  const action = (b && b.action) ? String(b.action) : "WARMUP";
  const shortAct = action.replace("APPROACH_", "GO ").replace("DETOUR_OBSTACLE", "DETOUR").replace("TRACK_PARTNER", "PARTNER").replace("EXPLORE_SCAN", "SCAN");
  const detMap = {};
  for (const c of (b && b.top_classes) || []) detMap[String(c.name)] = c;
  let focusKey = ACT_FOCUS[action] || "";
  if (!focusKey && b && b.top_classes && b.top_classes.length) focusKey = String(b.top_classes[0].name || "");
  const pills = [];
  if (b && b.bumped) pills.push(`<span class="ev-pill bump">BUMP</span>`);
  if (b && Number(b.reward || 0) > 0.1) pills.push(`<span class="ev-pill eat">EAT</span>`);
  if (b && Number(b.pain_nociception || 0) > 0.2) pills.push(`<span class="ev-pill bump">HURT</span>`);
  if (b && Number(b.coat_wetness || 0) > 0.25) pills.push(`<span class="attn-act">WET ${Math.round(Number(b.coat_wetness)*100)}%</span>`);
  if (b && b.body_temp_c !== undefined) pills.push(`<span class="attn-act">${Number(b.body_temp_c).toFixed(0)}°C</span>`);

  const chips = OBJ_META.map(m => {
    const d = detMap[m.key];
    const p = d ? Math.max(0, Math.min(1, Number(d.prob || 0))) : 0;
    const lit = d && p >= 0.4;
    const isF = lit && m.key === focusKey;
    const bx = d ? Number(d.bx || 0) : 0;
    const arrow = lit ? (bx < -0.22 ? "◀" : (bx > 0.22 ? "▶" : "●")) : "·";
    const op = lit ? (0.55 + 0.45 * p).toFixed(2) : "0.28";
    const bd = isF ? accent : (lit ? m.color : "#30363d");
    const glow = isF ? `0 0 8px ${accent}88` : (lit ? `0 0 6px ${m.color}55` : "none");
    const bg = lit ? `${m.color}26` : "#161b22";
    const pct = lit ? `${Math.round(p * 100)}% ${arrow}` : "—";
    return `<div class="chip${lit ? " lit" : ""}" style="opacity:${op};border-color:${bd};box-shadow:${glow};background:${bg};"><span class="c-lbl">${m.label}</span><span class="c-val">${pct}</span></div>`;
  }).join("");

  return `<div class="attn-card" style="border-top:3px solid ${accent};">` +
    `<div class="attn-top"><span class="attn-name" style="color:${accent};">${esc(name)}</span><span class="attn-act">${esc(shortAct)}</span>${pills.join("")}</div>` +
    `<div class="chip-grid">${chips}</div>` +
    `<div class="radar-wrap">${buildRadarSvg(b, focusKey, accent)}</div>` +
    `<div class="bars">` +
      buildBar("ACh", b && b.ach, "#58a6ff") +
      buildBar("NE", b && b.ne, "#f0883e") +
      buildBar("5HT", b && b.serotonin, "#a371f7") +
      buildBar("Hng", b && b.hunger, "#f85149") +
      buildBar("Thr", b && b.thirst, "#39c5cf") +
    `</div>` +
  `</div>`;
}

function resolveSnapshot(s, tk) {
  const snaps = s.tick_snapshots || {};
  if (snaps[String(tk)]) return snaps[String(tk)];
  const keys = Object.keys(snaps).map(Number).filter(n => !isNaN(n)).sort((a, b) => a - b);
  let best = null;
  for (const k of keys) {
    if (k <= tk) best = snaps[String(k)];
  }
  return best || (keys.length ? snaps[String(keys[keys.length - 1])] : null);
}

function selectEye(idx) {
  post("/api/3d/select_eye", {idx: Number(idx)});
}
function renderPortalUI(s) {
  lastState = s;
  document.getElementById("stat-mode").textContent = "mode: " + s.camera_mode;
  document.getElementById("stat-tick").textContent = "tick: " + s.tick + " · eyes: " + (s.eye_size || 32) + "px";
  document.getElementById("stat-warp").textContent = "warp: " + (s.warp_enabled ? "CUDA" : "CPU");
  if (s.weather) {
    const w = s.weather;
    const skyIcon = w.is_day ? "☀" : "☾";
    document.getElementById("stat-weather").textContent =
      `${skyIcon} D${w.day_index + 1} · ${w.weather} · ${w.outdoor_temp_c}°C (Hearth ${w.indoor_hearth_temp_c}°C)`;
  }
    const ep = document.getElementById("eye-pills");
  if (ep && s.troop && s.troop.length > 2) {
    const sel = Number(s.selected_eye_idx || 0);
    ep.innerHTML = s.troop.map(m =>
      `<button style="font-size:11px;padding:2px 7px;${m.idx === sel ? 'border-color:' + m.color + ';color:' + m.color + ';' : ''}" onclick="selectEye(${m.idx})">${esc(m.name)}</button>`
    ).join("");
    const sm = s.troop[sel] || s.troop[0];
    document.getElementById("eyes-lbl").textContent = `Live Stereo Retina (${s.eye_size}×${s.eye_size} foveated): ${sm.name} (L|R)`;
  }
  const ct = document.getElementById("chat-tgt");
  if (ct && s.troop && s.troop.length && ct.options.length !== s.troop.length + 1) {
    const prev = ct.value;
    ct.innerHTML = `<option value="both">All (${s.troop.length})</option>` +
      s.troop.map((m, i) => `<option value="${i === 0 ? "A" : (i === 1 ? "B" : m.name)}">${esc(m.name)}</option>`).join("");
    if (prev) ct.value = prev;
  }
  renderGazeOverlay(s);

  const log = document.getElementById("chat-log");
  const chatNearBottom = (log.scrollHeight - log.scrollTop - log.clientHeight) < 40;
  log.innerHTML = (s.dialogue || []).map(d => {
    const sp = String(d.speaker || "");
    const tObj = (s.troop || []).find(m => m.name === sp);
    const cls = sp === "Human" ? "human" : ((sp === "Momo" || sp.endsWith("A")) ? "a" : "b");
    const bdStyle = tObj ? ` style="border-left:3px solid ${tObj.color};"` : "";
    const hasTk = d.tick !== undefined && d.tick !== null;
    const tkVal = hasTk ? Number(d.tick) : null;
    const isPin = hasTk && pinnedTick !== null && tkVal === pinnedTick;
    const tk = hasTk ? `<span class="tk">[${d.tick}]</span>` : "";
    const clickAttr = hasTk ? `data-tick="${tkVal}" onclick="pinTick(${tkVal})"` : "";
    return `<div class="msg ${cls}${isPin ? " pinned" : ""}"${bdStyle} ${clickAttr}>${tk}<b>${esc(sp)}</b>: ${esc(d.text)}</div>`;
  }).join("");
  if (chatNearBottom && pinnedTick === null) log.scrollTop = log.scrollHeight;

  document.getElementById("pose-info").textContent =
    (s.troop && s.troop.length > 2
      ? s.troop.map(m => `${m.name} [${m.pos[0]},${m.pos[2]}]`).join(" | ")
      : `Momo ${JSON.stringify(s.marm_a.pos)} | Pip ${JSON.stringify(s.marm_b.pos)}`)
    + ` | Visitor=${s.visitor.present}`;
  document.getElementById("btn-pre").textContent = s.prelinguistic_only ? "Mode: Pre-Ling (P0-P5)" : "Mode: Language";
  const spBtn = document.getElementById("btn-speed");
  if (spBtn && s.slow_mode !== undefined) spBtn.textContent = s.slow_mode ? "Speed: 0.5×" : "Speed: 1×";

  const unpinBtn = document.getElementById("btn-unpin");
  let snapA = s.brain_3d_a;
  let snapB = s.brain_3d_b;
  if (pinnedTick !== null) {
    const sn = resolveSnapshot(s, pinnedTick);
    if (sn) {
      snapA = sn.a;
      snapB = sn.b;
      unpinBtn.textContent = `Pinned @ tick ${sn.tick} · Live`;
    } else {
      unpinBtn.textContent = `Tick ${pinnedTick} (no snap) · Live`;
    }
    unpinBtn.style.display = "inline-block";
  } else {
    unpinBtn.style.display = "none";
  }

  document.getElementById("brain-hdr").textContent =
    `3D Visual Attention (${(s.troop || []).length || 2} troop · ${s.eye_size || 32}px · vision: ${s.vision3d_trained ? "trained" : "init"} · MoRAM: ${s.moram_facts || 0})`;
  if (pinnedTick === null && s.troop && s.troop.length > 2) {
    document.getElementById("attention-board").innerHTML = s.troop.map(m =>
      buildAttnCard(m.idx, m.telemetry, m.color)
    ).join("");
  } else {
    document.getElementById("attention-board").innerHTML =
      buildAttnCard("A", snapA) + buildAttnCard("B", snapB);
  }

  const blog = document.getElementById("brain-log");
  const prevScroll = blog.scrollTop;
  blog.innerHTML = (s.attention_log || []).map(e => {
    const sp = String(e.speaker || "");
    const cls = sp === "Visitor" ? "visitor" : ((sp === "Momo" || sp.endsWith("A")) ? "a" : "b");
    const tk = (e.tick !== undefined) ? `<span class="tk">[${e.tick}]</span>` : "";
    if (sp === "Visitor") {
      return `<div class="msg ${cls}">${tk}<b>Visitor</b> [${esc(e.action)}] ${esc(e.event || e.seen)}</div>`;
    }
    const ev = e.event ? ` · <i>${esc(e.event)}</i>` : "";
    return `<div class="msg ${cls}">${tk}<b>${esc(sp)}</b> [${esc(e.action)}] seen: ${esc(e.seen)}<br/>` +
      `<span class="mut">Z=${e.z_fix}m · ACh=${e.ach} NE=${e.ne} 5-HT=${e.serotonin} · slots=${e.slots} · XOR d=${e.cache_depth} w=${e.cache_w}${ev}</span></div>`;
  }).join("");
  blog.scrollTop = brainAutoScroll ? blog.scrollHeight : prevScroll;
}

async function refresh() {
  const ts = Date.now();
  view.src = "/api/3d/frame?t=" + ts;
  document.getElementById("eyes").src = "/api/3d/eyes?t=" + ts;
  try {
    const s = await (await fetch("/api/3d/state")).json();
    renderPortalUI(s);
  } catch (_) {}
}
setInterval(refresh, 110);
refresh();
</script>
</body>
</html>
"""


def create_3d_portal_server(
    host: str = "127.0.0.1",
    port: int = 8766,
    seed: int = 20261227,
    device: str | None = None,
    auto_step: bool = True,
    step_interval: float = 0.12,
    checkpoint_dir: str | Path | None = None,
    enable_rule_flips: bool = False,
    pragmatic_only: bool = False,
    llm_config: object | None = None,
    troop_size: int = 2,
    eye_size: int = 32,
    day_length_sec: float = 900.0,
    ecological_v45: bool | None = None,
):
    """Create a zero-dependency private-LAN + CSRF-guarded 3D Observatory Portal server."""
    portal = InteractiveWorld3D(
        seed=seed,
        device=device,
        checkpoint_dir=checkpoint_dir,
        llm_config=llm_config,
        enable_rule_flips=enable_rule_flips,
        pragmatic_only=pragmatic_only,
        troop_size=troop_size,
        eye_size=eye_size,
        day_length_sec=day_length_sec,
        ecological_v45=ecological_v45,
    )
    world_lock = threading.RLock()
    csrf_token = secrets.token_hex(16)
    html_bytes = _PORTAL3D_HTML.replace("__HOLOFIELD_CSRF__", csrf_token).encode("utf-8")
    state_flag = {"paused": False, "interval": float(step_interval)}
    stop_event = threading.Event()

    def _loop() -> None:
        n = 0
        while not stop_event.is_set():
            if auto_step and not state_flag["paused"]:
                with world_lock:
                    # Smooth 8-10 Hz 3D animation; tick cognitive world every 4th frame
                    portal.step(dt=float(state_flag["interval"]), step_brain=(n % 4 == 0))
                    n += 1
            time.sleep(max(0.05, float(state_flag["interval"])))

    worker = threading.Thread(target=_loop, daemon=True)
    worker.start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _check_private(self) -> bool:
            if not _is_private_client(str(self.client_address[0])):
                body = b"403 Forbidden: private LAN or loopback access only\n"
                self.send_response(403)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return False
            return True

        def _check_csrf(self) -> bool:
            sec_fetch = str(self.headers.get("Sec-Fetch-Site", "")).strip().lower()
            if sec_fetch == "cross-site":
                self.send_response(403)
                self.end_headers()
                return False
            origin = str(self.headers.get("Origin", "")).strip()
            host_hdr = str(self.headers.get("Host", "")).strip().lower()
            token = str(self.headers.get("X-Holofield-CSRF", "")).strip()
            if origin:
                orig_netloc = urlparse(origin).netloc.lower()
                if orig_netloc and host_hdr and orig_netloc != host_hdr:
                    self.send_response(403)
                    self.end_headers()
                    return False
                if not secrets.compare_digest(token, csrf_token):
                    self.send_response(403)
                    self.end_headers()
                    return False
            elif token and not secrets.compare_digest(token, csrf_token):
                self.send_response(403)
                self.end_headers()
                return False
            return True

        def _send_json(self, obj: Dict[str, object], status: int = 200) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_png(self, png: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(png)))
            self.end_headers()
            self.wfile.write(png)

        def _read_json(self) -> Optional[Dict[str, object]]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length < 0 or length > 4096:
                return None
            if length == 0:
                return {}
            try:
                return json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                return None

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_private():
                return
            path = urlparse(self.path).path
            if path == "/api/3d/state":
                with world_lock:
                    st = portal.state_dict()
                st["paused"] = state_flag["paused"]
                st["slow_mode"] = float(state_flag["interval"]) > 0.18
                self._send_json(st)
                return
            if path == "/api/3d/frame":
                with world_lock:
                    png = portal.render_view_png(width=512, height=320)
                self._send_png(png)
                return
            if path == "/api/3d/eyes":
                with world_lock:
                    png = portal.render_eyes_png()
                self._send_png(png)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_private() or not self._check_csrf():
                return
            path = urlparse(self.path).path
            req = self._read_json()
            if req is None:
                self._send_json({"ok": False, "reason": "INVALID_JSON"}, status=400)
                return
            with world_lock:
                if path == "/api/3d/move":
                    portal.move_camera(
                        fwd=float(req.get("fwd", 0.0)),
                        strafe=float(req.get("strafe", 0.0)),
                        up=float(req.get("up", 0.0)),
                        dyaw=float(req.get("dyaw", 0.0)),
                        dpitch=float(req.get("dpitch", 0.0)),
                    )
                    self._send_json({"ok": True, **portal.state_dict()})
                    return
                if path == "/api/3d/mode":
                    try:
                        mode = portal.set_camera_mode(str(req.get("mode", "spectator")))
                    except ValueError as exc:
                        self._send_json({"ok": False, "reason": str(exc)}, status=400)
                        return
                    self._send_json({"ok": True, "camera_mode": mode, "visitor_present": portal.visitor.present})
                    return
                if path == "/api/3d/drop":
                    self._send_json(portal.drop_object(str(req.get("kind", "fruit"))))
                    return
                if path == "/api/3d/wave":
                    portal.trigger_wave(duration=float(req.get("duration", 2.5)))
                    self._send_json({"ok": True, "waving": True})
                    return
                if path == "/api/3d/cct":
                    k = portal.set_cct(float(req.get("kelvin", 5500.0)))
                    self._send_json({"ok": True, "cct_kelvin": k})
                    return
                if path == "/api/3d/select_eye":
                    idx = portal.select_eye(int(req.get("idx", 0)))
                    self._send_json({"ok": True, "selected_eye_idx": idx})
                    return
                if path == "/api/3d/chat":
                    res = portal.human_say(str(req.get("text", "")), target=str(req.get("target", "both")))
                    self._send_json(res)
                    return
                if path == "/api/3d/control":
                    cmd = str(req.get("cmd", ""))
                    if cmd == "toggle":
                        state_flag["paused"] = not state_flag["paused"]
                    elif cmd == "speed":
                        state_flag["interval"] = 0.24 if float(state_flag["interval"]) <= 0.18 else 0.12
                    elif cmd == "toggle_prelinguistic":
                        portal.prelinguistic_only = not portal.prelinguistic_only
                    elif cmd == "save":
                        self._send_json({**portal.save_checkpoint(), **portal.state_dict()})
                        return
                    elif cmd == "step":
                        portal.step()
                    elif cmd == "reset":
                        portal.reset()
                    self._send_json({
                        "ok": True,
                        "paused": state_flag["paused"],
                        "slow_mode": float(state_flag["interval"]) > 0.18,
                        **portal.state_dict(),
                    })
                    return
            self._send_json({"ok": False, "reason": "NOT_FOUND"}, status=404)

    class ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    server = ReusableThreadingHTTPServer((host, port), Handler)
    server.stop_event = stop_event  # type: ignore[attr-defined]
    server.portal = portal  # type: ignore[attr-defined]
    server.world_lock = world_lock  # type: ignore[attr-defined]
    server.csrf_token = csrf_token  # type: ignore[attr-defined]
    return server


__all__ = [
    "CameraMode",
    "InteractiveWorld3D",
    "create_3d_portal_server",
]
