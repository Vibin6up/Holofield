# Copyright 2026 Vibin6up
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
    ground_3d_telemetry_to_utterance,
)
from holofield.schema_compiler import SchemaCompiler, encode_relational_situation_key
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
SLOT_OBJECTS = SLOT_VISITOR + VISITOR_PRIM_COUNT  # 19 (19..31 = 13 interactive objects)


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
    ) -> None:
        self.seed = int(seed)
        if device is None:
            dev = "cuda" if has_warp_cuda() else "cpu"
        else:
            dev = device
        self.device = dev
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.closed_loop_3d = bool(closed_loop_3d)
        self.prelinguistic_only = bool(prelinguistic_only)
        self.world = WarpWorld3D(
            batch_size=1,
            height=32,
            width=32,
            gamma_fov=1.6,
            room_half_w=3.2,
            room_half_d=3.2,
            room_h=2.7,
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
        )
        # Shared eval BinocularS2VisualCortex3D (keeps VRAM <20 MiB); independent brains/memory per agent
        self.vision3d_weights_loaded: bool = False
        self.vision3d = BinocularS2VisualCortex3D(
            use_fused_cuda=(dev == "cuda"),
            use_mono_kernel=(dev == "cuda"),
            seed=self.seed,
        ).to(dev)
        wpath = Path(vision3d_weights_path) if vision3d_weights_path is not None else (
            (self.checkpoint_dir / "vision3d.pt") if self.checkpoint_dir is not None else None
        )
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
        self.brain_3d_a = EmbodiedMarmoset3D(
            "Marmoset-A", vision3d=self.vision3d, motor_policy=self.motor_policy, seed=self.seed, device=dev
        )
        self.brain_3d_b = EmbodiedMarmoset3D(
            "Marmoset-B", vision3d=self.vision3d, motor_policy=self.motor_policy, seed=self.seed + 17, device=dev
        )
        if self.checkpoint_dir is not None:
            self.brain_3d_a.load_checkpoint(self.checkpoint_dir / "brain_3d_a.json")
            self.brain_3d_b.load_checkpoint(self.checkpoint_dir / "brain_3d_b.json")
        self._vel_a: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._vel_b: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._bumped_a: bool = False
        self._bumped_b: bool = False
        self._reward_a: float = 0.0
        self._reward_b: float = 0.0
        self._spawn_rng = __import__("random").Random(self.seed + 707)
        self.codec_3d = RecursiveGHRRCodec(n_blocks=512, seed=self.seed)
        self.moram = ProductKeyMoRAM(n_half=128, slot_dim=32, max_slots_per_bucket=4, seed=self.seed)
        self.schema_compiler = SchemaCompiler(self.moram, d_k=32)
        self.word_cache_a = BitwiseXORInductionCache(window_size=256, n_symbols=8)
        self.word_cache_b = BitwiseXORInductionCache(window_size=256, n_symbols=8)
        self._dialogue_3d: List[Dict[str, object]] = []
        self._attention_log: List[Dict[str, object]] = []
        self._custom_aliases_3d: Dict[str, Tuple[str, ...]] = {}
        self._last_action_a: str = ""
        self._last_action_b: str = ""
        self.cct_kelvin: float = 5500.0
        self.camera_mode: CameraMode = "spectator"
        self.cam_pos: Tuple[float, float, float] = (0.0, 1.35, -2.55)
        self.cam_yaw: float = 0.0
        self.cam_pitch: float = -0.26

        self.marm_a = MarmosetAvatar3D(
            name="Marmoset-A",
            owner_group=1,
            pos=(-0.78, 0.0, 0.72),
            body_yaw=math.pi * 0.85,
            fur_rgb=(0.64, 0.46, 0.30),
            face_rgb=(0.79, 0.65, 0.53),
            tail_rgb=(0.42, 0.34, 0.28),
        )
        self.marm_b = MarmosetAvatar3D(
            name="Marmoset-B",
            owner_group=2,
            pos=(0.82, 0.0, 0.78),
            body_yaw=-math.pi * 0.85,
            fur_rgb=(0.58, 0.54, 0.64),
            face_rgb=(0.80, 0.70, 0.66),
            tail_rgb=(0.40, 0.36, 0.46),
        )
        self.visitor = HumanVisitorAvatar3D(
            present=False,
            owner_group=3,
            pos=(0.0, 0.88, -1.75),
            yaw=0.0,
            pitch=-0.16,
        )

        self._next_obj_slot: int = SLOT_OBJECTS + 5
        self._tick: int = 0
        self._eye_a_l = torch.zeros((32, 32, 3), dtype=torch.float32)
        self._eye_a_r = torch.zeros((32, 32, 3), dtype=torch.float32)
        self._eye_b_l = torch.zeros((32, 32, 3), dtype=torch.float32)
        self._eye_b_r = torch.zeros((32, 32, 3), dtype=torch.float32)
        self._dropped_count: int = 0
        self._last_object_kind: str = "fruit"
        self.reset()

    def reset(self) -> None:
        self._tick = 0
        self.cct_kelvin = 5500.0
        self.world.prim_data.zero_()
        self.world.set_illuminant_cct(self.cct_kelvin, light_pos=(0.6, 2.3, -0.4), ambient=0.34)
        self.marm_a.pos = (-0.78, 0.0, 0.72)
        self.marm_a.body_yaw = math.pi * 0.85
        self.marm_a.head_yaw = 0.0
        self.marm_a.head_pitch = 0.0
        self.marm_b.pos = (0.82, 0.0, 0.78)
        self.marm_b.body_yaw = -math.pi * 0.85
        self.marm_b.head_yaw = 0.0
        self.marm_b.head_pitch = 0.0
        self.visitor.present = (self.camera_mode == "visitor")
        self.visitor.pos = (0.0, 0.88, -1.75)
        self.visitor.yaw = 0.0
        self.visitor.pitch = -0.16
        self.visitor.wave_timer = 0.0
        self.visitor.pointing = False
        self.visitor.held_kind = ""

        # Default interactive room objects (slots 19..23)
        _set_prim(
            self.world.prim_data, 0, SLOT_OBJECTS + 0, PRIM_SPHERE,
            (-0.12, 0.22, 1.05), (0.22, 0.22, 0.22), (0.94, 0.22, 0.18),
            tex_id=0, flags=FLAG_SOLID | FLAG_VISIBLE, owner_group=0,
        )
        _set_prim(
            self.world.prim_data, 0, SLOT_OBJECTS + 1, PRIM_CYLINDER,
            (1.18, 0.28, 1.25), (0.16, 0.28, 0.0), (0.18, 0.48, 0.94),
            tex_id=3, flags=FLAG_SOLID | FLAG_VISIBLE, owner_group=0,
        )
        _set_prim(
            self.world.prim_data, 0, SLOT_OBJECTS + 2, PRIM_SLATTED_FENCE,
            (-1.15, 0.36, -0.15), (0.68, 0.36, 0.04), (0.64, 0.46, 0.28),
            tex_id=2, flags=FLAG_SOLID | FLAG_VISIBLE, aux14=0.22, owner_group=0,
        )
        _set_prim(
            self.world.prim_data, 0, SLOT_OBJECTS + 3, PRIM_RAMP,
            (-1.85, 0.14, 1.15), (0.48, 0.14, 0.65), (0.56, 0.58, 0.62),
            tex_id=3, flags=FLAG_CLIMBABLE | FLAG_VISIBLE, owner_group=0,
        )
        _set_prim(
            self.world.prim_data, 0, SLOT_OBJECTS + 4, PRIM_BOX,
            (1.65, 0.22, -0.35), (0.16, 0.22, 0.16), (0.96, 0.74, 0.18),
            tex_id=0, flags=FLAG_SOLID | FLAG_VISIBLE | FLAG_EMISSIVE, owner_group=0,
        )
        self._next_obj_slot = SLOT_OBJECTS + 5
        self._sync_avatars()
        self._render_marmoset_eyes()

    def _sync_avatars(self) -> None:
        self.marm_a.write_to_prim_data(self.world.prim_data, 0, SLOT_MARM_A)
        self.marm_b.write_to_prim_data(self.world.prim_data, 0, SLOT_MARM_B)
        self.visitor.write_to_prim_data(self.world.prim_data, 0, SLOT_VISITOR)

    def _render_marmoset_eyes(self) -> None:
        for marm, is_a in ((self.marm_a, True), (self.marm_b, False)):
            eye_c, wyaw, wpitch, verg = marm.eye_pose()
            self.world.agent_state[0, 0] = eye_c[0]
            self.world.agent_state[0, 1] = eye_c[1]
            self.world.agent_state[0, 2] = eye_c[2]
            self.world.agent_state[0, 6] = wyaw
            self.world.agent_state[0, 7] = wpitch
            self.world.agent_state[0, 8] = verg
            el, er = self.world.render_binocular(ignore_group=marm.owner_group)
            if is_a:
                self._eye_a_l = el[0].detach().cpu().clone()
                self._eye_a_r = er[0].detach().cpu().clone()
            else:
                self._eye_b_l = el[0].detach().cpu().clone()
                self._eye_b_r = er[0].detach().cpu().clone()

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
        self.brain_3d_a.save_checkpoint(self.checkpoint_dir / "brain_3d_a.json")
        self.brain_3d_b.save_checkpoint(self.checkpoint_dir / "brain_3d_b.json")
        self.brain_world.save_checkpoint()
        return {"ok": True, "dir": str(self.checkpoint_dir)}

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

        marm.body_yaw = (marm.body_yaw + body_dyaw * dt * 5.0 + math.pi) % (2.0 * math.pi) - math.pi
        marm.head_yaw = max(-0.85, min(0.85, marm.head_yaw + head_dyaw * dt * 4.0))
        marm.head_pitch = max(-0.55, min(0.55, marm.head_pitch + head_dpitch * dt * 4.0))
        sy, cy = math.sin(marm.body_yaw), math.cos(marm.body_yaw)
        cmd_vx = fwd * sy + strafe * cy
        cmd_vz = fwd * cy - strafe * sy
        old_x, old_z = marm.pos[0], marm.pos[2]
        bx = self.world.room_half_w - 0.45
        bz = self.world.room_half_d - 0.45
        nx = max(-bx, min(bx, old_x + cmd_vx * dt))
        nz = max(-bz, min(bz, old_z + cmd_vz * dt))
        hit_obs = False

        # Collide gently against slatted fence (slot SLOT_OBJECTS + 2)
        f_row = self.world.prim_data[0, SLOT_OBJECTS + 2]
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

        # Keep marmosets from clipping through each other
        pdx, pdz = nx - other_marm.pos[0], nz - other_marm.pos[2]
        pd = math.hypot(pdx, pdz)
        if 1e-4 < pd < 0.48:
            hit_obs = True
            nx = other_marm.pos[0] + pdx * (0.48 / pd)
            nz = other_marm.pos[2] + pdz * (0.48 / pd)

        nx = max(-bx, min(bx, nx))
        nz = max(-bz, min(bz, nz))
        marm.pos = (nx, 0.0, nz)
        marm.right_hand_reach = (reach, 0.31 + 0.03 * math.sin(self._tick * 0.4), 0.18)
        marm.left_hand_reach = (max(0.24, reach - 0.04), 0.30, -0.18)

        act_vx = (nx - old_x) / max(1e-4, dt)
        act_vz = (nz - old_z) / max(1e-4, dt)
        cmd_spd = math.hypot(cmd_vx, cmd_vz)
        act_spd = math.hypot(act_vx, act_vz)
        bumped = bool(hit_obs or (cmd_spd > 0.05 and act_spd < 0.35 * cmd_spd))
        return (act_vx, 0.0, act_vz, bumped)

    def _check_consume_reward(self, marm: MarmosetAvatar3D, brain_3d: EmbodiedMarmoset3D) -> float:
        reward = 0.0
        # Fruit (slot 0)
        fr = self.world.prim_data[0, SLOT_OBJECTS + 0]
        if math.hypot(marm.pos[0] - float(fr[1].item()), marm.pos[2] - float(fr[3].item())) < 0.58:
            brain_3d.brain.drives.hunger = max(0.0, brain_3d.brain.drives.hunger - 0.45)
            reward += 0.50
            fr[1] = self._spawn_rng.uniform(-1.6, 1.6)
            fr[3] = self._spawn_rng.uniform(0.35, 1.8)
        # Drink (slot 1)
        dr = self.world.prim_data[0, SLOT_OBJECTS + 1]
        if math.hypot(marm.pos[0] - float(dr[1].item()), marm.pos[2] - float(dr[3].item())) < 0.58:
            brain_3d.brain.drives.thirst = max(0.0, brain_3d.brain.drives.thirst - 0.45)
            reward += 0.50
            dr[1] = self._spawn_rng.uniform(-1.6, 1.6)
            dr[3] = self._spawn_rng.uniform(0.35, 1.8)
        return reward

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

    def _emit_grounded_utterance(self, telem: Dict[str, object], word_cache: BitwiseXORInductionCache) -> None:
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

    def step(self, dt: float = 0.08, step_brain: bool = True) -> Dict[str, object]:
        self._tick += 1
        t = self._tick * dt

        self.marm_a.tail_phase = t * 2.1
        self.marm_b.tail_phase = t * 2.4 + 1.1
        if self.visitor.wave_timer > 0.0:
            self.visitor.wave_timer = max(0.0, self.visitor.wave_timer - dt)

        if self.closed_loop_3d:
            # Strict pixel-only closed loop + tactile bumper + genuine homeostatic reward
            ta = self.brain_3d_a.perceive_and_act(
                self._eye_a_l, self._eye_a_r, self._vel_a,
                dt=dt, prelinguistic_only=self.prelinguistic_only,
                bumped=self._bumped_a, reward_signal=self._reward_a,
                head_pitch_curr=self.marm_a.head_pitch, head_yaw_curr=self.marm_a.head_yaw,
            )
            tb = self.brain_3d_b.perceive_and_act(
                self._eye_b_l, self._eye_b_r, self._vel_b,
                dt=dt, prelinguistic_only=self.prelinguistic_only,
                bumped=self._bumped_b, reward_signal=self._reward_b,
                head_pitch_curr=self.marm_b.head_pitch, head_yaw_curr=self.marm_b.head_yaw,
            )
            vax, vay, vaz, self._bumped_a = self._apply_motor(self.marm_a, self.marm_b, ta["motor"], dt)  # type: ignore[arg-type]
            vbx, vby, vbz, self._bumped_b = self._apply_motor(self.marm_b, self.marm_a, tb["motor"], dt)  # type: ignore[arg-type]
            self._vel_a = (vax, vay, vaz)
            self._vel_b = (vbx, vby, vbz)
            self._reward_a = self._check_consume_reward(self.marm_a, self.brain_3d_a)
            self._reward_b = self._check_consume_reward(self.marm_b, self.brain_3d_b)
            self.marm_a.vergence = self.brain_3d_a.oculomotor.vergence
            self.marm_b.vergence = self.brain_3d_b.oculomotor.vergence

            # Compile verified positive consumption episodes into ProductKeyMoRAM
            for telem_x, rew_x in ((ta, self._reward_a), (tb, self._reward_b)):
                if rew_x > 0.1:
                    act_x = str(telem_x.get("action", "APPROACH_FOOD"))
                    goal_x = "drink" if "DRINK" in act_x else "food"
                    self.schema_compiler.compile_episode(goal_x, "center", False, "normal", act_x, True)

            # Tick-aligned attention log (every 6 ticks, or immediately on action change / bump / reward)
            act_a = str(ta.get("action", ""))
            act_b = str(tb.get("action", ""))
            if act_a != self._last_action_a or self._bumped_a or self._reward_a > 0.1 or (self._tick % 6 == 0):
                ev = "eat" if self._reward_a > 0.1 else ("bump" if self._bumped_a else ("switch" if act_a != self._last_action_a else ""))
                self._log_attention(ta, event=ev)
            if act_b != self._last_action_b or self._bumped_b or self._reward_b > 0.1 or (self._tick % 6 == 0):
                ev = "eat" if self._reward_b > 0.1 else ("bump" if self._bumped_b else ("switch" if act_b != self._last_action_b else ""))
                self._log_attention(tb, event=ev)
            self._last_action_a = act_a
            self._last_action_b = act_b

            # Grounded 3D Micro-English utterances synced to tick (never 2D room dialogue!)
            if step_brain and not self.prelinguistic_only:
                if self._tick % 24 == 1 or (self._reward_a > 0.1):
                    self._emit_grounded_utterance(ta, self.word_cache_a)
                elif self._tick % 24 == 13 or (self._reward_b > 0.1):
                    self._emit_grounded_utterance(tb, self.word_cache_b)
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
                fruit = (
                    float(self.world.prim_data[0, SLOT_OBJECTS, 1].item()),
                    float(self.world.prim_data[0, SLOT_OBJECTS, 2].item()),
                    float(self.world.prim_data[0, SLOT_OBJECTS, 3].item()),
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
        self.cct_kelvin = max(2200.0, min(7500.0, float(kelvin)))
        self.world.set_illuminant_cct(self.cct_kelvin, light_pos=(0.6, 2.3, -0.4), ambient=0.34)
        self._render_marmoset_eyes()
        return self.cct_kelvin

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
        self._next_obj_slot = SLOT_OBJECTS + ((slot - SLOT_OBJECTS + 1) % (MAX_PRIMS - SLOT_OBJECTS))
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
        if self.camera_mode == "eye_a":
            bar = torch.full((32, 2, 3), 0.12, dtype=torch.float32)
            pair = torch.cat([self._eye_a_l, bar, self._eye_a_r], dim=1)
            return encode_rgb_png(_upscale_nearest(pair, scale=4))
        if self.camera_mode == "eye_b":
            bar = torch.full((32, 2, 3), 0.12, dtype=torch.float32)
            pair = torch.cat([self._eye_b_l, bar, self._eye_b_r], dim=1)
            return encode_rgb_png(_upscale_nearest(pair, scale=4))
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
        bar = torch.full((32, 2, 3), 0.16, dtype=torch.float32)
        mid = torch.full((32, 6, 3), 0.08, dtype=torch.float32)
        strip = torch.cat(
            [self._eye_a_l, bar, self._eye_a_r, mid, self._eye_b_l, bar, self._eye_b_r], dim=1
        )
        return encode_rgb_png(_upscale_nearest(strip, scale=4))

    def state_dict(self) -> Dict[str, object]:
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
  #view { width:100%; border-radius:8px; border:1px solid var(--bd); background:#000; image-rendering:auto; cursor:grab; touch-action:none; }
  #eyes { width:100%; border-radius:6px; border:1px solid var(--bd); background:#000; image-rendering:pixelated; }
  .row { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
  button, select, input[type=text] { background:#21262d; color:var(--tx); border:1px solid var(--bd); border-radius:6px; padding:6px 10px; font-size:13px; cursor:pointer; }
  button:hover { border-color:var(--ac); }
  button.active { background:#1f6feb; border-color:#388bfd; }
  input[type=text] { flex:1; cursor:text; min-width:120px; }
  .chat-log { height:250px; overflow-y:auto; background:#0d1117; border:1px solid var(--bd); border-radius:8px; padding:8px; font-size:13px; display:flex; flex-direction:column; gap:6px; }
  .brain-log { height:220px; overflow-y:auto; background:#0d1117; border:1px solid var(--bd); border-radius:8px; padding:8px; font-size:12px; display:flex; flex-direction:column; gap:5px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
  .msg { padding:5px 8px; border-radius:6px; background:#1c2128; }
  .msg.human { border-left:3px solid var(--gr); }
  .msg.visitor { border-left:3px solid var(--ac); }
  .msg.a { border-left:3px solid #d29922; }
  .msg.b { border-left:3px solid #a371f7; }
  .tk { color:var(--mut); font-size:11px; margin-right:6px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
  .mut { color:var(--mut); font-size:12px; }
  .dpad { display:grid; grid-template-columns:repeat(3,44px); gap:4px; }
</style>
</head>
<body>
<header>
  <h1>Holofield 3D Observatory Portal</h1>
  <div class="row">
    <span class="pill" id="stat-mode">mode: spectator</span>
    <span class="pill" id="stat-tick">tick: 0</span>
    <span class="pill" id="stat-warp">warp: -</span>
  </div>
</header>
<main>
  <section class="card">
    <div class="row">
      <button onclick="setMode('spectator')" id="m-spectator" class="active">Spectator Fly-Cam</button>
      <button onclick="setMode('visitor')" id="m-visitor">Enter as Visitor</button>
      <button onclick="setMode('eye_a')" id="m-eye_a">Marmoset-A Eyes</button>
      <button onclick="setMode('eye_b')" id="m-eye_b">Marmoset-B Eyes</button>
      <button onclick="doControl('toggle')" id="btn-pause">Pause</button>
      <button onclick="doControl('toggle_prelinguistic')" id="btn-pre">Mode: Language</button>
      <button onclick="doControl('save')">Save</button>
      <button onclick="doControl('reset')">Reset Room</button>
    </div>
    <img id="view" alt="3D World View" src="/api/3d/frame" />
    <div>
      <div class="mut" style="margin-bottom:4px;">Live Stereo Retina Strip: A-L | A-R &nbsp;&nbsp; B-L | B-R</div>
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
        <option value="A">Marmoset-A</option>
        <option value="B">Marmoset-B</option>
      </select>
      <input type="text" id="chat-in" placeholder="hello / go food / word := red fruit" onkeydown="if(event.key==='Enter')sendChat()" />
      <button onclick="sendChat()">Send</button>
    </div>
    <div class="mut" id="pose-info"></div>
    <div style="border-top:1px solid var(--bd); padding-top:8px; display:flex; flex-direction:column; gap:6px;">
      <div class="row" style="justify-content:space-between;">
        <span style="font-size:12px; color:var(--ac);" id="brain-hdr">Closed-Loop 3D Brains · Attention Log</span>
        <button id="btn-brain-scroll" style="font-size:11px; padding:3px 8px;" onclick="toggleBrainScroll()">Auto-scroll: ON</button>
      </div>
      <div class="brain-log" id="brain-log"></div>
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
const view = document.getElementById("view");
view.addEventListener("pointerdown", (e) => { drag = {x: e.clientX, y: e.clientY}; view.setPointerCapture(e.pointerId); });
view.addEventListener("pointerup", () => { drag = null; });
view.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag = {x: e.clientX, y: e.clientY};
  mv(0, 0, 0, dx * 0.008, -dy * 0.006);
});
let brainAutoScroll = true;
function toggleBrainScroll() {
  brainAutoScroll = !brainAutoScroll;
  document.getElementById("btn-brain-scroll").textContent = "Auto-scroll: " + (brainAutoScroll ? "ON" : "OFF");
}
function esc(x) { return String(x || "").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
async function refresh() {
  const ts = Date.now();
  view.src = "/api/3d/frame?t=" + ts;
  document.getElementById("eyes").src = "/api/3d/eyes?t=" + ts;
  try {
    const s = await (await fetch("/api/3d/state")).json();
    document.getElementById("stat-mode").textContent = "mode: " + s.camera_mode;
    document.getElementById("stat-tick").textContent = "tick: " + s.tick + " · step: " + s.step;
    document.getElementById("stat-warp").textContent = "warp: " + (s.warp_enabled ? "CUDA" : "CPU");
    const log = document.getElementById("chat-log");
    const chatNearBottom = (log.scrollHeight - log.scrollTop - log.clientHeight) < 40;
    log.innerHTML = (s.dialogue || []).map(d => {
      const sp = String(d.speaker || "");
      const cls = sp === "Human" ? "human" : (sp.endsWith("A") ? "a" : "b");
      const tk = (d.tick !== undefined) ? `<span class="tk">[${d.tick}]</span>` : "";
      return `<div class="msg ${cls}">${tk}<b>${esc(sp)}</b>: ${esc(d.text)}</div>`;
    }).join("");
    if (chatNearBottom) log.scrollTop = log.scrollHeight;
    document.getElementById("pose-info").textContent =
      `A ${JSON.stringify(s.marm_a.pos)} | B ${JSON.stringify(s.marm_b.pos)} | Visitor present=${s.visitor.present} ${JSON.stringify(s.visitor.pos)}`;
    document.getElementById("btn-pre").textContent = s.prelinguistic_only ? "Mode: Pre-Ling (P0-P5)" : "Mode: Language";
    document.getElementById("brain-hdr").textContent =
      `3D Brain Attention Log (vision: ${s.vision3d_trained ? "trained" : "init"} · motor: ${s.motor3d_trained ? "trained" : "reflex"} · MoRAM: ${s.moram_facts || 0})`;
    const blog = document.getElementById("brain-log");
    const prevScroll = blog.scrollTop;
    blog.innerHTML = (s.attention_log || []).map(e => {
      const sp = String(e.speaker || "");
      const cls = sp === "Visitor" ? "visitor" : (sp.endsWith("A") ? "a" : "b");
      const tk = (e.tick !== undefined) ? `<span class="tk">[${e.tick}]</span>` : "";
      if (sp === "Visitor") {
        return `<div class="msg ${cls}">${tk}<b>Visitor</b> [${esc(e.action)}] ${esc(e.event || e.seen)}</div>`;
      }
      const ev = e.event ? ` · <i>${esc(e.event)}</i>` : "";
      return `<div class="msg ${cls}">${tk}<b>${esc(sp)}</b> [${esc(e.action)}] seen: ${esc(e.seen)}<br/>` +
        `<span class="mut">Z=${e.z_fix}m · ACh=${e.ach} NE=${e.ne} 5-HT=${e.serotonin} · slots=${e.slots} · XOR d=${e.cache_depth} w=${e.cache_w}${ev}</span></div>`;
    }).join("");
    blog.scrollTop = brainAutoScroll ? blog.scrollHeight : prevScroll;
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
):
    """Create a zero-dependency private-LAN + CSRF-guarded 3D Observatory Portal server."""
    portal = InteractiveWorld3D(
        seed=seed,
        device=device,
        checkpoint_dir=checkpoint_dir,
        llm_config=llm_config,
        enable_rule_flips=enable_rule_flips,
        pragmatic_only=pragmatic_only,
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
                if path == "/api/3d/chat":
                    res = portal.human_say(str(req.get("text", "")), target=str(req.get("target", "both")))
                    self._send_json(res)
                    return
                if path == "/api/3d/control":
                    cmd = str(req.get("cmd", ""))
                    if cmd == "toggle":
                        state_flag["paused"] = not state_flag["paused"]
                    elif cmd == "toggle_prelinguistic":
                        portal.prelinguistic_only = not portal.prelinguistic_only
                    elif cmd == "save":
                        self._send_json({**portal.save_checkpoint(), **portal.state_dict()})
                        return
                    elif cmd == "step":
                        portal.step()
                    elif cmd == "reset":
                        portal.reset()
                    self._send_json({"ok": True, "paused": state_flag["paused"], **portal.state_dict()})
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
