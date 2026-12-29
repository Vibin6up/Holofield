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
"""Phase 2D closed-loop 3D pixel-only marmoset brains & WarpWorld3D vision trainer.

Routes strictly RGB binocular stereo eyes `(1, 32, 32, 3)` + proprioception through:
  BiologicalRetinaFrontEnd -> BinocularS2VisualCortex3D -> ActiveOculomotorController (Z_fix)
  -> ObjectFileBank + AKOrNHopfBinder + ToroidalGridAttractor(D=3)
  -> MarmosetBrain (NeuromodulatorQuadrant, OpAL*) + BitwiseXORInductionCache (3.25 KiB)
  -> bounded 3D body/head/hand motor commands (zero symbolic world coordinates).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from holofield.connectome import MarmosetBrain
from holofield.induction_cache import BitwiseXORInductionCache
from holofield.locomotion3d import MarmosetMotorPolicy3D, build_ego_feature_vec
from holofield.object_files import (
    REGIME_VISIBLE,
    AKOrNHopfBinder,
    AffordanceWorldModel,
    LearningProgressCuriosity,
    ObjectFileBank,
)
from holofield.verify import CleverHansAuditor
from holofield.vision import VISION_CLASSES
from holofield.vision3d import (
    ActiveOculomotorController,
    BinocularS2VisualCortex3D,
    SchrodingerBridgeSweeper,
)
from holofield.warp_world3d import (
    FLAG_EMISSIVE,
    FLAG_SOLID,
    FLAG_VISIBLE,
    PRIM_BOX,
    PRIM_CYLINDER,
    PRIM_PARTNER_HEAD,
    PRIM_SLATTED_FENCE,
    PRIM_SPHERE,
    WarpWorld3D,
    has_warp_cuda,
    planckian_cct_rgb,
)

ACTIONS_3D: Tuple[str, ...] = (
    "APPROACH_FOVEA",
    "TURN_LEFT",
    "TURN_RIGHT",
    "APPROACH_FOOD",
    "APPROACH_DRINK",
    "TRACK_PARTNER",
    "DETOUR_OBSTACLE",
    "EXPLORE_SCAN",
)

# Map 3D object classes into VISION_CLASSES indices (food=0, drink=1, door=4, switch=5, partner=7)
CLASS_FOOD = 0
CLASS_DRINK = 1
CLASS_DOOR = 4
CLASS_SWITCH = 5
CLASS_PARTNER = 7


def _project_world_to_foveated_bearing(
    obj_xyz: Tensor,
    cam_xyz: Tensor,
    cam_yaw: Tensor,
    cam_pitch: Tensor,
    *,
    gamma_fov: float,
    tan_half_fov: float,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Project (B, 3) world point into (bearing_xy (B, 2), visible_in_fov (B,), depth (B,))."""
    d = obj_xyz - cam_xyz
    sy, cy = torch.sin(cam_yaw), torch.cos(cam_yaw)
    # Inverse yaw around Y (+Z fwd, +X right)
    x1 = d[:, 0] * cy - d[:, 2] * sy
    z1 = d[:, 0] * sy + d[:, 2] * cy
    y1 = d[:, 1]
    sp, cp = torch.sin(cam_pitch), torch.cos(cam_pitch)
    # Inverse pitch around X
    y_cam = y1 * cp + z1 * sp
    z_cam = -y1 * sp + z1 * cp
    x_cam = x1

    u = (x_cam / z_cam.clamp_min(0.15)) / float(tan_half_fov)
    v = -(y_cam / z_cam.clamp_min(0.15)) / float(tan_half_fov)
    in_fov = (z_cam > 0.25) & (z_cam < 6.0) & (u.abs() <= 0.96) & (v.abs() <= 0.96)
    if float(gamma_fov) > 1e-4:
        sh = math.sinh(float(gamma_fov))
        bx = torch.asinh(u.clamp(-1.0, 1.0) * sh) / float(gamma_fov)
        by = torch.asinh(v.clamp(-1.0, 1.0) * sh) / float(gamma_fov)
    else:
        bx = u.clamp(-1.0, 1.0)
        by = v.clamp(-1.0, 1.0)
    return torch.stack([bx, by], dim=-1), in_fov, z_cam.clamp(0.1, 6.0)


def generate_warp3d_vision_batch(
    world: WarpWorld3D,
    *,
    rng: np.random.Generator,
    cct_range: Tuple[float, float] = (2200.0, 7500.0),
) -> Dict[str, Tensor]:
    """Generate a randomized batched 3D stereo dataset strictly for training/eval."""
    B = world.batch_size
    dev = world.device
    world.prim_data.zero_()
    world.agent_state.zero_()

    # Camera pose randomized across full room + full yaw (sees walls, corners, & objects realistically)
    cam_x = torch.from_numpy(rng.uniform(-2.0, 2.0, size=B).astype(np.float32)).to(dev)
    cam_y = torch.full((B,), 0.50, device=dev, dtype=torch.float32)
    cam_z = torch.from_numpy(rng.uniform(-2.0, 2.0, size=B).astype(np.float32)).to(dev)
    cam_yaw = torch.from_numpy(rng.uniform(-math.pi, math.pi, size=B).astype(np.float32)).to(dev)
    cam_pitch = torch.from_numpy(rng.uniform(-0.18, 0.16, size=B).astype(np.float32)).to(dev)
    # 18% hard-negative empty-room / wall-facing scenes to eliminate blank-wall false positives
    non_empty = torch.from_numpy((rng.random(B) >= 0.18).astype(np.float32)).to(dev)
    sy_c, cy_c = torch.sin(cam_yaw), torch.cos(cam_yaw)
    world.agent_state[:, 0] = cam_x
    world.agent_state[:, 1] = cam_y
    world.agent_state[:, 2] = cam_z
    world.agent_state[:, 6] = cam_yaw
    world.agent_state[:, 7] = cam_pitch
    world.agent_state[:, 8] = 0.06
    world.agent_state[:, 12] = 1.0
    world.agent_state[:, 13] = world.room_half_w
    world.agent_state[:, 14] = world.room_half_d

    # Randomized Planckian illuminant across [2200K, 7500K] per room
    kelvins = rng.uniform(float(cct_range[0]), float(cct_range[1]), size=B)
    lrgb = np.array([planckian_cct_rgb(float(k)) for k in kelvins], dtype=np.float32)
    world.lights[:, 0] = torch.from_numpy(rng.uniform(-1.5, 1.5, size=B).astype(np.float32)).to(dev)
    world.lights[:, 1] = 2.2
    world.lights[:, 2] = torch.from_numpy(rng.uniform(-1.5, 1.5, size=B).astype(np.float32)).to(dev)
    world.lights[:, 3:6] = torch.from_numpy(lrgb).to(dev)
    world.lights[:, 6] = 0.34
    world.lights[:, 7] = torch.from_numpy(kelvins.astype(np.float32)).to(dev)

    cam_xyz = torch.stack([cam_x, cam_y, cam_z], dim=-1)
    tgt_present = torch.zeros((B, len(VISION_CLASSES)), device=dev, dtype=torch.float32)
    tgt_bearing = torch.zeros((B, len(VISION_CLASSES), 2), device=dev, dtype=torch.float32)
    tgt_depth_min = torch.full((B,), 3.0, device=dev, dtype=torch.float32)

    # Helper to place randomized object class in camera-relative cone clamped inside room
    def _place_obj(
        slot: int,
        cls_idx: int,
        kind: int,
        he: Tuple[float, float, float],
        rgb: Tuple[float, float, float] | Tensor,
        tex_id: int,
        y_pos: float,
        p_present: float = 0.62,
        flags: int = FLAG_SOLID | FLAG_VISIBLE,
        z_range: Tuple[float, float] = (0.55, 2.5),
        x_range: Tuple[float, float] = (-1.35, 1.35),
    ) -> Tuple[Tensor, Tensor, Tensor]:
        present = torch.from_numpy((rng.random(B) < p_present).astype(np.float32)).to(dev) * non_empty
        loc_x = torch.from_numpy(rng.uniform(x_range[0], x_range[1], size=B).astype(np.float32)).to(dev)
        loc_z = torch.from_numpy(rng.uniform(z_range[0], z_range[1], size=B).astype(np.float32)).to(dev)
        ox = (cam_x + loc_x * cy_c + loc_z * sy_c).clamp(-world.room_half_w + 0.32, world.room_half_w - 0.32)
        oz = (cam_z - loc_x * sy_c + loc_z * cy_c).clamp(-world.room_half_d + 0.32, world.room_half_d - 0.32)
        oy = torch.full((B,), y_pos, device=dev, dtype=torch.float32)
        world.prim_data[:, slot, 0] = kind
        world.prim_data[:, slot, 1] = ox
        world.prim_data[:, slot, 2] = oy
        world.prim_data[:, slot, 3] = oz
        world.prim_data[:, slot, 4] = he[0]
        world.prim_data[:, slot, 5] = he[1]
        world.prim_data[:, slot, 6] = he[2]
        if isinstance(rgb, Tensor):
            world.prim_data[:, slot, 7:10] = rgb
        else:
            world.prim_data[:, slot, 7] = rgb[0]
            world.prim_data[:, slot, 8] = rgb[1]
            world.prim_data[:, slot, 9] = rgb[2]
        world.prim_data[:, slot, 10] = float(tex_id)
        world.prim_data[:, slot, 11] = present * float(flags)
        if kind == PRIM_SLATTED_FENCE:
            world.prim_data[:, slot, 14] = 0.22
        if kind == PRIM_PARTNER_HEAD:
            world.prim_data[:, slot, 12] = torch.from_numpy(rng.uniform(-math.pi, math.pi, size=B).astype(np.float32)).to(dev)
        obj_xyz = torch.stack([ox, oy, oz], dim=-1)
        bxy, in_fov, depth = _project_world_to_foveated_bearing(
            obj_xyz, cam_xyz, cam_yaw, cam_pitch,
            gamma_fov=world.gamma_fov, tan_half_fov=world.tan_half_fov,
        )
        vis = (present > 0.5) & in_fov
        tgt_present[:, cls_idx] = torch.maximum(tgt_present[:, cls_idx], vis.float())
        tgt_bearing[:, cls_idx] = torch.where(vis[:, None], bxy, tgt_bearing[:, cls_idx])
        tgt_depth_min[:] = torch.where(vis, torch.minimum(tgt_depth_min, depth), tgt_depth_min)
        return obj_xyz, vis, present

    # Slot 0: food (red sphere)
    _place_obj(0, CLASS_FOOD, PRIM_SPHERE, (0.24, 0.24, 0.24), (0.94, 0.20, 0.18), 0, 0.24, p_present=0.62, z_range=(0.55, 2.5), x_range=(-1.35, 1.35))
    # Slot 1: drink (blue cylinder)
    _place_obj(1, CLASS_DRINK, PRIM_CYLINDER, (0.18, 0.30, 0.0), (0.18, 0.48, 0.94), 3, 0.30, p_present=0.62, z_range=(0.60, 2.6), x_range=(-1.45, 1.45))
    # Slot 2: door/barrier (slatted wooden fence)
    _place_obj(2, CLASS_DOOR, PRIM_SLATTED_FENCE, (0.62, 0.36, 0.04), (0.64, 0.46, 0.28), 2, 0.36, p_present=0.58, z_range=(0.65, 2.6), x_range=(-1.40, 1.40))
    # Slot 3: switch (emissive yellow box)
    _place_obj(3, CLASS_SWITCH, PRIM_BOX, (0.18, 0.22, 0.18), (0.98, 0.78, 0.18), 0, 0.22, p_present=0.58, flags=FLAG_SOLID | FLAG_VISIBLE | FLAG_EMISSIVE, z_range=(0.55, 2.6), x_range=(-1.45, 1.45))
    # Slots 4..7: partner marmoset (dual-fur Momo/Pip coats + yaw-rotated white ear-tufts!)
    is_pip = torch.from_numpy((rng.random(B) < 0.5).astype(np.float32)).to(dev)[:, None]
    momo_face = torch.tensor([0.79, 0.65, 0.53], device=dev, dtype=torch.float32)
    pip_face = torch.tensor([0.80, 0.70, 0.66], device=dev, dtype=torch.float32)
    momo_fur = torch.tensor([0.64, 0.46, 0.30], device=dev, dtype=torch.float32)
    pip_fur = torch.tensor([0.58, 0.54, 0.64], device=dev, dtype=torch.float32)
    p_face_rgb = (1.0 - is_pip) * momo_face + is_pip * pip_face
    p_fur_rgb = (1.0 - is_pip) * momo_fur + is_pip * pip_fur
    p_xyz, p_vis, p_pres = _place_obj(
        4, CLASS_PARTNER, PRIM_PARTNER_HEAD, (0.16, 0.16, 0.16), p_face_rgb, 0, 0.50,
        p_present=0.68, z_range=(0.45, 2.35), x_range=(-1.30, 1.30),
    )
    pyaw = world.prim_data[:, 4, 12]
    cpy, spy = torch.cos(pyaw), torch.sin(pyaw)
    # Partner torso
    world.prim_data[:, 5, 0] = PRIM_CYLINDER
    world.prim_data[:, 5, 1] = p_xyz[:, 0]
    world.prim_data[:, 5, 2] = 0.20
    world.prim_data[:, 5, 3] = p_xyz[:, 2]
    world.prim_data[:, 5, 4] = 0.125
    world.prim_data[:, 5, 5] = 0.18
    world.prim_data[:, 5, 7:10] = p_fur_rgb
    world.prim_data[:, 5, 10] = 5
    world.prim_data[:, 5, 11] = p_pres * float(FLAG_SOLID | FLAG_VISIBLE)
    # Partner white ear-tufts rotated accurately by partner yaw
    for si, dx in ((6, -0.155), (7, 0.155)):
        world.prim_data[:, si, 0] = PRIM_SPHERE
        world.prim_data[:, si, 1] = p_xyz[:, 0] + dx * cpy
        world.prim_data[:, si, 2] = 0.535
        world.prim_data[:, si, 3] = p_xyz[:, 2] - dx * spy
        world.prim_data[:, si, 4] = 0.072
        world.prim_data[:, si, 7] = 0.95
        world.prim_data[:, si, 8] = 0.94
        world.prim_data[:, si, 9] = 0.92
        world.prim_data[:, si, 11] = p_pres * float(FLAG_VISIBLE)

    el, er = world.render_binocular()
    return {
        "eye_l": el.clone(),
        "eye_r": er.clone(),
        "target_present": tgt_present,
        "target_bearing": tgt_bearing,
        "target_depth": (tgt_depth_min / 6.0).clamp(0.0, 1.0),
    }


def train_vision3d_on_warp(
    model: BinocularS2VisualCortex3D,
    *,
    steps: int = 200,
    batch_size: int = 64,
    img_size: int | None = None,
    lr: float = 2.5e-3,
    seed: int = 202601,
    device: str | None = None,
    save_path: str | Path | None = None,
) -> Dict[str, object]:
    """Train BinocularS2VisualCortex3D directly on WarpWorld3D stereo batches & audit."""
    dev = device or ("cuda" if has_warp_cuda() else "cpu")
    model = model.to(dev)
    sz = int(img_size) if img_size is not None else int(model.img_size)
    world = WarpWorld3D(
        batch_size=int(batch_size),
        height=sz,
        width=sz,
        gamma_fov=1.6,
        room_half_w=3.2,
        room_half_d=3.2,
        room_h=2.7,
        device=dev,
        use_warp=(dev == "cuda" and has_warp_cuda()),
        seed=seed,
    )
    rng_train = np.random.default_rng(int(seed))
    rng_val = np.random.default_rng(int(seed) + 99991)
    # Active 3D classes present in WarpWorld3D generator
    active_cols = [CLASS_FOOD, CLASS_DRINK, CLASS_DOOR, CLASS_SWITCH, CLASS_PARTNER]

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    model.train()
    last_loss = 0.0
    for _ in range(int(steps)):
        batch = generate_warp3d_vision_batch(world, rng=rng_train)
        opt.zero_grad(set_to_none=True)
        out = model(batch["eye_l"], batch["eye_r"])
        logits = out["logits"]  # type: ignore[index]
        bearing = out["bearing_xy"]  # type: ignore[index]
        depth_pred = out["depth_pred"]  # type: ignore[index]
        bce = F.binary_cross_entropy_with_logits(logits[:, active_cols], batch["target_present"][:, active_cols])
        mask = batch["target_present"][:, active_cols].unsqueeze(-1)
        b_err = ((bearing[:, active_cols] - batch["target_bearing"][:, active_cols]).abs() * mask).sum() / mask.sum().clamp_min(1.0)
        d_err = F.l1_loss(torch.sigmoid(depth_pred), batch["target_depth"])
        eq = out["eq_loss"]  # type: ignore[index]
        fp = out["fp_loss"]  # type: ignore[index]
        loss = bce + 0.35 * b_err + 0.25 * d_err + 0.01 * (eq + fp)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        last_loss = float(loss.item())

    model.eval()
    model.fold_triplet_scale_gauge()
    # Held-out validation + W8A8 + Von Kries 2200K<->7500K + CleverHansAuditor
    with torch.no_grad():
        val_batches = [generate_warp3d_vision_batch(world, rng=rng_val) for _ in range(3)]
        fp32_hits = 0.0
        w8_hits = 0.0
        tot = 0.0
        b_maes = []
        for vb in val_batches:
            o32 = model(vb["eye_l"], vb["eye_r"], quantize=False)
            o8 = model(vb["eye_l"], vb["eye_r"], quantize=True)
            t = vb["target_present"][:, active_cols]
            p32 = (o32["logits"][:, active_cols] > 0.0).float()  # type: ignore[index]
            p8 = (o8["logits"][:, active_cols] > 0.0).float()  # type: ignore[index]
            fp32_hits += float((p32 == t).float().sum().item())
            w8_hits += float((p8 == t).float().sum().item())
            tot += float(t.numel())
            m = t.unsqueeze(-1)
            b_maes.append(float((((o32["bearing_xy"][:, active_cols] - vb["target_bearing"][:, active_cols]).abs() * m).sum() / m.sum().clamp_min(1.0)).item()))  # type: ignore[index]
        val_acc = fp32_hits / max(1.0, tot)
        w8a8_acc = w8_hits / max(1.0, tot)
        w8a8_drop_pp = (val_acc - w8a8_acc) * 100.0

        # Von Kries 2200K vs 7500K matched scenes
        vb_vk = val_batches[0]
        audit_blind = CleverHansAuditor.probe_blindfold(model, (4, sz, sz, 3))
        audit_vk = CleverHansAuditor.probe_chromatic_shift(
            model, vb_vk["eye_l"], vb_vk["eye_r"], rgb_gain=(1.35, 1.00, 0.65)
        )
        # Signed stereo disparity sign-flip audit
        base_disp = model(vb_vk["eye_l"], vb_vk["eye_r"])["signed_disparity"]  # type: ignore[index]
        swap_disp = model(vb_vk["eye_r"], vb_vk["eye_l"])["signed_disparity"]  # type: ignore[index]
        stereo_corr = float(torch.corrcoef(torch.stack([base_disp, swap_disp]))[0, 1].item()) if base_disp.numel() > 2 else 0.0

    saved_to = ""
    if save_path is not None:
        sp = Path(save_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        tmp = sp.with_suffix(".tmp")
        torch.save(model.state_dict(), tmp)
        os.chmod(tmp, 0o600)
        os.replace(tmp, sp)
        saved_to = str(sp)

    return {
        "steps": int(steps),
        "batch_size": int(batch_size),
        "device": dev,
        "last_loss": last_loss,
        "val_acc": val_acc,
        "w8a8_acc": w8a8_acc,
        "w8a8_drop_pp": w8a8_drop_pp,
        "bearing_mae": float(np.mean(b_maes)),
        "audit_blindfold": audit_blind,
        "audit_chromatic_shift": audit_vk,
        "stereo_swap_corr": stereo_corr,
        "saved_path": saved_to,
    }


class EmbodiedMarmoset3D:
    """Closed-loop pixel-only 3D marmoset agent (zero symbolic world coordinates)."""

    def __init__(
        self,
        name: str = "Marmoset-A",
        vision3d: BinocularS2VisualCortex3D | None = None,
        motor_policy: MarmosetMotorPolicy3D | None = None,
        *,
        seed: int = 101,
        img_size: int = 32,
        bilateral_v4: bool = True,
        use_exact_xaxb_warmstart: bool = True,
        harmonic_cognition_v41: bool = True,
        v42_callosum_syndrome: bool = True,
        device: str | None = None,
    ) -> None:
        self.name = name
        self.seed = int(seed)
        self.img_size = int(img_size)
        self.bilateral_v4 = bool(bilateral_v4)
        self.use_exact_xaxb_warmstart = bool(use_exact_xaxb_warmstart) and self.bilateral_v4
        self.harmonic_cognition_v41 = bool(harmonic_cognition_v41) and self.bilateral_v4
        self.v42_callosum_syndrome = bool(v42_callosum_syndrome) and self.bilateral_v4
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.brain = MarmosetBrain(
            name=name,
            layer=2,
            seed=seed,
            spatial_dim=3,
            bilateral_v4=self.bilateral_v4,
            use_exact_xaxb_warmstart=self.use_exact_xaxb_warmstart,
            harmonic_cognition_v41=self.harmonic_cognition_v41,
            v42_callosum_syndrome=self.v42_callosum_syndrome,
        )
        self.sb_sweeper: Optional[SchrodingerBridgeSweeper] = (
            SchrodingerBridgeSweeper(grid_size=64) if self.bilateral_v4 else None
        )
        self.last_sb_stats: Dict[str, float] = {
            "v_diamond": 0.0,
            "delta_tau_cog": 0.0,
            "kappa_diamond": 0.0,
            "collicular_bias": 0.0,
        }
        if vision3d is None:
            self.vision3d = BinocularS2VisualCortex3D(
                img_size=self.img_size,
                use_fused_cuda=(self.device == "cuda"),
                use_mono_kernel=(self.device == "cuda"),
                bilateral_v4=self.bilateral_v4,
                seed=seed,
            ).to(self.device)
        else:
            self.vision3d = vision3d
            self.img_size = int(getattr(vision3d, "img_size", self.img_size))
        self.vision3d.eval()
        self.motor_policy: Optional[MarmosetMotorPolicy3D] = motor_policy
        if self.motor_policy is not None:
            self.motor_policy.eval()
        self.oculomotor = ActiveOculomotorController()
        self.object_files = ObjectFileBank(max_slots=16, device="cpu")
        self.binder = AKOrNHopfBinder(n_slots=16, device="cpu")
        self.curiosity = LearningProgressCuriosity(n_buckets=16, device="cpu")
        self.affordances = AffordanceWorldModel(feat_dim=12, n_aff=6, device="cpu")
        self.induction_cache = BitwiseXORInductionCache(window_size=256, n_symbols=len(ACTIONS_3D))

        self._prev_log_lum_l: Optional[Tensor] = None
        self._prev_log_lum_r: Optional[Tensor] = None
        self._prev_err: float = 0.25
        self._rng = np.random.default_rng(int(seed) + 555)
        self._last_telemetry: Dict[str, object] = {}
        self.step_count: int = 0
        self._stuck_ticks: int = 0
        self._empty_fov_ticks: int = 0
        self._prev_bumped: bool = False
        self._scan_dir: float = 1.0 if (int(seed) % 2 == 0) else -1.0
        self._turn_commit_ticks: int = 0
        self._forage_ticks: int = 0
        self._prev_action_idx: int = -1
        self._ema_probs: Optional[np.ndarray] = None
        self._ema_bearing: Optional[np.ndarray] = None
        self._commit_action: int = -1
        self._commit_ticks: int = 0

    @property
    def last_telemetry(self) -> Dict[str, object]:
        return dict(self._last_telemetry)

    @torch.no_grad()
    def perceive_and_act(
        self,
        eye_l: Tensor,
        eye_r: Tensor,
        proprio_vel_3d: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        dt: float = 0.08,
        prelinguistic_only: bool = False,
        bumped: bool = False,
        reward_signal: float = 0.0,
        head_pitch_curr: float = 0.0,
        head_yaw_curr: float = 0.0,
        schema_hint: Optional[str] = None,
        ambient_temp_c: float = 25.0,
        raining: bool = False,
        snowing: bool = False,
        under_roof: bool = True,
        impact_impulse: float = 0.0,
        day_length_sec: float = 900.0,
    ) -> Dict[str, object]:
        """Step closed-loop perception -> memory -> neuromod -> XOR cache -> 3D motor command."""
        self.step_count += 1
        vdev = next(self.vision3d.parameters()).device
        el = eye_l.to(device=vdev, dtype=torch.float32)
        er = eye_r.to(device=vdev, dtype=torch.float32)
        if el.ndim == 3:
            el = el.unsqueeze(0)
            er = er.unsqueeze(0)

        out = self.vision3d(
            el, er,
            prev_log_lum_l=self._prev_log_lum_l,
            prev_log_lum_r=self._prev_log_lum_r,
            return_intermediates=True,
        )
        self._prev_log_lum_l = out.get("log_lum_l")  # type: ignore[assignment]
        self._prev_log_lum_r = out.get("log_lum_r")  # type: ignore[assignment]

        probs_raw = torch.sigmoid(out["logits"][0].float()).cpu().numpy()  # type: ignore[index]
        bearing_raw = out["bearing_xy"][0].float().cpu().numpy()  # type: ignore[index]
        if self._ema_probs is None or self._ema_bearing is None:
            self._ema_probs = probs_raw.copy()
            self._ema_bearing = bearing_raw.copy()
        else:
            # Leaky cortical evidence accumulation (~3-tick / ~350 ms fixation integration)
            self._ema_probs = 0.65 * self._ema_probs + 0.35 * probs_raw
            self._ema_bearing = 0.65 * self._ema_bearing + 0.35 * bearing_raw
        probs = self._ema_probs
        bearing = self._ema_bearing
        disp_mag = float(out["disparity"][0].item())  # type: ignore[index]
        glial_ps = float(out["glial_ps"][0].item())  # type: ignore[index]

        # Active stereo vergence reflex + metric fixation triangulation
        self.oculomotor.step_vergence_reflex(out["s0_l"], out["s0_r"])  # type: ignore[arg-type]
        z_fix = self.oculomotor.fixation_depth()

        # Velocity-driven 3D toroidal path integration (pure proprioception)
        self.brain.torus.step_velocity([float(v) * float(dt) for v in proprio_vel_3d])
        torus_err = self.brain.torus.max_norm_err()

        # Update class-agnostic ObjectFileBank purely from egocentric visual detections
        self.object_files.predict_unobserved(dt=dt)
        voe_max = 0.0
        top_classes: List[Dict[str, object]] = []
        for ci, cname in enumerate(VISION_CLASSES):
            p = float(probs[ci])
            if p >= 0.55:
                bx, by = float(bearing[ci, 0]), float(bearing[ci, 1])
                ego_pos = (bx * z_fix * 0.72, max(0.05, 0.50 - by * z_fix * 0.5), z_fix)
                voe = self.object_files.upsert(
                    ci, ego_pos, confidence=p, regime=REGIME_VISIBLE, dt=dt,
                )
                voe_max = max(voe_max, voe)
                top_classes.append({"name": cname, "prob": round(p, 3), "bx": round(bx, 3), "by": round(by, 3)})
        top_classes.sort(key=lambda d: float(d["prob"]), reverse=True)
        has_detection = len(top_classes) > 0
        # Keep slots bound with AKOrN Hopf phase synchronization
        self.binder.bind_step(self.object_files.slots[:, :8], n_iters=3)

        # Tactile bumper & empty-FOV stuck tracking (breaks wall-staring loops autonomously)
        if not has_detection:
            self._empty_fov_ticks += 1
        else:
            self._empty_fov_ticks = 0

        if bumped:
            self._stuck_ticks += 1
            if not self._prev_bumped and self._turn_commit_ticks == 0:
                self._scan_dir = -self._scan_dir
            self._turn_commit_ticks = 11
            self._forage_ticks = 0
        elif not has_detection:
            self._stuck_ticks = self._stuck_ticks + 1 if self._empty_fov_ticks >= 4 else self._stuck_ticks
            if self._turn_commit_ticks > 0:
                self._turn_commit_ticks -= 1
                if self._turn_commit_ticks == 0:
                    self._forage_ticks = 22
            elif self._forage_ticks > 0:
                self._forage_ticks -= 1
            else:
                self._turn_commit_ticks = 8
        else:
            self._stuck_ticks = max(0, self._stuck_ticks - 1)
            self._turn_commit_ticks = 0
            self._forage_ticks = 0
        self._prev_bumped = bool(bumped)

        # Homeostatic drives + Sanctuary interoception + 4-neuromodulator quadrant
        self.brain.drives.step_metabolism(dh=0.0012, dt=0.0015)
        env_res = self.brain.drives.step_environment(
            ambient_temp_c=float(ambient_temp_c),
            raining=bool(raining),
            snowing=bool(snowing),
            under_roof=bool(under_roof),
            impact_impulse=float(impact_impulse),
            dt=dt,
            day_length_sec=float(day_length_sec),
        )
        pred_err = max(glial_ps, min(1.5, voe_max * 0.35))
        tactile_shock = 1.6 if (bumped or self._stuck_ticks >= 6 or env_res["pain_nociception"] > 0.25) else 0.0
        nm = self.brain.neuromod.update(
            pred_err=pred_err,
            value_now=float(reward_signal) - self.brain.drives.extended_drive_cost(),
            drive_cost=self.brain.drives.extended_drive_cost(),
            surprise_shock=max(tactile_shock, max(0.0, voe_max - 1.2)),
        )
        if nm["ne"] >= 0.55:
            self.induction_cache.apply_ne_discount(nm["ne"])
            self.brain.opal.apply_ne_reset(nm["ne"])
        lp_val = self.curiosity.update(int(np.argmax(probs)), pred_err)
        self._prev_err = pred_err

        if self.bilateral_v4 and self.sb_sweeper is not None:
            sb_out = self.sb_sweeper.step(
                el, er, disparity=disp_mag, hl_certainty=max(0.0, 1.0 - self.brain.last_p_abstain)
            )
            self.last_sb_stats = sb_out
            self.brain.wave_bus.clock.advance_proper_time(sb_out["delta_tau_cog"])
            if self.brain.btsp_trace is not None:
                self.brain.btsp_trace.step(None, delta_tau_cog=sb_out["delta_tau_cog"])
            sal_3d = {
                "sensory_colliculus": min(1.0, 0.35 + (0.55 if bumped else 0.0) + abs(sb_out["collicular_bias"])),
                "trn_thalamic_gate": 0.65,
                "basal_action_gate": 0.55 if abs(reward_signal) > 0.05 else 0.30,
                "interoceptive_drive": max(0.20, min(0.95, 0.5 * (self.brain.drives.hunger + self.brain.drives.thirst))),
                "cerebellar_predictor": max(0.20, min(0.95, 0.25 + pred_err)),
                "ventral_what": min(1.0, max(0.25, float(probs.max()))),
                "dorsal_where": min(1.0, 0.45 + 0.5 * sb_out["kappa_diamond"]),
                "auditory_text_comprehension": 0.20,
                "vocal_text_production": 0.20,
                "parietal_numeric_compute": 0.35,
                "granular_pfc_planner": 0.72 if has_detection else 0.40,
                "social_other_tracker": min(1.0, max(0.25, float(probs[CLASS_PARTNER]))),
            }
            self.brain.last_sc_popout = bool(bumped or env_res["pain_nociception"] > 0.25)
            self.brain.step_brain(saliences=sal_3d, velocity=None)

        # Build action preferences from OpAL* + homeostatic need + pure visual detections
        # Gate APPROACH_FOVEA strictly on real detection & no tactile bumper!
        foraging = bool(not bumped and not has_detection and self._turn_commit_ticks == 0 and self._forage_ticks > 0)
        escaping = bool(bumped or self._turn_commit_ticks > 0 or not has_detection)
        logits = np.zeros((len(ACTIONS_3D),), dtype=np.float64)
        if foraging:
            # Walk forward into the open room while gently scanning head left/right
            logits[0] = -2.0
            logits[1] = -0.5
            logits[2] = -0.5
            logits[3] = -1.0
            logits[4] = -1.0
            logits[5] = -1.0
            logits[6] = -0.5
            logits[7] = 2.6  # EXPLORE_SCAN (forward walk)
        elif escaping:
            # Suppress forward wall-ramming actions and bias decisive scan turn into open room
            logits[0] = -2.5  # APPROACH_FOVEA blocked
            logits[1] = 1.6 if self._scan_dir < 0.0 else -0.4  # TURN_LEFT
            logits[2] = 1.6 if self._scan_dir > 0.0 else -0.4  # TURN_RIGHT
            logits[3] = -2.0 if bumped else (0.5 * float(probs[CLASS_FOOD]))
            logits[4] = -2.0 if bumped else (0.5 * float(probs[CLASS_DRINK]))
            logits[5] = -1.5 if bumped else (0.6 * float(probs[CLASS_PARTNER]))
            logits[6] = 1.9 if bumped else 0.4  # DETOUR_OBSTACLE
            logits[7] = 0.8 + 0.5 * lp_val  # EXPLORE_SCAN
        else:
            near_fence = (
                float(probs[CLASS_DOOR]) >= 0.78
                and abs(float(bearing[CLASS_DOOR, 0])) < 0.32
                and disp_mag > 0.42
                and float(probs[CLASS_FOOD]) < 0.65
                and float(probs[CLASS_DRINK]) < 0.65
            )
            logits[0] = 0.25 + 0.4 * float(probs.max())  # APPROACH_FOVEA
            logits[1] = 0.10
            logits[2] = 0.10
            logits[3] = 2.6 * float(probs[CLASS_FOOD]) * (0.45 + self.brain.drives.hunger)
            logits[4] = 2.6 * float(probs[CLASS_DRINK]) * (0.45 + self.brain.drives.thirst)
            logits[5] = 1.6 * float(probs[CLASS_PARTNER])
            logits[6] = 1.6 if near_fence else -0.8
            logits[7] = 0.30 + 1.0 * lp_val
            # Mix in OpAL* learned D1-D2 preference
            opal_g = self.brain.opal.go.detach().cpu().numpy().astype(np.float64)
            opal_n = self.brain.opal.nogo.detach().cpu().numpy().astype(np.float64)
            logits += 0.20 * (opal_g[: len(ACTIONS_3D)] - opal_n[: len(ACTIONS_3D)])
            if schema_hint and schema_hint in ACTIONS_3D:
                logits[ACTIONS_3D.index(schema_hint)] += 0.35
            if self.bilateral_v4:
                logits[6] += 0.65 * float(self.last_sb_stats.get("kappa_diamond", 0.0))
                if self.brain.last_p_abstain > 0.45:
                    logits[7] += 1.25
                col_bias = float(self.last_sb_stats.get("collicular_bias", 0.0))
                if col_bias < 0.0:
                    logits[1] += abs(col_bias) * 2.0
                else:
                    logits[2] += abs(col_bias) * 2.0
        logits -= logits.max()
        p_model = np.exp(logits) / np.sum(np.exp(logits))
        conf = float(p_model.max())

        # Transition-compressed XOR cache + PFC goal-dwell hysteresis (curbs erratic 10 Hz switching)
        if has_detection and not bumped and self._stuck_ticks < 4:
            ic = self.induction_cache.query(p_model, confidence=conf, max_blend=0.30)
            p_blend = ic["blended_probs"]
            cand_idx = int(np.argmax(p_blend)) if (self._commit_ticks > 0 or self._rng.random() > 0.02) else int(self._rng.choice(len(ACTIONS_3D), p=p_blend))
            cache_depth = int(ic["max_depth"])
            cache_w = float(ic["blend_w"])
        else:
            p_blend = p_model
            cand_idx = int(np.argmax(p_blend))
            cache_depth = 0
            cache_w = 0.0

        urgent = bool(bumped or reward_signal > 0.05 or nm["ne"] >= 0.72 or escaping or foraging)
        if urgent:
            self._commit_ticks = 0
            act_idx = cand_idx
        elif self._commit_ticks > 0 and 0 <= self._commit_action < len(ACTIONS_3D):
            if cand_idx != self._commit_action and float(p_blend[cand_idx]) > float(p_blend[self._commit_action]) + 0.30:
                act_idx = cand_idx
                self._commit_action = act_idx
                self._commit_ticks = 10
            else:
                act_idx = self._commit_action
                self._commit_ticks -= 1
        else:
            act_idx = cand_idx
            self._commit_action = act_idx
            self._commit_ticks = 10

        if has_detection and not bumped and self._stuck_ticks < 4 and act_idx != self._prev_action_idx:
            self.induction_cache.observe(act_idx)
        self._prev_action_idx = act_idx
        act_name = ACTIONS_3D[act_idx]

        # OpAL* update using genuine homeostatic reward + thermal/wet/pain delta + mild progress drop
        rpe = max(
            -0.8,
            min(
                0.8,
                float(reward_signal)
                + 0.35 * float(env_res["reward_delta"])
                + (self._prev_err - pred_err)
                - (0.15 if bumped else 0.0),
            ),
        )
        self.brain.opal.update(act_idx, rpe)

        # Map action + visual bearing into bounded 3D motor command
        bx_target = 0.0
        by_target = 0.0
        fwd = 0.0
        strafe = 0.0
        hand_reach = 0.28
        body_dyaw_override: Optional[float] = None
        if act_name == "APPROACH_FOOD":
            bx_target, by_target = float(bearing[CLASS_FOOD, 0]), float(bearing[CLASS_FOOD, 1])
            fwd = 0.45
            hand_reach = 0.42
        elif act_name == "APPROACH_DRINK":
            bx_target, by_target = float(bearing[CLASS_DRINK, 0]), float(bearing[CLASS_DRINK, 1])
            fwd = 0.45
            hand_reach = 0.40
        elif act_name == "TRACK_PARTNER":
            bx_target, by_target = float(bearing[CLASS_PARTNER, 0]), float(bearing[CLASS_PARTNER, 1])
            fwd = 0.22 if disp_mag < 0.38 else 0.04
            hand_reach = 0.36
        elif act_name == "DETOUR_OBSTACLE":
            strafe = 0.65 * self._scan_dir
            fwd = -0.18 if bumped else 0.28
            body_dyaw_override = (0.30 if bumped else 0.08) * self._scan_dir
        elif act_name == "TURN_LEFT":
            body_dyaw_override = -0.35
            fwd = -0.10 if bumped else 0.04
        elif act_name == "TURN_RIGHT":
            body_dyaw_override = 0.35
            fwd = -0.10 if bumped else 0.04
        elif act_name == "APPROACH_FOVEA":
            best_c = int(np.argmax(probs))
            bx_target, by_target = float(bearing[best_c, 0]), float(bearing[best_c, 1])
            fwd = 0.25
        else:  # EXPLORE_SCAN
            body_dyaw_override = 0.06 * math.sin(self.step_count * 0.20)
            fwd = -0.08 if bumped else 0.42

        if body_dyaw_override is not None:
            body_dyaw = body_dyaw_override
        else:
            body_dyaw = max(-0.26, min(0.26, 0.36 * bx_target))

        # Blend learned pixel-only MarmosetMotorPolicy3D when attached (zero symbolic coords!)
        motor_learned = self.motor_policy is not None
        if self.motor_policy is not None and not bumped and self._turn_commit_ticks == 0:
            active_cols = (CLASS_FOOD, CLASS_DRINK, CLASS_DOOR, CLASS_SWITCH, CLASS_PARTNER)
            mdev = next(self.motor_policy.parameters()).device
            p5 = torch.tensor([float(probs[c]) for c in active_cols], device=mdev, dtype=torch.float32)
            bx5 = torch.tensor([float(bearing[c, 0]) for c in active_cols], device=mdev, dtype=torch.float32)
            sdisp = float(out["signed_disparity"][0].item())  # type: ignore[index]
            z_norm = float(torch.sigmoid(out["depth_pred"][0]).item())  # type: ignore[index]
            feat18 = build_ego_feature_vec(
                p5.unsqueeze(0),
                bx5.unsqueeze(0),
                torch.tensor([min(2.0, max(0.0, disp_mag))], device=mdev),
                torch.tensor([min(2.0, max(-2.0, sdisp))], device=mdev),
                torch.tensor([z_norm], device=mdev),
                torch.tensor([float(self.brain.drives.hunger)], device=mdev),
                torch.tensor([float(self.brain.drives.thirst)], device=mdev),
                torch.tensor([1.0 if bumped else 0.0], device=mdev),
                torch.tensor([1.0 if has_detection else 0.0], device=mdev),
                torch.tensor([float(self._scan_dir)], device=mdev),
            )
            _, m_pred, _ = self.motor_policy(feat18)
            mp = m_pred[0].detach().cpu().numpy()
            fwd = float(0.65 * float(mp[0]) + 0.35 * fwd)
            strafe = float(0.65 * float(mp[1]) + 0.35 * strafe)
            body_dyaw = float(max(-0.35, min(0.35, 0.65 * float(mp[2]) + 0.35 * body_dyaw)))
            if has_detection:
                head_dyaw_m = float(mp[3])
            else:
                head_dyaw_m = 0.0
        else:
            head_dyaw_m = 0.0

        if has_detection and not bumped:
            head_dyaw = max(-0.28, min(0.28, 0.55 * bx_target + 0.35 * head_dyaw_m - 0.12 * float(head_yaw_curr)))
            head_dpitch = max(-0.18, min(0.18, -0.35 * by_target - 0.15 * float(head_pitch_curr)))
        elif foraging:
            head_dyaw = 0.24 * math.sin(self.step_count * 0.25) - 0.12 * float(head_yaw_curr)
            head_dpitch = -0.35 * float(head_pitch_curr)
        else:
            # Spring head back toward level horizon & forward when staring at walls/floor
            head_dyaw = -0.30 * float(head_yaw_curr)
            head_dpitch = -0.35 * float(head_pitch_curr)

        active_slots = int((self.object_files.slots[:, 15] > 0.0).sum().item())
        telem = {
            "name": self.name,
            "action": act_name,
            "action_idx": act_idx,
            "top_classes": top_classes[:4],
            "z_fix": round(z_fix, 3),
            "disparity": round(disp_mag, 4),
            "ach": round(nm["ach"], 3),
            "ne": round(nm["ne"], 3),
            "serotonin": round(nm["serotonin"], 3),
            "hunger": round(self.brain.drives.hunger, 3),
            "thirst": round(self.brain.drives.thirst, 3),
            "body_temp_c": round(float(env_res["body_temp_c"]), 2),
            "thermal_discomfort": round(float(env_res["thermal_discomfort"]), 3),
            "coat_wetness": round(float(env_res["coat_wetness"]), 3),
            "pain_nociception": round(float(env_res["pain_nociception"]), 3),
            "under_roof": bool(under_roof),
            "circadian_phase": round(float(env_res["circadian_phase"]), 4),
            "active_slots": active_slots,
            "cache_depth": cache_depth,
            "cache_w": round(cache_w, 3),
            "cache_bytes": self.induction_cache.nbytes,
            "bumped": bool(bumped),
            "stuck_ticks": int(self._stuck_ticks),
            "reward": round(float(reward_signal), 3),
            "motor_learned": motor_learned,
            "torus_norm_err": float(torus_err),
            "prelinguistic_only": bool(prelinguistic_only),
            "motor": {
                "fwd": round(fwd, 4),
                "strafe": round(strafe, 4),
                "body_dyaw": round(body_dyaw, 4),
                "head_dyaw": round(head_dyaw, 4),
                "head_dpitch": round(head_dpitch, 4),
                "hand_reach": round(hand_reach, 4),
            },
        }
        self._last_telemetry = telem
        return telem

    def save_checkpoint(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "step_count": self.step_count,
            "drives": self.brain.drives.as_vector(),
            "neuromod": self.brain.neuromod.state_dict(),
            "induction_cache": self.induction_cache.state_dict(),
            "object_files": self.object_files.slots.tolist(),
            "vergence": float(self.oculomotor.vergence),
        }
        tmp = out.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, out)
        return out

    def load_checkpoint(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.exists():
            return False
        data = json.loads(p.read_text(encoding="utf-8"))
        self.step_count = int(data.get("step_count", 0))
        dr = data.get("drives")
        if isinstance(dr, list) and len(dr) == 3:
            self.brain.drives.hunger, self.brain.drives.thirst, self.brain.drives.sleep_pressure = (
                float(dr[0]), float(dr[1]), float(dr[2])
            )
        if isinstance(data.get("neuromod"), dict):
            self.brain.neuromod.load_state_dict(data["neuromod"])
        if isinstance(data.get("induction_cache"), dict):
            self.induction_cache.load_state_dict(data["induction_cache"])
        slots = data.get("object_files")
        if isinstance(slots, list) and len(slots) == self.object_files.max_slots:
            self.object_files.slots = torch.tensor(slots, dtype=torch.float32)
        self.oculomotor.vergence = float(data.get("vergence", self.oculomotor.vergence))
        return True

    def verify_world_echo(
        self,
        proposal_id: int,
        psi_pred: Tensor,
        psi_echo: Tensor,
        *,
        holon_name: str = "HippocampalHolon",
        theta_echo: float = 0.55,
    ) -> Dict[str, object]:
        """Promote a pending HYPOTHESIS -> VERIFIED via L5 BTSP after consonant sensory echo."""
        hol = self.brain.holons.get(holon_name) or next(iter(self.brain.holons.values()))
        return hol.verify_hypothesis_with_world_echo(
            proposal_id=proposal_id,
            psi_pred=psi_pred,
            psi_echo=psi_echo,
            theta_echo=theta_echo,
            btsp_trace=self.brain.btsp_trace,
        )


__all__ = [
    "ACTIONS_3D",
    "generate_warp3d_vision_batch",
    "train_vision3d_on_warp",
    "EmbodiedMarmoset3D",
]
