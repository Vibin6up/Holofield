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
from holofield.growth import (
    CriticalPeriodController,
    birth_dual_gradmax_spinor,
    build_error_g_aux,
    graduate_or_prune_immature_spinors,
    mitotic_divide_overloaded_spinors,
    prune_idle_mature_spinors,
    srigl_rem_triage,
)
from holofield.induction_cache import BitwiseXORInductionCache
from holofield.locomotion3d import MarmosetMotorPolicy3D, build_ego_feature_vec
from holofield.moram import ProductKeyMoRAM
from holofield.neuromodulation import YagishitaEligibilityTrace, convex_homeostatic_rpe
from holofield.object_files import (
    REGIME_VISIBLE,
    AKOrNHopfBinder,
    AffordanceWorldModel,
    LearningProgressCuriosity,
    ObjectFileBank,
)
from holofield.recursive_language import ResonatorListener, WaveLanguagePolicy
from holofield.schema_compiler import SchemaCompiler, encode_relational_situation_key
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
    "SEEK_SHELTER",
    "CLIMB_TREE",
    "REST_SLEEP",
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
        ecological_v45: bool = False,
        cortical_scale: float | None = None,
        device: str | None = None,
    ) -> None:
        self.name = name
        self.seed = int(seed)
        self.img_size = int(img_size)
        self.bilateral_v4 = bool(bilateral_v4)
        self.use_exact_xaxb_warmstart = bool(use_exact_xaxb_warmstart) and self.bilateral_v4
        self.harmonic_cognition_v41 = bool(harmonic_cognition_v41) and self.bilateral_v4
        self.v42_callosum_syndrome = bool(v42_callosum_syndrome) and self.bilateral_v4
        self.ecological_v45 = bool(ecological_v45)
        eff_scale = (2.0 if self.ecological_v45 else 1.0) if cortical_scale is None else float(cortical_scale)
        eff_d_holon = 64 if self.ecological_v45 else 32
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.brain = MarmosetBrain(
            name=name,
            layer=2,
            seed=seed,
            spatial_dim=3,
            d_holon=eff_d_holon,
            bilateral_v4=self.bilateral_v4,
            use_exact_xaxb_warmstart=self.use_exact_xaxb_warmstart,
            harmonic_cognition_v41=self.harmonic_cognition_v41,
            v42_callosum_syndrome=self.v42_callosum_syndrome,
            cortical_scale=eff_scale,
            n_actions=len(ACTIONS_3D),
        )
        self.moram = ProductKeyMoRAM(n_half=128, slot_dim=32, max_slots_per_bucket=4, seed=self.seed + 19)
        self.personal_schemas = SchemaCompiler(self.moram, d_k=32)
        self.w_cb_motor = torch.zeros((4, 18), dtype=torch.float32)
        self.cb_motor_trace = YagishitaEligibilityTrace((4, 18))
        self.w_vocal_3d = torch.zeros((6, 10), dtype=torch.float32)
        self.vocal_trace_3d = YagishitaEligibilityTrace((6, 10))
        self.cp_ctrl_3d = CriticalPeriodController()
        self.place_memory: Dict[str, Tuple[float, float, float]] = {}
        self.place_confidence: Dict[str, float] = {}
        self._ego_yaw_est: float = 0.0
        self.cortical_policy = WaveLanguagePolicy(
            n_blocks=512, n_actions=len(ACTIONS_3D), feat_dim=64, seed=self.seed + 31
        )
        self.futility_astro: float = 0.0
        self._futility_pause_ticks: int = 0
        self.frustration_resets: int = 0
        self.mitotic_splits: int = 0
        self._last_rpe: float = 0.0
        self.creative_ticks: int = 0
        self.heard_cue: Optional[Dict[str, object]] = None
        self._sleep_ticks: int = 0
        self._is_sleeping: bool = False
        self._sleep_morph_done: bool = False
        self._shelter_warm_ticks: int = 0
        self.sleep_bouts: int = 0
        self.spinors_born: int = 0
        self.spinors_graduated: int = 0
        self.spinors_pruned: int = 0
        self._wake_da_pos: float = 0.0
        self._wake_pred_err_ema: float = 0.20
        self._prev_exertion: float = 0.2
        self._prev_cb_feat18: Optional[Tensor] = None
        self._prev_cb_motor: Optional[Tensor] = None
        self.calls_heard: int = 0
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

    def record_place_discovery(self, tag: str) -> None:
        """Store velocity-integrated ToroidalGridAttractor coordinates on physical discovery."""
        coords = tuple(float(c) for c in self.brain.torus.coords)
        if len(coords) < 3:
            coords = coords + (0.0,) * (3 - len(coords))
        t_s = str(tag)
        self.place_memory[t_s] = (coords[0], coords[1], coords[2])
        self.place_confidence[t_s] = 1.0
        if self.ecological_v45:
            bx_tag = "left" if coords[0] < -0.5 else ("right" if coords[0] > 0.5 else "center")
            k = encode_relational_situation_key("place", str(tag), False, bx_tag, d_k=32)
            v = encode_relational_situation_key("coords", f"{int(round(coords[0]))}_{int(round(coords[2]))}", False, bx_tag, d_k=32)
            self.moram.write(k, v, label=f"PLACE:{tag}")

    def _ego_bearing_to_remembered(self, tag: str) -> Optional[float]:
        """Convert remembered path-integrated displacement into body-relative bearing [-1, 1]."""
        tgt = self.place_memory.get(tag)
        if tgt is None:
            return None
        cur = self.brain.torus.coords
        dx = float(tgt[0]) - float(cur[0] if len(cur) > 0 else 0.0)
        dz = float(tgt[2]) - float(cur[2] if len(cur) > 2 else 0.0)
        if math.hypot(dx, dz) < 0.35:
            return None
        ang_w = math.atan2(dx, dz)
        rel = (ang_w - self._ego_yaw_est + math.pi) % (2.0 * math.pi) - math.pi
        return max(-1.0, min(1.0, rel / (math.pi * 0.5)))

    def receive_peer_call(
        self,
        wave: Tensor,
        *,
        speaker_name: str,
        rel_bearing_x: float,
        audibility: float,
        listener: ResonatorListener,
    ) -> Dict[str, object]:
        """Decode a distance-attenuated peer SU(2)^(512) utterance wave via ResonatorListener."""
        aud = max(0.05, min(1.0, float(audibility)))
        w_cpu = wave.detach().to(dtype=torch.float32, device="cpu")
        if aud < 0.99:
            noise = torch.from_numpy(self._rng.normal(0.0, 0.35, size=w_cpu.shape).astype(np.float32))
            w_in = aud * w_cpu + (1.0 - aud) * noise
        else:
            w_in = w_cpu
        dec = listener.decode_utterance_wave(w_in, threshold=0.16)
        toks = set(str(t).lower() for t in dec.get("tokens", []))  # type: ignore[union-attr]
        topic = ""
        if toks & {"food", "red", "berry"}:
            topic = "food"
        elif toks & {"switch", "amber", "locked", "lever"}:
            topic = "switch"
        elif toks & {"fire", "warm", "inside", "hearth"}:
            topic = "shelter"
        elif toks & {"drink", "blue", "water"}:
            topic = "drink"
        if topic:
            self.heard_cue = {
                "topic": topic,
                "speaker": str(speaker_name),
                "bx": float(max(-1.0, min(1.0, rel_bearing_x))),
                "audibility": aud,
                "ttl": 55,
            }
            self.calls_heard += 1
        return {"topic": topic, "audibility": round(aud, 3), **dec}

    def _run_3d_sleep_morphogenesis(self) -> Dict[str, int]:
        """Run live NREM-SHY + exponential k->2k mitotic division + immature/mature apoptosis + SRigL triage."""
        self.brain.sleep.mode = "NREM"
        self.brain.sleep.astro.clear_nrem(dt_nrem=2.0, rho_compacted=0.45)
        self.cp_ctrl_3d.cascade_brain(self.brain)
        target_ganglia = list(self.brain.ganglia.items()) + [
            (f"{k}_r", v) for k, v in self.brain.ganglia_r.items()
        ]
        n_born = 0
        n_mit = 0
        n_grad = 0
        n_prun = 0
        for g_name, g in target_ganglia:
            if g is None or g.cp_state == "PNN_LOCKED":
                continue
            grad_res = graduate_or_prune_immature_spinors(
                g,
                da_credit=float(self._wake_da_pos),
                min_mature_age=2.0,
                min_survival_credit=0.22,
                theta_surv=0.35,
                eps_idle=0.04,
            )
            base_prot = int(g.cfg.n_content + g.cfg.n_status)
            pm = prune_idle_mature_spinors(g, base_n_content=base_prot)
            n_grad += len(grad_res["graduated"])  # type: ignore[arg-type]
            n_prun += len(grad_res["pruned"]) + len(pm["pruned"])  # type: ignore[arg-type]
            srigl_rem_triage(g, n_rewire=1)
            mit_res = mitotic_divide_overloaded_spinors(g, pred_err=self._wake_pred_err_ema)
            sp_n = int(mit_res.get("splits", 0))
            n_mit += sp_n
            n_born += sp_n
            if sp_n == 0 and self._wake_pred_err_ema > 0.30 and bool((g.slot_state == 0).any().item()):
                b_res = birth_dual_gradmax_spinor(
                    g, g_aux=build_error_g_aux(g, self._wake_pred_err_ema)
                )
                if b_res.get("woken"):
                    n_born += 1
        if self.brain.sleep.inbox:
            try:
                self.brain.sleep.run_nrem_shy(use_shy=True)
            except Exception:
                pass
        self.brain.sleep.mode = "WAKE"
        self._wake_da_pos = 0.0
        self.sleep_bouts += 1
        self.mitotic_splits += n_mit
        self.spinors_born += n_born
        self.spinors_graduated += n_grad
        self.spinors_pruned += n_prun
        self.brain.evidence_ledger.append_observation(
            step=self.step_count,
            payload={
                "kind": "NREM_3D_SLEEP_MORPHOGENESIS",
                "sleep_bout": self.sleep_bouts,
                "born": n_born,
                "mitotic_splits": n_mit,
                "graduated": n_grad,
                "pruned": n_prun,
            },
            source_tag="SLEEP_CONTROLLER",
            event_boundary_id=self.brain.last_boundary_stamp.boundary_id if self.brain.last_boundary_stamp else None,
            rns_residue=self.brain.wave_bus.clock.residue_key,
            wave_phase=self.brain.last_phase,
        )
        return {"born": n_born, "mitotic_splits": n_mit, "graduated": n_grad, "pruned": n_prun}

    @staticmethod
    def _extract_canopy_and_ramp_cues(el_bhwc: Tensor) -> Tuple[float, float, float, float]:
        """Pure-pixel optical detector for elevated canopy red fruit & lower climbable green branch."""
        img = el_bhwc[0]
        h = int(img.shape[0])
        w = int(img.shape[1])
        top = img[: max(1, (h * 45) // 100), :, :]
        red_ex = (top[..., 0] - 0.55 * (top[..., 1] + top[..., 2])).clamp_min(0.0)
        red_mass = float(red_ex.mean().item()) * 12.0
        if red_mass > 0.05:
            xs = torch.linspace(-1.0, 1.0, w, device=img.device, dtype=img.dtype).view(1, w)
            red_bx = float(((red_ex * xs).sum() / red_ex.sum().clamp_min(1e-6)).item())
        else:
            red_bx = 0.0
        bot = img[max(0, (h * 40) // 100) :, :, :]
        grn_ex = (bot[..., 1] - 0.60 * (bot[..., 0] + bot[..., 2])).clamp_min(0.0)
        grn_mass = float(grn_ex.mean().item()) * 10.0
        if grn_mass > 0.05:
            xs = torch.linspace(-1.0, 1.0, w, device=img.device, dtype=img.dtype).view(1, w)
            grn_bx = float(((grn_ex * xs).sum() / grn_ex.sum().clamp_min(1e-6)).item())
        else:
            grn_bx = 0.0
        return (min(1.0, red_mass), red_bx, min(1.0, grn_mass), grn_bx)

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
        thermo_grad_ego: Tuple[float, float] = (0.0, 0.0),
        on_climbable: bool = False,
        vestibular_elev: float = 0.0,
        huddle_neighbors: int = 0,
        event_tag: str = "",
        proprio_dyaw: float = 0.0,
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
        p_abstain = float(self.brain.last_p_abstain)
        for ci, cname in enumerate(VISION_CLASSES):
            p = float(probs[ci])
            p_eff = p * (1.0 - 0.45 * p_abstain) if self.ecological_v45 else p
            if p_eff >= (0.56 if self.ecological_v45 else 0.55):
                bx, by = float(bearing[ci, 0]), float(bearing[ci, 1])
                ego_pos = (bx * z_fix * 0.72, max(0.05, 0.50 - by * z_fix * 0.5), z_fix)
                if self.ecological_v45:
                    _, voe = self.object_files.upsert_associative(
                        ci, ego_pos, confidence=p_eff, regime=REGIME_VISIBLE, dt=dt,
                    )
                else:
                    voe = self.object_files.upsert(
                        ci, ego_pos, confidence=p, regime=REGIME_VISIBLE, dt=dt,
                    )
                voe_max = max(voe_max, voe)
                top_classes.append({"name": cname, "prob": round(p, 3), "bx": round(bx, 3), "by": round(by, 3)})
        top_classes.sort(key=lambda d: float(d["prob"]), reverse=True)
        has_detection = len(top_classes) > 0
        # Keep slots bound with AKOrN Hopf phase synchronization
        self.binder.bind_step(self.object_files.slots[:, :8], n_iters=3)

        # Pure-pixel canopy/ramp optical cues (0 oracle coordinates)
        upper_red_food, upper_red_bx, climb_cue, climb_bx = (
            self._extract_canopy_and_ramp_cues(el) if self.ecological_v45 else (0.0, 0.0, 0.0, 0.0)
        )

        # Record hippocampal place discoveries strictly on physical contact/events
        if self.ecological_v45:
            if under_roof:
                self.record_place_discovery("shelter")
            if on_climbable or vestibular_elev > 0.25:
                self.record_place_discovery("tree")
            if event_tag == "drank_water":
                self.record_place_discovery("drink")
            elif event_tag == "hit_switch":
                self.record_place_discovery("switch")
            elif event_tag == "ate_food":
                self.record_place_discovery("food")

        # Tick active heard acoustic cue TTL
        heard_topic = ""
        heard_bx = 0.0
        if self.heard_cue is not None:
            ttl = int(self.heard_cue.get("ttl", 0)) - 1
            if ttl <= 0:
                self.heard_cue = None
            else:
                self.heard_cue["ttl"] = ttl
                heard_topic = str(self.heard_cue.get("topic", ""))
                heard_bx = float(self.heard_cue.get("bx", 0.0))

        # Tactile bumper & empty-FOV stuck tracking (breaks wall-staring loops autonomously)
        has_eco_cue = bool(
            has_detection
            or (
                self.ecological_v45
                and (on_climbable or upper_red_food > 0.10 or climb_cue > 0.10 or bool(heard_topic))
            )
        )
        if not has_eco_cue:
            self._empty_fov_ticks += 1
        else:
            self._empty_fov_ticks = 0

        if self.ecological_v45:
            if bumped:
                self._stuck_ticks += 1
                if not self._prev_bumped and self._turn_commit_ticks == 0:
                    self._scan_dir = -self._scan_dir
                self._turn_commit_ticks = int(self._rng.integers(7, 13))
                self._forage_ticks = 0
            elif not has_eco_cue:
                # Open-field walking never triggers false NE working-memory wipes
                self._stuck_ticks = self._stuck_ticks + 1 if self._empty_fov_ticks >= 95 else max(0, self._stuck_ticks - 1)
                if self._turn_commit_ticks > 0:
                    self._turn_commit_ticks -= 1
                    if self._turn_commit_ticks == 0:
                        self._forage_ticks = int(self._rng.integers(48, 88))
                elif self._forage_ticks > 0:
                    self._forage_ticks -= 1
                else:
                    if float(self._rng.random()) < 0.45:
                        self._scan_dir = -self._scan_dir
                    self._turn_commit_ticks = int(self._rng.integers(4, 10))
            else:
                self._stuck_ticks = max(0, self._stuck_ticks - 1)
                self._turn_commit_ticks = 0
                self._forage_ticks = 0
        else:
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
        if self.ecological_v45:
            self.brain.drives.step_ecological_metabolism(
                dt=dt, day_length_sec=float(day_length_sec),
                exertion=self._prev_exertion, resting=self._is_sleeping,
            )
            env_res = self.brain.drives.step_environment(
                ambient_temp_c=float(ambient_temp_c),
                raining=bool(raining),
                snowing=bool(snowing),
                under_roof=bool(under_roof),
                impact_impulse=float(impact_impulse),
                dt=dt,
                day_length_sec=float(day_length_sec),
                huddle_neighbors=int(huddle_neighbors),
                exertion=self._prev_exertion,
                resting=self._is_sleeping,
                ecological_v45=True,
            )
        else:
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
        self._wake_pred_err_ema = 0.90 * self._wake_pred_err_ema + 0.10 * pred_err
        tactile_shock = (
            1.6
            if (self._stuck_ticks >= 6 or env_res["pain_nociception"] > 0.25 or (not self.ecological_v45 and bumped))
            else 0.0
        )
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
            aud_sal = 0.78 if heard_topic else 0.20
            sal_3d = {
                "sensory_colliculus": min(1.0, 0.35 + (0.55 if bumped else 0.0) + abs(sb_out["collicular_bias"])),
                "trn_thalamic_gate": 0.65,
                "basal_action_gate": 0.55 if abs(reward_signal) > 0.05 else 0.30,
                "interoceptive_drive": max(0.20, min(0.95, 0.5 * (self.brain.drives.hunger + self.brain.drives.thirst))),
                "cerebellar_predictor": max(0.20, min(0.95, 0.25 + pred_err)),
                "ventral_what": min(1.0, max(0.25, float(probs.max()))),
                "dorsal_where": min(1.0, 0.45 + 0.5 * sb_out["kappa_diamond"]),
                "auditory_text_comprehension": aud_sal,
                "vocal_text_production": 0.25 if abs(reward_signal) > 0.05 else 0.20,
                "parietal_numeric_compute": 0.35,
                "granular_pfc_planner": 0.72 if has_detection else 0.40,
                "social_other_tracker": min(1.0, max(0.25, float(probs[CLASS_PARTNER]), 0.65 if heard_topic else 0.0)),
            }
            self.brain.last_sc_popout = bool(bumped or env_res["pain_nociception"] > 0.25)
            sp_saved = float(self.brain.drives.sleep_pressure)
            self.brain.step_brain(saliences=sal_3d, velocity=None)
            if self.ecological_v45:
                # Preserve day-normalized ecological fatigue/rest pressure (don't clobber with 0.05 astro default)
                self.brain.drives.sleep_pressure = sp_saved
                self.brain.sleep.astro.buf[:, 1] = float(sp_saved)

        # Build action preferences: unshackled Cortical WaveBus + OpAL* + soft priors in ecological_v45
        active_cue = has_eco_cue if self.ecological_v45 else has_detection
        foraging = bool(not bumped and not active_cue and self._turn_commit_ticks == 0 and self._forage_ticks > 0)
        escaping = bool(bumped or self._turn_commit_ticks > 0 or not active_cue)
        logits = np.zeros((len(ACTIONS_3D),), dtype=np.float64)
        sun_elev = float(env_res.get("sun_elev", 0.5))

        if self.ecological_v45:
            # Decay stale place memories & drop confidence faster on wall bump so bad memories fade
            for pk in list(self.place_confidence.keys()):
                dec = 0.992 * (0.88 if bumped else 1.0)
                nc = float(self.place_confidence[pk]) * dec
                if nc < 0.15:
                    self.place_confidence.pop(pk, None)
                    self.place_memory.pop(pk, None)
                else:
                    self.place_confidence[pk] = nc
            mem_food_bx = self._ego_bearing_to_remembered("food")
            mem_tree_bx = self._ego_bearing_to_remembered("tree")
            mem_sw_bx = self._ego_bearing_to_remembered("switch")
            mem_drink_bx = self._ego_bearing_to_remembered("drink")
            mem_sh_bx = self._ego_bearing_to_remembered("shelter")

            # Mu et al. (Cell 2019) astrocyte futility integrator: accumulates unrewarded effort & pain
            effort_fail = self._prev_exertion * (
                max(0.0, -float(self._last_rpe))
                + (0.32 if bumped else 0.0)
                + 0.45 * float(env_res["pain_nociception"])
            )
            progress_relief = (
                max(0.0, float(reward_signal))
                + max(0.0, float(env_res["reward_delta"]))
                + 0.40 * max(0.0, lp_val - 0.02)
            )
            self.futility_astro = max(
                0.0, min(1.0, 0.94 * self.futility_astro + 0.14 * effort_fail - 0.45 * progress_relief)
            )
            # Frustration shifts callosal arbiter LOGIC (<=6/16 knot) -> CREATIVE (>=14/16 Bohr-lift)
            pfc_g = self.brain.ganglia.get("granular_pfc_planner")
            soc_g = self.brain.ganglia.get("social_other_tracker")
            if pfc_g is not None and soc_g is not None:
                self.brain.hemispheres.step_callosal_bridge(
                    pfc_g.state,
                    soc_g.state,
                    cb_err=min(1.5, pred_err + 0.85 * self.futility_astro),
                    mean_uncertainty=float(self.brain.last_p_abstain),
                    surprise_spike=(self.futility_astro > 0.45),
                )
            if self.brain.hemispheres.dominant == "CREATIVE":
                self.creative_ticks += 1
                for g_su in list(self.brain.ganglia.values()) + list(self.brain.ganglia_r.values()):
                    if g_su.cfg.manifold == "su2" and g_su.clifford_tracker is not None:
                        g_su.step_clifford_ergodicity(steps=1, mode="CREATIVE")

            # Emergent futility/sadness pause condition: high astrocyte futility + low prospective 5-HT
            if self.futility_astro >= 0.72 and nm["serotonin"] < 0.48 and not self._is_sleeping:
                self._futility_pause_ticks = 4
                self.frustration_resets += 1
                self.futility_astro *= 0.45
                for g_su in list(self.brain.ganglia.values()) + list(self.brain.ganglia_r.values()):
                    if g_su.cfg.manifold == "su2":
                        g_su.trigger_ahp_recirculation(active=True, detune_clifford=True)
                self.brain.opal.relax_toward_baseline(rate=0.22)
                self.induction_cache.apply_ne_discount(0.65)
            else:
                # Ongoing gentle synaptic elasticity so old No-Go scars fade over time
                self.brain.opal.relax_toward_baseline(rate=0.0015)

            if self._is_sleeping and (float(self.brain.drives.sleep_pressure) <= 0.18 or float(env_res["pain_nociception"]) > 0.45):
                self._is_sleeping = False
                self._sleep_ticks = 0
                self._sleep_morph_done = False

            if self._is_sleeping:
                p_blend = np.zeros((len(ACTIONS_3D),), dtype=np.float64)
                p_blend[10] = 1.0
                cand_idx = 10
                cache_depth = 0
                cache_w = 0.0
                act_idx = 10
            else:
                h_drv = float(self.brain.drives.hunger)
                t_drv = float(self.brain.drives.thirst)
                s_drv = float(self.brain.drives.sleep_pressure)
                therm = float(env_res["thermal_discomfort"])
                wet = float(env_res["coat_wetness"])
                sw_p = float(probs[CLASS_SWITCH])
                f_p = float(probs[CLASS_FOOD])
                f_by = float(bearing[CLASS_FOOD, 1])
                near_fence = (
                    float(probs[CLASS_DOOR]) >= 0.78
                    and abs(float(bearing[CLASS_DOOR, 0])) < 0.32
                    and disp_mag > 0.42
                    and f_p < 0.65
                    and float(probs[CLASS_DRINK]) < 0.65
                )
                # 1. Cortical WaveBus linear geodesic readout
                cort_t, _ = self.cortical_policy.forward(self.brain.wave_bus.field_fast)
                u_cort = 1.15 * cort_t.detach().cpu().numpy().astype(np.float64)
                # 2. Full OpAL* D1/D2 authority (no artificial 0.20 attenuation!)
                u_opal = np.array([self.brain.opal.action_value(a) for a in range(len(ACTIONS_3D))], dtype=np.float64)
                # 3. Bounded soft neonatal subcortical priors [-1.0, +1.35] (always overridable by OpAL*!)
                u_prior = np.zeros((len(ACTIONS_3D),), dtype=np.float64)
                u_prior[0] = min(1.30, 0.30 * float(probs.max()) + (1.10 * h_drv if (sw_p >= 0.46 or heard_topic == "switch") else 0.0)) - (0.8 if bumped else 0.0)
                u_prior[1] = (0.45 if bumped else 0.0) + 0.35 * lp_val + (0.20 if self._scan_dir < 0.0 else 0.0)
                u_prior[2] = (0.45 if bumped else 0.0) + 0.35 * lp_val + (0.20 if self._scan_dir > 0.0 else 0.0)
                u_prior[3] = min(
                    1.35,
                    1.30 * f_p * (0.35 + h_drv)
                    + (0.75 * h_drv if heard_topic == "food" else 0.0)
                    + (0.45 * h_drv * self.place_confidence.get("food", 0.0) if mem_food_bx is not None else 0.0),
                ) - (0.7 if bumped else 0.0)
                u_prior[4] = min(
                    1.35,
                    1.30 * float(probs[CLASS_DRINK]) * (0.35 + t_drv)
                    + (0.70 * t_drv if heard_topic == "drink" else 0.0)
                    + (0.45 * t_drv * self.place_confidence.get("drink", 0.0) if mem_drink_bx is not None else 0.0),
                ) - (0.7 if bumped else 0.0)
                u_prior[5] = min(1.0, 0.85 * float(probs[CLASS_PARTNER]) + (0.45 if heard_topic else 0.0))
                u_prior[6] = 0.95 if (bumped or near_fence) else -0.35
                u_prior[7] = 0.55 + 0.85 * lp_val + (0.40 * max(h_drv, t_drv) if not has_detection else 0.0)
                if not under_roof:
                    u_prior[8] = min(
                        1.35,
                        1.15 * therm
                        + 0.95 * wet
                        + (0.75 if sun_elev < -0.08 and s_drv > 0.55 else 0.0)
                        + (0.45 if heard_topic == "shelter" else 0.0)
                        - 0.95 * max(0.0, max(h_drv, t_drv) - 0.50),
                    )
                elif (therm > 0.10 or wet > 0.12) and self._shelter_warm_ticks > 0 and max(h_drv, t_drv) < 0.80:
                    self._shelter_warm_ticks -= 1
                    u_prior[8] = 0.80
                else:
                    u_prior[8] = -0.80
                if vestibular_elev < 0.95:
                    u_prior[9] = min(
                        1.35,
                        h_drv
                        * (
                            0.95 * upper_red_food
                            + 0.85 * climb_cue
                            + (0.90 if (f_p >= 0.45 and f_by < -0.10) else 0.0)
                            + (0.65 if on_climbable else 0.0)
                            + (0.35 * self.place_confidence.get("tree", 0.0) if mem_tree_bx is not None else 0.0)
                        ),
                    ) - (0.85 if bumped else 0.0)
                else:
                    u_prior[9] = -0.90
                u_prior[10] = (
                    min(2.2, 1.5 * (s_drv - 0.65) + (0.6 if under_roof else 0.0))
                    if s_drv >= 0.68
                    else -1.0
                )
                u_prior = np.clip(u_prior, -1.0, 2.2)

                # Frustration-modulated inverse temperature: melts rigid argmax habits under futility/NE!
                beta_eff = max(0.42, 1.85 / (1.0 + 2.4 * self.futility_astro + 1.4 * nm["ne"]))
                logits = beta_eff * (u_cort + u_opal + u_prior)
                logits -= logits.max()
                p_model = np.exp(logits) / np.sum(np.exp(logits))
                conf = float(p_model.max())
                if has_detection and not bumped and self._stuck_ticks < 4 and self.futility_astro < 0.60:
                    ic = self.induction_cache.query(p_model, confidence=conf, max_blend=0.20 * (1.0 - self.futility_astro))
                    p_blend = ic["blended_probs"]
                    cache_depth = int(ic["max_depth"])
                    cache_w = float(ic["blend_w"])
                else:
                    p_blend = p_model
                    cache_depth = 0
                    cache_w = 0.0
                p_blend = np.maximum(1e-8, p_blend)
                p_blend = p_blend / np.sum(p_blend)
                # Genuine stochastic sampling (zero deterministic lock-in)
                cand_idx = int(self._rng.choice(len(ACTIONS_3D), p=p_blend))
                if not bumped and self.futility_astro < 0.28 and self._commit_ticks > 0 and 0 <= self._commit_action < len(ACTIONS_3D):
                    act_idx = self._commit_action
                    self._commit_ticks -= 1
                else:
                    act_idx = cand_idx
                    self._commit_action = act_idx
                    self._commit_ticks = 3 if (not bumped and self.futility_astro < 0.28) else 0
        else:
            mem_food_bx = None
            mem_tree_bx = None
            mem_sw_bx = None
            mem_drink_bx = None
            mem_sh_bx = None
            if foraging:
                logits[0] = -2.0
                logits[1] = -0.5
                logits[2] = -0.5
                logits[3] = -1.0
                logits[4] = -1.0
                logits[5] = -1.0
                logits[6] = -0.5
                logits[7] = 2.6  # EXPLORE_SCAN (forward walk)
                logits[8:11] = -2.0
            elif escaping:
                logits[0] = -2.5
                logits[1] = 1.6 if self._scan_dir < 0.0 else -0.4
                logits[2] = 1.6 if self._scan_dir > 0.0 else -0.4
                logits[3] = -2.0 if bumped else (0.5 * float(probs[CLASS_FOOD]))
                logits[4] = -2.0 if bumped else (0.5 * float(probs[CLASS_DRINK]))
                logits[5] = -1.5 if bumped else (0.6 * float(probs[CLASS_PARTNER]))
                logits[6] = 1.9 if bumped else 0.4
                logits[7] = 0.8 + 0.5 * lp_val
                logits[8:11] = -2.0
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
                logits[8:11] = -1e4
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

        # Enter sleep latch & execute 3D NREM/REM morphogenesis at tick 10 of bout
        if self.ecological_v45 and act_name == "SEEK_SHELTER" and not under_roof:
            self._shelter_warm_ticks = 14
        if self.ecological_v45 and act_name == "REST_SLEEP":
            self._is_sleeping = True
            self._sleep_ticks += 1
            if self._sleep_ticks == 10 and not self._sleep_morph_done:
                self._run_3d_sleep_morphogenesis()
                self._sleep_morph_done = True
        else:
            self._is_sleeping = False
            self._sleep_ticks = 0
            self._sleep_morph_done = False

        # OpAL* + Cortical WaveBus policy update using convex homeostatic relief + real reward
        if self.ecological_v45:
            conv_delta = convex_homeostatic_rpe(env_res["cost_prev"], env_res["cost_curr"], scale=1.2)
            rpe = max(-0.9, min(0.9, float(reward_signal) + 0.45 * conv_delta + (self._prev_err - pred_err) - (0.18 if bumped else 0.0)))
            self._last_rpe = float(rpe)
            if rpe > 0.0:
                self._wake_da_pos += rpe
            if not self._is_sleeping:
                self.cortical_policy.update(self.brain.wave_bus.field_fast, act_idx, advantage=rpe, lr=0.06)
        else:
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
            self._last_rpe = float(rpe)
        self.brain.opal.update(act_idx, rpe)

        # Map action + visual/audio/thermal/memory bearing into bounded 3D motor command
        bx_target = 0.0
        by_target = 0.0
        fwd = 0.0
        strafe = 0.0
        hand_reach = 0.28
        body_dyaw_override: Optional[float] = None
        cruise = 0.62 if self.ecological_v45 else 0.45
        if act_name == "REST_SLEEP":
            fwd = 0.0
            strafe = 0.0
            body_dyaw_override = 0.0
            hand_reach = 0.22
        elif act_name == "SEEK_SHELTER":
            if heard_topic == "shelter":
                bx_target = heard_bx
            elif abs(thermo_grad_ego[0]) + abs(thermo_grad_ego[1]) > 1e-4:
                bx_target = max(-1.0, min(1.0, math.atan2(float(thermo_grad_ego[0]), float(thermo_grad_ego[1])) / 1.2))
            elif mem_sh_bx is not None:
                bx_target = mem_sh_bx
            else:
                bx_target = 0.6 * self._scan_dir
            fwd = cruise
        elif act_name == "CLIMB_TREE":
            if vestibular_elev < 0.30 and climb_cue > 0.08:
                bx_target, by_target = climb_bx, -0.10
            elif float(probs[CLASS_FOOD]) >= 0.45 and float(bearing[CLASS_FOOD, 1]) < -0.10:
                bx_target, by_target = float(bearing[CLASS_FOOD, 0]), float(bearing[CLASS_FOOD, 1])
            elif upper_red_food > 0.12:
                bx_target, by_target = upper_red_bx, -0.35
            elif climb_cue > 0.12:
                bx_target, by_target = climb_bx, -0.10
            elif mem_tree_bx is not None:
                bx_target = mem_tree_bx
            fwd = cruise
            hand_reach = 0.44
        elif act_name == "APPROACH_FOOD":
            if float(probs[CLASS_FOOD]) >= 0.45:
                bx_target, by_target = float(bearing[CLASS_FOOD, 0]), float(bearing[CLASS_FOOD, 1])
            elif heard_topic == "food":
                bx_target = heard_bx
            elif mem_food_bx is not None:
                bx_target = mem_food_bx
            fwd = cruise
            hand_reach = 0.44
        elif act_name == "APPROACH_DRINK":
            if float(probs[CLASS_DRINK]) >= 0.45:
                bx_target, by_target = float(bearing[CLASS_DRINK, 0]), float(bearing[CLASS_DRINK, 1])
            elif heard_topic == "drink":
                bx_target = heard_bx
            elif mem_drink_bx is not None:
                bx_target = mem_drink_bx
            fwd = cruise
            hand_reach = 0.42
        elif act_name == "TRACK_PARTNER":
            bx_target, by_target = float(bearing[CLASS_PARTNER, 0]), float(bearing[CLASS_PARTNER, 1])
            fwd = (0.28 if self.ecological_v45 else 0.22) if disp_mag < 0.38 else 0.04
            hand_reach = 0.36
        elif act_name == "DETOUR_OBSTACLE":
            strafe = 0.65 * self._scan_dir
            fwd = -0.18 if bumped else (0.36 if self.ecological_v45 else 0.28)
            body_dyaw_override = (0.30 if bumped else 0.08) * self._scan_dir
        elif act_name == "TURN_LEFT":
            body_dyaw_override = -0.35
            fwd = -0.10 if bumped else 0.04
        elif act_name == "TURN_RIGHT":
            body_dyaw_override = 0.35
            fwd = -0.10 if bumped else 0.04
        elif act_name == "APPROACH_FOVEA":
            if self.ecological_v45 and self.brain.drives.hunger > 0.32 and (float(probs[CLASS_SWITCH]) >= 0.48 or heard_topic == "switch" or mem_sw_bx is not None):
                if float(probs[CLASS_SWITCH]) >= 0.48:
                    bx_target, by_target = float(bearing[CLASS_SWITCH, 0]), float(bearing[CLASS_SWITCH, 1])
                elif heard_topic == "switch":
                    bx_target = heard_bx
                elif mem_sw_bx is not None:
                    bx_target = mem_sw_bx
                fwd = cruise
                hand_reach = 0.42
            else:
                best_c = int(np.argmax(probs))
                bx_target, by_target = float(bearing[best_c, 0]), float(bearing[best_c, 1])
                fwd = 0.36 if self.ecological_v45 else 0.25
        else:  # EXPLORE_SCAN
            body_dyaw_override = 0.06 * math.sin(self.step_count * 0.20)
            fwd = -0.08 if bumped else (0.58 if self.ecological_v45 else 0.42)

        if body_dyaw_override is not None:
            body_dyaw = body_dyaw_override
        else:
            body_dyaw = max(-0.28, min(0.28, 0.38 * bx_target))

        # Online linear cerebellar motor residual + AffordanceWorldModel update (ecological_v45)
        active_cols = (CLASS_FOOD, CLASS_DRINK, CLASS_DOOR, CLASS_SWITCH, CLASS_PARTNER)
        p5_cpu = torch.tensor([float(probs[c]) for c in active_cols], dtype=torch.float32)
        bx5_cpu = torch.tensor([float(bearing[c, 0]) for c in active_cols], dtype=torch.float32)
        sdisp = float(out["signed_disparity"][0].item())  # type: ignore[index]
        z_norm = float(torch.sigmoid(out["depth_pred"][0]).item())  # type: ignore[index]
        feat18_cpu = build_ego_feature_vec(
            p5_cpu.unsqueeze(0),
            bx5_cpu.unsqueeze(0),
            torch.tensor([min(2.0, max(0.0, disp_mag))]),
            torch.tensor([min(2.0, max(-2.0, sdisp))]),
            torch.tensor([z_norm]),
            torch.tensor([float(self.brain.drives.hunger)]),
            torch.tensor([float(self.brain.drives.thirst)]),
            torch.tensor([1.0 if bumped else 0.0]),
            torch.tensor([1.0 if has_detection else 0.0]),
            torch.tensor([float(self._scan_dir)]),
        )[0].detach().cpu()

        if self.ecological_v45:
            # Update online AffordanceWorldModel from physical outcomes (12-D compact vector)
            aff_feat = torch.cat([feat18_cpu[:10], torch.tensor([1.0 if on_climbable else 0.0, min(1.0, vestibular_elev)])])
            aff_tgt = torch.tensor([
                1.0 if event_tag == "ate_food" else 0.0,
                1.0 if event_tag == "drank_water" else 0.0,
                1.0 if bumped else 0.0,
                1.0 if on_climbable else 0.0,
                1.0 if event_tag == "hit_switch" else 0.0,
                1.0 if under_roof else 0.0,
            ], dtype=torch.float32)
            self.affordances.update(aff_feat, aff_tgt, lr=0.05)

            # Update w_cb_motor ((4, 18), 288 B): gentle weight decay, repel on bump/fall, reinforce on +RPE
            self.w_cb_motor.mul_(0.995)
            if self._prev_cb_feat18 is not None and self._prev_cb_motor is not None:
                elig_cb = self.cb_motor_trace.step(torch.outer(self._prev_cb_motor, self._prev_cb_feat18))
                if bumped or float(impact_impulse) > 0.35:
                    repel = -0.012 * torch.outer(self._prev_cb_motor, self._prev_cb_feat18)
                    self.w_cb_motor.add_(repel).clamp_(-0.18, 0.18)
                elif rpe > 0.05:
                    self.w_cb_motor.add_(0.025 * rpe * elig_cb).clamp_(-0.18, 0.18)

        # Blend learned pixel-only MarmosetMotorPolicy3D (+ online w_cb_motor in ecological_v45)
        motor_learned = self.motor_policy is not None
        if act_name == "REST_SLEEP":
            head_dyaw_m = 0.0
        elif self.motor_policy is not None and not bumped and self._turn_commit_ticks == 0:
            mdev = next(self.motor_policy.parameters()).device
            feat18 = feat18_cpu.unsqueeze(0).to(mdev)
            _, m_pred, _ = self.motor_policy(feat18)
            mp = m_pred[0].detach().cpu().numpy()
            if self.ecological_v45:
                cb_p = (self.w_cb_motor @ feat18_cpu).detach().cpu().numpy()
                if act_name in ("SEEK_SHELTER", "CLIMB_TREE") or not has_detection:
                    fwd = float(0.86 * fwd + 0.14 * float(cb_p[0]))
                    strafe = float(0.86 * strafe + 0.14 * float(cb_p[1]))
                    body_dyaw = float(max(-0.35, min(0.35, 0.86 * body_dyaw + 0.14 * float(cb_p[2]))))
                    head_dyaw_m = float(0.14 * float(cb_p[3])) if has_detection else 0.0
                else:
                    fwd = float(0.72 * fwd + 0.14 * float(mp[0]) + 0.14 * float(cb_p[0]))
                    strafe = float(0.72 * strafe + 0.14 * float(mp[1]) + 0.14 * float(cb_p[1]))
                    body_dyaw = float(max(-0.35, min(0.35, 0.72 * body_dyaw + 0.14 * float(mp[2]) + 0.14 * float(cb_p[2]))))
                    head_dyaw_m = float(0.5 * float(mp[3]) + 0.14 * float(cb_p[3]))
            else:
                fwd = float(0.65 * float(mp[0]) + 0.35 * fwd)
                strafe = float(0.65 * float(mp[1]) + 0.35 * strafe)
                body_dyaw = float(max(-0.35, min(0.35, 0.65 * float(mp[2]) + 0.35 * body_dyaw)))
                head_dyaw_m = float(mp[3]) if has_detection else 0.0
        else:
            head_dyaw_m = 0.0

        # Apply homeostatic stamina speed penalty + emergent futility pause damping
        if self.ecological_v45 and act_name != "REST_SLEEP":
            stam = self.brain.drives.stamina_speed_factor()
            fwd *= stam
            strafe *= stam
            if self._futility_pause_ticks > 0:
                self._futility_pause_ticks -= 1
                fwd *= 0.12
                strafe *= 0.12
                if self._futility_pause_ticks == 0:
                    for g_su in list(self.brain.ganglia.values()) + list(self.brain.ganglia_r.values()):
                        if g_su.cfg.manifold == "su2":
                            g_su.trigger_ahp_recirculation(active=False, detune_clifford=False)
            self._prev_exertion = min(1.5, math.hypot(fwd, strafe) * 1.4 + (0.35 if on_climbable else 0.0))
            self._prev_cb_feat18 = feat18_cpu.clone()
            self._prev_cb_motor = torch.tensor([fwd, strafe, body_dyaw, head_dyaw_m], dtype=torch.float32)
            yaw_step = float(proprio_dyaw) * float(dt) if abs(float(proprio_dyaw)) > 0.0 else (body_dyaw * dt * 5.0)
            self._ego_yaw_est = (self._ego_yaw_est + yaw_step + math.pi) % (2.0 * math.pi) - math.pi
        else:
            self._prev_exertion = 0.0 if act_name == "REST_SLEEP" else 0.2

        if has_detection and not bumped:
            head_dyaw = max(-0.28, min(0.28, 0.55 * bx_target + 0.35 * head_dyaw_m - 0.12 * float(head_yaw_curr)))
            head_dpitch = max(-0.18, min(0.18, -0.35 * by_target - 0.15 * float(head_pitch_curr)))
        elif foraging:
            head_dyaw = 0.24 * math.sin(self.step_count * 0.25) - 0.12 * float(head_yaw_curr)
            head_dpitch = (
                (0.14 * math.sin(self.step_count * 0.17) - 0.25 * float(head_pitch_curr))
                if self.ecological_v45
                else (-0.35 * float(head_pitch_curr))
            )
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
            "sleep_pressure": round(self.brain.drives.sleep_pressure, 3),
            "body_temp_c": round(float(env_res["body_temp_c"]), 2),
            "thermal_discomfort": round(float(env_res["thermal_discomfort"]), 3),
            "coat_wetness": round(float(env_res["coat_wetness"]), 3),
            "pain_nociception": round(float(env_res["pain_nociception"]), 3),
            "under_roof": bool(under_roof),
            "sleeping": bool(self._is_sleeping),
            "sleep_bouts": int(self.sleep_bouts),
            "spinors_born": int(self.spinors_born),
            "mitotic_splits": int(self.mitotic_splits),
            "spinors_graduated": int(self.spinors_graduated),
            "spinors_pruned": int(self.spinors_pruned),
            "futility_astro": round(float(self.futility_astro), 3),
            "frustration_resets": int(self.frustration_resets),
            "hemisphere_mode": str(self.brain.hemispheres.dominant),
            "active_neurons": int(
                sum(int((g.slot_state != 0).sum().item()) for g in list(self.brain.ganglia.values()) + list(self.brain.ganglia_r.values()))
            ),
            "calls_heard": int(self.calls_heard),
            "heard_topic": heard_topic,
            "huddle_neighbors": int(huddle_neighbors),
            "w_cb_motor_norm": round(float(self.w_cb_motor.norm().item()), 4),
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
        from holofield.checkpoint import _serialize_brain

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "step_count": self.step_count,
            "ecological_v45": bool(self.ecological_v45),
            "drives": self.brain.drives.as_vector(),
            "drives_ext": self.brain.drives.as_sanctuary_dict(),
            "neuromod": self.brain.neuromod.state_dict(),
            "induction_cache": self.induction_cache.state_dict(),
            "object_files": self.object_files.slots.tolist(),
            "vergence": float(self.oculomotor.vergence),
            "w_cb_motor": self.w_cb_motor.tolist(),
            "w_vocal_3d": self.w_vocal_3d.tolist(),
            "affordances_w": self.affordances.W_aff.tolist(),
            "curiosity_state": self.curiosity.state.tolist(),
            "place_memory": {k: list(v) for k, v in self.place_memory.items()},
            "place_confidence": {k: float(v) for k, v in self.place_confidence.items()},
            "ego_yaw_est": float(self._ego_yaw_est),
            "cortical_policy_w": self.cortical_policy.W_action.tolist(),
            "cortical_policy_b": self.cortical_policy.b_action.tolist(),
            "futility_astro": float(self.futility_astro),
            "frustration_resets": int(self.frustration_resets),
            "mitotic_splits": int(self.mitotic_splits),
            "creative_ticks": int(self.creative_ticks),
            "sleep_bouts": int(self.sleep_bouts),
            "spinors_born": int(self.spinors_born),
            "mitotic_splits": int(self.mitotic_splits),
            "spinors_graduated": int(self.spinors_graduated),
            "spinors_pruned": int(self.spinors_pruned),
            "futility_astro": round(float(self.futility_astro), 3),
            "frustration_resets": int(self.frustration_resets),
            "hemisphere_mode": str(self.brain.hemispheres.dominant),
            "active_neurons": int(
                sum(int((g.slot_state != 0).sum().item()) for g in list(self.brain.ganglia.values()) + list(self.brain.ganglia_r.values()))
            ),
            "calls_heard": int(self.calls_heard),
            "brain_full": _serialize_brain(self.brain),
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
        from holofield.checkpoint import _restore_brain

        p = Path(path)
        if not p.exists():
            return False
        data = json.loads(p.read_text(encoding="utf-8"))
        self.step_count = int(data.get("step_count", 0))
        if isinstance(data.get("brain_full"), dict):
            try:
                _restore_brain(self.brain, data["brain_full"])
            except Exception:
                pass
        dr = data.get("drives")
        if isinstance(dr, list) and len(dr) == 3:
            self.brain.drives.hunger, self.brain.drives.thirst, self.brain.drives.sleep_pressure = (
                float(dr[0]), float(dr[1]), float(dr[2])
            )
        dr_ext = data.get("drives_ext")
        if isinstance(dr_ext, dict):
            self.brain.drives.body_temp_c = float(dr_ext.get("body_temp_c", self.brain.drives.body_temp_c))
            self.brain.drives.coat_wetness = float(dr_ext.get("coat_wetness", self.brain.drives.coat_wetness))
            self.brain.drives.pain_nociception = float(dr_ext.get("pain_nociception", self.brain.drives.pain_nociception))
            self.brain.drives.circadian_phase = float(dr_ext.get("circadian_phase", self.brain.drives.circadian_phase))
        if isinstance(data.get("neuromod"), dict):
            self.brain.neuromod.load_state_dict(data["neuromod"])
        if isinstance(data.get("induction_cache"), dict):
            self.induction_cache.load_state_dict(data["induction_cache"])
        slots = data.get("object_files")
        if isinstance(slots, list) and len(slots) == self.object_files.max_slots:
            self.object_files.slots = torch.tensor(slots, dtype=torch.float32)
        if isinstance(data.get("w_cb_motor"), list):
            wcm = torch.tensor(data["w_cb_motor"], dtype=torch.float32)
            if wcm.shape == self.w_cb_motor.shape:
                self.w_cb_motor.copy_(wcm)
        if isinstance(data.get("w_vocal_3d"), list):
            wv = torch.tensor(data["w_vocal_3d"], dtype=torch.float32)
            if wv.shape == self.w_vocal_3d.shape:
                self.w_vocal_3d.copy_(wv)
        if isinstance(data.get("affordances_w"), list):
            aw = torch.tensor(data["affordances_w"], dtype=torch.float32)
            if aw.shape == self.affordances.W_aff.shape:
                self.affordances.W_aff.copy_(aw)
        if isinstance(data.get("curiosity_state"), list):
            cs = torch.tensor(data["curiosity_state"], dtype=torch.float32)
            if cs.shape == self.curiosity.state.shape:
                self.curiosity.state.copy_(cs)
        pm = data.get("place_memory")
        if isinstance(pm, dict):
            self.place_memory = {
                str(k): (float(v[0]), float(v[1]), float(v[2]))
                for k, v in pm.items()
                if isinstance(v, list) and len(v) == 3
            }
        pc = data.get("place_confidence")
        if isinstance(pc, dict):
            self.place_confidence = {str(k): float(v) for k, v in pc.items()}
        cpw = data.get("cortical_policy_w")
        cpb = data.get("cortical_policy_b")
        if isinstance(cpw, list) and isinstance(cpb, list):
            wt = torch.tensor(cpw, dtype=torch.float32)
            bt = torch.tensor(cpb, dtype=torch.float32)
            if wt.shape == self.cortical_policy.W_action.shape and bt.shape == self.cortical_policy.b_action.shape:
                self.cortical_policy.W_action.copy_(wt)
                self.cortical_policy.b_action.copy_(bt)
        self.futility_astro = float(data.get("futility_astro", self.futility_astro))
        self.frustration_resets = int(data.get("frustration_resets", self.frustration_resets))
        self.mitotic_splits = int(data.get("mitotic_splits", self.mitotic_splits))
        self.creative_ticks = int(data.get("creative_ticks", self.creative_ticks))
        self._ego_yaw_est = float(data.get("ego_yaw_est", self._ego_yaw_est))
        self.sleep_bouts = int(data.get("sleep_bouts", self.sleep_bouts))
        self.spinors_born = int(data.get("spinors_born", self.spinors_born))
        self.spinors_graduated = int(data.get("spinors_graduated", self.spinors_graduated))
        self.spinors_pruned = int(data.get("spinors_pruned", self.spinors_pruned))
        self.calls_heard = int(data.get("calls_heard", self.calls_heard))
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
