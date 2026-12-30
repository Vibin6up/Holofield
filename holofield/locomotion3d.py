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
"""Phase 2E batched 3D pixel-only locomotion & detour policy trained in WarpWorld3D.

`MarmosetMotorPolicy3D` (`hidden_dim=28`, `909` params = `3,636 B <= 4 KiB`, `0` BN/LN)
maps strictly 18-D egocentric pixel/proprioception features:
  `[probs(5), bearing_x(5), disparity, signed_disparity, z_fix_norm, hunger, thirst,
    bumped, has_detection, scan_dir]`
to discrete action logits `(8,)`, bounded continuous motor commands `(fwd, strafe,
body_dyaw, head_dyaw)`, and a scalar state value `(1,)`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from holofield.vision3d import BinocularS2VisualCortex3D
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

# Match brain3d.py VISION_CLASSES indices
_ACTIVE_COLS = (0, 1, 4, 5, 7)  # food, drink, door(fence), switch, partner
_IDX_FOOD = 0
_IDX_DRINK = 1
_IDX_DOOR = 4


def build_ego_feature_vec(
    probs_5: Tensor,
    bearing_x_5: Tensor,
    disparity: Tensor,
    signed_disparity: Tensor,
    z_fix_norm: Tensor,
    hunger: Tensor,
    thirst: Tensor,
    bumped: Tensor,
    has_detection: Tensor,
    scan_dir: Tensor,
) -> Tensor:
    """Pack strictly egocentric visual + proprioception signals into `(..., 18)` FP32."""
    scalars = torch.stack(
        [disparity, signed_disparity, z_fix_norm, hunger, thirst, bumped, has_detection, scan_dir],
        dim=-1,
    )
    return torch.cat([probs_5, bearing_x_5, scalars], dim=-1).float()


class MarmosetMotorPolicy3D(nn.Module):
    """Compact (`909` params = `3,636 B <= 4 KiB`, `0` BN/LN) 3D locomotion actor-critic."""

    def __init__(self, in_dim: int = 18, hidden_dim: int = 28, n_actions: int = 8, seed: int = 303) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_actions = int(n_actions)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.fc1 = nn.Linear(self.in_dim, self.hidden_dim, bias=True)
            self.act_head = nn.Linear(self.hidden_dim, self.n_actions, bias=True)
            self.motor_head = nn.Linear(self.hidden_dim, 4, bias=True)
            self.val_head = nn.Linear(self.hidden_dim, 1, bias=True)
            self.log_std = nn.Parameter(torch.full((4,), -1.15, dtype=torch.float32))
            with torch.no_grad():
                self.act_head.weight.mul_(0.15)
                self.motor_head.weight.mul_(0.15)
                self.motor_head.bias.zero_()
                self.val_head.weight.mul_(0.15)
                self.val_head.bias.zero_()

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad and p is not self.log_std)

    @property
    def nbytes_policy(self) -> int:
        return self.param_count * 4

    def forward(self, feat: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Return `(act_logits (..., 8), motor_mean (..., 4), value (...,))`."""
        h = torch.tanh(self.fc1(feat))
        act_logits = self.act_head(h)
        raw_m = torch.tanh(self.motor_head(h))
        # Bounded continuous motor outputs:
        #   fwd in [-0.25, +0.55], strafe in [-0.65, +0.65],
        #   body_dyaw in [-0.35, +0.35], head_dyaw in [-0.28, +0.28]
        fwd = 0.15 + 0.40 * raw_m[..., 0]
        strafe = 0.65 * raw_m[..., 1]
        body_dyaw = 0.35 * raw_m[..., 2]
        head_dyaw = 0.28 * raw_m[..., 3]
        motor_mean = torch.stack([fwd, strafe, body_dyaw, head_dyaw], dim=-1)
        val = self.val_head(h).squeeze(-1)
        return act_logits, motor_mean, val


def _init_locomotion_rooms(
    world: WarpWorld3D,
    rng: np.random.Generator,
    *,
    fence_prob: float = 0.80,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Populate `B` parallel rooms with fruit, drink, optional slatted fence, and partner."""
    B = world.batch_size
    dev = world.device
    world.prim_data.zero_()
    world.agent_state.zero_()

    # Randomized Planckian illuminant across [2200K, 7500K]
    kelvins = rng.uniform(2200.0, 7500.0, size=B)
    lrgb = np.array([planckian_cct_rgb(float(k)) for k in kelvins], dtype=np.float32)
    world.lights[:, 0] = torch.from_numpy(rng.uniform(-1.0, 1.0, size=B).astype(np.float32)).to(dev)
    world.lights[:, 1] = 2.2
    world.lights[:, 2] = torch.from_numpy(rng.uniform(-0.8, 0.8, size=B).astype(np.float32)).to(dev)
    world.lights[:, 3:6] = torch.from_numpy(lrgb).to(dev)
    world.lights[:, 6] = 0.34
    world.lights[:, 7] = torch.from_numpy(kelvins.astype(np.float32)).to(dev)

    # Start agent in lower half facing roughly +Z
    ax = torch.from_numpy(rng.uniform(-1.8, 1.8, size=B).astype(np.float32)).to(dev)
    az = torch.from_numpy(rng.uniform(-2.1, -0.8, size=B).astype(np.float32)).to(dev)
    ayaw = torch.from_numpy(rng.uniform(-0.7, 0.7, size=B).astype(np.float32)).to(dev)
    world.agent_state[:, 0] = ax
    world.agent_state[:, 1] = 0.50
    world.agent_state[:, 2] = az
    world.agent_state[:, 6] = ayaw
    world.agent_state[:, 8] = 0.06
    world.agent_state[:, 12] = 1.0
    world.agent_state[:, 13] = world.room_half_w
    world.agent_state[:, 14] = world.room_half_d

    # Slot 0: red fruit sphere
    fx = torch.from_numpy(rng.uniform(-1.9, 1.9, size=B).astype(np.float32)).to(dev)
    fz = torch.from_numpy(rng.uniform(0.35, 2.1, size=B).astype(np.float32)).to(dev)
    world.prim_data[:, 0, 0] = PRIM_SPHERE
    world.prim_data[:, 0, 1] = fx
    world.prim_data[:, 0, 2] = 0.22
    world.prim_data[:, 0, 3] = fz
    world.prim_data[:, 0, 4:7] = 0.22
    world.prim_data[:, 0, 7] = 0.94
    world.prim_data[:, 0, 8] = 0.22
    world.prim_data[:, 0, 9] = 0.18
    world.prim_data[:, 0, 11] = FLAG_SOLID | FLAG_VISIBLE

    # Slot 1: blue drink cylinder
    dx = torch.from_numpy(rng.uniform(-1.9, 1.9, size=B).astype(np.float32)).to(dev)
    dz = torch.from_numpy(rng.uniform(0.35, 2.1, size=B).astype(np.float32)).to(dev)
    world.prim_data[:, 1, 0] = PRIM_CYLINDER
    world.prim_data[:, 1, 1] = dx
    world.prim_data[:, 1, 2] = 0.28
    world.prim_data[:, 1, 3] = dz
    world.prim_data[:, 1, 4] = 0.16
    world.prim_data[:, 1, 5] = 0.28
    world.prim_data[:, 1, 7] = 0.18
    world.prim_data[:, 1, 8] = 0.48
    world.prim_data[:, 1, 9] = 0.94
    world.prim_data[:, 1, 10] = 3.0
    world.prim_data[:, 1, 11] = FLAG_SOLID | FLAG_VISIBLE

    # Slot 2: wooden slatted fence (often placed between agent and targets!)
    f_vis = torch.from_numpy((rng.random(B) < fence_prob).astype(np.float32)).to(dev)
    fnx = torch.from_numpy(rng.uniform(-1.1, 1.1, size=B).astype(np.float32)).to(dev)
    fnz = torch.from_numpy(rng.uniform(-0.35, 0.20, size=B).astype(np.float32)).to(dev)
    world.prim_data[:, 2, 0] = PRIM_SLATTED_FENCE
    world.prim_data[:, 2, 1] = fnx
    world.prim_data[:, 2, 2] = 0.36
    world.prim_data[:, 2, 3] = fnz
    world.prim_data[:, 2, 4] = 0.68
    world.prim_data[:, 2, 5] = 0.36
    world.prim_data[:, 2, 6] = 0.04
    world.prim_data[:, 2, 7] = 0.64
    world.prim_data[:, 2, 8] = 0.46
    world.prim_data[:, 2, 9] = 0.28
    world.prim_data[:, 2, 10] = 2.0
    world.prim_data[:, 2, 11] = f_vis * float(FLAG_SOLID | FLAG_VISIBLE)
    world.prim_data[:, 2, 14] = 0.22

    # Slot 3: emissive switch
    world.prim_data[:, 3, 0] = PRIM_BOX
    world.prim_data[:, 3, 1] = torch.from_numpy(rng.uniform(-2.0, 2.0, size=B).astype(np.float32)).to(dev)
    world.prim_data[:, 3, 2] = 0.22
    world.prim_data[:, 3, 3] = torch.from_numpy(rng.uniform(-0.5, 1.6, size=B).astype(np.float32)).to(dev)
    world.prim_data[:, 3, 4] = 0.16
    world.prim_data[:, 3, 5] = 0.22
    world.prim_data[:, 3, 6] = 0.16
    world.prim_data[:, 3, 7] = 0.96
    world.prim_data[:, 3, 8] = 0.74
    world.prim_data[:, 3, 9] = 0.18
    world.prim_data[:, 3, 11] = FLAG_SOLID | FLAG_VISIBLE | FLAG_EMISSIVE

    # Slot 4: partner head (distractor/social target)
    world.prim_data[:, 4, 0] = PRIM_PARTNER_HEAD
    world.prim_data[:, 4, 1] = torch.from_numpy(rng.uniform(-2.0, 2.0, size=B).astype(np.float32)).to(dev)
    world.prim_data[:, 4, 2] = 0.50
    world.prim_data[:, 4, 3] = torch.from_numpy(rng.uniform(0.3, 2.0, size=B).astype(np.float32)).to(dev)
    world.prim_data[:, 4, 4] = 0.155
    world.prim_data[:, 4, 7] = 0.80
    world.prim_data[:, 4, 8] = 0.70
    world.prim_data[:, 4, 9] = 0.66
    world.prim_data[:, 4, 11] = FLAG_SOLID | FLAG_VISIBLE
    world.prim_data[:, 4, 12] = math.pi

    hunger = torch.from_numpy(rng.uniform(0.35, 0.95, size=B).astype(np.float32)).to(dev)
    thirst = torch.from_numpy(rng.uniform(0.35, 0.95, size=B).astype(np.float32)).to(dev)
    bumped = torch.zeros((B,), device=dev, dtype=torch.float32)
    scan_dir = torch.from_numpy(rng.choice([-1.0, 1.0], size=B).astype(np.float32)).to(dev)
    return hunger, thirst, bumped, scan_dir


def _step_locomotion_rooms(
    world: WarpWorld3D,
    motor: Tensor,
    hunger: Tensor,
    thirst: Tensor,
    rng: np.random.Generator,
    dt: float = 0.12,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Step `B` rooms with wall/fence collision & fruit/drink consumption (returns rewards)."""
    dev = world.device
    B = world.batch_size
    fwd = motor[:, 0]
    strafe = motor[:, 1]
    body_dyaw = motor[:, 2]

    old_x = world.agent_state[:, 0].clone()
    old_z = world.agent_state[:, 2].clone()
    yaw = world.agent_state[:, 6] + body_dyaw * dt * 4.5
    yaw = (yaw + math.pi) % (2.0 * math.pi) - math.pi

    sy, cy = torch.sin(yaw), torch.cos(yaw)
    cmd_vx = fwd * sy + strafe * cy
    cmd_vz = fwd * cy - strafe * sy
    bx = world.room_half_w - 0.45
    bz = world.room_half_d - 0.45
    nx = (old_x + cmd_vx * dt).clamp(-bx, bx)
    nz = (old_z + cmd_vz * dt).clamp(-bz, bz)

    # Slatted fence collision (slot 2)
    f_vis = (world.prim_data[:, 2, 11] > 0.5)
    fx, fz = world.prim_data[:, 2, 1], world.prim_data[:, 2, 3]
    ex, ez = world.prim_data[:, 2, 4] + 0.24, world.prim_data[:, 2, 6] + 0.24
    dx_f, dz_f = nx - fx, nz - fz
    hit_f = f_vis & (dx_f.abs() < ex) & (dz_f.abs() < ez)
    push_x = hit_f & ((ex - dx_f.abs()) < (ez - dz_f.abs()))
    push_z = hit_f & (~push_x)
    nx = torch.where(push_x, fx + torch.where(dx_f >= 0.0, ex, -ex), nx).clamp(-bx, bx)
    nz = torch.where(push_z, fz + torch.where(dz_f >= 0.0, ez, -ez), nz).clamp(-bz, bz)

    world.agent_state[:, 0] = nx
    world.agent_state[:, 2] = nz
    world.agent_state[:, 6] = yaw

    act_spd = torch.sqrt((nx - old_x) ** 2 + (nz - old_z) ** 2) / max(1e-4, dt)
    cmd_spd = torch.sqrt(cmd_vx ** 2 + cmd_vz ** 2)
    bumped = (hit_f | ((cmd_spd > 0.08) & (act_spd < 0.35 * cmd_spd))).float()

    # Fruit & drink proximity consummation + respawn
    d_food = torch.sqrt((nx - world.prim_data[:, 0, 1]) ** 2 + (nz - world.prim_data[:, 0, 3]) ** 2)
    d_drink = torch.sqrt((nx - world.prim_data[:, 1, 1]) ** 2 + (nz - world.prim_data[:, 1, 3]) ** 2)
    ate = d_food < 0.62
    drank = d_drink < 0.62
    consumed = ate.float() + drank.float()

    reward = ate.float() * (1.4 + 1.2 * hunger) + drank.float() * (1.4 + 1.2 * thirst)
    hunger = (hunger - ate.float() * 0.45 + 0.004).clamp(0.0, 1.0)
    thirst = (thirst - drank.float() * 0.45 + 0.005).clamp(0.0, 1.0)

    if bool(ate.any()):
        n_a = int(ate.sum().item())
        world.prim_data[ate, 0, 1] = torch.from_numpy(rng.uniform(-2.0, 2.0, size=n_a).astype(np.float32)).to(dev)
        world.prim_data[ate, 0, 3] = torch.from_numpy(rng.uniform(-1.2, 2.1, size=n_a).astype(np.float32)).to(dev)
    if bool(drank.any()):
        n_d = int(drank.sum().item())
        world.prim_data[drank, 1, 1] = torch.from_numpy(rng.uniform(-2.0, 2.0, size=n_d).astype(np.float32)).to(dev)
        world.prim_data[drank, 1, 3] = torch.from_numpy(rng.uniform(-1.2, 2.1, size=n_d).astype(np.float32)).to(dev)

    nearest_d = torch.minimum(d_food, d_drink)
    return reward, hunger, thirst, bumped, consumed, nearest_d


@torch.no_grad()
def _extract_ego_features_batch(
    vision3d: BinocularS2VisualCortex3D,
    world: WarpWorld3D,
    hunger: Tensor,
    thirst: Tensor,
    bumped: Tensor,
    scan_dir: Tensor,
) -> Tensor:
    el, er = world.render_binocular()
    out = vision3d(el, er, return_intermediates=False)
    probs = torch.sigmoid(out["logits"][:, _ACTIVE_COLS].float())  # type: ignore[index]
    bx = out["bearing_xy"][:, _ACTIVE_COLS, 0].float()  # type: ignore[index]
    disp = out["disparity"].float().clamp(0.0, 2.0)  # type: ignore[index]
    sdisp = out["signed_disparity"].float().clamp(-2.0, 2.0)  # type: ignore[index]
    z_norm = torch.sigmoid(out["depth_pred"].float())  # type: ignore[index]
    has_det = (probs.amax(dim=-1) >= 0.55).float()
    return build_ego_feature_vec(probs, bx, disp, sdisp, z_norm, hunger, thirst, bumped, has_det, scan_dir)


@torch.no_grad()
def eval_locomotion3d_policy(
    vision3d: BinocularS2VisualCortex3D,
    motor_policy: MarmosetMotorPolicy3D,
    *,
    batch_size: int = 128,
    steps: int = 60,
    seed: int = 202699,
    device: str | None = None,
) -> Dict[str, float]:
    """Deterministic held-out evaluation of pixel-only 3D foraging & detour policy."""
    dev = device or ("cuda" if has_warp_cuda() else "cpu")
    vision3d = vision3d.to(dev).eval()
    motor_policy = motor_policy.to(dev).eval()
    world = WarpWorld3D(
        batch_size=int(batch_size), height=32, width=32, gamma_fov=1.6,
        room_half_w=3.2, room_half_d=3.2, room_h=2.7,
        device=dev, use_warp=(dev == "cuda" and has_warp_cuda()), seed=seed,
    )
    rng = np.random.default_rng(int(seed))
    hunger, thirst, bumped, scan_dir = _init_locomotion_rooms(world, rng, fence_prob=0.80)
    tot_consumed = 0.0
    tot_bumps = 0.0
    tot_spins = 0.0
    tot_rew = 0.0
    for _ in range(int(steps)):
        feat = _extract_ego_features_batch(vision3d, world, hunger, thirst, bumped, scan_dir)
        _, motor, _ = motor_policy(feat)
        rew, hunger, thirst, bumped, consumed, _ = _step_locomotion_rooms(world, motor, hunger, thirst, rng)
        tot_consumed += float(consumed.sum().item())
        tot_bumps += float(bumped.sum().item())
        tot_spins += float(((motor[:, 2].abs() > 0.24) & (motor[:, 0].abs() < 0.14)).float().sum().item())
        tot_rew += float(rew.sum().item())
        scan_dir = torch.where(bumped > 0.5, -scan_dir, scan_dir)
    denom = float(batch_size * steps)
    return {
        "consumptions_per_ep": tot_consumed / float(batch_size),
        "collision_rate": tot_bumps / denom,
        "spin_rate": tot_spins / denom,
        "mean_reward_per_ep": tot_rew / float(batch_size),
    }


def train_locomotion3d_on_warp(
    vision3d: BinocularS2VisualCortex3D,
    motor_policy: MarmosetMotorPolicy3D,
    *,
    batch_size: int = 128,
    n_updates: int = 120,
    rollout_steps: int = 32,
    lr: float = 3e-3,
    gamma: float = 0.94,
    seed: int = 202601,
    device: str | None = None,
    save_path: str | Path | None = None,
) -> Dict[str, object]:
    """Train MarmosetMotorPolicy3D via batched A2C directly inside WarpWorld3D pixels."""
    dev = device or ("cuda" if has_warp_cuda() else "cpu")
    vision3d = vision3d.to(dev).eval()
    for p in vision3d.parameters():
        p.requires_grad_(False)
    motor_policy = motor_policy.to(dev)

    before = eval_locomotion3d_policy(vision3d, motor_policy, batch_size=min(128, int(batch_size)), steps=60, seed=seed + 9991, device=dev)

    world = WarpWorld3D(
        batch_size=int(batch_size), height=32, width=32, gamma_fov=1.6,
        room_half_w=3.2, room_half_d=3.2, room_h=2.7,
        device=dev, use_warp=(dev == "cuda" and has_warp_cuda()), seed=seed,
    )
    rng = np.random.default_rng(int(seed))
    opt = torch.optim.Adam(motor_policy.parameters(), lr=float(lr))

    hunger, thirst, bumped, scan_dir = _init_locomotion_rooms(world, rng, fence_prob=0.80)
    prev_d = torch.minimum(
        torch.sqrt((world.agent_state[:, 0] - world.prim_data[:, 0, 1]) ** 2 + (world.agent_state[:, 2] - world.prim_data[:, 0, 3]) ** 2),
        torch.sqrt((world.agent_state[:, 0] - world.prim_data[:, 1, 1]) ** 2 + (world.agent_state[:, 2] - world.prim_data[:, 1, 3]) ** 2),
    )

    motor_policy.train()
    for upd in range(int(n_updates)):
        if upd > 0 and upd % 4 == 0:
            hunger, thirst, bumped, scan_dir = _init_locomotion_rooms(world, rng, fence_prob=0.80)
            prev_d = torch.minimum(
                torch.sqrt((world.agent_state[:, 0] - world.prim_data[:, 0, 1]) ** 2 + (world.agent_state[:, 2] - world.prim_data[:, 0, 3]) ** 2),
                torch.sqrt((world.agent_state[:, 0] - world.prim_data[:, 1, 1]) ** 2 + (world.agent_state[:, 2] - world.prim_data[:, 1, 3]) ** 2),
            )
        log_probs = []
        values = []
        rewards = []
        entropies = []

        for _ in range(int(rollout_steps)):
            feat = _extract_ego_features_batch(vision3d, world, hunger, thirst, bumped, scan_dir)
            _, motor_mean, val = motor_policy(feat)
            std = motor_policy.log_std.exp().clamp(0.08, 0.65)
            dist = torch.distributions.Normal(motor_mean, std)
            act_s = dist.sample()
            act_exec = torch.stack(
                [
                    act_s[:, 0].clamp(-0.25, 0.55),
                    act_s[:, 1].clamp(-0.65, 0.65),
                    act_s[:, 2].clamp(-0.35, 0.35),
                    act_s[:, 3].clamp(-0.28, 0.28),
                ],
                dim=-1,
            )
            rew_cons, hunger, thirst, bumped, consumed, nearest_d = _step_locomotion_rooms(
                world, act_exec.detach(), hunger, thirst, rng
            )
            # Potential-based training shaping (strictly in reward, NEVER in policy inputs!)
            prog = (prev_d - nearest_d).clamp(-0.35, 0.35)
            # Suppress artificial jump penalty on respawn tick
            prog = torch.where(consumed > 0.5, torch.zeros_like(prog), prog)
            prev_d = nearest_d
            spin_pen = ((act_exec[:, 2].abs() > 0.24) & (act_exec[:, 0].abs() < 0.14)).float()
            fovea_bonus = 0.03 * (1.0 - feat[:, 5:7].abs().amin(dim=-1)) * (feat[:, 16] > 0.5).float()
            rew = rew_cons + 1.8 * prog - 0.18 * bumped - 0.05 * spin_pen + fovea_bonus

            log_probs.append(dist.log_prob(act_s).sum(dim=-1))
            values.append(val)
            rewards.append(rew)
            entropies.append(dist.entropy().sum(dim=-1))
            scan_dir = torch.where(bumped > 0.5, -scan_dir, scan_dir)

        # Bootstrap value & compute A2C returns
        with torch.no_grad():
            feat_last = _extract_ego_features_batch(vision3d, world, hunger, thirst, bumped, scan_dir)
            _, _, v_next = motor_policy(feat_last)
        returns = []
        R = v_next
        for r in reversed(rewards):
            R = r + float(gamma) * R
            returns.append(R)
        returns.reverse()

        ret_t = torch.stack(returns, dim=0)
        val_t = torch.stack(values, dim=0)
        lp_t = torch.stack(log_probs, dim=0)
        ent_t = torch.stack(entropies, dim=0)
        adv = ret_t - val_t.detach()
        adv_n = (adv - adv.mean()) / adv.std().clamp_min(1e-5)

        pg_loss = -(lp_t * adv_n).mean()
        v_loss = F.mse_loss(val_t, ret_t)
        ent_loss = -0.008 * ent_t.mean()
        loss = pg_loss + 0.5 * v_loss + ent_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(motor_policy.parameters(), 1.5)
        opt.step()

    motor_policy.eval()
    after = eval_locomotion3d_policy(vision3d, motor_policy, batch_size=min(128, int(batch_size)), steps=60, seed=seed + 9991, device=dev)

    saved_to = ""
    if save_path is not None:
        sp = Path(save_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        tmp = sp.with_suffix(".tmp")
        torch.save(motor_policy.state_dict(), tmp)
        os.chmod(tmp, 0o600)
        os.replace(tmp, sp)
        saved_to = str(sp)

    return {
        "batch_size": int(batch_size),
        "n_updates": int(n_updates),
        "rollout_steps": int(rollout_steps),
        "total_env_steps": int(batch_size * n_updates * rollout_steps),
        "policy_params": motor_policy.param_count,
        "policy_bytes": motor_policy.nbytes_policy,
        "before": before,
        "after": after,
        "saved_path": saved_to,
    }


def unconfound_drift_vs_gradient(
    rate_pos: Tensor | float,
    rate_neg: Tensor | float,
    v_speed: Tensor | float = 1.0,
    eps: float = 1e-8,
) -> Dict[str, Tensor | float]:
    """Separate temporal world drift from spatial slope via symmetric +v / -v probing.

    Given forward rate d_+ = d_t c + v * grad c and reversed rate d_- = d_t c - v * grad c:
      d_t c      = 0.5 * (d_+ + d_-)
      v * grad c = 0.5 * (d_+ - d_-)
      grad c     = 0.5 * (d_+ - d_-) / v
    """
    if isinstance(rate_pos, Tensor) or isinstance(rate_neg, Tensor) or isinstance(v_speed, Tensor):
        rp = torch.as_tensor(rate_pos, dtype=torch.float64)
        rn = torch.as_tensor(rate_neg, dtype=torch.float64)
        vs = torch.as_tensor(v_speed, dtype=rp.dtype, device=rp.device)
        v_safe = torch.where(vs.abs() < eps, torch.full_like(vs, eps), vs)
        dt_c = 0.5 * (rp + rn)
        v_dot_grad = 0.5 * (rp - rn)
        return {"dt_c": dt_c, "v_dot_grad_c": v_dot_grad, "grad_c": v_dot_grad / v_safe}
    rp_f, rn_f, v_f = float(rate_pos), float(rate_neg), float(v_speed)
    v_safe_f = eps if abs(v_f) < eps else v_f
    dt_c_f = 0.5 * (rp_f + rn_f)
    vg_f = 0.5 * (rp_f - rn_f)
    return {"dt_c": dt_c_f, "v_dot_grad_c": vg_f, "grad_c": vg_f / v_safe_f}


class HeadingReversalMicroProbe3D:
    """Stateful +v / -v 3D motor micro-probe triggered by DRIFT_VS_GRADIENT ambiguity."""

    def __init__(self) -> None:
        self.active: bool = False
        self.phase: int = 0
        self.probe_speed: float = 0.30
        self._c0: float = 0.0
        self._c1: float = 0.0
        self._d_pos: float = 0.0
        self.last_result: Optional[Dict[str, float]] = None

    def start(self, c0: float, probe_speed: float = 0.30) -> None:
        self.active = True
        self.phase = 0
        self.probe_speed = max(1e-4, float(probe_speed))
        self._c0 = float(c0)
        self._c1 = float(c0)
        self._d_pos = 0.0

    def step_motor(self, c_now: float, dt: float = 0.12) -> Tuple[Optional[Tensor], Optional[Dict[str, float]]]:
        """Emit +v then -v motor command, returning unconfounded (dt_c, grad_c) on completion."""
        if not self.active:
            return None, None
        dt_s = max(1e-6, float(dt))
        if self.phase == 0:
            self.phase = 1
            return torch.tensor([self.probe_speed, 0.0, 0.0, 0.0], dtype=torch.float32), None
        if self.phase == 1:
            self._c1 = float(c_now)
            self._d_pos = (self._c1 - self._c0) / dt_s
            self.phase = 2
            return torch.tensor([-self.probe_speed, 0.0, 0.0, 0.0], dtype=torch.float32), None
        d_neg = (float(c_now) - self._c1) / dt_s
        raw = unconfound_drift_vs_gradient(self._d_pos, d_neg, v_speed=self.probe_speed)
        res = {
            "dt_c": float(raw["dt_c"]),
            "v_dot_grad_c": float(raw["v_dot_grad_c"]),
            "grad_c": float(raw["grad_c"]),
            "d_pos": float(self._d_pos),
            "d_neg": float(d_neg),
        }
        self.last_result = res
        self.active = False
        self.phase = 0
        return None, res


__all__ = [
    "build_ego_feature_vec",
    "MarmosetMotorPolicy3D",
    "unconfound_drift_vs_gradient",
    "HeadingReversalMicroProbe3D",
    "eval_locomotion3d_policy",
    "train_locomotion3d_on_warp",
]
