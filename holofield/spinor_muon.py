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
"""Clean-room Packed Real-Symplectic U(n) Projections & SpinorMuon Optimizer (Apache-2.0).

Conceptual citation:
  - klooloo-group/spinor-muon (Apache-2.0, v0.1.0, Dec 2026, commit 3d8031ac) for packed
    (X, Y) real-symplectic U(n) parameterization, 0.5-scaled tangent projection, ZP-NS5
    quintic Newton-Schulz polar normalization, and pure-matmul Paterson-Stockmeyer expm.
  - Standard Lie-group / Newton-Schulz / Paterson-Stockmeyer references (Higham 2008).

All code here is implemented clean-room from first principles in pure PyTorch (CUDA-Graph safe).
"""

from __future__ import annotations

import math
from typing import Iterable, Literal, Optional

import torch
import torch.nn as nn
from torch import Tensor

_NS5_A = 3.4445
_NS5_B = -4.7750
_NS5_C = 2.0315


def pack_to_dense_unitary(xy: Tensor) -> Tensor:
    """Convert packed [K, 2, n, n] (X, Y) to dense real-symplectic [K, 2n, 2n] [[X, -Y], [Y, X]]."""
    x, y = xy[:, 0], xy[:, 1]
    top = torch.cat([x, -y], dim=-1)
    bot = torch.cat([y, x], dim=-1)
    return torch.cat([top, bot], dim=-2)


def packed_unitary_matmul(x_in: Tensor, xy: Tensor) -> Tensor:
    """Apply packed [K, 2, n, n] unitary U = [[X, -Y], [Y, X]] to x_in[..., K, 2n] as x @ U^T.

    Never materializes the dense [K, 2n, 2n] block matrix.
    """
    k, _, n, _ = xy.shape
    orig_shape = x_in.shape
    assert orig_shape[-2] == k and orig_shape[-1] == 2 * n, (
        f"Expected trailing ({k}, {2*n}), got {orig_shape[-2:]}"
    )
    xb = x_in.reshape(-1, k, 2 * n)
    u = xb[..., :n]
    v = xb[..., n:]
    x_mat = xy[:, 0].to(dtype=xb.dtype, device=xb.device)
    y_mat = xy[:, 1].to(dtype=xb.dtype, device=xb.device)
    # y0 = u @ X^T - v @ Y^T,  y1 = u @ Y^T + v @ X^T
    y0 = torch.einsum("bkj,kij->bki", u, x_mat) - torch.einsum("bkj,kij->bki", v, y_mat)
    y1 = torch.einsum("bkj,kij->bki", u, y_mat) + torch.einsum("bkj,kij->bki", v, x_mat)
    return torch.cat([y0, y1], dim=-1).reshape(orig_shape)


def complex_mm_packed(a_xy: Tensor, b_xy: Tensor) -> Tensor:
    """Batched complex matrix multiply (Xa + iYa)(Xb + iYb) on packed [K, 2, n, n]."""
    xa, ya = a_xy[:, 0], a_xy[:, 1]
    xb, yb = b_xy[:, 0], b_xy[:, 1]
    re = torch.matmul(xa, xb) - torch.matmul(ya, yb)
    im = torch.matmul(xa, yb) + torch.matmul(ya, xb)
    return torch.stack([re, im], dim=1)


def complex_conj_t_packed(a_xy: Tensor) -> Tensor:
    """Conjugate transpose A^dagger = (X^T, -Y^T) on packed [K, 2, n, n]."""
    return torch.stack([a_xy[:, 0].transpose(-1, -2), -a_xy[:, 1].transpose(-1, -2)], dim=1)


def _skew_hermitian_proj_packed(p_xy: Tensor) -> Tensor:
    """Project P onto u(n): 0.5 * (P - P^dagger)."""
    return 0.5 * (p_xy - complex_conj_t_packed(p_xy))


def tangent_project_packed(m_xy: Tensor, w_xy: Tensor, grad_scale: float = 0.5) -> Tensor:
    """Packed symplectic tangent projection: A = 0.5 * (P - P^dagger), P = (grad_scale * M) W^dagger."""
    p = complex_mm_packed(m_xy * float(grad_scale), complex_conj_t_packed(w_xy))
    return _skew_hermitian_proj_packed(p)


def zp_ns5_packed(a_xy: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """5-step quintic Newton-Schulz polar normalization (ZP-NS5) on skew-Hermitian packed A."""
    # Match dense Frobenius norm ||U||_F = sqrt(2) * ||(X, Y)||_F
    frob = torch.sqrt(2.0 * (a_xy * a_xy).sum(dim=(1, 2, 3), keepdim=True)).clamp_min(eps)
    x = a_xy / frob
    for _ in range(int(steps)):
        xxt = complex_mm_packed(x, complex_conj_t_packed(x))
        xxt2 = complex_mm_packed(xxt, xxt)
        poly = _NS5_B * xxt + _NS5_C * xxt2
        x = _NS5_A * x + complex_mm_packed(poly, x)
    return _skew_hermitian_proj_packed(x)


def _identity_packed(k: int, n: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
    eye = torch.eye(n, device=device, dtype=dtype).unsqueeze(0).expand(k, n, n).clone()
    zeros = torch.zeros((k, n, n), device=device, dtype=dtype)
    return torch.stack([eye, zeros], dim=1)


def expm_paterson_stockmeyer_packed(a_xy: Tensor, step_size: float) -> Tensor:
    """Pure-matmul 6th-order Paterson-Stockmeyer matrix exponential exp(-step_size * A) (CUDA-Graph safe)."""
    k, _, n, _ = a_xy.shape
    eta = float(abs(step_size))
    if eta <= 0.06:
        squarings = 0
    elif eta <= 0.25:
        squarings = 1
    else:
        squarings = max(1, int(math.ceil(math.log2(eta / 0.125))))
    scale = -float(step_size) / float(1 << squarings)
    b = a_xy * scale
    ident = _identity_packed(k, n, device=a_xy.device, dtype=a_xy.dtype)
    b2 = complex_mm_packed(b, b)
    b3 = complex_mm_packed(b2, b)
    # 6th-order Taylor factored via Paterson-Stockmeyer (3 complex muls total for degree 6!)
    # p(B) = (I + B + B^2/2 + B^3/6) + B^3 * (B/24 + B^2/120 + B^3/720)
    low = ident + b + (0.5) * b2 + (1.0 / 6.0) * b3
    high = (1.0 / 24.0) * b + (1.0 / 120.0) * b2 + (1.0 / 720.0) * b3
    e = low + complex_mm_packed(b3, high)
    for _ in range(squarings):
        e = complex_mm_packed(e, e)
    return e


def cayley_retract_packed(a_xy: Tensor, w_xy: Tensor, step_size: float) -> Tensor:
    """Exact Cayley retraction W_new = (I + 0.5*eta*A)^{-1} (I - 0.5*eta*A) W via dense complex solve."""
    k, _, n, _ = a_xy.shape
    a_c = torch.complex(a_xy[:, 0], a_xy[:, 1])
    w_c = torch.complex(w_xy[:, 0], w_xy[:, 1])
    eye = torch.eye(n, device=a_xy.device, dtype=a_c.dtype).unsqueeze(0).expand(k, n, n)
    half = 0.5 * float(step_size) * a_c
    rhs = torch.matmul(eye - half, w_c)
    res_c = torch.linalg.solve(eye + half, rhs)
    return torch.stack([res_c.real, res_c.imag], dim=1)


def reproject_cubic_ns_packed(w_xy: Tensor, steps: int = 2) -> Tensor:
    """Periodic 2-step cubic Newton-Schulz reprojection: W <- 0.5 * W * (3I - W^dagger W)."""
    k, _, n, _ = w_xy.shape
    three_i = 3.0 * _identity_packed(k, n, device=w_xy.device, dtype=w_xy.dtype)
    w = w_xy
    for _ in range(int(steps)):
        wt_w = complex_mm_packed(complex_conj_t_packed(w), w)
        w = 0.5 * complex_mm_packed(w, three_i - wt_w)
    return w


class PackedUnitaryLinear(nn.Module):
    """On-manifold packed real-symplectic block-unitary linear map U(n)^K in SO(2n)^K."""

    def __init__(
        self,
        dim: int,
        n_blocks: int = 1,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if dim % (2 * n_blocks) != 0:
            raise ValueError(f"dim ({dim}) must be divisible by 2 * n_blocks ({2 * n_blocks})")
        self.dim = int(dim)
        self.n_blocks = int(n_blocks)
        self.n = self.dim // (2 * self.n_blocks)
        init_xy = _identity_packed(self.n_blocks, self.n, device=torch.device("cpu"), dtype=dtype)
        self.weight_xy = nn.Parameter(init_xy)

    def forward(self, x: Tensor) -> Tensor:
        orig_shape = x.shape
        x_blk = x.reshape(*orig_shape[:-1], self.n_blocks, 2 * self.n)
        y_blk = packed_unitary_matmul(x_blk, self.weight_xy)
        return y_blk.reshape(orig_shape)

    def dense_weight(self) -> Tensor:
        """Materialize full block-diagonal [dim, dim] SO(2n)^K matrix (for parity/fusion only)."""
        blocks = pack_to_dense_unitary(self.weight_xy.detach())
        if self.n_blocks == 1:
            return blocks[0]
        return torch.block_diag(*[blocks[i] for i in range(self.n_blocks)])

    def spectral_metrics(self) -> dict[str, float]:
        """Return (||U^dagger U - I||_F, max_sigma, min_sigma) in FP64."""
        with torch.no_grad():
            u = self.dense_weight().to(dtype=torch.float64)
            eye = torch.eye(u.shape[0], device=u.device, dtype=torch.float64)
            ortho_err = float((u.T @ u - eye).norm().item())
            sv = torch.linalg.svdvals(u)
            return {
                "ortho_err": ortho_err,
                "sigma_max": float(sv.max().item()),
                "sigma_min": float(sv.min().item()),
            }

    @torch.no_grad()
    def fuse_into_linear(
        self,
        base_linear: nn.Linear,
        side: Literal["output", "input"] = "output",
    ) -> nn.Linear:
        """Algebraically fold U into base nn.Linear for exact 0.0% inference overhead."""
        u = self.dense_weight().to(device=base_linear.weight.device, dtype=base_linear.weight.dtype)
        has_bias = base_linear.bias is not None
        fused = nn.Linear(
            base_linear.in_features,
            base_linear.out_features,
            bias=has_bias,
            device=base_linear.weight.device,
            dtype=base_linear.weight.dtype,
        )
        if side == "output":
            fused.weight.copy_(u @ base_linear.weight)
            if has_bias and base_linear.bias is not None and fused.bias is not None:
                fused.bias.copy_(u @ base_linear.bias)
        else:
            fused.weight.copy_(base_linear.weight @ u)
            if has_bias and base_linear.bias is not None and fused.bias is not None:
                fused.bias.copy_(base_linear.bias)
        return fused


class SpinorMuon(torch.optim.Optimizer):
    """Single-buffer FP16-momentum Riemannian optimizer for packed U(n)^K parameters.

    Features:
      - FP32 master weights, single FP16 EMA momentum buffer (~6 B/param vs 16 B/param AdamW).
      - 0.5-scaled packed real-symplectic tangent projection.
      - 5-step quintic Newton-Schulz polar normalization (ZP-NS5).
      - Pure-matmul 6th-order Paterson-Stockmeyer expm (default) or Cayley retraction.
      - Periodic 2-step cubic Newton-Schulz reprojection (reproject_every=32).
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 0.03,
        momentum: float = 0.90,
        nesterov: bool = True,
        retraction: Literal["expm", "cayley"] = "expm",
        reproject_every: int = 32,
        grad_scale: float = 0.5,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            retraction=retraction,
            reproject_every=int(reproject_every),
            grad_scale=float(grad_scale),
            ns_steps=int(ns_steps),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            retraction = str(group["retraction"])
            rep_every = int(group["reproject_every"])
            g_scale = float(group["grad_scale"])
            ns_steps = int(group["ns_steps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach()
                state = self.state[p]
                is_packed_unitary = (p.ndim == 4 and p.shape[1] == 2 and p.shape[2] == p.shape[3])

                if is_packed_unitary:
                    if len(state) == 0:
                        state["step"] = 0
                        state["momentum_fp16"] = torch.zeros_like(p, dtype=torch.float16)
                    step_idx = int(state["step"]) + 1
                    state["step"] = step_idx

                    b_fp32 = state["momentum_fp16"].to(dtype=torch.float32)
                    g_fp32 = g.to(dtype=torch.float32)
                    b_fp32.mul_(beta).add_(g_fp32, alpha=1.0 - beta)
                    state["momentum_fp16"].copy_(b_fp32.to(dtype=torch.float16))
                    m_eff = (g_fp32 * (1.0 - beta) + b_fp32 * beta) if nesterov else b_fp32

                    w_fp32 = p.data.to(dtype=torch.float32)
                    a_tan = tangent_project_packed(m_eff, w_fp32, grad_scale=g_scale)
                    a_hat = zp_ns5_packed(a_tan, steps=ns_steps)
                    if retraction == "cayley":
                        w_new = cayley_retract_packed(a_hat, w_fp32, step_size=lr)
                    else:
                        step_mat = expm_paterson_stockmeyer_packed(a_hat, step_size=lr)
                        w_new = complex_mm_packed(step_mat, w_fp32)
                    if rep_every > 0 and (step_idx % rep_every == 0):
                        w_new = reproject_cubic_ns_packed(w_new, steps=2)
                    p.data.copy_(w_new.to(dtype=p.dtype))
                else:
                    # Lightweight single-buffer momentum SGD fallback for non-unitary params
                    if len(state) == 0:
                        state["step"] = 0
                        state["momentum_fp16"] = torch.zeros_like(p, dtype=torch.float16)
                    state["step"] = int(state["step"]) + 1
                    b_fp32 = state["momentum_fp16"].to(dtype=torch.float32)
                    g_fp32 = g.to(dtype=torch.float32)
                    b_fp32.mul_(beta).add_(g_fp32, alpha=1.0 - beta)
                    state["momentum_fp16"].copy_(b_fp32.to(dtype=torch.float16))
                    p.data.add_(b_fp32.to(dtype=p.dtype), alpha=-lr)
        return loss


__all__ = [
    "pack_to_dense_unitary",
    "packed_unitary_matmul",
    "complex_mm_packed",
    "complex_conj_t_packed",
    "tangent_project_packed",
    "zp_ns5_packed",
    "expm_paterson_stockmeyer_packed",
    "cayley_retract_packed",
    "reproject_cubic_ns_packed",
    "PackedUnitaryLinear",
    "SpinorMuon",
    "higham_coupled_ns_inv_sqrt",
    "mp2s_half_power_step",
]


def higham_coupled_ns_inv_sqrt(a_spd: Tensor, steps: int = 8) -> Tensor:
    """Higham (2008) quadratically convergent coupled Newton-Schulz inverse square root A^{-1/2}."""
    n = int(a_spd.shape[-1])
    eye = torch.eye(n, dtype=a_spd.dtype, device=a_spd.device)
    alpha = 0.5 * torch.linalg.norm(a_spd, ord="fro").clamp_min(1e-12)
    yk = a_spd / alpha
    zk = eye.clone()
    for _ in range(int(steps)):
        tk = 0.5 * (3.0 * eye - zk @ yk)
        yk = yk @ tk
        zk = tk @ zk
    return (0.5 * (zk + zk.transpose(-1, -2))) / torch.sqrt(alpha)


def mp2s_half_power_step(
    w: Tensor,
    grad: Tensor,
    *,
    lr: float = 1e-2,
    c_rms: float = 0.45,
    ns_steps: int = 6,
    damp: float = 1e-2,
    soft_stiefel_wq: float = 0.0,
    is_wq: bool = False,
) -> Tensor:
    """Clean-room MP-2S(p=1/2) whitened matrix-polar step with Moonlight RMS scaling c_rms=0.45.

    Applies Soft-Stiefel orthogonality regularization strictly when is_wq=True.
    """
    orig_dtype = w.dtype
    wf = w.to(dtype=torch.float64)
    gf = grad.to(dtype=torch.float64)
    d_out, d_in = int(wf.shape[-2]), int(wf.shape[-1])
    c_cov = (gf @ gf.transpose(-1, -2)) / max(float(d_in), 1.0) + float(damp) * torch.eye(
        d_out, dtype=torch.float64, device=wf.device
    )
    l_cov = (gf.transpose(-1, -2) @ gf) / max(float(d_out), 1.0) + float(damp) * torch.eye(
        d_in, dtype=torch.float64, device=wf.device
    )
    p_l = higham_coupled_ns_inv_sqrt(c_cov, steps=ns_steps)
    p_r = higham_coupled_ns_inv_sqrt(l_cov, steps=ns_steps)
    m_wh = p_l @ gf @ p_r
    # Polar sign via SVD-free Newton-Schulz iteration (converges to orthogonal factor)
    mn = torch.linalg.norm(m_wh, ord="fro").clamp_min(1e-12)
    x = m_wh / mn
    for _ in range(5):
        a = x @ x.transpose(-1, -2)
        b = _NS5_B * a + _NS5_C * (a @ a)
        x = _NS5_A * x + b @ x
    u_pol = p_l @ x @ p_r
    u_rms = torch.sqrt((u_pol * u_pol).mean()).clamp_min(1e-12)
    step_mat = (u_pol / u_rms) * float(c_rms)
    w_next = wf - float(lr) * step_mat
    if is_wq and float(soft_stiefel_wq) > 0.0:
        eye_in = torch.eye(d_in, dtype=torch.float64, device=wf.device)
        stiefel_grad = w_next @ (w_next.transpose(-1, -2) @ w_next - eye_in)
        w_next = w_next - float(lr) * float(soft_stiefel_wq) * stiefel_grad
    return w_next.to(dtype=orig_dtype)
