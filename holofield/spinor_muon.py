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
from typing import Callable, Dict, Iterable, List, Literal, Optional, Sequence

import torch
import torch.nn as nn
from torch import Tensor

_NS5_A = 3.4445
_NS5_B = -4.7750
_NS5_C = 2.0315

# Amsel et al. (ICLR 2026) 6-step BF16-safe Polar Express minimax quintic coefficients
POLAR_EXPRESS_6STEP_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
)

# Leading 5-step BF16 Polar Express schedule used with Step-1 Ozaki split
POLAR_EXPRESS_5STEP_COEFFS: tuple[tuple[float, float, float], ...] = POLAR_EXPRESS_6STEP_COEFFS[:5]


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


def zp_polar_express_packed(
    a_xy: Tensor,
    coeffs: Sequence[tuple[float, float, float]] = POLAR_EXPRESS_6STEP_COEFFS,
    safety_scale: float = 1.01,
    eps: float = 1e-7,
) -> Tensor:
    """6-step Polar Express Horner minimax polar normalization on skew-Hermitian packed A."""
    frob = torch.sqrt(2.0 * (a_xy * a_xy).sum(dim=(1, 2, 3), keepdim=True)).clamp_min(eps)
    s_fac = float(safety_scale)
    x = a_xy / (s_fac * frob)
    for step_idx, (a_c, b_c, c_c) in enumerate(coeffs):
        s = (1.0 / s_fac) if step_idx > 0 else 1.0
        a_e = float(a_c) * s
        b_e = float(b_c) * (s ** 3)
        c_e = float(c_c) * (s ** 5)
        xxt = complex_mm_packed(x, complex_conj_t_packed(x))
        xxt2 = complex_mm_packed(xxt, xxt)
        poly = b_e * xxt + c_e * xxt2
        x = a_e * x + complex_mm_packed(poly, x)
    return _skew_hermitian_proj_packed(x)


def philox4x32_10_u32(
    numel: int,
    *,
    seed: int = 20261230,
    step: int = 0,
    offset: int = 0,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Vectorized counter-based 10-round Philox-4x32 PRNG returning uint32 values stored in int64."""
    n = max(0, int(numel))
    if n == 0:
        return torch.empty((0,), dtype=torch.int64, device=device)
    n_quads = (n + 3) // 4
    mask32 = 0xFFFFFFFF
    c0 = torch.arange(n_quads, dtype=torch.int64, device=device) & mask32
    c1 = torch.full((n_quads,), int(step) & mask32, dtype=torch.int64, device=device)
    c2 = torch.full((n_quads,), int(offset) & mask32, dtype=torch.int64, device=device)
    c3 = torch.full((n_quads,), 0x12345678, dtype=torch.int64, device=device)
    k0 = int(seed) & mask32
    k1 = (int(seed) >> 32) & mask32
    for _ in range(10):
        p0 = c0 * 0xD2511F53
        p1 = c2 * 0xCD9E8D57
        lo0 = p0 & mask32
        hi0 = (p0 >> 32) & mask32
        lo1 = p1 & mask32
        hi1 = (p1 >> 32) & mask32
        c0, c1, c2, c3 = (hi1 ^ c1 ^ k0) & mask32, lo1, (hi0 ^ c3 ^ k1) & mask32, lo0
        k0 = (k0 + 0x9E3779B9) & mask32
        k1 = (k1 + 0xBB67AE85) & mask32
    return torch.stack((c0, c1, c2, c3), dim=-1).reshape(-1)[:n]


def philox_stochastic_round_bf16(
    x: Tensor,
    *,
    seed: int = 20261230,
    step: int = 0,
    offset: int = 0,
) -> Tensor:
    """Unbiased Philox-4x32-10 stochastic rounding FP32 -> BF16 (Theorem 2.3)."""
    xf = x.to(dtype=torch.float32).contiguous()
    r32 = philox4x32_10_u32(
        xf.numel(), seed=seed, step=step, offset=offset, device=xf.device
    ).reshape(xf.shape)
    r16 = (r32 >> 16) & 0xFFFF
    bits = xf.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = bits & 0x80000000
    mag = bits & 0x7FFFFFFF
    is_finite_nz = (mag < 0x7F800000) & (mag > 0)
    # Round finite magnitude probabilistically and clamp below Inf (0x7F7F0000)
    sr_mag = ((mag + r16) & 0x7FFF0000).clamp_max(0x7F7F0000)
    out_bits = torch.where(is_finite_nz, sign | sr_mag, bits & 0xFFFF0000)
    return out_bits.to(torch.int32).view(torch.float32).to(torch.bfloat16)


def bf16_fma_spinor_norm_polish(q: Tensor) -> Tensor:
    """Single-pass zero-SFU FMA unit-sphere Newton polish: q <- q * (1.5 - 0.5 * ||q||^2)."""
    qf = q.to(dtype=torch.float32)
    nsq = (qf * qf).sum(dim=-1, keepdim=True)
    scale = torch.addcmul(torch.full_like(nsq, 1.5), nsq, torch.full_like(nsq, -0.5))
    return (qf * scale).to(dtype=q.dtype)


def audit_bf16_spinor_loop_polish(
    n_spinors: int = 4096,
    loops: int = 64,
    bias_step: float = 1.008,
    seed: int = 20261230,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Run R-loop BF16 Cayley rotation drift test comparing raw vs. 1-pass FMA norm polish."""
    from holofield.spinor_math import cayley_su2, quat_mul

    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    q0 = torch.randn((int(n_spinors), 4), generator=gen, dtype=torch.float32).to(dev)
    q0 = q0 / q0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w_rot = torch.tensor([0.08, -0.06, 0.05], dtype=torch.float32, device=dev)
    r_bf16 = cayley_su2(w_rot).to(torch.bfloat16).expand(int(n_spinors), 4)
    s_raw = q0.to(torch.bfloat16)
    s_pol = q0.to(torch.bfloat16)
    bs = float(bias_step)
    with torch.no_grad():
        for _ in range(int(loops)):
            s_raw = (quat_mul(r_bf16.float(), s_raw.float()) * bs).to(torch.bfloat16)
            s_step = (quat_mul(r_bf16.float(), s_pol.float()) * bs).to(torch.bfloat16)
            s_pol = bf16_fma_spinor_norm_polish(s_step)
    err_raw = float((s_raw.float().norm(dim=-1) - 1.0).abs().max().item())
    err_pol = float((s_pol.float().norm(dim=-1) - 1.0).abs().max().item())
    return {
        "err_raw": err_raw,
        "err_polished": err_pol,
        "loops": float(loops),
        "n_spinors": float(n_spinors),
        "passed": 1.0 if (err_raw > 0.25 and err_pol < 0.015) else 0.0,
    }


def self_correcting_bf16_inv_sqrt(
    a_spd: Tensor,
    steps: int = 4,
    eps: float = 1e-12,
) -> Tensor:
    """BF16-safe self-correcting symmetric residual inverse-sqrt A^{-1/2} (G = Z^T A Z).

    Uses quintic inverse-root polynomial p(G) = (15 I - 10 G + 3 G^2) / 8 obeying
    64 - g*(15 - 10g + 3g^2)^2 = (1 - g)^3 * (64 - 33g + 9g^2) with exact re-anchored symmetry.
    """
    orig_dtype = a_spd.dtype
    af = a_spd.to(dtype=torch.float32)
    a_sym = 0.5 * (af + af.transpose(-1, -2))
    d = int(a_sym.shape[-1])
    eye_f32 = torch.eye(d, dtype=torch.float32, device=a_sym.device)
    frob = torch.linalg.norm(a_sym, ord="fro", dim=(-2, -1)).clamp_min(eps)
    inf_ub = a_sym.abs().sum(dim=-1).max(dim=-1).values.clamp_min(eps)
    safe_ub = torch.minimum(inf_ub, frob)
    # 4-step deterministic SVD-free power iteration for tight spectral scaling
    v0 = torch.linspace(0.5, 1.5, d, dtype=torch.float32, device=a_sym.device)
    v = (v0 / v0.norm().clamp_min(eps)).expand(*a_sym.shape[:-2], d).unsqueeze(-1)
    for _ in range(4):
        av = torch.matmul(a_sym, v)
        vn = torch.linalg.norm(av, dim=-2, keepdim=True).clamp_min(eps)
        v = av / vn
    lam_rayleigh = torch.matmul(v.transpose(-1, -2), torch.matmul(a_sym, v)).squeeze(-1).squeeze(-1)
    lam_est = torch.maximum(lam_rayleigh, frob / math.sqrt(max(float(d), 1.0)))
    alpha = torch.minimum(1.35 / lam_est.clamp_min(eps), 1.95 / safe_ub)
    alpha_view = alpha.unsqueeze(-1).unsqueeze(-1)

    a_bf = (alpha_view * a_sym).to(torch.bfloat16)
    z_bf = eye_f32.expand_as(a_sym).to(torch.bfloat16)
    for _ in range(max(1, int(steps))):
        g_res = torch.matmul(z_bf.transpose(-1, -2), torch.matmul(a_bf, z_bf)).to(torch.float32)
        g_sym = 0.5 * (g_res + g_res.transpose(-1, -2))
        p_g = (15.0 * eye_f32 - 10.0 * g_sym + 3.0 * torch.matmul(g_sym, g_sym)) * 0.125
        z_bf = torch.matmul(z_bf.to(torch.float32), p_g).to(torch.bfloat16)
    zf = z_bf.to(dtype=torch.float32)
    z_out = 0.5 * (zf + zf.transpose(-1, -2)) * torch.sqrt(alpha_view)
    return z_out.to(dtype=orig_dtype)


def polar_express_bf16(
    mat: Tensor,
    *,
    coeffs: Sequence[tuple[float, float, float]] = POLAR_EXPRESS_6STEP_COEFFS,
    mp_soft_floor: float = 0.0,
    safety_scale: float = 1.01,
    eps: float = 1e-7,
) -> Tensor:
    """6-step BF16 Polar Express Horner minimax polar factor with optional MP soft-polar floor."""
    orig_dtype = mat.dtype
    mf = mat.to(dtype=torch.float32)
    transposed = int(mf.shape[-2]) > int(mf.shape[-1])
    if transposed:
        mf = mf.transpose(-1, -2)
    m, n = int(mf.shape[-2]), int(mf.shape[-1])
    eye_f32 = torch.eye(m, dtype=torch.float32, device=mf.device)
    frob = torch.linalg.norm(mf, ord="fro", dim=(-2, -1), keepdim=True).clamp_min(eps)
    s_fac = max(1.0, float(safety_scale))
    mp_eta = max(0.0, float(mp_soft_floor))
    if mp_eta <= 0.0:
        xk = (mf / (s_fac * frob)).to(torch.bfloat16)
        for step_idx, (a_c, b_c, c_c) in enumerate(coeffs):
            # Per-step Amsel safety cushion (s_fac) prevents BF16 rounding overshoot across the polynomial shoulder;
            # intermediate matmuls accumulate in FP32 (matching BF16 Tensor Core MMA) before rounding xk to BF16.
            s = (1.0 / s_fac) if step_idx > 0 else 1.0
            a_e = float(a_c) * s
            b_e = float(b_c) * (s ** 3)
            c_e = float(c_c) * (s ** 5)
            xf = xk.to(dtype=torch.float32)
            yk = torch.matmul(xf, xf.transpose(-1, -2))
            hk = a_e * eye_f32 + torch.matmul(yk, b_e * eye_f32 + c_e * yk)
            xk = torch.matmul(hk, xf).to(torch.bfloat16)
    else:
        gamma = float(m) / max(float(n), 1.0)
        sigma_mp = mp_eta * 0.5 * (1.0 + math.sqrt(gamma)) * (frob / math.sqrt(max(float(m), 1.0)))
        c_norm = s_fac * torch.sqrt(frob * frob + float(m) * sigma_mp * sigma_mp).clamp_min(eps)
        xk = (mf / c_norm).to(torch.bfloat16)
        sk = ((sigma_mp / c_norm) * eye_f32).to(torch.bfloat16)
        for step_idx, (a_c, b_c, c_c) in enumerate(coeffs):
            s = (1.0 / s_fac) if step_idx > 0 else 1.0
            a_e = float(a_c) * s
            b_e = float(b_c) * (s ** 3)
            c_e = float(c_c) * (s ** 5)
            xf = xk.to(dtype=torch.float32)
            sf = sk.to(dtype=torch.float32)
            yk = torch.matmul(xf, xf.transpose(-1, -2)) + torch.matmul(sf, sf.transpose(-1, -2))
            hk = a_e * eye_f32 + torch.matmul(yk, b_e * eye_f32 + c_e * yk)
            xk = torch.matmul(hk, xf).to(torch.bfloat16)
            sk = torch.matmul(hk, sf).to(torch.bfloat16)
    if transposed:
        xk = xk.transpose(-1, -2)
    return xk.to(dtype=orig_dtype)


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
        use_polar_express: bool = False,
        stochastic_round_bf16: bool = False,
        philox_seed: int = 20261230,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            retraction=retraction,
            reproject_every=int(reproject_every),
            grad_scale=float(grad_scale),
            ns_steps=int(ns_steps),
            use_polar_express=bool(use_polar_express),
            stochastic_round_bf16=bool(stochastic_round_bf16),
            philox_seed=int(philox_seed),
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
            use_pe = bool(group.get("use_polar_express", False))
            sr_bf16 = bool(group.get("stochastic_round_bf16", False))
            philox_seed = int(group.get("philox_seed", 20261230))

            for p_idx, p in enumerate(group["params"]):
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
                    a_hat = zp_polar_express_packed(a_tan) if use_pe else zp_ns5_packed(a_tan, steps=ns_steps)
                    if retraction == "cayley":
                        w_new = cayley_retract_packed(a_hat, w_fp32, step_size=lr)
                    else:
                        step_mat = expm_paterson_stockmeyer_packed(a_hat, step_size=lr)
                        w_new = complex_mm_packed(step_mat, w_fp32)
                    if rep_every > 0 and (step_idx % rep_every == 0):
                        w_new = reproject_cubic_ns_packed(w_new, steps=2)
                    if sr_bf16 and p.dtype == torch.bfloat16:
                        p.data.copy_(philox_stochastic_round_bf16(w_new, seed=philox_seed, step=step_idx, offset=p_idx))
                    else:
                        p.data.copy_(w_new.to(dtype=p.dtype))
                else:
                    # Lightweight single-buffer momentum SGD fallback for non-unitary params
                    if len(state) == 0:
                        state["step"] = 0
                        state["momentum_fp16"] = torch.zeros_like(p, dtype=torch.float16)
                    step_idx = int(state["step"]) + 1
                    state["step"] = step_idx
                    b_fp32 = state["momentum_fp16"].to(dtype=torch.float32)
                    g_fp32 = g.to(dtype=torch.float32)
                    b_fp32.mul_(beta).add_(g_fp32, alpha=1.0 - beta)
                    state["momentum_fp16"].copy_(b_fp32.to(dtype=torch.float16))
                    if sr_bf16 and p.dtype == torch.bfloat16:
                        w_next = p.data.to(dtype=torch.float32) - lr * b_fp32
                        p.data.copy_(philox_stochastic_round_bf16(w_next, seed=philox_seed, step=step_idx, offset=p_idx))
                    else:
                        p.data.add_(b_fp32.to(dtype=p.dtype), alpha=-lr)
        return loss


__all__ = [
    "POLAR_EXPRESS_6STEP_COEFFS",
    "POLAR_EXPRESS_5STEP_COEFFS",
    "pack_to_dense_unitary",
    "packed_unitary_matmul",
    "complex_mm_packed",
    "complex_conj_t_packed",
    "tangent_project_packed",
    "zp_ns5_packed",
    "zp_polar_express_packed",
    "philox4x32_10_u32",
    "philox_stochastic_round_bf16",
    "bf16_fma_spinor_norm_polish",
    "audit_bf16_spinor_loop_polish",
    "self_correcting_bf16_inv_sqrt",
    "polar_express_bf16",
    "symmetric_ozaki_bf16_gram",
    "polar_express_step1_ozaki_bf16",
    "gram_free_lie_preconditioner_step",
    "pack_base3_6tap_10bit",
    "unpack_base3_6tap_10bit",
    "half_address_27_27_tables",
    "half_address_27_27_pack",
    "half_address_27_27_unpack",
    "half_address_27_27_roundtrip",
    "odd_ternary_deadzone_snap",
    "expm_paterson_stockmeyer_packed",
    "cayley_retract_packed",
    "reproject_cubic_ns_packed",
    "PackedUnitaryLinear",
    "SpinorMuon",
    "higham_coupled_ns_inv_sqrt",
    "mp2s_half_power_step",
    "start_frozen_regulated_adapter_step",
    "fp_resolvent_solve",
    "fp_resolvent_implicit_grad",
    "check_int8_int32_l1_overflow_guard",
    "offset_balanced_unsigned_ternary_gemm",
    "modular_right_inverse_mod_p",
    "certify_modular_right_inverse",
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


def symmetric_ozaki_bf16_gram(
    x: Tensor,
    *,
    include_ll: bool = False,
) -> Tensor:
    """Symmetric 2-GEMM BF16->FP32 Ozaki Gram split X^T X (Ootomo, Ozaki & Yokota 2024).

    Splits X = H + L in BF16 and accumulates H^T H + (H^T L + (H^T L)^T) directly in FP32
    so weak singular modes survive squaring without single-slice BF16 mantissa erasure.
    """
    xf = x.to(dtype=torch.float32)
    x_hi = xf.to(torch.bfloat16)
    x_lo = (xf - x_hi.to(torch.float32)).to(torch.bfloat16)
    x_hi_f = x_hi.to(torch.float32)
    x_lo_f = x_lo.to(torch.float32)
    g_hh = torch.matmul(x_hi_f.transpose(-1, -2), x_hi_f)
    g_hl = torch.matmul(x_hi_f.transpose(-1, -2), x_lo_f)
    g_out = g_hh + (g_hl + g_hl.transpose(-1, -2))
    if include_ll:
        g_out = g_out + torch.matmul(x_lo_f.transpose(-1, -2), x_lo_f)
    return g_out


def polar_express_step1_ozaki_bf16(
    x: Tensor,
    *,
    mp_soft_floor: float = 0.0,
    coeffs: Sequence[tuple[float, float, float]] = POLAR_EXPRESS_5STEP_COEFFS,
    safety_scale: float = 1.01,
    eps: float = 1e-12,
) -> Tensor:
    """Step-1 Ozaki split + Steps 2-5 BF16 Polar Express polar sign iteration.

    Preserves weak singular modes down to sigma_min ~= 0.01 in Step 1 via FP32-accumulated
    symmetric 2-GEMM Ozaki splitting, then runs fast pure-BF16 iterates on remaining steps.
    """
    orig_dtype = x.dtype
    xf = x.to(dtype=torch.float32)
    transposed = int(xf.shape[-2]) > int(xf.shape[-1])
    if transposed:
        xf = xf.transpose(-1, -2)
    m, d = int(xf.shape[-2]), int(xf.shape[-1])
    s_fac = max(1.0, float(safety_scale))
    frob = torch.linalg.norm(xf, ord="fro", dim=(-2, -1), keepdim=True).clamp_min(eps)
    mp_eta = max(0.0, float(mp_soft_floor))
    if mp_eta > 0.0:
        gamma = float(m) / max(float(d), 1.0)
        sigma_mp = mp_eta * 0.5 * (1.0 + math.sqrt(gamma)) * (frob / math.sqrt(max(float(d), 1.0)))
        denom = s_fac * torch.sqrt(frob * frob + float(d) * sigma_mp * sigma_mp).clamp_min(eps)
        x_cur = xf / denom
    else:
        x_cur = xf / (s_fac * frob)
    eye_d = torch.eye(d, dtype=torch.float32, device=x_cur.device)
    for step_idx, (a_c, b_c, c_c) in enumerate(coeffs):
        if step_idx == 0:
            a_m = symmetric_ozaki_bf16_gram(x_cur)
            if mp_eta > 0.0:
                reg = (sigma_mp / denom).squeeze(-1).squeeze(-1)
                a_m = a_m + (reg * reg).unsqueeze(-1).unsqueeze(-1) * eye_d
            a2_m = torch.matmul(a_m, a_m)
            poly = float(a_c) * eye_d + float(b_c) * a_m + float(c_c) * a2_m
            x_cur = torch.matmul(x_cur, poly)
        else:
            xb = x_cur.to(torch.bfloat16)
            a_m = torch.matmul(xb.transpose(-1, -2), xb).to(torch.float32)
            a2_m = torch.matmul(a_m.to(torch.bfloat16), a_m.to(torch.bfloat16)).to(torch.float32)
            poly = float(a_c) * eye_d + float(b_c) * a_m + float(c_c) * a2_m
            x_cur = torch.matmul(xb.to(torch.float32), poly).to(torch.bfloat16).to(torch.float32)
    out = x_cur.transpose(-1, -2) if transposed else x_cur
    return out.to(dtype=orig_dtype)


def gram_free_lie_preconditioner_step(
    p_mat: Tensor,
    x_stream: Tensor,
    lr: float = 0.35,
    *,
    quantize_bf16: bool = True,
) -> Tensor:
    """Gram-free pre-whitened PSGD Lie-group preconditioner step (zero C_ema / L_ema).

    Whitens FIRST (x_tilde = x_stream @ p_mat) before forming the residual Gram matrix,
    preventing raw X^T X condition-number squaring, then applies a norm-guarded multiplicative
    Lie-group update P <- P (I - step_p * G_res).
    """
    pf = p_mat.to(dtype=torch.float32)
    xf = x_stream.to(dtype=torch.float32)
    n_samp = max(int(xf.shape[-2]), 1)
    m_dim = int(pf.shape[-1])
    eye = torch.eye(m_dim, dtype=torch.float32, device=pf.device)
    x_tilde = torch.matmul(xf, pf)
    g_res = torch.matmul(x_tilde.transpose(-1, -2), x_tilde) / float(n_samp) - eye
    gnorm = torch.linalg.norm(g_res, ord=2, dim=(-2, -1))
    step_p = float(lr) / (gnorm + 1.0)
    step_p = step_p.unsqueeze(-1).unsqueeze(-1)
    p_next = torch.matmul(pf, eye - step_p * g_res)
    if quantize_bf16:
        return p_next.to(torch.bfloat16).to(dtype=p_mat.dtype)
    return p_next.to(dtype=p_mat.dtype)


_HALF_ADDR_27_CACHE: Dict[Tuple[str, Optional[int]], Tuple[Tensor, Tensor]] = {}


def half_address_27_27_tables(device: torch.device | str) -> Tuple[Tensor, Tensor]:
    """Return cached per-device (pow3_i32, lut27_i32) tables for 27+27 base-3 split decoding."""
    dev = torch.device(device)
    key = (dev.type, dev.index)
    hit = _HALF_ADDR_27_CACHE.get(key)
    if hit is not None:
        return hit
    pow3 = torch.tensor([1, 3, 9], dtype=torch.int32, device=dev)
    idx27 = torch.arange(27, dtype=torch.int32, device=dev)
    lut27 = torch.stack([(idx27 % 3) - 1, ((idx27 // 3) % 3) - 1, ((idx27 // 9) % 3) - 1], dim=-1)
    _HALF_ADDR_27_CACHE[key] = (pow3, lut27)
    return pow3, lut27


def half_address_27_27_pack(trits_6: Tensor) -> Tensor:
    """Device-native 6-tap base-3 -> 10-bit code (lo + 27 * hi) with zero host syncs."""
    pow3, _ = half_address_27_27_tables(trits_6.device)
    t = (trits_6 + 1).clamp(0, 2).to(torch.int32)
    lo = (t[..., :3] * pow3).sum(dim=-1)
    hi = (t[..., 3:] * pow3).sum(dim=-1)
    return (lo + 27 * hi).to(torch.int32)


def half_address_27_27_unpack(codes: Tensor) -> Tensor:
    """Device-native 10-bit code -> 6 ternary taps via cached 27+27 split LUT (zero host syncs)."""
    _, lut27 = half_address_27_27_tables(codes.device)
    c = codes.to(torch.int64).clamp(0, 728)
    return torch.cat([lut27[c % 27], lut27[c // 27]], dim=-1)


def half_address_27_27_roundtrip(trits_6: Tensor) -> Tuple[Tensor, Tensor]:
    """Device-native 6-tap base-3 -> 10-bit -> 27+27 split LUT roundtrip (cached LUTs, zero .cpu())."""
    packed = half_address_27_27_pack(trits_6)
    rec = half_address_27_27_unpack(packed)
    return packed, rec


def pack_base3_6tap_10bit(deltas: Tensor, *, validate: bool = True) -> Tensor:
    """Losslessly pack 6 ternary synaptic deltas in {-1, 0, +1} into a 10-bit base-3 integer (< 729)."""
    d_i = deltas.to(dtype=torch.int64)
    if int(d_i.shape[-1]) != 6:
        raise ValueError(f"Expected trailing dimension 6 for base-3 packing, got {tuple(d_i.shape)}")
    if validate and bool(((d_i < -1) | (d_i > 1)).any().item()):
        raise ValueError("Ternary deltas must lie strictly in {-1, 0, +1}")
    pow3, _ = half_address_27_27_tables(d_i.device)
    p3 = pow3.to(dtype=torch.int64)
    t = d_i + 1
    lo = (t[..., :3] * p3).sum(dim=-1)
    hi = (t[..., 3:] * p3).sum(dim=-1)
    return lo + 27 * hi


def unpack_base3_6tap_10bit(codes: Tensor, *, validate: bool = True) -> Tensor:
    """Inverse of pack_base3_6tap_10bit recovering exact 6-tap ternary deltas via cached 27+27 LUT."""
    c_i = codes.to(dtype=torch.int64)
    if validate and bool(((c_i < 0) | (c_i >= 729)).any().item()):
        raise ValueError("Base-3 6-tap codes must lie in [0, 728]")
    _, lut27 = half_address_27_27_tables(c_i.device)
    lut64 = lut27.to(dtype=torch.int64)
    return torch.cat([lut64[c_i % 27], lut64[c_i // 27]], dim=-1)


def odd_ternary_deadzone_snap(delta: Tensor, tau: float) -> Tensor:
    """Odd-antisymmetric ternary dead-zone snap: +1 (d >= tau), -1 (d <= -tau), 0 (|d| < tau)."""
    t = float(tau)
    if t <= 0.0:
        raise ValueError(f"Dead-zone threshold tau must be > 0, got {tau}")
    pos = torch.ones_like(delta)
    neg = -pos
    zero = torch.zeros_like(delta)
    return torch.where(delta >= t, pos, torch.where(delta <= -t, neg, zero))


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
    use_bf16_polar_express: bool = False,
    use_step1_ozaki: bool = False,
    mp_soft_floor: float = 0.0,
    stochastic_round_bf16: bool = False,
    philox_seed: int = 20261230,
    philox_step: int = 0,
) -> Tensor:
    """Clean-room MP-2S(p=1/2) whitened matrix-polar step with Moonlight RMS scaling c_rms=0.45.

    Applies Soft-Stiefel orthogonality regularization strictly when is_wq=True.
    Optionally uses BF16 self-correcting symmetric residual inverse-sqrt, 6-step
    Polar Express Horner minimax coefficients (or Step-1 Ozaki split + BF16 Steps 2-5
    when use_step1_ozaki=True) with Marchenko-Pastur soft-polar noise floor, and
    unbiased Philox-4x32-10 stochastic rounding.
    """
    orig_dtype = w.dtype
    if use_bf16_polar_express:
        wf = w.to(dtype=torch.float32)
        gf = grad.to(dtype=torch.float32)
        d_out, d_in = int(wf.shape[-2]), int(wf.shape[-1])
        c_cov = (gf @ gf.transpose(-1, -2)) / max(float(d_in), 1.0) + float(damp) * torch.eye(
            d_out, dtype=torch.float32, device=wf.device
        )
        l_cov = (gf.transpose(-1, -2) @ gf) / max(float(d_out), 1.0) + float(damp) * torch.eye(
            d_in, dtype=torch.float32, device=wf.device
        )
        bf_steps = min(max(int(ns_steps), 1), 6)
        p_l = self_correcting_bf16_inv_sqrt(c_cov, steps=bf_steps)
        p_r = self_correcting_bf16_inv_sqrt(l_cov, steps=bf_steps)
        m_wh = (p_l.to(torch.bfloat16) @ gf.to(torch.bfloat16) @ p_r.to(torch.bfloat16)).float()
        if use_step1_ozaki:
            x = polar_express_step1_ozaki_bf16(m_wh, mp_soft_floor=mp_soft_floor).float()
        else:
            x = polar_express_bf16(m_wh, mp_soft_floor=mp_soft_floor).float()
        u_pol = p_l @ x @ p_r
        u_rms = torch.sqrt((u_pol * u_pol).mean()).clamp_min(1e-12)
        step_mat = (u_pol / u_rms) * float(c_rms)
        w_next = wf - float(lr) * step_mat
        if is_wq and float(soft_stiefel_wq) > 0.0:
            eye_in = torch.eye(d_in, dtype=torch.float32, device=wf.device)
            stiefel_grad = w_next @ (w_next.transpose(-1, -2) @ w_next - eye_in)
            w_next = w_next - float(lr) * float(soft_stiefel_wq) * stiefel_grad
        if stochastic_round_bf16:
            return philox_stochastic_round_bf16(w_next, seed=philox_seed, step=philox_step)
        return w_next.to(dtype=orig_dtype)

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
    if stochastic_round_bf16:
        return philox_stochastic_round_bf16(w_next, seed=philox_seed, step=philox_step)
    return w_next.to(dtype=orig_dtype)


def start_frozen_regulated_adapter_step(
    core_update: Tensor,
    counterterm: Tensor,
    *,
    eta: float = 1e-6,
    transport_fn: Optional[Callable[[Tensor, float], Tensor]] = None,
) -> Dict[str, Tensor]:
    """Start-Frozen regulated-adapter parity guard.

    Ensures counterterm subtractions share the exact regulated transport T_eta used on the
    plastic core update so no phantom -C unlearning drift leaks through.
    """
    e = float(eta)
    t_fn = (lambda z, eps: z / (1.0 + float(eps))) if transport_fn is None else transport_fn
    if e == 0.0:
        reg_u = t_fn(core_update, 0.0)
        return {
            "regulated_update": reg_u,
            "unregulated_update": reg_u,
            "target_t0": reg_u,
            "phantom_drift": torch.zeros_like(reg_u),
        }
    scaled_c = counterterm / e
    regulated_diff = t_fn(scaled_c + core_update, e) - t_fn(scaled_c, e)
    unregulated_diff = t_fn(scaled_c + core_update, e) - t_fn(scaled_c, 0.0)
    target_t0 = t_fn(core_update, 0.0)
    return {
        "regulated_update": regulated_diff,
        "unregulated_update": unregulated_diff,
        "target_t0": target_t0,
        "phantom_drift": unregulated_diff - target_t0,
    }


def fp_resolvent_solve(a_mat: Tensor, *, cube_zero: bool = False) -> Tensor:
    """Compute resolvent Y = (I + A)^{-1}, or exact I - A + A^2 when cube_zero=True (A^3 = 0)."""
    d = int(a_mat.shape[-1])
    eye = torch.eye(d, dtype=a_mat.dtype, device=a_mat.device).expand_as(a_mat)
    if cube_zero:
        return eye - a_mat + torch.matmul(a_mat, a_mat)
    return torch.linalg.solve(eye + a_mat, eye)


def fp_resolvent_implicit_grad(y_resolvent: Tensor, da: Tensor) -> Tensor:
    """h^2 != 0-tolerant two-sided implicit fixed-point gradient: dy = -y @ da @ y."""
    return -torch.matmul(torch.matmul(y_resolvent, da), y_resolvent)


def check_int8_int32_l1_overflow_guard(
    w_int: Tensor,
    *,
    x_max: int = 256,
    bias_max: int = 256,
    max_macs: int = 16384,
    strict: bool = False,
) -> Dict[str, object]:
    """Pre-accumulation INT8 -> INT32 L1 overflow guard (16,384 MACs before flush)."""
    int32_max = (1 << 31) - 1
    w_abs = w_int.to(dtype=torch.int64).abs()
    col_l1 = w_abs.sum(dim=-1)
    max_row_l1 = int(col_l1.max().item()) if col_l1.numel() > 0 else 0
    max_mac_bound = int(bias_max) + max_row_l1 * int(x_max)
    worst_16k_bound = int(bias_max) + int(max_macs) * 128 * int(x_max)
    safe = (max_mac_bound < int32_max) and (worst_16k_bound < int32_max)
    if strict and not safe:
        raise OverflowError(
            f"INT32 L1 overflow guard failed: bound={max_mac_bound}, worst_16k={worst_16k_bound}, max={int32_max}"
        )
    return {
        "safe": safe,
        "max_row_l1": max_row_l1,
        "max_mac_bound": max_mac_bound,
        "worst_16k_bound": worst_16k_bound,
        "int32_max": int32_max,
    }


def offset_balanced_unsigned_ternary_gemm(
    w_ternary: Tensor,
    x_int: Tensor,
    *,
    slice_cols: int = 36,
) -> Tensor:
    """Offset-balanced unsigned {0, 1, 2} ternary GEMM with <=36-column suffix-checkpoint fold."""
    w_i = w_ternary.to(dtype=torch.int64)
    x_i = x_int.to(dtype=torch.int64)
    cols = int(w_i.shape[-1])
    step = max(1, min(36, int(slice_cols)))
    w_u = w_i + 1
    if x_i.ndim == 1:
        acc = torch.zeros((w_i.shape[0],), dtype=torch.int64, device=w_i.device)
        x_sum = torch.zeros((), dtype=torch.int64, device=w_i.device)
        for end in range(cols, 0, -step):
            start = max(0, end - step)
            acc = acc + torch.matmul(w_u[:, start:end], x_i[start:end])
            x_sum = x_sum + x_i[start:end].sum()
        return acc - x_sum
    acc = torch.zeros((w_i.shape[0], x_i.shape[1]), dtype=torch.int64, device=w_i.device)
    x_sum = torch.zeros((1, x_i.shape[1]), dtype=torch.int64, device=w_i.device)
    for end in range(cols, 0, -step):
        start = max(0, end - step)
        acc = acc + torch.matmul(w_u[:, start:end], x_i[start:end, :])
        x_sum = x_sum + x_i[start:end, :].sum(dim=0, keepdim=True)
    return acc - x_sum


def _to_int_matrix(mat: Tensor | Sequence[Sequence[int]]) -> List[List[int]]:
    if isinstance(mat, Tensor):
        return [[int(v) for v in row] for row in mat.detach().cpu().to(dtype=torch.int64).tolist()]
    return [[int(v) for v in row] for row in mat]


def modular_right_inverse_mod_p(
    a_mat: Tensor | Sequence[Sequence[int]],
    p: int = 257,
) -> List[List[int]]:
    """Compute right inverse B (n x m) with A @ B == I_m (mod p) via pure integer Gauss-Jordan."""
    p_mod = int(p)
    if p_mod < 2:
        raise ValueError(f"Modulus p must be >= 2, got {p}")
    a_rows = _to_int_matrix(a_mat)
    m = len(a_rows)
    if m == 0:
        return []
    n = len(a_rows[0])
    if n < m or any(len(r) != n for r in a_rows):
        raise ValueError(f"Expected rectangular m x n matrix with m <= n, got {m} x {n}")
    # Work on A^T (n x m) or row-reduce A directly by finding m pivot columns
    a_red = [[x % p_mod for x in row] for row in a_rows]
    aug = [a_red[i] + [1 if i == j else 0 for j in range(m)] for i in range(m)]
    piv_cols: List[int] = []
    used_cols: set[int] = set()
    for r_i in range(m):
        piv_c: Optional[int] = None
        piv_r: Optional[int] = None
        for c in range(n):
            if c in used_cols:
                continue
            for rr in range(r_i, m):
                val = aug[rr][c]
                if val != 0 and math.gcd(val, p_mod) == 1:
                    piv_c = c
                    piv_r = rr
                    break
            if piv_c is not None:
                break
        if piv_c is None or piv_r is None:
            raise ValueError(f"Matrix is not full row rank modulo {p_mod}")
        aug[r_i], aug[piv_r] = aug[piv_r], aug[r_i]
        inv_p = pow(aug[r_i][piv_c], -1, p_mod)
        aug[r_i] = [(v * inv_p) % p_mod for v in aug[r_i]]
        for rr in range(m):
            if rr != r_i and aug[rr][piv_c] != 0:
                fac = aug[rr][piv_c]
                aug[rr] = [(aug[rr][c] - fac * aug[r_i][c]) % p_mod for c in range(n + m)]
        piv_cols.append(piv_c)
        used_cols.add(piv_c)
    b_out = [[0 for _ in range(m)] for _ in range(n)]
    for i, c in enumerate(piv_cols):
        for j in range(m):
            b_out[c][j] = aug[i][n + j]
    return b_out


def certify_modular_right_inverse(
    a_mat: Tensor | Sequence[Sequence[int]],
    b_mat: Optional[Tensor | Sequence[Sequence[int]]] = None,
    p: int = 257,
) -> Dict[str, object]:
    """Base-2^32 packed integer modular right-inverse rank certificate (0 FP64 SVD).

    Verifies A' B' == I_m + p Q row-by-row over exact Python integers with zero-carry
    limb guard n * (p - 1)^2 < 2^32.
    """
    p_mod = int(p)
    base_l0 = 1 << 32
    a_rows = _to_int_matrix(a_mat)
    m = len(a_rows)
    n = len(a_rows[0]) if m > 0 else 0
    if m == 0 or n < m or any(len(r) != n for r in a_rows):
        return {
            "certified": False,
            "m": m,
            "n": n,
            "p": p_mod,
            "base": base_l0,
            "zero_carry_safe": False,
            "b_mod_p": [],
            "b_packed": [],
            "lhs_rows": [],
            "rhs_rows": [],
        }
    a_red = [[x % p_mod for x in row] for row in a_rows]
    if b_mat is None:
        b_red = modular_right_inverse_mod_p(a_red, p=p_mod)
    else:
        b_raw = _to_int_matrix(b_mat)
        if len(b_raw) != n or any(len(r) != m for r in b_raw):
            return {
                "certified": False,
                "m": m,
                "n": n,
                "p": p_mod,
                "base": base_l0,
                "zero_carry_safe": False,
                "b_mod_p": [],
                "b_packed": [],
                "lhs_rows": [],
                "rhs_rows": [],
            }
        b_red = [[x % p_mod for x in row] for row in b_raw]
    zero_carry_safe = (n * (p_mod - 1) * (p_mod - 1)) < base_l0
    b_pack = [sum(b_red[k][j] * (base_l0 ** j) for j in range(m)) for k in range(n)]
    lhs_rows: List[int] = []
    rhs_rows: List[int] = []
    all_ok = zero_carry_safe
    for i in range(m):
        lhs = sum(a_red[i][k] * b_pack[k] for k in range(n))
        q_row: List[int] = []
        for j in range(m):
            dot_ij = sum(a_red[i][k] * b_red[k][j] for k in range(n))
            target = 1 if i == j else 0
            diff = dot_ij - target
            if diff < 0 or (diff % p_mod) != 0:
                all_ok = False
            q_row.append(diff // p_mod)
        rhs = (base_l0 ** i) + p_mod * sum(q_row[j] * (base_l0 ** j) for j in range(m))
        lhs_rows.append(lhs)
        rhs_rows.append(rhs)
        if lhs != rhs:
            all_ok = False
    return {
        "certified": all_ok,
        "m": m,
        "n": n,
        "p": p_mod,
        "base": base_l0,
        "zero_carry_safe": zero_carry_safe,
        "b_mod_p": b_red,
        "b_packed": b_pack,
        "lhs_rows": lhs_rows,
        "rhs_rows": rhs_rows,
    }
