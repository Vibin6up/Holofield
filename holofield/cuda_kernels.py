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
"""Portable launcher & SM_86 ptxas zero-spill auditor for Holofield SU(2) CUDA kernels.

Dispatches to the fused SMEM-resident float4 zero-SFU CUDA extension on CUDA float32
tensors (N_max <= 64) and falls back cleanly to exact pure-PyTorch reference math on
CPU-only environments (e.g., CUDA_VISIBLE_DEVICES="").
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import Tensor

from holofield.spinor_math import (
    baoab_step_su2,
    cayley_fiber_rotor,
    cayley_su2,
    diwd_quadrature_step_su2,
    glial_unit_ball_project,
    quat_conj,
    quat_im,
    quat_mul,
    wk_stiffening_factor,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CUDA_SRC = Path(__file__).resolve().parent / "cuda" / "su2_cayley_kernel.cu"

_EXT_CACHE: Dict[str, object] = {"tried": False, "ext": None, "err": ""}


def _find_nvcc() -> str | None:
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13/bin/nvcc"):
        if os.path.exists(cand):
            return cand
    return None


def _load_cuda_ext(device: torch.device | str | int | None = None):
    if not torch.cuda.is_available():
        _EXT_CACHE["tried"] = True
        _EXT_CACHE["err"] = "CUDA not available"
        return None
    if device is None:
        maj, min_ = torch.cuda.get_device_capability()
    else:
        maj, min_ = torch.cuda.get_device_capability(device)
    arch = f"sm_{maj}{min_}"
    cache_key = f"ext_{arch}"
    if cache_key in _EXT_CACHE:
        return _EXT_CACHE[cache_key]
    _EXT_CACHE["tried"] = True
    nvcc = _find_nvcc()
    if nvcc is None:
        _EXT_CACHE["err"] = "nvcc not found"
        return None
    try:
        build_dir = REPO_ROOT / ".holofield_state" / "cuda_build"
        build_dir.mkdir(parents=True, exist_ok=True)
        so_path = build_dir / f"libholofield_v43_q10_{arch}.so"
        src_mtime = CUDA_SRC.stat().st_mtime
        if not so_path.exists() or so_path.stat().st_mtime < src_mtime:
            cmd = [
                nvcc,
                "--shared",
                "-Xcompiler",
                "-fPIC",
                "-O3",
                f"-arch={arch}",
                "--ptxas-options=-v",
                "-DHOLOFIELD_STANDALONE_CUBIN",
                str(CUDA_SRC),
                "-o",
                str(so_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not so_path.exists():
                _EXT_CACHE["err"] = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-800:]
                _EXT_CACHE[cache_key] = None
                return None

        lib = ctypes.CDLL(str(so_path))
        lib.launch_su2_cayley_fused.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_su2_cayley_fused.restype = ctypes.c_int

        lib.launch_su2_ghrr_bind_decay.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.launch_su2_ghrr_bind_decay.restype = ctypes.c_int

        lib.launch_su2_adaptive_clear_flags.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_su2_adaptive_clear_flags.restype = ctypes.c_int

        lib.launch_su2_adaptive_tick.argtypes = [
            ctypes.c_void_p,  # s_buf
            ctypes.c_void_p,  # v_buf
            ctypes.c_void_p,  # anc_buf
            ctypes.c_void_p,  # src_idx
            ctypes.c_void_p,  # j_sparse
            ctypes.c_void_p,  # active_mask
            ctypes.c_void_p,  # omega_z
            ctypes.c_void_p,  # d_halt_flags
            ctypes.c_void_p,  # d_exec_steps
            ctypes.c_int,     # B
            ctypes.c_int,     # n_max
            ctypes.c_int,     # fan_in
            ctypes.c_int,     # tick_idx
            ctypes.c_float,   # dt
            ctypes.c_float,   # gamma
            ctypes.c_float,   # lambda_anc
            ctypes.c_float,   # j_scale
            ctypes.c_float,   # wk_kappa
            ctypes.c_float,   # fp_tol
            ctypes.c_float,   # baoab_mu
            ctypes.c_float,   # baoab_fric
            ctypes.c_float,   # baoab_coriolis
            ctypes.c_int,     # use_glial
            ctypes.c_int,     # use_baoab
            ctypes.c_int,     # include_fiber
            ctypes.c_void_p,  # stream
        ]
        lib.launch_su2_adaptive_tick.restype = ctypes.c_int

        lib.launch_su2_adaptive_fused.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_su2_adaptive_fused.restype = ctypes.c_int

        lib.launch_su2_diwd_quadrature.argtypes = [
            ctypes.c_void_p,  # state_in
            ctypes.c_void_p,  # anchor_in
            ctypes.c_void_p,  # bus_apical_in
            ctypes.c_void_p,  # src_idx
            ctypes.c_void_p,  # j_sparse
            ctypes.c_void_p,  # active_mask
            ctypes.c_void_p,  # omega_z
            ctypes.c_void_p,  # eta_bus
            ctypes.c_void_p,  # state_out
            ctypes.c_int,     # B
            ctypes.c_int,     # n_max
            ctypes.c_int,     # fan_in
            ctypes.c_int,     # steps
            ctypes.c_float,   # dt
            ctypes.c_float,   # gamma
            ctypes.c_float,   # lambda_anc
            ctypes.c_float,   # j_scale
            ctypes.c_float,   # g_winfree
            ctypes.c_float,   # g_bac
            ctypes.c_float,   # d_base
            ctypes.c_float,   # wk_kappa
            ctypes.c_float,   # gaba_b_shunt
            ctypes.c_float,   # omega_bar
            ctypes.c_float,   # prime_arch_gain
            ctypes.c_float,   # dm_gain
            ctypes.c_float,   # phi4_kappa
            ctypes.c_float,   # phi4_alpha
            ctypes.c_float,   # phi_max
            ctypes.c_float,   # gamma_ahp
            ctypes.c_int,     # post_burst
            ctypes.c_int,     # include_fiber
            ctypes.c_int,     # sc_popout
            ctypes.c_void_p,  # stream
        ]
        lib.launch_su2_diwd_quadrature.restype = ctypes.c_int

        _EXT_CACHE["ext"] = lib
        _EXT_CACHE[cache_key] = lib
        return lib
    except Exception as exc:
        _EXT_CACHE["err"] = str(exc)
        _EXT_CACHE[cache_key] = None
        return None


def compile_and_audit_sm86_kernels(arch: str = "sm_86") -> Dict[str, object]:
    """Compile standalone .cubin with ptxas -v and verify 0 bytes spill stores/loads."""
    nvcc = _find_nvcc()
    if nvcc is None:
        return {"available": False, "reason": "nvcc not found", "kernels": {}}
    with tempfile.TemporaryDirectory() as tmp:
        cubin = Path(tmp) / "holofield_su2.cubin"
        cmd = [
            nvcc,
            "-cubin",
            f"-arch={arch}",
            "-O3",
            "--ptxas-options=-v",
            "-DHOLOFIELD_STANDALONE_CUBIN",
            str(CUDA_SRC),
            "-o",
            str(cubin),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        log = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0 or not cubin.exists():
            return {
                "available": True,
                "compiled": False,
                "arch": arch,
                "reason": log.strip()[-800:],
                "kernels": {},
            }
        kernels: Dict[str, Dict[str, int]] = {}
        current_name = ""
        for line in log.splitlines():
            m_fn = re.search(r"Compiling entry function '([^']+)'", line)
            if m_fn:
                current_name = m_fn.group(1)
                kernels.setdefault(
                    current_name,
                    {
                        "registers": 0,
                        "smem_bytes": 0,
                        "stack_bytes": 0,
                        "spill_stores_bytes": 0,
                        "spill_loads_bytes": 0,
                    },
                )
            if not current_name:
                continue
            m_reg = re.search(r"Used\s+(\d+)\s+registers", line)
            if m_reg:
                kernels[current_name]["registers"] = int(m_reg.group(1))
            m_smem = re.search(r"(\d+)\s+bytes smem", line)
            if m_smem:
                kernels[current_name]["smem_bytes"] = int(m_smem.group(1))
            m_stack = re.search(r"(\d+)\s+bytes\s+stack\s+frame", line)
            if m_stack:
                kernels[current_name]["stack_bytes"] = int(m_stack.group(1))
            m_spill = re.search(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", line)
            if m_spill:
                kernels[current_name]["spill_stores_bytes"] = int(m_spill.group(1))
                kernels[current_name]["spill_loads_bytes"] = int(m_spill.group(2))
        zero_spill = bool(kernels) and all(
            k["spill_stores_bytes"] == 0 and k["spill_loads_bytes"] == 0 for k in kernels.values()
        )
        zero_stack = bool(kernels) and all(k["stack_bytes"] == 0 for k in kernels.values())

        diwd_zero_sfu = True
        diwd_banned_sfu: List[str] = []
        cuobjdump = shutil.which("cuobjdump")
        if cuobjdump is None:
            for cand in ("/usr/local/cuda/bin/cuobjdump", "/usr/local/cuda-13/bin/cuobjdump"):
                if os.path.exists(cand):
                    cuobjdump = cand
                    break
        if cuobjdump is not None:
            s_proc = subprocess.run([cuobjdump, "-sass", str(cubin)], capture_output=True, text=True, check=False)
            if s_proc.returncode == 0:
                in_diwd = False
                for sline in (s_proc.stdout or "").splitlines():
                    if "Function :" in sline:
                        in_diwd = "su2_diwd_quadrature_kernel" in sline
                        continue
                    if in_diwd:
                        for op in ("MUFU.SIN", "MUFU.COS", "MUFU.EX2", "MUFU.LG2", "MUFU.SQRT", "MUFU.RSQ"):
                            if op in sline:
                                diwd_banned_sfu.append(op)
                diwd_zero_sfu = len(diwd_banned_sfu) == 0

        return {
            "available": True,
            "compiled": True,
            "arch": arch,
            "cubin_bytes": cubin.stat().st_size,
            "zero_spill": zero_spill,
            "zero_stack": zero_stack,
            "diwd_zero_sfu": diwd_zero_sfu,
            "diwd_banned_sfu": diwd_banned_sfu,
            "kernels": kernels,
        }


def _su2_cayley_fused_ref(
    state: Tensor,
    anchor: Tensor,
    src_idx: Tensor,
    j_sparse: Tensor,
    active_mask: Tensor,
    omega_z: Tensor,
    steps: int,
    dt: float,
    gamma: float,
    lambda_anc: float,
    j_scale: float = 1.0,
    include_fiber: bool = True,
) -> Tensor:
    q = state.clone()
    j_eff = (j_sparse * j_scale) * active_mask[src_idx]
    fib_r = cayley_fiber_rotor((0.5 * dt) * omega_z) if include_fiber else None
    for _ in range(steps):
        gathered = q[:, src_idx, :]  # (B, N, F, 4)
        h_rec = (gathered * j_eff.unsqueeze(0).unsqueeze(-1)).sum(dim=-2)
        h_tot = h_rec + lambda_anc * anchor
        torque = quat_im(quat_mul(h_tot, quat_conj(q)))
        w = (0.5 * dt * gamma) * torque
        q = quat_mul(cayley_su2(w), q)
        if fib_r is not None:
            q = quat_mul(q, fib_r.unsqueeze(0))
    # Zero-SFU, zero-division FMA unit-sphere Newton polisher (unit carriers only)
    q2 = (q * q).sum(dim=-1, keepdim=True)
    q = q * torch.add(1.5, q2, alpha=-0.5)
    return q


def _su2_ghrr_bind_decay_ref(
    field: Tensor,
    role: Tensor,
    packet: Tensor,
    gain: float,
    decay: float,
) -> Tensor:
    bound = quat_mul(role.unsqueeze(0), packet)
    return (field + gain * bound) * decay


def su2_cayley_fused_loops(
    state: Tensor,
    anchor: Tensor,
    src_idx: Tensor,
    j_sparse: Tensor,
    active_mask: Tensor,
    omega_z: Tensor,
    steps: int,
    dt: float,
    gamma: float,
    lambda_anc: float,
    j_scale: float = 1.0,
    include_fiber: bool = True,
    force_ref: bool = False,
) -> Tensor:
    """Run K fused zero-SFU SU(2) Cayley-Kuramoto-Lohe loops on CUDA SM_86 or PyTorch ref."""
    if (
        not force_ref
        and state.is_cuda
        and state.dtype == torch.float32
        and state.dim() == 3
        and state.shape[2] == 4
        and state.shape[1] <= 64
    ):
        ext = _load_cuda_ext(state.device)
        if ext is not None:
            s_c = state.contiguous()
            a_c = anchor.contiguous()
            src_c = src_idx.to(dtype=torch.int64).contiguous()
            j_c = j_sparse.to(dtype=torch.float32).contiguous()
            act_c = active_mask.to(dtype=torch.float32).contiguous()
            om_c = omega_z.to(dtype=torch.float32).contiguous()
            out = torch.empty_like(s_c)
            with torch.cuda.device_of(s_c):
                stream = torch.cuda.current_stream(s_c.device).cuda_stream
                rc = ext.launch_su2_cayley_fused(
                    s_c.data_ptr(),
                    a_c.data_ptr(),
                    src_c.data_ptr(),
                    j_c.data_ptr(),
                    act_c.data_ptr(),
                    om_c.data_ptr(),
                    out.data_ptr(),
                    int(s_c.shape[0]),
                    int(s_c.shape[1]),
                    int(src_c.shape[1]),
                    int(steps),
                    float(dt),
                    float(gamma),
                    float(lambda_anc),
                    float(j_scale),
                    1 if include_fiber else 0,
                    ctypes.c_void_p(stream),
                )
            if rc != 0:
                raise RuntimeError(f"launch_su2_cayley_fused failed with CUDA error {rc}")
            return out
    return _su2_cayley_fused_ref(
        state, anchor, src_idx, j_sparse, active_mask, omega_z,
        steps, dt, gamma, lambda_anc, j_scale, include_fiber,
    )


def su2_ghrr_bind_decay(
    field: Tensor,
    role: Tensor,
    packet: Tensor,
    gain: float = 0.5,
    decay: float = 0.9,
    force_ref: bool = False,
) -> Tensor:
    """Run fused SU(2)^(M/2) GHRR bind + superpose + DIWD decay on CUDA SM_86 or PyTorch ref."""
    if (
        not force_ref
        and field.is_cuda
        and field.dtype == torch.float32
        and field.dim() == 3
        and field.shape[2] == 4
    ):
        ext = _load_cuda_ext(field.device)
        if ext is not None:
            f_c = field.contiguous()
            r_c = role.contiguous()
            p_c = packet.contiguous()
            out = torch.empty_like(f_c)
            with torch.cuda.device_of(f_c):
                stream = torch.cuda.current_stream(f_c.device).cuda_stream
                rc = ext.launch_su2_ghrr_bind_decay(
                    f_c.data_ptr(),
                    r_c.data_ptr(),
                    p_c.data_ptr(),
                    out.data_ptr(),
                    int(f_c.shape[0]),
                    int(f_c.shape[1]),
                    float(gain),
                    float(decay),
                    ctypes.c_void_p(stream),
                )
            if rc != 0:
                raise RuntimeError(f"launch_su2_ghrr_bind_decay failed with CUDA error {rc}")
            return out
    return _su2_ghrr_bind_decay_ref(field, role, packet, gain, decay)


def _su2_adaptive_fused_ref(
    state: Tensor,
    anchor: Tensor,
    src_idx: Tensor,
    j_sparse: Tensor,
    active_mask: Tensor,
    omega_z: Tensor,
    max_steps: int,
    dt: float,
    gamma: float,
    lambda_anc: float,
    j_scale: float = 1.0,
    wk_kappa: float = 0.0,
    fp_tol: float = 0.0,
    baoab_mu: float = 6.0,
    baoab_alpha: float = 2.0,
    baoab_coriolis: float = 0.25,
    use_glial: bool = False,
    use_baoab: bool = False,
    include_fiber: bool = True,
) -> Tuple[Tensor, Tensor]:
    b_sz = int(state.shape[0])
    q = state.clone()
    v = torch.zeros((*q.shape[:-1], 3), dtype=q.dtype, device=q.device)
    halted = torch.zeros((b_sz,), dtype=torch.bool, device=q.device)
    exec_steps = torch.zeros((b_sz,), dtype=torch.int32, device=q.device)
    j_eff = (j_sparse * j_scale) * active_mask[src_idx]
    fib_r = cayley_fiber_rotor((0.5 * dt) * omega_z).unsqueeze(0) if include_fiber else None

    for step in range(max_steps):
        if bool(halted.all().item()):
            break
        q_old = q.clone()
        gathered = q[:, src_idx, :]  # (B, N, F, 4)
        h_rec = (gathered * j_eff.unsqueeze(0).unsqueeze(-1)).sum(dim=-2)
        if wk_kappa > 0.0:
            g_wk, _ = wk_stiffening_factor(q, src_idx, active_mask=active_mask, kappa=wk_kappa)
            h_rec = h_rec * g_wk.unsqueeze(-1).unsqueeze(-1)
        h_raw = h_rec + lambda_anc * anchor
        if use_glial:
            h_tot, _ = glial_unit_ball_project(h_raw)
        else:
            h_tot = h_raw

        if use_baoab:
            q_next, v_next, _ = baoab_step_su2(
                q, v, h_tot, dt=dt, mu=baoab_mu, alpha_c=baoab_alpha, gamma_c=baoab_coriolis, fiber_rotor=fib_r
            )
        else:
            torque = quat_im(quat_mul(h_tot, quat_conj(q)))
            w = (0.5 * dt * gamma) * torque
            q_next = quat_mul(cayley_su2(w), q)
            if fib_r is not None:
                q_next = quat_mul(q_next, fib_r)
            v_next = v

        active_b = ~halted
        q = torch.where(active_b.view(-1, 1, 1), q_next, q)
        v = torch.where(active_b.view(-1, 1, 1), v_next, v)
        exec_steps = torch.where(active_b, torch.full_like(exec_steps, step + 1), exec_steps)
        if step >= 1 and fp_tol > 0.0:
            fp_max = ((q - q_old) ** 2).sum(dim=-1).max(dim=-1).values
            halted = halted | (fp_max <= fp_tol)
    return q, exec_steps


def su2_adaptive_fused_loops(
    state: Tensor,
    anchor: Tensor,
    src_idx: Tensor,
    j_sparse: Tensor,
    active_mask: Tensor,
    omega_z: Tensor,
    max_steps: int,
    dt: float,
    gamma: float,
    lambda_anc: float,
    j_scale: float = 1.0,
    wk_kappa: float = 0.0,
    fp_tol: float = 0.0,
    baoab_mu: float = 6.0,
    baoab_alpha: float = 2.0,
    baoab_coriolis: float = 0.25,
    use_glial: bool = False,
    use_baoab: bool = False,
    include_fiber: bool = True,
    force_ref: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Run up to max_steps fused Adaptive-K SU(2) loops with WK, Glial & Cayley/BAOAB."""
    if (
        not force_ref
        and state.is_cuda
        and state.dtype == torch.float32
        and state.dim() == 3
        and state.shape[2] == 4
        and state.shape[1] <= 64
    ):
        ext = _load_cuda_ext(state.device)
        if ext is not None:
            s_c = state.contiguous()
            a_c = anchor.contiguous()
            src_c = src_idx.to(dtype=torch.int64).contiguous()
            j_c = j_sparse.to(dtype=torch.float32).contiguous()
            act_c = active_mask.to(dtype=torch.float32).contiguous()
            om_c = omega_z.to(dtype=torch.float32).contiguous()
            out = torch.empty_like(s_c)
            exec_steps = torch.zeros((s_c.shape[0],), dtype=torch.int32, device=s_c.device)
            baoab_fric = math.exp(-(2.0 * baoab_alpha + 0.5) * dt)
            with torch.cuda.device_of(s_c):
                stream = torch.cuda.current_stream(s_c.device).cuda_stream
                rc = ext.launch_su2_adaptive_fused(
                    s_c.data_ptr(),
                    a_c.data_ptr(),
                    src_c.data_ptr(),
                    j_c.data_ptr(),
                    act_c.data_ptr(),
                    om_c.data_ptr(),
                    out.data_ptr(),
                    exec_steps.data_ptr(),
                    int(s_c.shape[0]),
                    int(s_c.shape[1]),
                    int(src_c.shape[1]),
                    int(max_steps),
                    float(dt),
                    float(gamma),
                    float(lambda_anc),
                    float(j_scale),
                    float(wk_kappa),
                    float(fp_tol),
                    float(baoab_mu),
                    float(baoab_fric),
                    float(baoab_coriolis),
                    1 if use_glial else 0,
                    1 if use_baoab else 0,
                    1 if include_fiber else 0,
                    ctypes.c_void_p(stream),
                )
            if rc != 0:
                raise RuntimeError(f"launch_su2_adaptive_fused failed with CUDA error {rc}")
            return out, exec_steps
    return _su2_adaptive_fused_ref(
        state, anchor, src_idx, j_sparse, active_mask, omega_z,
        max_steps, dt, gamma, lambda_anc, j_scale, wk_kappa, fp_tol,
        baoab_mu, baoab_alpha, baoab_coriolis, use_glial, use_baoab, include_fiber,
    )


class StaticCUDAGraphPhysicsRunner:
    """Zero-allocation static CUDA Graph runner with branchless device-side d_halt_flags.

    Pre-allocates s_buf, v_buf, anc_buf, d_halt_flags, and d_exec_steps once, then
    captures clear_flags + max_steps * adaptive_tick into a single torch.cuda.CUDAGraph.
    Falls back transparently to the exact reference loop on CPU.
    """

    def __init__(
        self,
        batch_size: int,
        src_idx: Tensor,
        j_sparse: Tensor,
        active_mask: Tensor,
        omega_z: Tensor,
        max_steps: int = 16,
        dt: float = 0.1,
        gamma: float = 0.25,
        lambda_anc: float = 0.65,
        j_scale: float = 1.0,
        wk_kappa: float = 0.12,
        fp_tol: float = 1e-6,
        baoab_mu: float = 6.0,
        baoab_alpha: float = 2.0,
        baoab_coriolis: float = 0.25,
        use_glial: bool = True,
        use_baoab: bool = True,
        include_fiber: bool = False,
        device: torch.device | str = "cuda",
    ) -> None:
        self.batch_size = int(batch_size)
        self.n_max = int(src_idx.shape[0])
        self.fan_in = int(src_idx.shape[1])
        self.max_steps = int(max_steps)
        self.dt = float(dt)
        self.gamma = float(gamma)
        self.lambda_anc = float(lambda_anc)
        self.j_scale = float(j_scale)
        self.wk_kappa = float(wk_kappa)
        self.fp_tol = float(fp_tol)
        self.baoab_mu = float(baoab_mu)
        self.baoab_alpha = float(baoab_alpha)
        self.baoab_fric = math.exp(-(2.0 * self.baoab_alpha + 0.5) * self.dt)
        self.baoab_coriolis = float(baoab_coriolis)
        self.use_glial = bool(use_glial)
        self.use_baoab = bool(use_baoab)
        self.include_fiber = bool(include_fiber)

        use_cuda = torch.cuda.is_available() and str(device).startswith("cuda")
        self.device = torch.device(device if use_cuda else "cpu")
        self.src_idx = src_idx.to(device=self.device, dtype=torch.int64).contiguous()
        self.j_sparse = j_sparse.to(device=self.device, dtype=torch.float32).contiguous()
        self.active_mask = active_mask.to(device=self.device, dtype=torch.float32).contiguous()
        self.omega_z = omega_z.to(device=self.device, dtype=torch.float32).contiguous()

        self.s_buf = torch.zeros((self.batch_size, self.n_max, 4), dtype=torch.float32, device=self.device)
        self.s_buf[..., 0] = 1.0
        self.v_buf = torch.zeros((self.batch_size, self.n_max, 4), dtype=torch.float32, device=self.device)
        self.anc_buf = self.s_buf.clone()
        self.d_halt_flags = torch.zeros((self.batch_size,), dtype=torch.int32, device=self.device)
        self.d_exec_steps = torch.zeros((self.batch_size,), dtype=torch.int32, device=self.device)

        self._ext = _load_cuda_ext() if (use_cuda and self.n_max <= 64) else None
        self.graph: torch.cuda.CUDAGraph | None = None
        self.graphed = False

        if self._ext is not None:
            self._capture_graph()

    def _enqueue_ticks(self, stream_ptr: int) -> None:
        assert self._ext is not None
        rc = self._ext.launch_su2_adaptive_clear_flags(
            self.d_halt_flags.data_ptr(),
            self.d_exec_steps.data_ptr(),
            self.v_buf.data_ptr(),
            self.batch_size,
            self.n_max,
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"launch_su2_adaptive_clear_flags failed with CUDA error {rc}")
        for k in range(self.max_steps):
            rc = self._ext.launch_su2_adaptive_tick(
                self.s_buf.data_ptr(),
                self.v_buf.data_ptr(),
                self.anc_buf.data_ptr(),
                self.src_idx.data_ptr(),
                self.j_sparse.data_ptr(),
                self.active_mask.data_ptr(),
                self.omega_z.data_ptr(),
                self.d_halt_flags.data_ptr(),
                self.d_exec_steps.data_ptr(),
                self.batch_size,
                self.n_max,
                self.fan_in,
                k,
                self.dt,
                self.gamma,
                self.lambda_anc,
                self.j_scale,
                self.wk_kappa,
                self.fp_tol,
                self.baoab_mu,
                self.baoab_fric,
                self.baoab_coriolis,
                1 if self.use_glial else 0,
                1 if self.use_baoab else 0,
                1 if self.include_fiber else 0,
                ctypes.c_void_p(stream_ptr),
            )
            if rc != 0:
                raise RuntimeError(f"launch_su2_adaptive_tick failed at tick {k} with CUDA error {rc}")

    def _capture_graph(self) -> None:
        s_warm = torch.cuda.Stream(device=self.device)
        s_warm.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s_warm):
            self._enqueue_ticks(s_warm.cuda_stream)
        torch.cuda.current_stream(self.device).wait_stream(s_warm)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s_warm):
            self._enqueue_ticks(s_warm.cuda_stream)
        self.graph = g
        self.graphed = True

    def run(self, state_in: Tensor, anchor_in: Tensor) -> Tuple[Tensor, Tensor]:
        """Execute graph (or CPU fallback) returning (final_state, exec_steps)."""
        if self.graphed and self.graph is not None:
            self.s_buf.copy_(state_in.to(device=self.device, dtype=torch.float32))
            self.anc_buf.copy_(anchor_in.to(device=self.device, dtype=torch.float32))
            self.graph.replay()
            return self.s_buf.clone(), self.d_exec_steps.clone()
        return _su2_adaptive_fused_ref(
            state_in.to(device=self.device, dtype=torch.float32),
            anchor_in.to(device=self.device, dtype=torch.float32),
            self.src_idx,
            self.j_sparse,
            self.active_mask,
            self.omega_z,
            self.max_steps,
            self.dt,
            self.gamma,
            self.lambda_anc,
            self.j_scale,
            self.wk_kappa,
            self.fp_tol,
            self.baoab_mu,
            self.baoab_alpha,
            self.baoab_coriolis,
            self.use_glial,
            self.use_baoab,
            self.include_fiber,
        )


def cuda_ext_status() -> Dict[str, object]:
    ext = _load_cuda_ext()
    return {
        "cuda_available": torch.cuda.is_available(),
        "ext_loaded": ext is not None,
        "error": str(_EXT_CACHE["err"]),
    }


def su2_diwd_quadrature_loops(
    state: Tensor,
    anchor: Tensor,
    src_idx: Tensor,
    j_sparse: Tensor,
    active_mask: Tensor,
    omega_z: Tensor,
    *,
    bus_apical: Tensor | None = None,
    eta_bus: Tensor | None = None,
    steps: int = 1,
    dt: float = 0.1,
    gamma: float = 0.25,
    lambda_anc: float = 0.65,
    j_scale: float = 1.0,
    g_winfree: float = 0.0,
    g_bac: float = 0.0,
    d_base: float = 0.05,
    wk_kappa: float = 0.12,
    gaba_b_shunt: float = 0.0,
    omega_bar: float = 0.0,
    prime_arch_gain: float = 0.0,
    dm_gain: float = 0.0,
    phi4_kappa: float = 0.0,
    phi4_alpha: float = 1.0,
    phi_max: float = 1.0,
    gamma_ahp: float = 0.0,
    post_burst: bool = False,
    include_fiber: bool = True,
    sc_popout: bool = False,
    force_ref: bool = False,
) -> Tensor:
    """Run fused zero-SFU two-stage DIWD sub-unit SU(2) quadrature loops (CUDA or CPU ref)."""
    squeeze = False
    s_in = state
    a_in = anchor
    ap_in = bus_apical
    eta_in = eta_bus
    if s_in.dim() == 2:
        s_in = s_in.unsqueeze(0)
        a_in = a_in.unsqueeze(0)
        if ap_in is not None:
            ap_in = ap_in.unsqueeze(0)
        if eta_in is not None and eta_in.dim() == 1:
            eta_in = eta_in.unsqueeze(0)
        squeeze = True

    if (
        not force_ref
        and s_in.is_cuda
        and s_in.dtype == torch.float32
        and s_in.dim() == 3
        and s_in.shape[2] == 4
        and s_in.shape[1] <= 64
    ):
        ext = _load_cuda_ext(s_in.device)
        if ext is not None:
            s_c = s_in.contiguous()
            a_c = a_in.to(device=s_c.device, dtype=torch.float32).contiguous()
            ap_c = ap_in.to(device=s_c.device, dtype=torch.float32).contiguous() if ap_in is not None else None
            eta_c = eta_in.to(device=s_c.device, dtype=torch.float32).contiguous() if eta_in is not None else None
            src_c = src_idx.to(device=s_c.device, dtype=torch.int64).contiguous()
            j_c = j_sparse.to(device=s_c.device, dtype=torch.float32).contiguous()
            act_c = active_mask.to(device=s_c.device, dtype=torch.float32).contiguous()
            om_c = omega_z.to(device=s_c.device, dtype=torch.float32).contiguous()
            out = torch.empty_like(s_c)
            with torch.cuda.device_of(s_c):
                stream = torch.cuda.current_stream(s_c.device).cuda_stream
                rc = ext.launch_su2_diwd_quadrature(
                    s_c.data_ptr(),
                    a_c.data_ptr(),
                    ap_c.data_ptr() if ap_c is not None else None,
                    src_c.data_ptr(),
                    j_c.data_ptr(),
                    act_c.data_ptr(),
                    om_c.data_ptr(),
                    eta_c.data_ptr() if eta_c is not None else None,
                    out.data_ptr(),
                    int(s_c.shape[0]),
                    int(s_c.shape[1]),
                    int(src_c.shape[1]),
                    int(steps),
                    float(dt),
                    float(gamma),
                    float(lambda_anc),
                    float(j_scale),
                    float(g_winfree),
                    float(g_bac),
                    float(d_base),
                    float(wk_kappa),
                    float(gaba_b_shunt),
                    float(omega_bar),
                    float(prime_arch_gain),
                    float(dm_gain),
                    float(phi4_kappa),
                    float(phi4_alpha),
                    float(phi_max),
                    float(gamma_ahp),
                    1 if post_burst else 0,
                    1 if include_fiber else 0,
                    1 if sc_popout else 0,
                    ctypes.c_void_p(stream),
                )
            if rc != 0:
                raise RuntimeError(f"launch_su2_diwd_quadrature failed with CUDA error {rc}")
            return out.squeeze(0) if squeeze else out

    psi = s_in
    for _ in range(int(steps)):
        psi = diwd_quadrature_step_su2(
            psi,
            a_in,
            src_idx,
            j_sparse,
            active_mask,
            omega_z,
            bus_apical=ap_in,
            eta_bus=eta_in,
            dt=dt,
            gamma=gamma,
            lambda_anc=lambda_anc,
            j_scale=j_scale,
            g_winfree=g_winfree,
            g_bac=g_bac,
            d_base=d_base,
            wk_kappa=wk_kappa,
            gaba_b_shunt=gaba_b_shunt,
            omega_bar=omega_bar,
            prime_arch_gain=prime_arch_gain,
            dm_gain=dm_gain,
            phi4_kappa=phi4_kappa,
            phi4_alpha=phi4_alpha,
            phi_max=phi_max,
            gamma_ahp=gamma_ahp,
            post_burst=post_burst,
            include_fiber=include_fiber,
            sc_popout=sc_popout,
        )
    return psi.squeeze(0) if squeeze else psi


__all__ = [
    "compile_and_audit_sm86_kernels",
    "su2_cayley_fused_loops",
    "su2_ghrr_bind_decay",
    "su2_adaptive_fused_loops",
    "su2_diwd_quadrature_loops",
    "StaticCUDAGraphPhysicsRunner",
    "cuda_ext_status",
]
