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
"""Portable launcher & SM_86 ptxas zero-spill auditor for Holofield SU(2) CUDA kernels.

Dispatches to the fused SMEM-resident float4 zero-SFU CUDA extension on CUDA float32
tensors (N_max <= 64) and falls back cleanly to exact pure-PyTorch reference math on
CPU-only environments (e.g., CUDA_VISIBLE_DEVICES="").
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

import torch
from torch import Tensor

from holofield.spinor_math import cayley_fiber_rotor, cayley_su2, quat_conj, quat_im, quat_mul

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


def _load_cuda_ext():
    if _EXT_CACHE["tried"]:
        return _EXT_CACHE["ext"]
    _EXT_CACHE["tried"] = True
    if not torch.cuda.is_available():
        _EXT_CACHE["err"] = "CUDA not available"
        return None
    nvcc = _find_nvcc()
    if nvcc is None:
        _EXT_CACHE["err"] = "nvcc not found"
        return None
    try:
        build_dir = REPO_ROOT / ".holofield_state" / "cuda_build"
        build_dir.mkdir(parents=True, exist_ok=True)
        so_path = build_dir / "libholofield_sm86.so"
        src_mtime = CUDA_SRC.stat().st_mtime
        if not so_path.exists() or so_path.stat().st_mtime < src_mtime:
            cmd = [
                nvcc,
                "--shared",
                "-Xcompiler",
                "-fPIC",
                "-O3",
                "-arch=sm_86",
                "--ptxas-options=-v",
                "-DHOLOFIELD_STANDALONE_CUBIN",
                str(CUDA_SRC),
                "-o",
                str(so_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not so_path.exists():
                _EXT_CACHE["err"] = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-800:]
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
        _EXT_CACHE["ext"] = lib
        return lib
    except Exception as exc:
        _EXT_CACHE["err"] = str(exc)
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
                    {"registers": 0, "smem_bytes": 0, "spill_stores_bytes": 0, "spill_loads_bytes": 0},
                )
            if not current_name:
                continue
            m_reg = re.search(r"Used\s+(\d+)\s+registers", line)
            if m_reg:
                kernels[current_name]["registers"] = int(m_reg.group(1))
            m_smem = re.search(r"(\d+)\s+bytes smem", line)
            if m_smem:
                kernels[current_name]["smem_bytes"] = int(m_smem.group(1))
            m_spill = re.search(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", line)
            if m_spill:
                kernels[current_name]["spill_stores_bytes"] = int(m_spill.group(1))
                kernels[current_name]["spill_loads_bytes"] = int(m_spill.group(2))
        zero_spill = bool(kernels) and all(
            k["spill_stores_bytes"] == 0 and k["spill_loads_bytes"] == 0 for k in kernels.values()
        )
        return {
            "available": True,
            "compiled": True,
            "arch": arch,
            "cubin_bytes": cubin.stat().st_size,
            "zero_spill": zero_spill,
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
        ext = _load_cuda_ext()
        if ext is not None:
            s_c = state.contiguous()
            a_c = anchor.contiguous()
            src_c = src_idx.to(dtype=torch.int64).contiguous()
            j_c = j_sparse.to(dtype=torch.float32).contiguous()
            act_c = active_mask.to(dtype=torch.float32).contiguous()
            om_c = omega_z.to(dtype=torch.float32).contiguous()
            out = torch.empty_like(s_c)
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
        ext = _load_cuda_ext()
        if ext is not None:
            f_c = field.contiguous()
            r_c = role.contiguous()
            p_c = packet.contiguous()
            out = torch.empty_like(f_c)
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


def cuda_ext_status() -> Dict[str, object]:
    ext = _load_cuda_ext()
    return {
        "cuda_available": torch.cuda.is_available(),
        "ext_loaded": ext is not None,
        "error": str(_EXT_CACHE["err"]),
    }


__all__ = [
    "compile_and_audit_sm86_kernels",
    "su2_cayley_fused_loops",
    "su2_ghrr_bind_decay",
    "cuda_ext_status",
]
