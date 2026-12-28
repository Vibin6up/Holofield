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
"""Portable ctypes launcher & ptxas SM_86 auditor for fused BC3HW S^2 WK+Glial+BAOAB CUDA kernels."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict

import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parent.parent
S2_CUDA_SRC = Path(__file__).resolve().parent / "cuda" / "s2_baoab_kernel.cu"

_S2_EXT_CACHE: Dict[str, object] = {"tried": False, "ext": None, "err": ""}


def _find_nvcc() -> str | None:
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13/bin/nvcc"):
        if os.path.exists(cand):
            return cand
    return None


def _load_s2_cuda_ext():
    if _S2_EXT_CACHE["tried"]:
        return _S2_EXT_CACHE["ext"]
    _S2_EXT_CACHE["tried"] = True
    if not torch.cuda.is_available():
        _S2_EXT_CACHE["err"] = "CUDA not available"
        return None
    nvcc = _find_nvcc()
    if nvcc is None:
        _S2_EXT_CACHE["err"] = "nvcc not found"
        return None
    try:
        build_dir = REPO_ROOT / ".holofield_state" / "cuda_build"
        build_dir.mkdir(parents=True, exist_ok=True)
        so_path = build_dir / "libholofield_s2_bc3hw_sm86.so"
        if not so_path.exists() or so_path.stat().st_mtime < S2_CUDA_SRC.stat().st_mtime:
            cmd = [
                nvcc,
                "--shared",
                "-Xcompiler",
                "-fPIC",
                "-O3",
                "-arch=sm_86",
                "--ptxas-options=-v",
                str(S2_CUDA_SRC),
                "-o",
                str(so_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not so_path.exists():
                _S2_EXT_CACHE["err"] = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-800:]
                return None

        lib = ctypes.CDLL(str(so_path))
        lib.launch_s2_wk_edef_fwd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.launch_s2_wk_edef_fwd.restype = ctypes.c_int

        lib.launch_s2_wk_edef_bwd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.launch_s2_wk_edef_bwd.restype = ctypes.c_int

        lib.launch_s2_baoab_tick_fwd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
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
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.launch_s2_baoab_tick_fwd.restype = ctypes.c_int

        lib.launch_s2_baoab_tick_bwd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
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
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.launch_s2_baoab_tick_bwd.restype = ctypes.c_int
        _S2_EXT_CACHE["ext"] = lib
        return lib
    except Exception as exc:
        _S2_EXT_CACHE["err"] = str(exc)
        return None


def s2_cuda_available() -> bool:
    return _load_s2_cuda_ext() is not None


def compile_and_audit_s2_sm86_kernels(arch: str = "sm_86") -> Dict[str, object]:
    """Compile standalone .cubin with ptxas -v and verify 0 B spill stores/loads."""
    nvcc = _find_nvcc()
    if nvcc is None:
        return {"available": False, "reason": "nvcc not found", "kernels": {}}
    with tempfile.TemporaryDirectory() as tmp:
        cubin = Path(tmp) / "holofield_s2_bc3hw.cubin"
        cmd = [
            nvcc,
            "-cubin",
            f"-arch={arch}",
            "-O3",
            "--ptxas-options=-v",
            str(S2_CUDA_SRC),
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
            m_smem = re.search(r"(\d+)\s+bytes\s+smem", line)
            if m_smem:
                kernels[current_name]["smem_bytes"] = int(m_smem.group(1))
            m_spill = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", line)
            if m_spill:
                kernels[current_name]["spill_stores_bytes"] = int(m_spill.group(1))
                kernels[current_name]["spill_loads_bytes"] = int(m_spill.group(2))
        all_zero_spill = bool(kernels) and all(
            k["spill_stores_bytes"] == 0 and k["spill_loads_bytes"] == 0 for k in kernels.values()
        )
        return {
            "available": True,
            "compiled": True,
            "arch": arch,
            "all_zero_spill": all_zero_spill,
            "kernels": kernels,
        }


class S2WkEdefFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s: Tensor, wk_kappa: float) -> Tensor:
        """Input s: BC3HW (B, C, 3, H, W)."""
        lib = _load_s2_cuda_ext()
        s_c = s.contiguous()
        B, C, _, H, W = s_c.shape
        out_gwk = torch.ones((1,), device=s_c.device, dtype=torch.float32)
        stream = torch.cuda.current_stream(s_c.device).cuda_stream
        err = lib.launch_s2_wk_edef_fwd(
            s_c.data_ptr(), out_gwk.data_ptr(), B, C, H, W, float(wk_kappa), stream
        )
        if err != 0:
            raise RuntimeError(f"launch_s2_wk_edef_fwd failed with CUDA error {err}")
        ctx.save_for_backward(s_c)
        ctx.wk_kappa = float(wk_kappa)
        return out_gwk

    @staticmethod
    def backward(ctx, d_gwk: Tensor):
        lib = _load_s2_cuda_ext()
        (s_c,) = ctx.saved_tensors
        B, C, _, H, W = s_c.shape
        dg = d_gwk.contiguous().reshape(1)
        d_s = torch.empty_like(s_c)
        stream = torch.cuda.current_stream(s_c.device).cuda_stream
        err = lib.launch_s2_wk_edef_bwd(
            s_c.data_ptr(), dg.data_ptr(), d_s.data_ptr(), B, C, H, W, ctx.wk_kappa, stream
        )
        if err != 0:
            raise RuntimeError(f"launch_s2_wk_edef_bwd failed with CUDA error {err}")
        return d_s, None


class S2BaoabTickFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        s_in: Tensor,
        v_in: Tensor,
        h_ext: Tensor,
        ex: Tensor,
        aniso: Tensor,
        bias: Tensor,
        g_wk: Tensor,
        dt: float,
        mu: float,
        damp: float,
    ):
        """Inputs s_in, v_in, h_ext, ex: BC3HW (B, C, 3, H, W)."""
        lib = _load_s2_cuda_ext()
        s_c = s_in.contiguous()
        v_c = v_in.contiguous()
        he_c = h_ext.contiguous()
        ex_c = ex.contiguous()
        an_c = aniso.contiguous().reshape(-1, 3)
        bi_c = bias.contiguous().reshape(-1, 3)
        g_c = g_wk.contiguous().reshape(1)
        B, C, _, H, W = s_c.shape
        HW = H * W

        s_out = torch.empty_like(s_c)
        v_out = torch.empty_like(v_c)
        h_eff_out = torch.empty_like(s_c)
        tens_out = torch.empty((B, C, H, W), device=s_c.device, dtype=torch.float32)

        stream = torch.cuda.current_stream(s_c.device).cuda_stream
        err = lib.launch_s2_baoab_tick_fwd(
            s_c.data_ptr(), v_c.data_ptr(), he_c.data_ptr(), ex_c.data_ptr(),
            an_c.data_ptr(), bi_c.data_ptr(), g_c.data_ptr(),
            s_out.data_ptr(), v_out.data_ptr(), h_eff_out.data_ptr(), tens_out.data_ptr(),
            B, C, HW, float(dt), float(mu), float(damp), stream,
        )
        if err != 0:
            raise RuntimeError(f"launch_s2_baoab_tick_fwd failed with CUDA error {err}")

        ctx.save_for_backward(s_c, v_c, he_c, ex_c, an_c, bi_c, g_c, h_eff_out)
        ctx.aniso_shape = aniso.shape
        ctx.bias_shape = bias.shape
        ctx.gwk_shape = g_wk.shape
        ctx.params = (B, C, HW, float(dt), float(mu), float(damp))
        return s_out, v_out, h_eff_out, tens_out

    @staticmethod
    def backward(ctx, d_s_out: Tensor, d_v_out: Tensor, d_h_eff_out: Tensor, d_tens_out: Tensor):
        lib = _load_s2_cuda_ext()
        s_c, v_c, he_c, ex_c, an_c, bi_c, g_c, h_eff_saved = ctx.saved_tensors
        B, C, HW, dt, mu, damp = ctx.params

        ds_o = d_s_out.contiguous() if d_s_out is not None else torch.zeros_like(s_c)
        dv_o = d_v_out.contiguous() if d_v_out is not None else torch.zeros_like(v_c)
        dh_o = d_h_eff_out.contiguous() if d_h_eff_out is not None else torch.zeros_like(s_c)
        dt_o = d_tens_out.contiguous() if d_tens_out is not None else torch.zeros(
            (B, C, s_c.shape[3], s_c.shape[4]), device=s_c.device, dtype=torch.float32
        )

        d_s_in = torch.empty_like(s_c)
        d_v_in = torch.empty_like(v_c)
        d_h_ext = torch.empty_like(he_c)
        d_ex = torch.empty_like(ex_c)
        d_aniso = torch.zeros_like(an_c)
        d_bias = torch.zeros_like(bi_c)
        d_g_wk = torch.zeros((1,), device=s_c.device, dtype=torch.float32)

        stream = torch.cuda.current_stream(s_c.device).cuda_stream
        err = lib.launch_s2_baoab_tick_bwd(
            s_c.data_ptr(), v_c.data_ptr(), he_c.data_ptr(), ex_c.data_ptr(),
            an_c.data_ptr(), bi_c.data_ptr(), g_c.data_ptr(), h_eff_saved.data_ptr(),
            ds_o.data_ptr(), dv_o.data_ptr(), dh_o.data_ptr(), dt_o.data_ptr(),
            d_s_in.data_ptr(), d_v_in.data_ptr(), d_h_ext.data_ptr(), d_ex.data_ptr(),
            d_aniso.data_ptr(), d_bias.data_ptr(), d_g_wk.data_ptr(),
            B, C, HW, dt, mu, damp, stream,
        )
        if err != 0:
            raise RuntimeError(f"launch_s2_baoab_tick_bwd failed with CUDA error {err}")
        return (
            d_s_in,
            d_v_in,
            d_h_ext,
            d_ex,
            d_aniso.view(ctx.aniso_shape),
            d_bias.view(ctx.bias_shape),
            d_g_wk.view(ctx.gwk_shape),
            None,
            None,
            None,
        )


def fused_s2_wk_edef(s: Tensor, wk_kappa: float) -> Tensor:
    return S2WkEdefFunction.apply(s, wk_kappa)


def fused_s2_baoab_tick(
    s_in: Tensor,
    v_in: Tensor,
    h_ext: Tensor,
    ex: Tensor,
    aniso: Tensor,
    bias: Tensor,
    g_wk: Tensor,
    dt: float,
    mu: float,
    damp: float,
):
    return S2BaoabTickFunction.apply(s_in, v_in, h_ext, ex, aniso, bias, g_wk, dt, mu, damp)


__all__ = [
    "S2_CUDA_SRC",
    "s2_cuda_available",
    "compile_and_audit_s2_sm86_kernels",
    "fused_s2_wk_edef",
    "fused_s2_baoab_tick",
]
