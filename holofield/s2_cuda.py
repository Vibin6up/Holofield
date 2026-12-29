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


def _detect_arch() -> str:
    if torch.cuda.is_available():
        maj, min_ = torch.cuda.get_device_capability()
        return f"sm_{maj}{min_}"
    return "sm_86"


def _load_s2_cuda_ext(device: torch.device | str | int | None = None):
    if not torch.cuda.is_available():
        _S2_EXT_CACHE["tried"] = True
        _S2_EXT_CACHE["err"] = "CUDA not available"
        return None
    if device is None:
        maj, min_ = torch.cuda.get_device_capability()
    else:
        maj, min_ = torch.cuda.get_device_capability(device)
    arch = f"sm_{maj}{min_}"
    cache_key = f"ext_{arch}"
    if cache_key in _S2_EXT_CACHE:
        return _S2_EXT_CACHE[cache_key]
    _S2_EXT_CACHE["tried"] = True
    nvcc = _find_nvcc()
    if nvcc is None:
        _S2_EXT_CACHE["err"] = "nvcc not found"
        return None
    try:
        build_dir = REPO_ROOT / ".holofield_state" / "cuda_build"
        build_dir.mkdir(parents=True, exist_ok=True)
        so_path = build_dir / f"libholofield_s2_v211_{arch}.so"
        if not so_path.exists() or so_path.stat().st_mtime < S2_CUDA_SRC.stat().st_mtime:
            cmd = [
                nvcc,
                "--shared",
                "-Xcompiler",
                "-fPIC",
                "-O3",
                f"-arch={arch}",
                "--ptxas-options=-v",
                str(S2_CUDA_SRC),
                "-o",
                str(so_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not so_path.exists():
                _S2_EXT_CACHE["err"] = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-800:]
                _S2_EXT_CACHE[cache_key] = None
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

        lib.launch_s2_stage_mono_fwd.argtypes = [
            ctypes.c_void_p,  # h_ext_in
            ctypes.c_void_p,  # w_dw
            ctypes.c_void_p,  # w_pw
            ctypes.c_void_p,  # aniso
            ctypes.c_void_p,  # bias
            ctypes.c_void_p,  # w_global
            ctypes.c_void_p,  # s_out
            ctypes.c_void_p,  # s_prev_out
            ctypes.c_void_p,  # v_out
            ctypes.c_void_p,  # h_eff_out
            ctypes.c_void_p,  # tens_out
            ctypes.c_void_p,  # g_wk_tick0_out
            ctypes.c_void_p,  # s_traj
            ctypes.c_void_p,  # v_traj
            ctypes.c_void_p,  # ex_traj
            ctypes.c_void_p,  # heff_traj
            ctypes.c_void_p,  # smean_traj
            ctypes.c_void_p,  # gwk_traj
            ctypes.c_int,     # B
            ctypes.c_int,     # C
            ctypes.c_int,     # H
            ctypes.c_int,     # W
            ctypes.c_int,     # k_ticks
            ctypes.c_float,   # dt
            ctypes.c_float,   # mu
            ctypes.c_float,   # damp
            ctypes.c_float,   # wk_kappa
            ctypes.c_int,     # use_dilated_wave
            ctypes.c_int,     # use_mean_field
            ctypes.c_int,     # save_traj
            ctypes.c_void_p,  # stream
        ]
        lib.launch_s2_stage_mono_fwd.restype = ctypes.c_int

        lib.launch_s2_baoab_tick_ps_bwd.argtypes = [
            ctypes.c_void_p,  # s_in
            ctypes.c_void_p,  # v_in
            ctypes.c_void_p,  # h_ext
            ctypes.c_void_p,  # ex
            ctypes.c_void_p,  # aniso
            ctypes.c_void_p,  # bias
            ctypes.c_void_p,  # w_global
            ctypes.c_void_p,  # s_mean
            ctypes.c_void_p,  # g_wk_ps
            ctypes.c_void_p,  # h_eff_saved
            ctypes.c_void_p,  # d_s_out
            ctypes.c_void_p,  # d_v_out
            ctypes.c_void_p,  # d_h_eff_out
            ctypes.c_void_p,  # d_tens_out
            ctypes.c_void_p,  # d_s_in
            ctypes.c_void_p,  # d_v_in
            ctypes.c_void_p,  # d_h_ext_acc
            ctypes.c_void_p,  # d_ex
            ctypes.c_void_p,  # d_aniso
            ctypes.c_void_p,  # d_bias
            ctypes.c_void_p,  # d_w_global
            ctypes.c_void_p,  # d_s_mean
            ctypes.c_void_p,  # d_g_wk_ps
            ctypes.c_int,     # B
            ctypes.c_int,     # C
            ctypes.c_int,     # HW
            ctypes.c_float,   # dt
            ctypes.c_float,   # mu
            ctypes.c_float,   # damp
            ctypes.c_int,     # use_mean_field
            ctypes.c_void_p,  # stream
        ]
        lib.launch_s2_baoab_tick_ps_bwd.restype = ctypes.c_int

        lib.launch_s2_ex_dw_pw_wk_bwd.argtypes = [
            ctypes.c_void_p,  # s_in
            ctypes.c_void_p,  # w_dw
            ctypes.c_void_p,  # w_pw
            ctypes.c_void_p,  # d_ex
            ctypes.c_void_p,  # d_s_mean
            ctypes.c_void_p,  # d_g_wk_ps
            ctypes.c_void_p,  # d_s_inout
            ctypes.c_void_p,  # d_w_dw
            ctypes.c_void_p,  # d_w_pw
            ctypes.c_int,     # B
            ctypes.c_int,     # C
            ctypes.c_int,     # H
            ctypes.c_int,     # W
            ctypes.c_int,     # dil
            ctypes.c_float,   # wk_kappa
            ctypes.c_int,     # use_mean_field
            ctypes.c_void_p,  # stream
        ]
        lib.launch_s2_ex_dw_pw_wk_bwd.restype = ctypes.c_int

        lib.launch_s2_stage_mono_bwd.argtypes = [ctypes.c_void_p] * 24 + [
            ctypes.c_int,   # B
            ctypes.c_int,   # C
            ctypes.c_int,   # H
            ctypes.c_int,   # W
            ctypes.c_int,   # dil
            ctypes.c_float, # dt
            ctypes.c_float, # mu
            ctypes.c_float, # damp
            ctypes.c_float, # wk_kappa
            ctypes.c_int,   # use_mean_field
            ctypes.c_void_p,# stream
        ]
        lib.launch_s2_stage_mono_bwd.restype = ctypes.c_int

        lib.launch_s2_cortex_infer_mega.argtypes = [ctypes.c_void_p] * 42 + [
            ctypes.c_int,   # B
            ctypes.c_int,   # k_ticks
            ctypes.c_float, # dt
            ctypes.c_float, # mu
            ctypes.c_float, # damp
            ctypes.c_float, # wk_kappa
            ctypes.c_int,   # use_dilated
            ctypes.c_int,   # use_mf
            ctypes.c_void_p,# stream
        ]
        lib.launch_s2_cortex_infer_mega.restype = ctypes.c_int

        _S2_EXT_CACHE["ext"] = lib
        _S2_EXT_CACHE[cache_key] = lib
        return lib
    except Exception as exc:
        _S2_EXT_CACHE["err"] = str(exc)
        _S2_EXT_CACHE[cache_key] = None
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
            m_smem = re.search(r"(\d+)\s+bytes\s+smem", line)
            if m_smem:
                kernels[current_name]["smem_bytes"] = int(m_smem.group(1))
            m_stack = re.search(r"(\d+)\s+bytes\s+stack\s+frame", line)
            if m_stack:
                kernels[current_name]["stack_bytes"] = int(m_stack.group(1))
            m_spill = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", line)
            if m_spill:
                kernels[current_name]["spill_stores_bytes"] = int(m_spill.group(1))
                kernels[current_name]["spill_loads_bytes"] = int(m_spill.group(2))
        all_zero_spill = bool(kernels) and all(
            k["spill_stores_bytes"] == 0 and k["spill_loads_bytes"] == 0 for k in kernels.values()
        )
        all_zero_stack = bool(kernels) and all(k["stack_bytes"] == 0 for k in kernels.values())
        return {
            "available": True,
            "compiled": True,
            "arch": arch,
            "all_zero_spill": all_zero_spill,
            "all_zero_stack": all_zero_stack,
            "kernels": kernels,
        }


class S2WkEdefFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s: Tensor, wk_kappa: float) -> Tensor:
        """Input s: BC3HW (B, C, 3, H, W)."""
        lib = _load_s2_cuda_ext(s.device)
        s_c = s.contiguous()
        B, C, _, H, W = s_c.shape
        out_gwk = torch.ones((1,), device=s_c.device, dtype=torch.float32)
        with torch.cuda.device_of(s_c):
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
        (s_c,) = ctx.saved_tensors
        lib = _load_s2_cuda_ext(s_c.device)
        B, C, _, H, W = s_c.shape
        dg = d_gwk.contiguous().reshape(1)
        d_s = torch.empty_like(s_c)
        with torch.cuda.device_of(s_c):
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
        lib = _load_s2_cuda_ext(s_in.device)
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

        with torch.cuda.device_of(s_c):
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
        s_c, v_c, he_c, ex_c, an_c, bi_c, g_c, h_eff_saved = ctx.saved_tensors
        lib = _load_s2_cuda_ext(s_c.device)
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

        with torch.cuda.device_of(s_c):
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


class S2StageMonoFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_ext: Tensor,
        ex_dw_w: Tensor,
        ex_pw_w: Tensor,
        aniso: Tensor,
        bias: Tensor,
        w_global: Tensor | None,
        k_ticks: int,
        dt: float,
        mu: float,
        damp: float,
        wk_kappa: float,
        use_dilated_wave: bool,
        use_mean_field: bool,
    ):
        """Fused SMEM/register S^2 stage mono-kernel (all K ticks in 1 launch!)."""
        lib = _load_s2_cuda_ext(h_ext.device)
        he_c = h_ext.contiguous()
        wdw_c = ex_dw_w.contiguous()
        wpw_c = ex_pw_w.contiguous()
        an_c = aniso.contiguous().reshape(-1, 3)
        bi_c = bias.contiguous().reshape(-1, 3)
        has_mf = bool(use_mean_field and w_global is not None)
        wg_c = w_global.contiguous().reshape(-1, 3) if has_mf else None  # type: ignore[union-attr]

        B, C, _, H, W = he_c.shape
        K = int(k_ticks)
        save_traj = bool(any(ctx.needs_input_grad[:6]))

        s_out = torch.empty_like(he_c)
        s_prev_out = torch.empty_like(he_c)
        v_out = torch.empty_like(he_c)
        h_eff_out = torch.empty_like(he_c)
        tens_out = torch.empty((B, C, H, W), device=he_c.device, dtype=torch.float32)
        g_wk_tick0 = torch.empty((B,), device=he_c.device, dtype=torch.float32)

        if save_traj:
            s_traj = torch.empty((K, B, C, 3, H, W), device=he_c.device, dtype=torch.float32)
            v_traj = torch.empty((K, B, C, 3, H, W), device=he_c.device, dtype=torch.float32)
            ex_traj = torch.empty((K, B, C, 3, H, W), device=he_c.device, dtype=torch.float32)
            heff_traj = torch.empty((K, B, C, 3, H, W), device=he_c.device, dtype=torch.float32)
            smean_traj = torch.empty((K, B, C, 3), device=he_c.device, dtype=torch.float32) if has_mf else None
            gwk_traj = torch.empty((K, B), device=he_c.device, dtype=torch.float32)
        else:
            s_traj = v_traj = ex_traj = heff_traj = smean_traj = gwk_traj = None

        with torch.cuda.device_of(he_c):
            stream = torch.cuda.current_stream(he_c.device).cuda_stream
            err = lib.launch_s2_stage_mono_fwd(
                he_c.data_ptr(),
                wdw_c.data_ptr(),
                wpw_c.data_ptr(),
                an_c.data_ptr(),
                bi_c.data_ptr(),
                wg_c.data_ptr() if wg_c is not None else 0,
                s_out.data_ptr(),
                s_prev_out.data_ptr(),
                v_out.data_ptr(),
                h_eff_out.data_ptr(),
                tens_out.data_ptr(),
                g_wk_tick0.data_ptr(),
                s_traj.data_ptr() if s_traj is not None else 0,
                v_traj.data_ptr() if v_traj is not None else 0,
                ex_traj.data_ptr() if ex_traj is not None else 0,
                heff_traj.data_ptr() if heff_traj is not None else 0,
                smean_traj.data_ptr() if smean_traj is not None else 0,
                gwk_traj.data_ptr() if gwk_traj is not None else 0,
                B, C, H, W, K,
                float(dt), float(mu), float(damp), float(wk_kappa),
                1 if use_dilated_wave else 0,
                1 if has_mf else 0,
                1 if save_traj else 0,
                stream,
            )
        if err != 0:
            raise RuntimeError(f"launch_s2_stage_mono_fwd failed with CUDA error {err}")

        ctx.mark_non_differentiable(g_wk_tick0)
        if save_traj:
            ctx.save_for_backward(
                he_c, wdw_c, wpw_c, an_c, bi_c,
                wg_c if wg_c is not None else torch.empty(0, device=he_c.device),
                s_traj, v_traj, ex_traj, heff_traj,
                smean_traj if smean_traj is not None else torch.empty(0, device=he_c.device),
                gwk_traj,
            )
            ctx.shapes = (ex_dw_w.shape, ex_pw_w.shape, aniso.shape, bias.shape, w_global.shape if has_mf else None)
            ctx.params = (B, C, H, W, K, float(dt), float(mu), float(damp), float(wk_kappa), bool(use_dilated_wave), has_mf)
        return s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0

    @staticmethod
    def backward(ctx, d_s_out, d_s_prev_out, d_v_out, d_h_eff_out, d_tens_out, _d_gwk0):
        he_c, wdw_c, wpw_c, an_c, bi_c, wg_c, s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj = ctx.saved_tensors
        lib = _load_s2_cuda_ext(he_c.device)
        wdw_shape, wpw_shape, an_shape, bi_shape, wg_shape = ctx.shapes
        B, C, H, W, K, dt, mu, damp, wk_kappa, use_dil, has_mf = ctx.params
        HW = H * W
        dev = he_c.device

        d_s_cur = d_s_out.contiguous() if d_s_out is not None else torch.zeros_like(he_c)
        d_s_prev = d_s_prev_out.contiguous() if d_s_prev_out is not None else None
        d_v_cur = d_v_out.contiguous() if d_v_out is not None else torch.zeros_like(he_c)
        d_heff_final = d_h_eff_out.contiguous() if d_h_eff_out is not None else torch.zeros_like(he_c)
        d_tens_final = d_tens_out.contiguous() if d_tens_out is not None else torch.zeros((B, C, H, W), device=dev, dtype=torch.float32)

        zero_heff = torch.zeros_like(he_c) if K > 1 else None
        zero_tens = torch.zeros((B, C, H, W), device=dev, dtype=torch.float32) if K > 1 else None

        d_h_ext_acc = torch.zeros_like(he_c)
        d_w_dw = torch.zeros_like(wdw_c)
        d_w_pw = torch.zeros_like(wpw_c)
        d_aniso = torch.zeros_like(an_c)
        d_bias = torch.zeros_like(bi_c)
        d_w_global = torch.zeros_like(wg_c) if has_mf else None
        d_s_next = torch.empty_like(he_c)
        d_v_next = torch.empty_like(he_c)

        use_fused_bwd = (C, H, W) in ((4, 12, 12), (5, 6, 6))
        d_ex_buf = None if use_fused_bwd else torch.empty_like(he_c)
        d_g_wk_ps = None if use_fused_bwd else torch.empty((B,), device=dev, dtype=torch.float32)
        d_s_mean = (None if (use_fused_bwd or not has_mf) else torch.empty((B, C, 3), device=dev, dtype=torch.float32))

        with torch.cuda.device_of(he_c):
            stream = torch.cuda.current_stream(dev).cuda_stream
            for k in range(K - 1, -1, -1):
                d_ho = d_heff_final if k == K - 1 else zero_heff
                d_to = d_tens_final if k == K - 1 else zero_tens
                dil = 2 if (use_dil and (k % 2 == 1)) else 1
                if use_fused_bwd:
                    err = lib.launch_s2_stage_mono_bwd(
                        s_traj[k].data_ptr(),
                        v_traj[k].data_ptr(),
                        he_c.data_ptr(),
                        ex_traj[k].data_ptr(),
                        wdw_c.data_ptr(),
                        wpw_c.data_ptr(),
                        an_c.data_ptr(),
                        bi_c.data_ptr(),
                        wg_c.data_ptr() if has_mf else 0,
                        smean_traj[k].data_ptr() if has_mf else 0,
                        gwk_traj[k].data_ptr(),
                        heff_traj[k].data_ptr(),
                        d_s_cur.data_ptr(),
                        d_v_cur.data_ptr(),
                        d_ho.data_ptr(),
                        d_to.data_ptr(),
                        d_s_next.data_ptr(),
                        d_v_next.data_ptr(),
                        d_h_ext_acc.data_ptr(),
                        d_w_dw.data_ptr(),
                        d_w_pw.data_ptr(),
                        d_aniso.data_ptr(),
                        d_bias.data_ptr(),
                        d_w_global.data_ptr() if d_w_global is not None else 0,
                        B, C, H, W, dil, dt, mu, damp, wk_kappa, 1 if has_mf else 0, stream,
                    )
                    if err != 0:
                        raise RuntimeError(f"launch_s2_stage_mono_bwd failed with CUDA error {err}")
                else:
                    d_g_wk_ps.zero_()  # type: ignore[union-attr]
                    if d_s_mean is not None:
                        d_s_mean.zero_()
                    err1 = lib.launch_s2_baoab_tick_ps_bwd(
                        s_traj[k].data_ptr(),
                        v_traj[k].data_ptr(),
                        he_c.data_ptr(),
                        ex_traj[k].data_ptr(),
                        an_c.data_ptr(),
                        bi_c.data_ptr(),
                        wg_c.data_ptr() if has_mf else 0,
                        smean_traj[k].data_ptr() if has_mf else 0,
                        gwk_traj[k].data_ptr(),
                        heff_traj[k].data_ptr(),
                        d_s_cur.data_ptr(),
                        d_v_cur.data_ptr(),
                        d_ho.data_ptr(),
                        d_to.data_ptr(),
                        d_s_next.data_ptr(),
                        d_v_next.data_ptr(),
                        d_h_ext_acc.data_ptr(),
                        d_ex_buf.data_ptr(),  # type: ignore[union-attr]
                        d_aniso.data_ptr(),
                        d_bias.data_ptr(),
                        d_w_global.data_ptr() if d_w_global is not None else 0,
                        d_s_mean.data_ptr() if d_s_mean is not None else 0,
                        d_g_wk_ps.data_ptr(),  # type: ignore[union-attr]
                        B, C, HW, dt, mu, damp, 1 if has_mf else 0, stream,
                    )
                    if err1 != 0:
                        raise RuntimeError(f"launch_s2_baoab_tick_ps_bwd failed with CUDA error {err1}")
                    err2 = lib.launch_s2_ex_dw_pw_wk_bwd(
                        s_traj[k].data_ptr(),
                        wdw_c.data_ptr(),
                        wpw_c.data_ptr(),
                        d_ex_buf.data_ptr(),  # type: ignore[union-attr]
                        d_s_mean.data_ptr() if d_s_mean is not None else 0,
                        d_g_wk_ps.data_ptr(),  # type: ignore[union-attr]
                        d_s_next.data_ptr(),
                        d_w_dw.data_ptr(),
                        d_w_pw.data_ptr(),
                        B, C, H, W, dil, wk_kappa, 1 if has_mf else 0, stream,
                    )
                    if err2 != 0:
                        raise RuntimeError(f"launch_s2_ex_dw_pw_wk_bwd failed with CUDA error {err2}")

                if k == K - 1 and d_s_prev is not None:
                    d_s_next.add_(d_s_prev)
                d_s_cur, d_s_next = d_s_next, d_s_cur
                d_v_cur, d_v_next = d_v_next, d_v_cur

        # Initial s = h_ext feeds directly into tick 0
        d_h_ext_acc.add_(d_s_cur)
        return (
            d_h_ext_acc,
            d_w_dw.view(wdw_shape),
            d_w_pw.view(wpw_shape),
            d_aniso.view(an_shape),
            d_bias.view(bi_shape),
            d_w_global.view(wg_shape) if (has_mf and d_w_global is not None) else None,
            None, None, None, None, None, None, None,
        )


def fused_s2_stage_mono(
    h_ext: Tensor,
    ex_dw_w: Tensor,
    ex_pw_w: Tensor,
    aniso: Tensor,
    bias: Tensor,
    w_global: Tensor | None,
    k_ticks: int,
    dt: float,
    mu: float,
    damp: float,
    wk_kappa: float,
    use_dilated_wave: bool = False,
    use_mean_field: bool = False,
):
    return S2StageMonoFunction.apply(
        h_ext, ex_dw_w, ex_pw_w, aniso, bias, w_global,
        int(k_ticks), float(dt), float(mu), float(damp), float(wk_kappa),
        bool(use_dilated_wave), bool(use_mean_field),
    )


class CUDAGraphTrainer:
    """Captures full fwd + static masked loss + bwd + clip + AdamW into ONE static CUDA Graph."""

    def __init__(
        self,
        model: torch.nn.Module,
        loss_fn,
        *,
        batch_size: int,
        lr: float,
        weight_decay: float = 1e-4,
        grad_clip: float = 2.0,
        device: torch.device | str = "cuda",
        with_lock_states: bool = True,
        warmup_steps: int = 3,
        batch_fn=None,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.dev = torch.device(device)
        self.grad_clip = float(grad_clip)
        self.with_lock_states = bool(with_lock_states)
        self.batch_fn = batch_fn

        B = int(batch_size)
        self.el_buf = torch.zeros((B, 24, 24, 3), device=self.dev, dtype=torch.float32)
        self.er_buf = torch.zeros((B, 24, 24, 3), device=self.dev, dtype=torch.float32)
        self.gt_p_buf = torch.zeros((B, 8), device=self.dev, dtype=torch.float32)
        self.gt_off_buf = torch.zeros((B, 8, 2), device=self.dev, dtype=torch.float32)
        self.gt_db_buf = torch.zeros((B,), device=self.dev, dtype=torch.float32)
        self.gt_dm_buf = torch.zeros((B,), device=self.dev, dtype=torch.float32)
        self.gt_dl_buf = torch.zeros((B,), device=self.dev, dtype=torch.float32) if with_lock_states else None
        self.gt_sl_buf = torch.zeros((B,), device=self.dev, dtype=torch.float32) if with_lock_states else None
        self.lr_t = torch.tensor(float(lr), device=self.dev, dtype=torch.float32)
        self.loss_out = torch.zeros((), device=self.dev, dtype=torch.float32)

        try:
            self.opt = torch.optim.AdamW(
                list(model.parameters()),
                lr=self.lr_t,
                weight_decay=float(weight_decay),
                capturable=True,
                fused=True,
            )
        except Exception:
            self.opt = torch.optim.AdamW(
                list(model.parameters()),
                lr=self.lr_t,
                weight_decay=float(weight_decay),
                capturable=True,
                foreach=True,
            )

        def _one_step() -> Tensor:
            if self.batch_fn is not None:
                batch = self.batch_fn()
                el_in, er_in, gp, go, gdb, gdm = batch[:6]
                out = self.model(el_in, er_in)
                if self.with_lock_states:
                    loss = self.loss_fn(out, gp, go, gdb, gdm, batch[6], batch[7])
                else:
                    loss = self.loss_fn(out, gp, go, gdb, gdm)
            else:
                out = self.model(self.el_buf, self.er_buf)
                if self.with_lock_states:
                    loss = self.loss_fn(
                        out, self.gt_p_buf, self.gt_off_buf, self.gt_db_buf, self.gt_dm_buf, self.gt_dl_buf, self.gt_sl_buf
                    )
                else:
                    loss = self.loss_fn(out, self.gt_p_buf, self.gt_off_buf, self.gt_db_buf, self.gt_dm_buf)
            self.opt.zero_grad(set_to_none=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.opt.step()
            self.loss_out.copy_(loss.detach())
            return loss

        # Side-stream warmup initializes AdamW moments & cuDNN workspaces before capture
        self.model.train()
        side = torch.cuda.Stream(device=self.dev)
        side.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(side):
            for _ in range(int(warmup_steps)):
                _one_step()
        torch.cuda.current_stream(self.dev).wait_stream(side)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            _one_step()

    def step(
        self,
        el: Tensor,
        er: Tensor,
        gt_p: Tensor,
        gt_off: Tensor,
        gt_db: Tensor,
        gt_dm: Tensor,
        gt_dl: Tensor | None = None,
        gt_sl: Tensor | None = None,
        *,
        lr_now: float | None = None,
    ) -> Tensor:
        self.el_buf.copy_(el)
        self.er_buf.copy_(er)
        self.gt_p_buf.copy_(gt_p)
        self.gt_off_buf.copy_(gt_off)
        self.gt_db_buf.copy_(gt_db)
        self.gt_dm_buf.copy_(gt_dm)
        if self.with_lock_states:
            if gt_dl is not None:
                self.gt_dl_buf.copy_(gt_dl)  # type: ignore[union-attr]
            if gt_sl is not None:
                self.gt_sl_buf.copy_(gt_sl)  # type: ignore[union-attr]
        if lr_now is not None:
            self.lr_t.fill_(float(lr_now))
        self.graph.replay()
        return self.loss_out


def capture_cuda_graph_infer(model: torch.nn.Module, sample_el: Tensor, sample_er: Tensor):
    """Capture eval-mode forward into a static CUDA Graph; returns (replay_fn, out_dict)."""
    model.eval()
    dev = sample_el.device
    el_buf = sample_el.clone()
    er_buf = sample_er.clone()
    side = torch.cuda.Stream(device=dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side), torch.no_grad():
        for _ in range(3):
            model(el_buf, er_buf)
    torch.cuda.current_stream(dev).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.no_grad():
        out_static = model(el_buf, er_buf)

    def _run(el: Tensor, er: Tensor):
        el_buf.copy_(el)
        er_buf.copy_(er)
        graph.replay()
        return out_static

    return _run, out_static


def s2_cortex_infer_mega(
    cortex: torch.nn.Module,
    eye_left: Tensor,
    eye_right: Tensor,
    *,
    k_override: int | None = None,
) -> Dict[str, Tensor]:
    """Single-launch SM_86 full-cortex eval() inference megakernel (c0=4, c1=5)."""
    import math

    lib = _load_s2_cuda_ext(eye_left.device)
    if lib is None:
        raise RuntimeError("S2 CUDA extension unavailable")
    if not (eye_left.is_cuda and eye_right.is_cuda):
        raise ValueError("eye_left and eye_right must be CUDA float32 tensors")
    if int(cortex.c0) != 4 or int(cortex.c1) != 5 or bool(getattr(cortex, "use_cl30_stereo", False)):
        raise ValueError("s2_cortex_infer_mega requires c0=4, c1=5, use_cl30_stereo=False")

    el = eye_left.contiguous()
    er = eye_right.contiguous()
    B = int(el.shape[0])
    dev = el.device
    k_ticks = int(cortex.k_ticks) if k_override is None else int(k_override)
    dt = float(cortex.dt)
    mu = float(cortex.mu)
    damp = math.exp(-(2.0 * float(cortex.alpha) + 0.5) * dt)
    wk_kappa = float(cortex.wk_kappa)
    use_dil = 1 if bool(cortex.use_dilated_wave) else 0
    use_mf = 1 if (bool(cortex.use_mean_field) and cortex.stage0.w_global is not None) else 0

    def _p(t) -> int:
        return int(t.data_ptr()) if t is not None else 0

    logits_out = torch.empty((B, 8), device=dev, dtype=torch.float32)
    bearing_out = torch.empty((B, 8, 2), device=dev, dtype=torch.float32)
    dc_out = torch.empty((B,), device=dev, dtype=torch.float32)
    dl_out = torch.empty((B,), device=dev, dtype=torch.float32)
    sl_out = torch.empty((B,), device=dev, dtype=torch.float32)
    disp_out = torch.empty((B,), device=dev, dtype=torch.float32)
    gl_out = torch.empty((B,), device=dev, dtype=torch.float32)
    wk_out = torch.empty((B,), device=dev, dtype=torch.float32)

    with torch.cuda.device_of(el):
        stream = torch.cuda.current_stream(dev).cuda_stream
        err = lib.launch_s2_cortex_infer_mega(
            _p(el), _p(er),
            _p(cortex.proj0.weight), _p(cortex.proj0.bias),
            _p(cortex.stage0.ex_dw.weight), _p(cortex.stage0.ex_pw.weight),
            _p(cortex.stage0.aniso), _p(cortex.stage0.bias_s), _p(cortex.stage0.w_global if use_mf else None),
            _p(cortex.proj1.weight), _p(cortex.proj1.bias),
            _p(cortex.stage1.ex_dw.weight), _p(cortex.stage1.ex_pw.weight),
            _p(cortex.stage1.aniso), _p(cortex.stage1.bias_s), _p(cortex.stage1.w_global if use_mf else None),
            _p(cortex.proj2_dw.weight), _p(cortex.proj2_pw.weight), _p(cortex.proj2_pw.bias),
            _p(cortex.stage2.ex_dw.weight), _p(cortex.stage2.ex_pw.weight),
            _p(cortex.stage2.aniso), _p(cortex.stage2.bias_s), _p(cortex.stage2.w_global if use_mf else None),
            _p(cortex.readout.weight), _p(cortex.readout.bias),
            _p(cortex.door_color_head.weight), _p(cortex.door_color_head.bias),
            _p(cortex.door_locked_head.weight), _p(cortex.door_locked_head.bias),
            _p(cortex.switch_locked_head.weight), _p(cortex.switch_locked_head.bias),
            _p(cortex.loc_head.weight), _p(cortex.loc_head.bias),
            _p(logits_out), _p(bearing_out),
            _p(dc_out), _p(dl_out), _p(sl_out),
            _p(disp_out), _p(gl_out), _p(wk_out),
            B, k_ticks, dt, mu, damp, wk_kappa, use_dil, use_mf, stream,
        )
    if err != 0:
        raise RuntimeError(f"launch_s2_cortex_infer_mega failed with CUDA error {err}")
    return {
        "logits": logits_out,
        "bearing_xy": bearing_out,
        "door_color_logit": dc_out,
        "door_locked_logit": dl_out,
        "switch_locked_logit": sl_out,
        "disparity": disp_out,
        "glial_ps": gl_out,
        "wk_edef_ps": wk_out,
    }


__all__ = [
    "S2_CUDA_SRC",
    "s2_cuda_available",
    "compile_and_audit_s2_sm86_kernels",
    "fused_s2_wk_edef",
    "fused_s2_baoab_tick",
    "fused_s2_stage_mono",
    "CUDAGraphTrainer",
    "capture_cuda_graph_infer",
    "s2_cortex_infer_mega",
]
