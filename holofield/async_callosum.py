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
"""Asynchronous GPU Callosum Wave Daemon & pinned zero-copy CallosumSeqLock.

Clean-room implementation of canonical odd/even generation SeqLock semantics
(Linux kernel seqlock.h pattern; Lean 4 module
`BilateralZeroDivisorAndCliffordErgodicity.lean` Theorem 7) paired with a
non-blocking `torch.cuda.Stream` background wave/DMN loop publishing compact
48 B (`12 x float32`) snapshots into a page-locked (`pin_memory=True`) host
buffer. The CPU executive calls lock-free `read_watch()` with zero
`torch.cuda.synchronize()` host stalls and drops any odd/straddling snapshot.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

import torch
from torch import Tensor

from holofield.hemispheres import (
    bilateral_16d_fold_observe,
    decode_bilateral_left,
    decode_bilateral_right,
)
from holofield.spinor_math import polyphonic_chord_lock, quat_mul
from holofield.wave_bus import biharmonic_enstrophy_damp, su2_orthant_bitmask

_SNAPSHOT_FLOATS = 12


def seq_lock_accept(seq_begin: int, seq_end: int) -> bool:
    """Accept snapshot iff generation is even (quiescent) and unchanged across read."""
    return (int(seq_begin) % 2 == 0) and (int(seq_begin) == int(seq_end))


def fma_unit_polish_quat(q: Tensor) -> Tensor:
    """Single-pass zero-SFU, zero-division FMA unit-sphere Newton polisher (unit carriers only).

    Computes q * (1.5 - 0.5 * ||q||^2). Never apply to sub-unit QCPF envelopes Psi_i.
    """
    q2 = (q * q).sum(dim=-1, keepdim=True)
    return q * torch.add(torch.full_like(q2, 1.5), q2, alpha=-0.5)


@dataclass(frozen=True)
class CallosumWaveSnapshot:
    """Immutable atomic snapshot published by AsyncCallosumWaveDaemon."""

    generation: int
    seq: int
    su2_chord: Tuple[float, float, float, float]
    sigma_bilat: float
    orthant_coverage: int
    orthant_mask: int
    glial_tension: float
    e_consonance: float
    e_dissonance: float
    wave_ticks: int
    checksum: float

    def is_valid(self, tol: float = 1e-3) -> bool:
        qw, qx, qy, qz = self.su2_chord
        q_norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if abs(q_norm - 1.0) > tol:
            return False
        s_chk = (
            qw
            + qx
            + qy
            + qz
            + self.sigma_bilat
            + float(self.orthant_coverage)
            + float(self.orthant_mask)
            + self.glial_tension
            + self.e_consonance
            + self.e_dissonance
            + float(self.wave_ticks)
        )
        return abs(s_chk - self.checksum) <= max(tol, 1e-4 * abs(self.checksum))

    def to_dict(self) -> Dict[str, object]:
        return {
            "generation": int(self.generation),
            "seq": int(self.seq),
            "su2_chord": [round(float(x), 6) for x in self.su2_chord],
            "sigma_bilat": round(float(self.sigma_bilat), 6),
            "orthant_coverage": int(self.orthant_coverage),
            "orthant_mask": int(self.orthant_mask),
            "glial_tension": round(float(self.glial_tension), 6),
            "e_consonance": round(float(self.e_consonance), 6),
            "e_dissonance": round(float(self.e_dissonance), 6),
            "wave_ticks": int(self.wave_ticks),
        }


class CallosumSeqLock:
    """Canonical odd/even SeqLock guarding a 48 B pinned host snapshot buffer."""

    def __init__(self, pin_memory: bool | None = None) -> None:
        use_pin = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
        self._seq: int = 0
        self._host_buf = torch.zeros((_SNAPSHOT_FLOATS,), dtype=torch.float32, pin_memory=use_pin)
        # Initialize quiescent valid generation 0 with unit quaternion [1, 0, 0, 0]
        self._host_buf[0] = 1.0
        self._host_buf[11] = 1.0
        self.pin_memory: bool = use_pin
        self.published_count: int = 0
        self.accepted_reads: int = 0
        self.dropped_reads: int = 0
        self.torn_checksum_failures: int = 0

    @property
    def nbytes(self) -> int:
        return int(self._host_buf.numel() * self._host_buf.element_size())

    def publish(self, pkt_cpu: Tensor) -> int:
        """Writer-side publish: odd while copying, even upon completion."""
        odd_seq = self._seq + 1
        self._seq = odd_seq
        self._host_buf.copy_(pkt_cpu, non_blocking=False)
        even_seq = odd_seq + 1
        self._seq = even_seq
        self.published_count += 1
        return even_seq

    def read_watch(self) -> Optional[CallosumWaveSnapshot]:
        """Lock-free, zero-CUDA-sync CPU reader ("read at watch")."""
        sb = self._seq
        if (sb & 1) != 0:
            self.dropped_reads += 1
            return None
        raw = self._host_buf.clone()
        se = self._seq
        if not seq_lock_accept(sb, se):
            self.dropped_reads += 1
            return None
        vals = raw.tolist()
        snap = CallosumWaveSnapshot(
            generation=se // 2,
            seq=se,
            su2_chord=(float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])),
            sigma_bilat=float(vals[4]),
            orthant_coverage=int(round(vals[5])),
            orthant_mask=int(round(vals[6])),
            glial_tension=float(vals[7]),
            e_consonance=float(vals[8]),
            e_dissonance=float(vals[9]),
            wave_ticks=int(round(vals[10])),
            checksum=float(vals[11]),
        )
        if not snap.is_valid():
            self.torn_checksum_failures += 1
        self.accepted_reads += 1
        return snap


def _cayley_rotor_2d(angle: float) -> Tuple[float, float]:
    t = math.tan(0.5 * float(angle))
    t2 = t * t
    inv = 1.0 / (1.0 + t2)
    return (1.0 - t2) * inv, (2.0 * t) * inv


class AsyncCallosumWaveDaemon:
    """Persistent non-blocking GPU wave/DMN loop publishing via CallosumSeqLock."""

    def __init__(
        self,
        device: str | torch.device | None = None,
        *,
        n_pairs: int = 8,
        micro_steps_per_publish: int = 16,
        publish_interval_s: float = 0.0,
        mode: Literal["CREATIVE", "LOGIC"] = "CREATIVE",
        seed: int = 2026,
    ) -> None:
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self._use_cuda = (self.device.type == "cuda") and torch.cuda.is_available()
        self.n_pairs = max(1, int(n_pairs))
        self.micro_steps_per_publish = max(1, int(micro_steps_per_publish))
        self.publish_interval_s = max(0.0, float(publish_interval_s))
        self.mode: Literal["CREATIVE", "LOGIC"] = mode
        self._seed = int(seed)

        self.seqlock = CallosumSeqLock(pin_memory=self._use_cuda)
        self._stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=self.device) if self._use_cuda else None
        )
        self._copy_event: Optional[torch.cuda.Event] = (
            torch.cuda.Event() if self._use_cuda else None
        )
        self._staging_pinned = torch.zeros(
            (_SNAPSHOT_FLOATS,), dtype=torch.float32, pin_memory=self._use_cuda
        )
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._mode_lock = threading.Lock()
        self._corrupt_pending: float = 0.0
        self._wave_ticks: int = 0
        self._orthant_mask: int = 0
        self._mask_history: list[int] = []
        self._window_len: int = 128

        # Initialize GPU/device wave registers strictly on daemon stream
        gen = torch.Generator(device="cpu").manual_seed(self._seed)
        inv_s2 = 1.0 / math.sqrt(2.0)
        self._z1 = torch.tensor([inv_s2, 0.0], dtype=torch.float32, device=self.device)
        self._z2 = torch.tensor([inv_s2, 0.0], dtype=torch.float32, device=self.device)
        self._dt_phase = 0.73
        self._r1_c, self._r1_s = _cayley_rotor_2d(1.0 * self._dt_phase)
        w2 = math.sqrt(5.0) if self.mode == "CREATIVE" else 1.0
        self._r2_c, self._r2_s = _cayley_rotor_2d(w2 * self._dt_phase)

        q0 = torch.randn((self.n_pairs * 2, 4), generator=gen, dtype=torch.float32)
        q0 = q0 / q0.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self._psi_l = q0.to(self.device)
        self._psi_r = q0.roll(shifts=1, dims=0).to(self.device)
        # Balanced 16D observer (||a_L||^2 == ||a_R||^2 == 0.5)
        a_raw = torch.randn((self.n_pairs, 16), generator=gen, dtype=torch.float32)
        al = a_raw[:, :8] / a_raw[:, :8].norm(dim=-1, keepdim=True).clamp_min(1e-8) * inv_s2
        ar = a_raw[:, 8:] / a_raw[:, 8:].norm(dim=-1, keepdim=True).clamp_min(1e-8) * inv_s2
        self._a_obs = torch.cat([al, ar], dim=-1).to(self.device)
        self._dmn_field = torch.full((16,), 0.05, dtype=torch.float32, device=self.device)
        self._gpu_pkt = torch.zeros((_SNAPSHOT_FLOATS,), dtype=torch.float32, device=self.device)
        self._step_q_rotor = self._make_step_rotor(0.07, 0.11, 0.13)
        self._gpu_q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
        self._q_lock_error: Optional[BaseException] = None

    def _make_step_rotor(self, wx: float, wy: float, wz: float) -> Tensor:
        w2 = wx * wx + wy * wy + wz * wz
        inv_d = 1.0 / (1.0 + w2)
        return torch.tensor(
            [(1.0 - w2) * inv_d, 2.0 * wx * inv_d, 2.0 * wy * inv_d, 2.0 * wz * inv_d],
            dtype=torch.float32,
            device=self.device,
        )

    def set_mode(self, mode: Literal["CREATIVE", "LOGIC"], *, trigger_ahp: bool = False) -> None:
        with self._mode_lock:
            self.mode = mode
            w2 = math.sqrt(5.0) if mode == "CREATIVE" else 1.0
            self._r2_c, self._r2_s = _cayley_rotor_2d(w2 * self._dt_phase)
            if trigger_ahp:
                self._mask_history.clear()
                self._orthant_mask = 0

    def inject_unshared_corruption(self, magnitude: float = 1.0) -> None:
        with self._mode_lock:
            self._corrupt_pending = float(magnitude)

    def _advance_and_pack_on_device(self) -> None:
        with torch.no_grad():
            with self._mode_lock:
                r1c, r1s = self._r1_c, self._r1_s
                r2c, r2s = self._r2_c, self._r2_s
                corrupt_mag = self._corrupt_pending
                self._corrupt_pending = 0.0

            # Advance Clifford-torus phases & background SU(2) wave carrier (zero SFUs)
            z1x, z1y = float(self._z1[0].item()), float(self._z1[1].item())
            z2x, z2y = float(self._z2[0].item()), float(self._z2[1].item())
            mask_acc = 0
            for _ in range(self.micro_steps_per_publish):
                nz1x = r1c * z1x - r1s * z1y
                nz1y = r1s * z1x + r1c * z1y
                nz2x = r2c * z2x - r2s * z2y
                nz2y = r2s * z2x + r2c * z2y
                z1x, z1y, z2x, z2y = nz1x, nz1y, nz2x, nz2y
                code = ((1 if z1x >= 0.0 else 0) << 3) | ((1 if z1y >= 0.0 else 0) << 2) | (
                    (1 if z2x >= 0.0 else 0) << 1
                ) | (1 if z2y >= 0.0 else 0)
                mask_acc |= 1 << code
                self._mask_history.append(1 << code)
                if len(self._mask_history) > self._window_len:
                    self._mask_history = self._mask_history[-self._window_len :]
                self._gpu_q = quat_mul(self._step_q_rotor, self._gpu_q)
                # Zero-SFU, zero-division FMA Newton unit-sphere polisher
                self._gpu_q = fma_unit_polish_quat(self._gpu_q)
                self._wave_ticks += 1

            # Zero-SFU, zero-division Newton polisher on |z_k| = 1/sqrt(2) Clifford-torus phasors
            s1 = 1.5 - (z1x * z1x + z1y * z1y)
            s2 = 1.5 - (z2x * z2x + z2y * z2y)
            self._z1[0] = z1x * s1
            self._z1[1] = z1y * s1
            self._z2[0] = z2x * s2
            self._z2[1] = z2y * s2

            union_mask = mask_acc
            for m in self._mask_history:
                union_mask |= m
            self._orthant_mask = union_mask
            orthant_cov = union_mask.bit_count()

            # Evolve bilateral SU(2) pair & evaluate 1:2:3:4 harmonic chord + 16D syndrome
            self._psi_l = fma_unit_polish_quat(quat_mul(self._step_q_rotor.unsqueeze(0), self._psi_l))
            self._psi_r = fma_unit_polish_quat(quat_mul(self._gpu_q.unsqueeze(0), self._psi_r))
            ch = polyphonic_chord_lock(self._psi_l, self._psi_r)
            e_cons = ch["e_consonance"].mean()
            e_diss = ch["e_dissonance"].mean()

            x_16 = torch.cat(
                [self._psi_l.reshape(self.n_pairs, 8), self._psi_r.reshape(self.n_pairs, 8)], dim=-1
            )
            y_pos, y_neg = bilateral_16d_fold_observe(self._a_obs, x_16)
            if corrupt_mag != 0.0:
                corr = torch.zeros_like(y_pos)
                corr[:, :8] = corrupt_mag * self._a_obs[:, :8]
                y_pos = y_pos + corr
            xh_l = decode_bilateral_left(self._a_obs, y_pos, y_neg)
            xh_r = decode_bilateral_right(self._a_obs, y_pos, y_neg)
            sigma_bilat = (xh_l - xh_r).norm(dim=-1).max()

            # Biharmonic enstrophy-damped DMN glial tension scalar
            d_next, _ = biharmonic_enstrophy_damp(self._dmn_field, nu=0.04)
            mean_d = d_next.mean()
            d_next = d_next + 0.02 * mean_d / (1.0 + 0.25 * mean_d * mean_d)
            self._dmn_field = d_next
            glial_t = d_next.abs().mean()

            # Polish outgoing unit chord summary strictly on device (zero SFU, zero divide)
            q_out = fma_unit_polish_quat(self._gpu_q)
            self._gpu_pkt[:4].copy_(q_out)
            self._gpu_pkt[4] = sigma_bilat
            self._gpu_pkt[5] = float(orthant_cov)
            self._gpu_pkt[6] = float(self._orthant_mask)
            self._gpu_pkt[7] = glial_t
            self._gpu_pkt[8] = e_cons
            self._gpu_pkt[9] = e_diss
            self._gpu_pkt[10] = float(self._wave_ticks % 1048576)
            self._gpu_pkt[11] = self._gpu_pkt[:11].sum()

    def step_publish_once(self) -> int:
        """Execute one non-blocking stream step and publish into the host SeqLock."""
        if self._stream is not None and self._copy_event is not None:
            with torch.cuda.stream(self._stream):
                self._advance_and_pack_on_device()
                self._staging_pinned.copy_(self._gpu_pkt, non_blocking=True)
                self._copy_event.record(self._stream)
            # Synchronize only the background copy event (never the global CUDA device).
            self._copy_event.synchronize()
        else:
            self._advance_and_pack_on_device()
            self._staging_pinned.copy_(self._gpu_pkt, non_blocking=False)
        return self.seqlock.publish(self._staging_pinned)

    def _worker_loop(self) -> None:
        try:
            while not self._stop_evt.is_set():
                self.step_publish_once()
                if self.publish_interval_s > 0.0:
                    time.sleep(self.publish_interval_s)
        except BaseException as exc:
            self._q_lock_error = exc

    def start(self) -> "AsyncCallosumWaveDaemon":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_evt.clear()
        self._q_lock_error = None
        # Publish one initial valid snapshot before spinning up the background thread
        self.step_publish_once()
        self._thread = threading.Thread(
            target=self._worker_loop, name="HolofieldAsyncCallosum", daemon=True
        )
        self._thread.start()
        return self

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def read_watch(self) -> Optional[CallosumWaveSnapshot]:
        """Lock-free CPU executive poll ('read at watch'); zero CUDA sync calls."""
        return self.seqlock.read_watch()

    def __enter__(self) -> "AsyncCallosumWaveDaemon":
        return self.start()

    def __exit__(self, *args) -> None:
        self.stop()


__all__ = [
    "seq_lock_accept",
    "fma_unit_polish_quat",
    "CallosumWaveSnapshot",
    "CallosumSeqLock",
    "AsyncCallosumWaveDaemon",
]
