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
"""Bounded bitwise-XOR suffix induction cache & great-circle S^(d-1) geodesic step.

Clean-room Holofield adaptation of S-BIC's non-parametric induction cache (Block 4)
and spherical great-circle embedding step (Block 1), keeping strictly O(W) fixed
memory (3,328 B = 3.25 KiB @ W=256) with autonomous NE rule-flip discounting.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch import Tensor

_MASK_56BIT = (1 << 56) - 1


class BitwiseXORInductionCache:
    """Fixed-size 56-bit (7-byte) rolling XOR suffix induction cache with NE invalidation.

    Memory layout @ window_size=256:
      - `keys`:     (256,) uint64  = 2,048 B
      - `next_sym`: (256,) uint8   =   256 B
      - `weights`:  (256,) float32 = 1,024 B
      - Total:                       3,328 B (3.25 KiB)
    """

    def __init__(self, window_size: int = 256, n_symbols: int = 8, key_len: int = 7) -> None:
        if not (1 <= int(key_len) <= 7):
            raise ValueError(f"key_len must be in [1, 7] for 56-bit uint64 key, got {key_len}")
        self.window_size = int(window_size)
        self.n_symbols = int(n_symbols)
        self.key_len = int(key_len)
        self._key_mask = (1 << (8 * self.key_len)) - 1

        self.keys = np.zeros((self.window_size,), dtype=np.uint64)
        self.next_sym = np.zeros((self.window_size,), dtype=np.uint8)
        self.weights = np.zeros((self.window_size,), dtype=np.float32)
        self.write_idx: int = 0
        self.filled: int = 0
        self.rolling_key: int = 0

    @property
    def nbytes(self) -> int:
        return int(self.keys.nbytes + self.next_sym.nbytes + self.weights.nbytes)

    def reset(self) -> None:
        self.keys.fill(0)
        self.next_sym.fill(0)
        self.weights.fill(0.0)
        self.write_idx = 0
        self.filled = 0
        self.rolling_key = 0

    def observe(self, symbol: int, weight: float = 1.0) -> None:
        """Record `(rolling_key -> symbol)` in the ring buffer and shift key by 1 byte."""
        sym_u8 = int(symbol) & 0xFF
        idx = self.write_idx
        self.keys[idx] = np.uint64(self.rolling_key & self._key_mask)
        self.next_sym[idx] = np.uint8(sym_u8)
        self.weights[idx] = np.float32(max(0.0, float(weight)))
        self.write_idx = (idx + 1) % self.window_size
        self.filled = min(self.window_size, self.filled + 1)
        self.rolling_key = ((self.rolling_key << 8) | sym_u8) & self._key_mask & _MASK_56BIT

    def apply_ne_discount(self, ne_level: float) -> float:
        """Autonomously discount stale sequence weights during NE unexpected-uncertainty spikes."""
        ne = float(ne_level)
        if ne < 0.55 or self.filled == 0:
            return 1.0
        factor = max(0.05, 1.0 - 1.2 * ne)
        self.weights[: self.filled] *= np.float32(factor)
        return factor

    def query(
        self,
        model_probs: np.ndarray,
        *,
        confidence: float = 0.5,
        max_blend: float = 0.85,
    ) -> Dict[str, object]:
        """Match current 7-byte suffix via vectorized XOR and blend successor probs."""
        p_mod = np.asarray(model_probs, dtype=np.float64).ravel()
        if p_mod.size != self.n_symbols:
            raise ValueError(f"Expected model_probs of length {self.n_symbols}, got {p_mod.size}")
        s_mod = float(p_mod.sum())
        if s_mod <= 1e-12:
            p_mod = np.full((self.n_symbols,), 1.0 / float(self.n_symbols), dtype=np.float64)
        else:
            p_mod = p_mod / s_mod

        if self.filled == 0:
            return {
                "blended_probs": p_mod,
                "p_cache": np.zeros((self.n_symbols,), dtype=np.float64),
                "max_depth": 0,
                "blend_w": 0.0,
            }

        n = self.filled
        cur_key = np.uint64(self.rolling_key & self._key_mask)
        xor = np.bitwise_xor(self.keys[:n], cur_key)
        # Count contiguous matching trailing bytes from LSB upward (0..key_len)
        depths = np.zeros((n,), dtype=np.int32)
        still_matching = np.ones((n,), dtype=bool)
        for byte_idx in range(self.key_len):
            byte_slice = (xor >> np.uint64(8 * byte_idx)) & np.uint64(0xFF)
            hit = still_matching & (byte_slice == 0)
            depths[hit] = byte_idx + 1
            still_matching = hit

        valid = (depths >= 1) & (self.next_sym[:n] < self.n_symbols) & (self.weights[:n] > 1e-6)
        if not bool(valid.any()):
            return {
                "blended_probs": p_mod,
                "p_cache": np.zeros((self.n_symbols,), dtype=np.float64),
                "max_depth": 0,
                "blend_w": 0.0,
            }

        v_depths = depths[valid]
        v_syms = self.next_sym[:n][valid]
        v_w = (2.0 ** v_depths.astype(np.float64)) * self.weights[:n][valid].astype(np.float64)
        total_w = float(v_w.sum())
        max_depth = int(v_depths.max())
        if total_w < 1e-4 or max_depth == 0:
            return {
                "blended_probs": p_mod,
                "p_cache": np.zeros((self.n_symbols,), dtype=np.float64),
                "max_depth": 0,
                "blend_w": 0.0,
            }

        counts = np.zeros((self.n_symbols,), dtype=np.float64)
        np.add.at(counts, v_syms, v_w)
        p_cache = counts / total_w
        conf = max(0.0, min(1.0, float(confidence)))
        blend_w = min(float(max_blend), (float(max_depth) / float(self.key_len)) * (1.0 - 0.65 * conf))
        blended = (1.0 - blend_w) * p_mod + blend_w * p_cache
        blended = blended / max(1e-12, float(blended.sum()))
        return {
            "blended_probs": blended,
            "p_cache": p_cache,
            "max_depth": max_depth,
            "blend_w": float(blend_w),
        }

    def state_dict(self) -> Dict[str, object]:
        return {
            "window_size": self.window_size,
            "n_symbols": self.n_symbols,
            "key_len": self.key_len,
            "keys": [int(x) for x in self.keys[: self.filled].tolist()],
            "next_sym": [int(x) for x in self.next_sym[: self.filled].tolist()],
            "weights": [float(x) for x in self.weights[: self.filled].tolist()],
            "write_idx": int(self.write_idx),
            "filled": int(self.filled),
            "rolling_key": int(self.rolling_key),
        }

    def load_state_dict(self, data: Dict[str, object]) -> None:
        self.reset()
        filled = min(self.window_size, int(data.get("filled", 0)))
        if filled > 0:
            ks = data.get("keys", [])
            ns = data.get("next_sym", [])
            ws = data.get("weights", [])
            if isinstance(ks, list) and isinstance(ns, list) and isinstance(ws, list):
                m = min(filled, len(ks), len(ns), len(ws))
                self.keys[:m] = np.array(ks[:m], dtype=np.uint64)
                self.next_sym[:m] = np.array(ns[:m], dtype=np.uint8)
                self.weights[:m] = np.array(ws[:m], dtype=np.float32)
                self.filled = m
        self.write_idx = int(data.get("write_idx", 0)) % self.window_size
        self.rolling_key = int(data.get("rolling_key", 0)) & self._key_mask & _MASK_56BIT


def geodesic_sphere_step(u: Tensor, grad: Tensor, lr: float, eps: float = 1e-8) -> Tensor:
    """Exact great-circle Riemannian step on unit sphere S^(d-1) (zero RMSNorm required)."""
    u_n = u / u.norm(dim=-1, keepdim=True).clamp_min(eps)
    dot = (grad * u_n).sum(dim=-1, keepdim=True)
    g_tan = grad - dot * u_n
    g_norm = g_tan.norm(dim=-1, keepdim=True)
    theta = float(lr) * g_norm
    d_hat = torch.where(g_norm > eps, g_tan / g_norm.clamp_min(eps), torch.zeros_like(g_tan))
    u_new = torch.cos(theta) * u_n - torch.sin(theta) * d_hat
    return u_new / u_new.norm(dim=-1, keepdim=True).clamp_min(eps)


__all__ = [
    "BitwiseXORInductionCache",
    "geodesic_sphere_step",
]
