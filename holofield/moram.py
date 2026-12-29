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
"""Phase 3A Product-Key MoRAM (16,384 buckets), CuckooTombstoneFilter (64 KiB), & mmap PBKC.

Design constraints:
  - Router memory: exactly 16 KiB (`C1`, `C2` each `(128, 16)` FP32)
  - Tombstone filter: exactly 64 KiB (`2 x 16,384` uint16 cuckoo tables)
  - Zero SVD: incremental modified Gram-Schmidt rank-1 orthogonalized delta writes
  - Zero cross-bucket leak: disjoint buckets indexed by `(arg_max(k_lo @ C1^T), arg_max(k_hi @ C2^T))`
  - Mmap cartridge: `magic = b"PBKC0001"`, read-only `mmap`, COW overlay + tombstone (<= 4.06 MiB live RAM)
"""

from __future__ import annotations

import hashlib
import math
import mmap
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

PBKC_MAGIC = b"PBKC0001"
_HEADER_FMT = "<8sIIII"  # magic(8), version(4), n_half(4), slot_dim(4), n_entries(4)
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_MAX_LIVE_RAM_BYTES = 4_259_840  # 4.0625 MiB cap


def _hash_pair(key_u64: int, table_len: int) -> Tuple[int, int, int]:
    """Derive deterministic (idx1, idx2, fp16_nonzero) from a 64-bit key."""
    b = struct.pack("<Q", int(key_u64) & 0xFFFFFFFFFFFFFFFF)
    d = hashlib.blake2b(b, digest_size=8).digest()
    h1 = int.from_bytes(d[0:4], "little")
    h2 = int.from_bytes(d[4:8], "little")
    fp = (h1 ^ (h2 >> 16)) & 0xFFFF
    if fp == 0:
        fp = 1
    i1 = h1 % table_len
    # Standard partial-key cuckoo alternate bucket: i2 = i1 ^ hash(fp)
    f_mix = (fp * 0x5BD1E995) & 0xFFFFFFFF
    i2 = (i1 ^ f_mix) % table_len
    if i2 == i1:
        i2 = (i1 + 1) % table_len
    return i1, i2, fp


def key_vec_to_u64(key_vec: Tensor | np.ndarray) -> int:
    """Stable 64-bit key identifier derived from a key vector."""
    arr = np.asarray(key_vec.detach().cpu().numpy() if isinstance(key_vec, Tensor) else key_vec, dtype=np.float32)
    return int.from_bytes(hashlib.blake2b(arr.tobytes(), digest_size=8).digest(), "little")


class CuckooTombstoneFilter:
    """Bounded 64 KiB two-table uint16 cuckoo tombstone filter (`2 x 16,384 x 2 B = 65,536 B`)."""

    def __init__(self, table_slots: int = 16384, max_kicks: int = 64) -> None:
        self.table_slots = int(table_slots)
        self.max_kicks = int(max_kicks)
        self.t1 = np.zeros((self.table_slots,), dtype=np.uint16)
        self.t2 = np.zeros((self.table_slots,), dtype=np.uint16)
        self.count: int = 0

    @property
    def nbytes(self) -> int:
        return int(self.t1.nbytes + self.t2.nbytes)

    def clear(self) -> None:
        self.t1.fill(0)
        self.t2.fill(0)
        self.count = 0

    def contains(self, key_u64: int) -> bool:
        i1, i2, fp = _hash_pair(key_u64, self.table_slots)
        return bool(int(self.t1[i1]) == fp or int(self.t2[i2]) == fp)

    def insert(self, key_u64: int) -> bool:
        i1, i2, fp = _hash_pair(key_u64, self.table_slots)
        if int(self.t1[i1]) == fp or int(self.t2[i2]) == fp:
            return True
        if int(self.t1[i1]) == 0:
            self.t1[i1] = np.uint16(fp)
            self.count += 1
            return True
        if int(self.t2[i2]) == 0:
            self.t2[i2] = np.uint16(fp)
            self.count += 1
            return True

        # Partial-key cuckoo kick loop
        cur_fp = fp
        cur_idx = i1
        use_t1 = True
        rng_state = (int(key_u64) ^ 0x9E3779B9) & 0xFFFFFFFF
        for _ in range(self.max_kicks):
            tbl = self.t1 if use_t1 else self.t2
            evicted = int(tbl[cur_idx])
            tbl[cur_idx] = np.uint16(cur_fp)
            cur_fp = evicted
            f_mix = (cur_fp * 0x5BD1E995) & 0xFFFFFFFF
            cur_idx = (cur_idx ^ f_mix) % self.table_slots
            use_t1 = not use_t1
            alt_tbl = self.t1 if use_t1 else self.t2
            if int(alt_tbl[cur_idx]) == 0:
                alt_tbl[cur_idx] = np.uint16(cur_fp)
                self.count += 1
                return True
            rng_state = (rng_state * 1664525 + 1013904223) & 0xFFFFFFFF
        return False

    def remove(self, key_u64: int) -> bool:
        i1, i2, fp = _hash_pair(key_u64, self.table_slots)
        if int(self.t1[i1]) == fp:
            self.t1[i1] = np.uint16(0)
            self.count = max(0, self.count - 1)
            return True
        if int(self.t2[i2]) == fp:
            self.t2[i2] = np.uint16(0)
            self.count = max(0, self.count - 1)
            return True
        return False


@dataclass
class _BucketState:
    """Sparse bucket holding incremental Gram-Schmidt basis & zero-interference operator."""

    slot_dim: int
    keys: List[np.ndarray] = field(default_factory=list)
    values: List[np.ndarray] = field(default_factory=list)
    key_ids: List[int] = field(default_factory=list)
    q_basis: List[np.ndarray] = field(default_factory=list)
    labels: List[str] = field(default_factory=list)
    matrix: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.matrix = np.zeros((self.slot_dim, self.slot_dim), dtype=np.float64)

    def rebuild_gram_schmidt(self) -> None:
        """Rebuild exact rank-1 associative operator via modified Gram-Schmidt (zero SVD)."""
        self.q_basis.clear()
        self.matrix.fill(0.0)
        for k_vec, v_vec in zip(self.keys, self.values):
            self._insert_op(k_vec, v_vec)

    def _insert_op(self, k_vec: np.ndarray, v_vec: np.ndarray) -> bool:
        r = k_vec.astype(np.float64, copy=True)
        for q in self.q_basis:
            r -= float(np.dot(q, r)) * q
        rn = float(np.linalg.norm(r))
        if rn <= 1e-7:
            return False
        q_new = r / rn
        denom = float(np.dot(q_new, k_vec))
        if abs(denom) <= 1e-8:
            return False
        dv = v_vec.astype(np.float64) - (self.matrix @ k_vec.astype(np.float64))
        self.matrix += np.outer(dv, q_new) / denom
        self.q_basis.append(q_new)
        return True

    def write(
        self,
        key_u64: int,
        k_unit: np.ndarray,
        v_vec: np.ndarray,
        max_slots: int,
        label: str = "",
        *,
        allow_parallel_widened: bool = False,
    ) -> bool:
        # Overwrite existing exact key_id
        for idx, kid in enumerate(self.key_ids):
            if kid == key_u64:
                self.keys[idx] = k_unit.astype(np.float32, copy=True)
                self.values[idx] = v_vec.astype(np.float32, copy=True)
                self.labels[idx] = label
                self.rebuild_gram_schmidt()
                return True
        if len(self.keys) >= max_slots:
            return False
        # Verify linear independence before inserting into Gram-Schmidt operator
        r = k_unit.astype(np.float64, copy=True)
        for q in self.q_basis:
            r -= float(np.dot(q, r)) * q
        indep = float(np.linalg.norm(r)) > 1e-6
        if not indep and not allow_parallel_widened:
            return False
        self.keys.append(k_unit.astype(np.float32, copy=True))
        self.values.append(v_vec.astype(np.float32, copy=True))
        self.key_ids.append(int(key_u64))
        self.labels.append(label)
        if indep:
            self._insert_op(k_unit, v_vec)
        return True

    def read(self, k_unit: np.ndarray) -> Tuple[np.ndarray, float, Optional[int], str]:
        if not self.keys:
            return np.zeros((self.slot_dim,), dtype=np.float32), 0.0, None, ""
        # Exact cosine similarity for provenance/id lookup + orthogonal operator read
        best_idx = 0
        best_sim = -2.0
        for idx, k in enumerate(self.keys):
            sim = float(np.dot(k, k_unit))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        pred = (self.matrix @ k_unit.astype(np.float64)).astype(np.float32)
        return pred, best_sim, self.key_ids[best_idx], self.labels[best_idx]

    def delete(self, key_u64: int) -> bool:
        for idx, kid in enumerate(self.key_ids):
            if kid == key_u64:
                self.keys.pop(idx)
                self.values.pop(idx)
                self.key_ids.pop(idx)
                self.labels.pop(idx)
                self.rebuild_gram_schmidt()
                return True
        return False


RNS_WIDEN_HORIZON: int = 255_255  # 3 * 5 * 7 * 11 * 13 * 17 (6-prime RRNS period)


def widen_bucket_with_rns_residue(
    bucket_id: int | Tensor,
    rns_tick: int | Tensor,
    rns_horizon: int = RNS_WIDEN_HORIZON,
) -> int | Tensor:
    """Spivak Remap Conservation Law: widen coarse bucket IDs with an RNS residue.

    Restores injectivity across colliding coarse buckets without destroying downstream
    commutative-monoid superposition on HolographicWaveBus.
    """
    h = int(rns_horizon)
    if h <= 0:
        raise ValueError(f"rns_horizon must be positive, got {rns_horizon}")
    if isinstance(bucket_id, Tensor) or isinstance(rns_tick, Tensor):
        b_t = bucket_id.to(dtype=torch.int64) if isinstance(bucket_id, Tensor) else int(bucket_id)
        t_t = rns_tick.to(dtype=torch.int64) if isinstance(rns_tick, Tensor) else torch.tensor(int(rns_tick), dtype=torch.int64)
        if isinstance(b_t, Tensor) and isinstance(t_t, Tensor) and t_t.device != b_t.device:
            t_t = t_t.to(device=b_t.device)
        return b_t * h + torch.remainder(t_t, h)
    return int(bucket_id) * h + (int(rns_tick) % h)


def unwiden_bucket_rns_key(
    widened_key: int,
    rns_horizon: int = RNS_WIDEN_HORIZON,
) -> Tuple[int, int]:
    """Invert widen_bucket_with_rns_residue back into (bucket_id, rns_residue)."""
    h = int(rns_horizon)
    if h <= 0:
        raise ValueError(f"rns_horizon must be positive, got {rns_horizon}")
    wk = int(widened_key)
    return (wk // h, wk % h)


class ProductKeyMoRAM:
    """16,384-bucket product-key sparse MoRAM with 16 KiB router & incremental Gram-Schmidt."""

    def __init__(
        self,
        n_half: int = 128,
        slot_dim: int = 32,
        max_slots_per_bucket: int = 4,
        seed: int = 2026,
    ) -> None:
        if int(slot_dim) % 2 != 0:
            raise ValueError("slot_dim must be even")
        self.n_half = int(n_half)
        self.n_buckets = self.n_half * self.n_half
        self.slot_dim = int(slot_dim)
        self.half_dim = self.slot_dim // 2
        self.max_slots_per_bucket = int(max_slots_per_bucket)
        rng = np.random.default_rng(int(seed))
        c1 = rng.standard_normal((self.n_half, self.half_dim)).astype(np.float32)
        c2 = rng.standard_normal((self.n_half, self.half_dim)).astype(np.float32)
        c1 /= np.maximum(1e-8, np.linalg.norm(c1, axis=1, keepdims=True))
        c2 /= np.maximum(1e-8, np.linalg.norm(c2, axis=1, keepdims=True))
        self.C1 = c1
        self.C2 = c2
        self.buckets: Dict[int, _BucketState] = {}
        self.tombstones = CuckooTombstoneFilter(table_slots=16384)
        self.fact_count: int = 0

    @property
    def router_nbytes(self) -> int:
        return int(self.C1.nbytes + self.C2.nbytes)

    def _norm_np(self, vec: Tensor | np.ndarray) -> np.ndarray:
        arr = np.asarray(vec.detach().cpu().numpy() if isinstance(vec, Tensor) else vec, dtype=np.float32).reshape(
            self.slot_dim
        )
        n = float(np.linalg.norm(arr))
        if n <= 1e-8:
            out = np.zeros((self.slot_dim,), dtype=np.float32)
            out[0] = 1.0
            return out
        return arr / n

    def route(self, key_vec: Tensor | np.ndarray) -> int:
        k = self._norm_np(key_vec)
        lo = k[: self.half_dim]
        hi = k[self.half_dim :]
        i1 = int(np.argmax(self.C1 @ lo))
        i2 = int(np.argmax(self.C2 @ hi))
        return i1 * self.n_half + i2

    def write(
        self,
        key_vec: Tensor | np.ndarray,
        value_vec: Tensor | np.ndarray,
        *,
        key_id: int | None = None,
        rns_tick: int | None = None,
        label: str = "",
    ) -> Dict[str, object]:
        k_u = self._norm_np(key_vec)
        v = np.asarray(value_vec.detach().cpu().numpy() if isinstance(value_vec, Tensor) else value_vec, dtype=np.float32).reshape(
            self.slot_dim
        )
        bid = self.route(k_u)
        if key_id is not None:
            kid = int(key_id)
        elif rns_tick is not None:
            kid = int(widen_bucket_with_rns_residue(bid, int(rns_tick)))
        else:
            kid = key_vec_to_u64(k_u)
        b = self.buckets.get(bid)
        if b is None:
            b = _BucketState(slot_dim=self.slot_dim)
            self.buckets[bid] = b
        existed = kid in b.key_ids
        ok = b.write(
            kid,
            k_u,
            v,
            max_slots=self.max_slots_per_bucket,
            label=label,
            allow_parallel_widened=(rns_tick is not None and key_id is None),
        )
        if ok:
            self.tombstones.remove(kid)
            if not existed:
                self.fact_count += 1
        return {"ok": ok, "bucket_id": bid, "key_id": kid, "slots_used": len(b.keys)}

    def read(
        self,
        key_vec: Tensor | np.ndarray,
        *,
        key_id: int | None = None,
        rns_tick: int | None = None,
        min_sim: float = 0.0,
    ) -> Dict[str, object]:
        k_u = self._norm_np(key_vec)
        bid = self.route(k_u)
        eff_kid = (
            int(key_id)
            if key_id is not None
            else (int(widen_bucket_with_rns_residue(bid, int(rns_tick))) if rns_tick is not None else None)
        )
        if eff_kid is not None and self.tombstones.contains(eff_kid):
            return {
                "found": False,
                "value": torch.zeros((self.slot_dim,), dtype=torch.float32),
                "bucket_id": bid,
                "sim": 0.0,
                "label": "",
            }
        b = self.buckets.get(bid)
        if b is None or not b.keys:
            return {
                "found": False,
                "value": torch.zeros((self.slot_dim,), dtype=torch.float32),
                "bucket_id": bid,
                "sim": 0.0,
                "label": "",
            }
        if eff_kid is not None and eff_kid in b.key_ids:
            idx = b.key_ids.index(eff_kid)
            sim = float(np.dot(b.keys[idx], k_u))
            found = bool(sim >= float(min_sim))
            return {
                "found": found,
                "value": torch.from_numpy(b.values[idx].copy()) if found else torch.zeros((self.slot_dim,), dtype=torch.float32),
                "bucket_id": bid,
                "sim": sim,
                "key_id": eff_kid,
                "label": b.labels[idx],
            }
        val, sim, matched_id, label = b.read(k_u)
        if matched_id is not None and self.tombstones.contains(matched_id):
            return {
                "found": False,
                "value": torch.zeros((self.slot_dim,), dtype=torch.float32),
                "bucket_id": bid,
                "sim": 0.0,
                "label": "",
            }
        found = bool(sim >= float(min_sim))
        return {
            "found": found,
            "value": torch.from_numpy(val) if found else torch.zeros((self.slot_dim,), dtype=torch.float32),
            "bucket_id": bid,
            "sim": float(sim),
            "key_id": matched_id,
            "label": label,
        }

    def read_soft_wave(
        self,
        key_vec: Tensor | np.ndarray,
        *,
        top_k_buckets: int = 4,
        min_sim: float = 0.15,
    ) -> Dict[str, object]:
        """Soft multi-bucket continuous wave lookup across top-k adjacent product-key buckets."""
        k_u = self._norm_np(key_vec)
        lo = k_u[: self.half_dim]
        hi = k_u[self.half_dim :]
        s1 = self.C1 @ lo
        s2 = self.C2 @ hi
        m = min(self.n_half, max(2, int(math.isqrt(max(1, top_k_buckets))) + 1))
        top1 = np.argsort(s1)[-m:][::-1]
        top2 = np.argsort(s2)[-m:][::-1]
        cand_bids = []
        for i1 in top1:
            for i2 in top2:
                cand_bids.append((float(s1[i1] + s2[i2]), int(i1) * self.n_half + int(i2)))
        cand_bids.sort(key=lambda x: x[0], reverse=True)

        acc_val = np.zeros((self.slot_dim,), dtype=np.float32)
        acc_w = 0.0
        best_sim = 0.0
        best_label = ""
        best_bid = cand_bids[0][1] if cand_bids else 0
        for _, bid in cand_bids[: max(1, int(top_k_buckets))]:
            b = self.buckets.get(bid)
            if b is None or not b.keys:
                continue
            val, sim, matched_id, label = b.read(k_u)
            if matched_id is not None and self.tombstones.contains(matched_id):
                continue
            if sim >= float(min_sim):
                w = float(sim * sim)
                acc_val += w * val
                acc_w += w
                if sim > best_sim:
                    best_sim = float(sim)
                    best_label = label
                    best_bid = bid
        found = acc_w > 0.0
        out_v = (acc_val / max(acc_w, 1e-8)) if found else np.zeros((self.slot_dim,), dtype=np.float32)
        return {
            "found": found,
            "value": torch.from_numpy(out_v),
            "bucket_id": best_bid,
            "sim": best_sim,
            "label": best_label,
        }

    def delete(
        self,
        key_vec: Tensor | np.ndarray,
        *,
        key_id: int | None = None,
        rns_tick: int | None = None,
    ) -> bool:
        k_u = self._norm_np(key_vec)
        bid = self.route(k_u)
        if key_id is not None:
            kid = int(key_id)
        elif rns_tick is not None:
            kid = int(widen_bucket_with_rns_residue(bid, int(rns_tick)))
        else:
            kid = key_vec_to_u64(k_u)
        self.tombstones.insert(kid)
        b = self.buckets.get(bid)
        if b is not None and b.delete(kid):
            self.fact_count = max(0, self.fact_count - 1)
            return True
        return False

    def export_pbkc(self, path: str | Path) -> Path:
        """Serialize router + sparse entries into an immutable binary `.pbkc` cartridge."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        entries: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
        for bid in sorted(self.buckets.keys()):
            b = self.buckets[bid]
            for kid, k_v, v_v in zip(b.key_ids, b.keys, b.values):
                if not self.tombstones.contains(kid):
                    entries.append((bid, kid, k_v, v_v))
        tmp = out.with_suffix(".pbkc.tmp")
        with open(tmp, "wb") as fh:
            fh.write(struct.pack(_HEADER_FMT, PBKC_MAGIC, 1, self.n_half, self.slot_dim, len(entries)))
            fh.write(self.C1.astype(np.float32).tobytes())
            fh.write(self.C2.astype(np.float32).tobytes())
            for bid, kid, k_v, v_v in entries:
                fh.write(struct.pack("<IQ", int(bid), int(kid) & 0xFFFFFFFFFFFFFFFF))
                fh.write(k_v.astype(np.float32).tobytes())
                fh.write(v_v.astype(np.float32).tobytes())
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, out)
        return out

    def import_pbkc(self, path: str | Path) -> int:
        """Load a `PBKC0001` binary cartridge into this `ProductKeyMoRAM` (zero SVD)."""
        p = Path(path)
        if not p.exists():
            return 0
        raw = p.read_bytes()
        if len(raw) < _HEADER_SIZE:
            raise ValueError(f"Truncated PBKC cartridge: {p}")
        magic, version, n_half, slot_dim, n_entries = struct.unpack_from(_HEADER_FMT, raw, 0)
        if magic != PBKC_MAGIC or version != 1:
            raise ValueError(f"Invalid PBKC cartridge header: {magic!r} v{version}")
        if int(n_half) != self.n_half or int(slot_dim) != self.slot_dim:
            raise ValueError(
                f"PBKC shape mismatch: file=({n_half}, {slot_dim}) vs moram=({self.n_half}, {self.slot_dim})"
            )
        off = _HEADER_SIZE
        c_count = self.n_half * self.half_dim
        c_bytes = c_count * 4
        self.C1 = np.frombuffer(raw, dtype=np.float32, count=c_count, offset=off).reshape(
            self.n_half, self.half_dim
        ).copy()
        off += c_bytes
        self.C2 = np.frombuffer(raw, dtype=np.float32, count=c_count, offset=off).reshape(
            self.n_half, self.half_dim
        ).copy()
        off += c_bytes
        self.buckets.clear()
        self.tombstones.clear()
        self.fact_count = 0
        rec_size = 12 + self.slot_dim * 8
        loaded = 0
        for idx in range(int(n_entries)):
            pos = off + idx * rec_size
            if pos + rec_size > len(raw):
                break
            bid, kid = struct.unpack_from("<IQ", raw, pos)
            k_v = np.frombuffer(raw, dtype=np.float32, count=self.slot_dim, offset=pos + 12).copy()
            v_v = np.frombuffer(raw, dtype=np.float32, count=self.slot_dim, offset=pos + 12 + self.slot_dim * 4).copy()
            b = self.buckets.get(int(bid))
            if b is None:
                b = _BucketState(slot_dim=self.slot_dim)
                self.buckets[int(bid)] = b
            if b.write(int(kid), k_v, v_v, max_slots=max(self.max_slots_per_bucket, 16)):
                self.fact_count += 1
                loaded += 1
        return loaded

    @classmethod
    def load_pbkc(cls, path: str | Path, max_slots_per_bucket: int = 4) -> "ProductKeyMoRAM":
        """Instantiate a `ProductKeyMoRAM` directly from a `PBKC0001` cartridge file."""
        p = Path(path)
        raw = p.read_bytes()
        magic, version, n_half, slot_dim, _ = struct.unpack_from(_HEADER_FMT, raw, 0)
        if magic != PBKC_MAGIC or version != 1:
            raise ValueError(f"Invalid PBKC cartridge header: {magic!r} v{version}")
        moram = cls(n_half=int(n_half), slot_dim=int(slot_dim), max_slots_per_bucket=max_slots_per_bucket)
        moram.import_pbkc(p)
        return moram


class MmapPBKCCartridge:
    """Read-only mmap `.pbkc` cartridge with COW delta overlay & 64 KiB tombstone filter."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fh = open(self.path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        magic, version, n_half, slot_dim, n_entries = struct.unpack_from(_HEADER_FMT, self._mm, 0)
        if magic != PBKC_MAGIC or version != 1:
            self.close()
            raise ValueError(f"Invalid PBKC cartridge header: {magic!r} v{version}")
        self.n_half = int(n_half)
        self.slot_dim = int(slot_dim)
        self.half_dim = self.slot_dim // 2
        self.n_entries = int(n_entries)
        off = _HEADER_SIZE
        c_bytes = self.n_half * self.half_dim * 4
        self.C1 = np.frombuffer(self._mm, dtype=np.float32, count=self.n_half * self.half_dim, offset=off).reshape(
            self.n_half, self.half_dim
        ).copy()
        off += c_bytes
        self.C2 = np.frombuffer(self._mm, dtype=np.float32, count=self.n_half * self.half_dim, offset=off).reshape(
            self.n_half, self.half_dim
        ).copy()
        off += c_bytes
        self._rec_size = 12 + self.slot_dim * 8  # bid(4) + key_id(8) + k(4*D) + v(4*D)
        # Compact offset directory: bucket_id -> list of byte offsets inside mmap (no data copied!)
        self._bucket_offsets: Dict[int, List[int]] = {}
        for idx in range(self.n_entries):
            pos = off + idx * self._rec_size
            bid, _ = struct.unpack_from("<IQ", self._mm, pos)
            self._bucket_offsets.setdefault(int(bid), []).append(pos)
        self._cow_deltas: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self.tombstones = CuckooTombstoneFilter(table_slots=16384)

    @property
    def live_ram_bytes(self) -> int:
        # Router (16 KiB) + tombstone (64 KiB) + offset index ints + COW deltas
        idx_entries = sum(len(v) for v in self._bucket_offsets.values())
        idx_bytes = len(self._bucket_offsets) * 32 + idx_entries * 8
        cow_bytes = len(self._cow_deltas) * (8 + self.slot_dim * 8)
        return int(self.C1.nbytes + self.C2.nbytes + self.tombstones.nbytes + idx_bytes + cow_bytes)

    def _norm_np(self, vec: Tensor | np.ndarray) -> np.ndarray:
        arr = np.asarray(vec.detach().cpu().numpy() if isinstance(vec, Tensor) else vec, dtype=np.float32).reshape(
            self.slot_dim
        )
        n = float(np.linalg.norm(arr))
        if n <= 1e-8:
            out = np.zeros((self.slot_dim,), dtype=np.float32)
            out[0] = 1.0
            return out
        return arr / n

    def route(self, key_vec: Tensor | np.ndarray) -> int:
        k = self._norm_np(key_vec)
        i1 = int(np.argmax(self.C1 @ k[: self.half_dim]))
        i2 = int(np.argmax(self.C2 @ k[self.half_dim :]))
        return i1 * self.n_half + i2

    def write_cow(self, key_vec: Tensor | np.ndarray, val_vec: Tensor | np.ndarray, key_id: int) -> None:
        kid = int(key_id)
        k_u = self._norm_np(key_vec)
        v = np.asarray(val_vec.detach().cpu().numpy() if isinstance(val_vec, Tensor) else val_vec, dtype=np.float32).reshape(
            self.slot_dim
        )
        self.tombstones.remove(kid)
        self._cow_deltas[kid] = (k_u, v)

    def delete(self, key_id: int) -> None:
        kid = int(key_id)
        self.tombstones.insert(kid)
        self._cow_deltas.pop(kid, None)

    def read(self, key_vec: Tensor | np.ndarray, *, key_id: int | None = None, min_sim: float = 0.0) -> Dict[str, object]:
        k_u = self._norm_np(key_vec)
        if key_id is not None:
            kid = int(key_id)
            if self.tombstones.contains(kid):
                return {"found": False, "value": torch.zeros((self.slot_dim,), dtype=torch.float32), "sim": 0.0}
            if kid in self._cow_deltas:
                ck, cv = self._cow_deltas[kid]
                return {"found": True, "value": torch.from_numpy(cv.copy()), "sim": float(np.dot(ck, k_u)), "source": "cow"}
        bid = self.route(k_u)
        offsets = self._bucket_offsets.get(bid, [])
        if not offsets:
            return {"found": False, "value": torch.zeros((self.slot_dim,), dtype=torch.float32), "sim": 0.0}
        # Reconstruct orthogonalized read directly from mmap slices (zero full-file RAM load)
        b_tmp = _BucketState(slot_dim=self.slot_dim)
        for pos in offsets:
            _, rec_kid = struct.unpack_from("<IQ", self._mm, pos)
            if self.tombstones.contains(int(rec_kid)):
                continue
            rk = np.frombuffer(self._mm, dtype=np.float32, count=self.slot_dim, offset=pos + 12)
            rv = np.frombuffer(self._mm, dtype=np.float32, count=self.slot_dim, offset=pos + 12 + self.slot_dim * 4)
            b_tmp.write(int(rec_kid), rk, rv, max_slots=16)
        if not b_tmp.keys:
            return {"found": False, "value": torch.zeros((self.slot_dim,), dtype=torch.float32), "sim": 0.0}
        val, sim, matched_id, _ = b_tmp.read(k_u)
        if matched_id is not None and matched_id in self._cow_deltas:
            _, cv = self._cow_deltas[matched_id]
            return {"found": True, "value": torch.from_numpy(cv.copy()), "sim": float(sim), "source": "cow"}
        found = bool(sim >= float(min_sim))
        return {
            "found": found,
            "value": torch.from_numpy(val) if found else torch.zeros((self.slot_dim,), dtype=torch.float32),
            "sim": float(sim),
            "source": "mmap",
        }

    def close(self) -> None:
        if hasattr(self, "_mm") and self._mm is not None:
            self._mm.close()
            self._mm = None  # type: ignore[assignment]
        if hasattr(self, "_fh") and self._fh is not None:
            self._fh.close()
            self._fh = None  # type: ignore[assignment]

    def __enter__(self) -> "MmapPBKCCartridge":
        return self

    def __exit__(self, *args) -> None:
        self.close()


__all__ = [
    "PBKC_MAGIC",
    "RNS_WIDEN_HORIZON",
    "key_vec_to_u64",
    "widen_bucket_with_rns_residue",
    "unwiden_bucket_rns_key",
    "CuckooTombstoneFilter",
    "ProductKeyMoRAM",
    "MmapPBKCCartridge",
]
