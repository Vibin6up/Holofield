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
"""Holofield: modular open-spinor Holospheres + orthogonal Holons + holographic wave bus."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np
import torch

__version__ = "5.3.0"

DEFAULT_RNG_STREAMS: Tuple[str, ...] = ("env", "agent_a", "agent_b", "audit", "sleep")
EVAL_SPLIT_DOMAINS: Tuple[str, ...] = ("train", "calib", "val", "test")


def _derive_seed(base_seed: int, stream_name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{stream_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False) & 0x7FFFFFFF


@dataclass
class SplitStreamRNG:
    """Independent deterministic PRNG streams preventing ablation/logging desync."""

    seed: int = 20261227
    stream_names: Tuple[str, ...] = DEFAULT_RNG_STREAMS
    _py: Dict[str, random.Random] = field(default_factory=dict, init=False, repr=False)
    _np: Dict[str, np.random.Generator] = field(default_factory=dict, init=False, repr=False)
    _torch: Dict[str, torch.Generator] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        for name in self.stream_names:
            sub = _derive_seed(self.seed, name)
            self._py[name] = random.Random(sub)
            self._np[name] = np.random.default_rng(sub)
            gen = torch.Generator(device="cpu")
            gen.manual_seed(sub)
            self._torch[name] = gen

    def _ensure(self, name: str) -> None:
        if name not in self._py:
            sub = _derive_seed(self.seed, name)
            self._py[name] = random.Random(sub)
            self._np[name] = np.random.default_rng(sub)
            gen = torch.Generator(device="cpu")
            gen.manual_seed(sub)
            self._torch[name] = gen

    def py(self, name: str) -> random.Random:
        self._ensure(name)
        return self._py[name]

    def np(self, name: str) -> np.random.Generator:
        self._ensure(name)
        return self._np[name]

    def torch(self, name: str) -> torch.Generator:
        self._ensure(name)
        return self._torch[name]

    def subseed(self, name: str) -> int:
        return _derive_seed(self.seed, name)

    def eval_subseeds(self) -> Dict[str, int]:
        """Return 4 cryptographically isolated eval-split seeds (train, calib, val, test)."""
        return {domain: _derive_seed(self.seed, f"split:{domain}") for domain in EVAL_SPLIT_DOMAINS}


from holofield.spinor_math import (
    cayley_fiber_rotor,
    cayley_rotor_batch,
    cayley_su2,
    certify_productive_arbor_seed,
    combinator_tesseract_vertices,
    compute_laminar_3d_vorticity_governor,
)
from holofield.spinor_muon import (
    half_address_27_27_pack,
    half_address_27_27_roundtrip,
    half_address_27_27_tables,
    half_address_27_27_unpack,
)

__all__ = [
    "__version__",
    "DEFAULT_RNG_STREAMS",
    "EVAL_SPLIT_DOMAINS",
    "SplitStreamRNG",
    "cayley_su2",
    "cayley_rotor_batch",
    "cayley_fiber_rotor",
    "combinator_tesseract_vertices",
    "certify_productive_arbor_seed",
    "compute_laminar_3d_vorticity_governor",
    "half_address_27_27_tables",
    "half_address_27_27_pack",
    "half_address_27_27_unpack",
    "half_address_27_27_roundtrip",
]
