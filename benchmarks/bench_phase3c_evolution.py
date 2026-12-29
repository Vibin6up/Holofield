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
"""Phase 3C RTX 3090 B=4,096 4-room multi-generation evolution & champion import benchmark."""

from __future__ import annotations

import json

import torch

from holofield.gpu_batched_world import BatchedGPUMarmosetWorld
from holofield.marmoset_world import DualMarmosetWorld


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 4096 if dev == "cuda" else 128
    cont = BatchedGPUMarmosetWorld(batch_size=batch_size, device=dev, seed=3300, control_mode="contingent", layout="4room")
    yoke = BatchedGPUMarmosetWorld(batch_size=batch_size, device=dev, seed=3300, control_mode="yoked", layout="4room")

    res_c = cont.evolve_generations(n_generations=3, steps_per_gen=40, elite_frac=0.15, mutation_std=0.04)
    res_y = yoke.evolve_generations(n_generations=3, steps_per_gen=40, elite_frac=0.15, mutation_std=0.04)

    live = DualMarmosetWorld(seed=3300, stage="D5", layout="4room")
    live.human_say("hello := see you", target="both")
    imp = cont.import_weights_into_world(live)

    gap_pp = round((res_c["history"][-1]["mean_acc"] - res_y["history"][-1]["mean_acc"]) * 100.0, 2)
    out = {
        "device": dev,
        "batch_size": batch_size,
        "contingent": res_c,
        "yoked": res_y,
        "causal_acc_gap_pp": gap_pp,
        "live_import": imp,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
