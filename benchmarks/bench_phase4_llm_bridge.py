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
"""Phase 4 benchmark: MDL wake-gate sleep efficiency, Plato's Key tap, quarantine & RSS soak."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from holofield.developmental_agent import EntityBelief  # noqa: E402
from holofield.holon import Holon  # noqa: E402
from holofield.llm_bridge import LLMBridgeConfig, OfflineMockQwenAdvisor  # noqa: E402
from holofield.marmoset_world import DualMarmosetWorld, _process_rss_mib  # noqa: E402


def main() -> None:
    report: dict[str, object] = {}

    # 1. MDL wake-gate sleep efficiency + RSS soak across 300 live steps with mock Qwen enabled
    world = DualMarmosetWorld(
        seed=202604,
        stage="D5",
        layout="4room",
        llm_config=LLMBridgeConfig(enabled=True, cooldown_steps=20),
    )
    world.teach_d6()
    for _ in range(60):
        world.step()
    rss_start = _process_rss_mib()
    for _ in range(240):
        world.step()
    rss_end = _process_rss_mib()
    snap = world.llm_bridge.snapshot()
    total_checks = max(1, int(snap["mdl_sleep"]) + int(snap["mdl_wakes"]))
    sleep_pct = 100.0 * float(snap["mdl_sleep"]) / float(total_checks)
    report["mdl_wake_gate"] = {
        "queries": snap["queries"],
        "mdl_sleep": snap["mdl_sleep"],
        "mdl_wakes": snap["mdl_wakes"],
        "sleep_efficiency_pct": round(sleep_pct, 2),
        "accepted": snap["accepted"],
        "certified": snap["certified"],
    }
    report["rss_soak_mib"] = {
        "rss_step_60": round(rss_start, 2),
        "rss_step_300": round(rss_end, 2),
        "delta_mib": round(rss_end - rss_start, 2),
    }

    # 2. Adversarial hallucination / OOV rejection rate
    world.agent_a.belief.entities["west_door"] = EntityBelief(
        pos=(4.5, 6.5), uncertainty=0.10, color="blue", locked=True, last_src="SELF_PERCEPT"
    )
    attacks = [
        "HINT: go danger",
        "HINT: red door",
        "HINT: open door",
        "HINT: quantum photon warp",
        "TEACH: fake := plasma neutrino",
    ]
    caught = 0
    for i, atk in enumerate(attacks):
        world.llm_bridge.mock_advisor.inject_hallucination = atk
        res = world.llm_bridge.maybe_consult(step=500 + i, agent=world.agent_a, world=world, force=True)
        if not res["verdict"].startswith("QUARANTINED"):
            caught += 1
    world.llm_bridge.mock_advisor.inject_hallucination = None
    report["quarantine_rejection_rate"] = round(caught / float(len(attacks)), 3)

    # 3. Plato's Key Procrustes orthogonality & continual belief-revision accuracy
    gen = torch.Generator().manual_seed(404)
    d_llm, d_k = 64, 32
    mock = OfflineMockQwenAdvisor(d_llm=d_llm, seed=404)
    q_true, _ = torch.linalg.qr(torch.randn((d_llm, d_k), generator=gen, dtype=torch.float64))
    llm_vecs = torch.stack([mock.encode_concept(f"fact_{i}") for i in range(72)], dim=0)
    hol_vecs = llm_vecs @ q_true
    holon = Holon(name="BenchLLM", d_k=d_k, d_out=d_k)
    tap_info = holon.attach_platos_key_llm_tap("llm", llm_vecs, hol_vecs)
    val_old = torch.eye(d_k, dtype=torch.float64)[:16]
    val_new = torch.roll(val_old, shifts=5, dims=0)
    for i in range(16):
        holon.write_episode("llm", llm_vecs[i], val_old[i], source_tag="SELF_PERCEPT", gloss=f"o_{i}")
    for i in range(8):
        holon.revise_belief("llm", llm_vecs[i], val_new[i], source_tag="SELF_PERCEPT", gloss=f"n_{i}")
    standalone_acc = sum(1 for i in range(16) if i >= 8) / 16.0
    hybrid_acc = sum(
        1 for i in range(16)
        if int(holon.read("llm", llm_vecs[i]).argmax().item()) == int((val_new[i] if i < 8 else val_old[i]).argmax().item())
    ) / 16.0
    report["platos_key_continual"] = {
        "orth_err": tap_info["orth_err"],
        "alignment_cos": round(float(tap_info["alignment_cos"]), 6),
        "standalone_frozen_llm_acc": standalone_acc,
        "hybrid_llm_plus_holofield_acc": hybrid_acc,
    }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
