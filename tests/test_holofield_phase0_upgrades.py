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
"""Phase 0 Upgrade Regression Tests: W8A8 P1/P2/T2, Fused Mono Bwd, Async LLM, fsync Rollback."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from holofield.checkpoint import (
    AsyncCheckpointWriter,
    load_world_checkpoint,
    save_world_checkpoint,
    verify_checkpoint,
)
from holofield.llm_bridge import LLMBridgeConfig, LLMProposalMailbox, QwenHolofieldBridge
from holofield.marmoset_world import DualMarmosetWorld
from holofield.s2_cuda import compile_and_audit_s2_sm86_kernels, s2_cuda_available
from holofield.vision import (
    BinocularS2VisualCortex,
    _equalize_dw_pw_pair,
    _q_rgb_centered_int8,
    _q_sym_int8,
)


class TestHolofieldPhase0Upgrades(unittest.TestCase):
    def test_p0_01_p1_centered_rgb_and_p2_cle_fp32_exactness(self) -> None:
        torch.manual_seed(5)
        z = torch.zeros((4, 3, 8, 8))
        self.assertEqual(float(_q_sym_int8(z).abs().max().item()), 0.0)

        x = torch.rand((2, 3, 24, 24))
        w = torch.randn((12, 3, 3, 3))
        b = torch.randn((12,))
        y_std = F.conv2d(x, w, b, stride=2, padding=1)
        x_pad = F.pad(x, (1, 1, 1, 1), mode="constant", value=0.0) - 0.5
        b_eff = b + 0.5 * w.sum(dim=(1, 2, 3))
        y_ctr = F.conv2d(x_pad, w, b_eff, stride=2, padding=0)
        self.assertLess((y_std - y_ctr).abs().max().item(), 1e-5)

        occ = torch.tensor([0.025, 0.035, 0.060])
        oob = torch.tensor([0.020, 0.030, 0.050])
        occ_q = _q_rgb_centered_int8(occ - 0.5) + 0.5
        oob_q = _q_rgb_centered_int8(oob - 0.5) + 0.5
        self.assertGreater((occ_q - oob_q).abs().min().item(), 0.002)

        inp = torch.randn((2, 15, 6, 6))
        wdw = torch.randn((15, 1, 3, 3))
        wpw = torch.randn((15, 15, 1, 1))
        with torch.no_grad():
            wdw[0] *= 10.0
            wpw[:, 0] *= 0.1
        wdw_eq, wpw_eq = _equalize_dw_pw_pair(wdw, wpw)
        y0 = F.conv2d(F.conv2d(inp, wdw, padding=1, groups=15), wpw)
        y1 = F.conv2d(F.conv2d(inp, wdw_eq, padding=1, groups=15), wpw_eq)
        self.assertLess((y0 - y1).abs().max().item(), 1e-4)

        m = BinocularS2VisualCortex(dt=0.18, alpha=2.0, k_ticks=1, use_mean_field=True, use_fused_cuda=False).eval()
        el, er = torch.rand((2, 24, 24, 3)), torch.rand((2, 24, 24, 3))
        with torch.no_grad():
            out_before = m(el, er)["logits"].clone()
            m.fold_triplet_scale_gauge()
            out_after = m(el, er)["logits"].clone()
        self.assertLess((out_before - out_after).abs().max().item(), 1e-4)

    def test_p0_02_t2_boundary_ste_trains_with_clean_gradients(self) -> None:
        torch.manual_seed(9)
        m = BinocularS2VisualCortex(
            dt=0.18,
            alpha=2.0,
            k_ticks=1,
            use_mean_field=True,
            use_dilated_wave=True,
            use_fused_cuda=False,
            use_boundary_ste=True,
        ).train()
        el, er = torch.rand((4, 24, 24, 3)), torch.rand((4, 24, 24, 3))
        out = m(el, er)
        loss = out["logits"].pow(2).mean() + out["bearing_xy"].pow(2).mean()
        loss.backward()
        self.assertIsNotNone(m.proj0.weight.grad)
        self.assertTrue(torch.isfinite(m.proj0.weight.grad).all())
        self.assertGreater(m.proj0.weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(m.readout.weight.grad)
        self.assertGreater(m.readout.weight.grad.abs().sum().item(), 0.0)

    def test_p0_03_s2_stage_mono_bwd_zero_spill_zero_stack(self) -> None:
        if not (torch.cuda.is_available() and s2_cuda_available()):
            self.skipTest("CUDA SM_86 required")
        audit = compile_and_audit_s2_sm86_kernels("sm_86")
        self.assertTrue(audit["compiled"])
        self.assertTrue(audit["all_zero_spill"])
        self.assertTrue(audit["all_zero_stack"])
        self.assertTrue(any("s2_stage_mono_bwd_tmpl" in name for name in audit["kernels"]))

    def test_p0_04_llm_proposal_mailbox_nonblocking(self) -> None:
        mb = LLMProposalMailbox()
        try:
            def _slow_advisor(msg: str) -> str:
                time.sleep(0.20)
                return f"HINT: {msg}"

            t0 = time.perf_counter()
            ok = mb.submit_if_idle(_slow_advisor, "go door", meta={"tag": 1})
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertTrue(ok)
            self.assertLess(elapsed_ms, 20.0)
            self.assertFalse(mb.submit_if_idle(_slow_advisor, "second"))
            self.assertIsNone(mb.poll_ready())

            deadline = time.perf_counter() + 2.0
            res = None
            while res is None and time.perf_counter() < deadline:
                time.sleep(0.01)
                res = mb.poll_ready()
            self.assertIsNotNone(res)
            meta, reply = res  # type: ignore[misc]
            self.assertEqual(meta["tag"], 1)
            self.assertEqual(reply, "HINT: go door")
        finally:
            mb.close(wait=True)

        br = QwenHolofieldBridge(LLMBridgeConfig(enabled=True, base_url="", model="mock"))
        self.assertTrue(br.cfg.async_http)
        self.assertIsInstance(br.mailbox, LLMProposalMailbox)
        br.mailbox.close(wait=False)

    def test_p0_06_holon_recall_hit_resets_per_agent_cooldown(self) -> None:
        from holofield.llm_bridge import _encode_hint_vector, encode_situation_key

        w = DualMarmosetWorld(seed=303, layout="4room", stage="D5")
        ag = w.agent_a
        lex_h = ag.brain.holons["LexicalSemanticHolon"]
        door_locked = any(o.locked for o in w.objects if o.kind == "door")
        sw_check = w.llm_bridge.parietal_verifier.verify_hint_tokens(ag, w, ("go", "press"))
        summary = {
            "stage": w.stage,
            "layout": w.layout,
            "hunger": round(ag.brain.drives.hunger, 2),
            "thirst": round(ag.brain.drives.thirst, 2),
            "door_locked": door_locked,
            "gates_locked": bool(w.gates_locked),
            "can_reach_switch": bool(sw_check["ok"]) if bool(w.gates_locked) else True,
            "rule_believed": ag.belief.believed_lever_rule,
        }
        k_sit = encode_situation_key(summary, d_k=lex_h.d_k)
        v_hint = _encode_hint_vector(ag, ("see", "here"))
        q_res = lex_h.write_episode(
            "vocal_text_production", k_sit, v_hint, source_tag="LLM_PROPOSAL", gloss="hint:see here"
        )
        pid = int(q_res["proposal_id"])
        cert = lex_h.certify_quarantined_proposal(proposal_id=pid, delta_surprise=5.0)
        self.assertTrue(cert.get("certified"))
        w.llm_bridge.set_enabled(True)
        w.llm_bridge.cfg.cooldown_steps = 20
        w.llm_bridge.mdl_gate.lambda_b = 0.0
        ag.last_cb_err_norm = 1.0

        r1 = w.llm_bridge.maybe_consult(step=100, agent=ag, world=w, deadlock_ticks=50)
        self.assertTrue(r1.get("recalled_from_holon"))
        self.assertEqual(w.llm_bridge._last_call_by_agent.get(ag.brain.name), 100)
        # Immediate next tick MUST respect cooldown (no repeat-memory spam!)
        r2 = w.llm_bridge.maybe_consult(step=101, agent=ag, world=w, deadlock_ticks=50)
        self.assertFalse(r2.get("called"))
        self.assertFalse(r2.get("recalled_from_holon"))
        self.assertEqual(r2.get("verdict"), "COOLDOWN")

    def test_p0_05_checkpoint_fsync_prev_rollback_and_async_writer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            ckpt = tmp_path / "checkpoint.json"
            prev = tmp_path / "checkpoint.prev.json"
            w1 = DualMarmosetWorld(seed=101, layout="4room")
            w1.step_num = 11
            save_world_checkpoint(w1, ckpt)
            self.assertTrue(ckpt.exists())
            self.assertFalse(prev.exists())

            w1.step_num = 22
            save_world_checkpoint(w1, ckpt)
            self.assertTrue(prev.exists())
            self.assertTrue(verify_checkpoint(ckpt)[0])
            self.assertTrue(verify_checkpoint(prev)[0])

            ckpt.write_text("{corrupt json", encoding="utf-8")
            w2 = DualMarmosetWorld(seed=202, layout="4room")
            res = load_world_checkpoint(w2, ckpt, allow_rollback=True)
            self.assertTrue(res["rolled_back"])
            self.assertEqual(w2.step_num, 11)

            with self.assertRaises(ValueError):
                load_world_checkpoint(w2, ckpt, allow_rollback=False)

            aw = AsyncCheckpointWriter()
            w1.step_num = 33
            self.assertTrue(aw.submit(w1, ckpt))
            self.assertTrue(aw.flush(timeout=5.0))
            self.assertEqual(aw.last_error, "")
            ok, msg = verify_checkpoint(ckpt)
            self.assertTrue(ok, msg)
            env = json.loads(ckpt.read_text(encoding="utf-8"))
            self.assertEqual(env["payload"]["step_num"], 33)
            aw.close()


if __name__ == "__main__":
    unittest.main()
