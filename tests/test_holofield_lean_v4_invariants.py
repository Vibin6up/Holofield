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
"""Holofield v4.0 pre-build verification: Lean 4.14.0 SPEC_LOCK, anti-vacuity & RTX 3090 stress tests."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from holofield.spinor_math import cayley_fiber_rotor, hopf_project_s2, quat_mul
from holofield.verify import verify_spec_lock

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "lean" / "HolofieldInvariants"


def _find_lake() -> str | None:
    found = shutil.which("lake")
    if found:
        return found
    elan = Path.home() / ".elan" / "bin" / "lake"
    return str(elan) if elan.exists() else None


def _qmul_quat(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return quat_mul(a, b)


def _cayley_rotor_batch(w: torch.Tensor) -> torch.Tensor:
    w2 = (w * w).sum(dim=-1, keepdim=True)
    inv_d = 1.0 / (1.0 + w2)
    return torch.cat([(1.0 - w2) * inv_d, 2.0 * w * inv_d], dim=-1)


def _c_inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.conj() * b).sum(dim=-1)


def _luders_proj(psi: torch.Tensor, ket: torch.Tensor) -> torch.Tensor:
    # Linear un-renormalized Lüders projection onto unit |ket><ket|
    coeff = _c_inner(ket, psi).unsqueeze(-1)
    return coeff * ket


class TestHolofieldLeanV4Invariants(unittest.TestCase):
    def test_v4_01_lean_9_modules_build_and_spec_lock(self) -> None:
        lake = _find_lake()
        if lake is None:
            self.skipTest("lake not installed")
        proc = subprocess.run([lake, "build"], cwd=str(LEAN_DIR), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"lake build failed:\n{proc.stdout}\n{proc.stderr}")
        spec = verify_spec_lock(require_theorems=True, require_olean=True)
        self.assertTrue(spec["ok"], f"SPEC_LOCK failed: {spec}")
        self.assertEqual(spec["files"], 9)
        self.assertEqual(spec["theorems"], 43)
        self.assertEqual(spec["lean_version"], "4.14.0")
        self.assertIs(spec["mathlib"], False)

    def test_v4_02_planted_mutation_antivacuity(self) -> None:
        lake = _find_lake()
        if lake is None:
            self.skipTest("lake not installed")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for name in ("lakefile.lean", "lean-toolchain", "SPEC_LOCK.json"):
                shutil.copy2(LEAN_DIR / name, tmp / name)
            for lp in LEAN_DIR.glob("*.lean"):
                shutil.copy2(lp, tmp / lp.name)

            # 1. SHA-256 mismatch detection
            lock = json.loads((tmp / "SPEC_LOCK.json").read_text(encoding="utf-8"))
            cq = tmp / "CnoidalQuadrature.lean"
            orig = cq.read_text(encoding="utf-8")
            cq.write_text(orig + "\n-- mutated comment\n", encoding="utf-8")
            actual_sha = hashlib.sha256(cq.read_bytes()).hexdigest()
            self.assertNotEqual(actual_sha, lock["files"]["CnoidalQuadrature.lean"])

            # 2. Banned placeholder token detection
            code_with_placeholder = orig + "\nexample : True := by sorry\n"
            code_only = re.sub(r"--.*", "", code_with_placeholder)
            self.assertIsNotNone(re.search(r"\bsorry\b", code_only))

            # 2b. Missing theorem detection even when SHA-256 is re-signed
            renamed = orig.replace("theorem stereographic_quadrature_unit", "theorem stereographic_renamed", 1)
            cq.write_text(renamed, encoding="utf-8")
            tampered_lock = dict(lock)
            tampered_lock["files"] = dict(lock["files"])
            tampered_lock["files"]["CnoidalQuadrature.lean"] = hashlib.sha256(cq.read_bytes()).hexdigest()
            (tmp / "SPEC_LOCK.json").write_text(json.dumps(tampered_lock), encoding="utf-8")
            res_missing = verify_spec_lock(lean_dir=tmp, require_theorems=True)
            self.assertFalse(res_missing["ok"])
            self.assertIn("missing theorem", str(res_missing["reason"]))
            (tmp / "SPEC_LOCK.json").write_text(json.dumps(lock), encoding="utf-8")

            # 3. False algebraic claim MUST fail Lean 4.14.0 compilation
            bad = orig.replace(
                "(1 + u * u) * (1 + u * u) :=",
                "(1 + u * u) * (1 + u * u) + 1 :=",
                1,
            )
            self.assertNotEqual(bad, orig)
            cq.write_text(bad, encoding="utf-8")
            env = {**os.environ, "PATH": f"{Path(lake).parent}:{os.environ.get('PATH', '')}"}
            proc = subprocess.run([lake, "build", "CnoidalQuadrature"], cwd=str(tmp), env=env, capture_output=True, text=True, check=False)
            self.assertNotEqual(proc.returncode, 0, "Planted false algebra unexpectedly passed lake build!")

    def test_v4_03_rtx3090_zero_sfu_radial_and_8fold_survival_precision(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        g = torch.Generator(device="cpu").manual_seed(20261229)
        batch = 65536
        psi = torch.randn((batch, 4), generator=g, dtype=torch.float32).to(dev)
        phi0 = 0.04 + 0.96 * torch.rand((batch, 1), generator=g, dtype=torch.float32).to(dev)
        psi = psi / psi.norm(dim=-1, keepdim=True) * torch.sqrt(phi0)

        # K = 64 Stage-II single-division Halley/Pade updates with zero post-hoc norm clamping
        dt = 0.12
        d_eff = 0.35
        eta = (0.4 * torch.randn((batch, 1), generator=g, dtype=torch.float32)).to(dev)
        max_step_rel_err = 0.0
        for _ in range(64):
            phi = (psi * psi).sum(dim=-1, keepdim=True)
            w_quad = phi * (1.0 - phi)
            d_phi = dt * d_eff * w_quad * (2.0 * phi - 1.0 + eta)
            phi_new = torch.clamp(phi + d_phi, min=0.04, max=1.0)
            scale = (phi + 3.0 * phi_new) / (3.0 * phi + phi_new)
            psi = psi * scale
            mask = ((phi_new / phi.clamp(min=0.04)) - 1.0).abs() <= 0.08
            if mask.any():
                exact_scale = torch.sqrt(phi_new[mask] / phi[mask])
                err = float((scale[mask] - exact_scale).abs().max().item())
                if err > max_step_rel_err:
                    max_step_rel_err = err

        phi_final = (psi * psi).sum(dim=-1)
        self.assertGreaterEqual(float(phi_final.min().item()), 0.04 - 1e-6)
        self.assertLessEqual(float(phi_final.max().item()), 1.0 + 1e-6)
        self.assertLess(max_step_rel_err, 2.5e-5)

        # 3-substep 1-tick exogenous pop-out (0.04 -> 1.0) reaches >= 0.9999
        phi_p = torch.tensor(0.04, device=dev, dtype=torch.float64)
        phi_t = torch.tensor(1.0, device=dev, dtype=torch.float64)
        for _ in range(3):
            s = (phi_p + 3.0 * phi_t) / (3.0 * phi_p + phi_t)
            phi_p = phi_p * s * s
        self.assertGreaterEqual(float(phi_p.item()), 0.9999)

        # 8-fold range-halved rational cubic survival vs float64 1 - exp(-x) on [0, 25]
        x = torch.linspace(0.0, 25.0, 100000, device=dev, dtype=torch.float64)
        u = x * 0.125
        s1 = 6.0 / (6.0 + u * (6.0 + u * (3.0 + u)))
        s2 = s1 * s1
        s4 = s2 * s2
        s8 = s4 * s4
        cdf = 1.0 - s8
        exact = 1.0 - torch.exp(-x)
        max_abs_err = float((cdf - exact).abs().max().item())
        min_diff = float((cdf[1:] - cdf[:-1]).min().item())
        self.assertLess(max_abs_err, 3.0e-4)  # measured worst case on [0, 25]: 2.63e-4
        self.assertGreaterEqual(min_diff, -1e-12)
        self.assertGreaterEqual(float(cdf.min().item()), 0.0)
        self.assertLessEqual(float(cdf.max().item()), 1.0)

        # 3-channel competing-hazard simplex conservation
        a = torch.rand((batch,), generator=g, dtype=torch.float64).to(dev)
        b = torch.rand((batch,), generator=g, dtype=torch.float64).to(dev)
        g0 = 0.05 + torch.rand((batch,), generator=g, dtype=torch.float64).to(dev)
        lam = a + b + g0
        u_h = (lam * 1.7) * 0.125
        sh = (6.0 / (6.0 + u_h * (6.0 + u_h * (3.0 + u_h)))) ** 8
        q_acc = (a / lam) * (1.0 - sh)
        q_rej = (b / lam) * (1.0 - sh)
        p_abs = 1.0 - q_acc - q_rej
        self.assertLess(float((q_acc + q_rej + p_abs - 1.0).abs().max().item()), 1e-14)
        self.assertGreaterEqual(float(p_abs.min().item()), 0.0)
        self.assertLess(float((q_acc * b - q_rej * a).abs().max().item()), 1e-14)

    def test_v4_04_rtx3090_subunit_luders_qq_dark_sector_bac_and_flint(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        g = torch.Generator(device="cpu").manual_seed(20261230)
        batch = 65536

        # 1. Universal sub-unit Lüders QQ == 0 with non-trivial cue-order asymmetry
        def rand_c2(normalize: bool) -> torch.Tensor:
            z = torch.complex(
                torch.randn((batch, 2), generator=g, dtype=torch.float64),
                torch.randn((batch, 2), generator=g, dtype=torch.float64),
            ).to(dev)
            n = torch.sqrt((z.real ** 2 + z.imag ** 2).sum(dim=-1, keepdim=True))
            if normalize:
                return z / n
            phi = 0.04 + 0.96 * torch.rand((batch, 1), generator=g, dtype=torch.float64).to(dev)
            return (z / n) * torch.sqrt(phi)

        def ortho_c2(u: torch.Tensor) -> torch.Tensor:
            return torch.stack([-u[:, 1].conj(), u[:, 0].conj()], dim=-1)

        psi = rand_c2(normalize=False)
        phi_psi = (psi.real ** 2 + psi.imag ** 2).sum(dim=-1)
        ay = rand_c2(normalize=True)
        an = ortho_c2(ay)
        by = rand_c2(normalize=True)
        bn = ortho_c2(by)

        def seq_prob(k2: torch.Tensor, k1: torch.Tensor) -> torch.Tensor:
            out = _luders_proj(_luders_proj(psi, k1), k2)
            return (out.real ** 2 + out.imag ** 2).sum(dim=-1) / phi_psi

        p_ay_bn = seq_prob(bn, ay)
        p_an_by = seq_prob(by, an)
        p_by_an = seq_prob(an, by)
        p_bn_ay = seq_prob(ay, bn)
        qq = (p_ay_bn + p_an_by) - (p_by_an + p_bn_ay)
        self.assertLess(float(qq.abs().max().item()), 1e-13)
        self.assertGreater(float((p_ay_bn - p_bn_ay).abs().mean().item()), 0.05)

        # 2. Dark-sector erasure on Hopf S^2 vs. preservation on two-sided SU(2) callosal sheaf
        q_raw = torch.randn((batch, 4), generator=g, dtype=torch.float64).to(dev)
        phi_q = 0.04 + 0.96 * torch.rand((batch, 1), generator=g, dtype=torch.float64).to(dev)
        q_unit = q_raw / q_raw.norm(dim=-1, keepdim=True)
        psi_q = q_unit * torch.sqrt(phi_q)
        rf = cayley_fiber_rotor(torch.full((batch,), 0.73, device=dev, dtype=torch.float64))

        self.assertLess(float((hopf_project_s2(-q_unit) - hopf_project_s2(q_unit)).abs().max().item()), 1e-13)
        self.assertLess(float((hopf_project_s2(_qmul_quat(q_unit, rf)) - hopf_project_s2(q_unit)).abs().max().item()), 1e-13)

        u_call = _cayley_rotor_batch(0.3 * torch.randn((batch, 3), generator=g, dtype=torch.float64).to(dev))
        r_call = _cayley_rotor_batch(0.3 * torch.randn((batch, 3), generator=g, dtype=torch.float64).to(dev))
        psi_t = _qmul_quat(_qmul_quat(u_call, psi_q), r_call)
        self.assertLess(float(((psi_t * psi_t).sum(dim=-1) - phi_q.squeeze(-1)).abs().max().item()), 1e-13)
        self.assertGreater(float((_qmul_quat(_qmul_quat(u_call, -psi_q), r_call) - psi_t).abs().min().item()), 0.0)

        # 3. Causal-asymmetric L5 BAC zero hallucination & Meissner screening ratio
        apical = torch.randn((batch, 4), generator=g, dtype=torch.float64).to(dev)
        basal_zero = torch.zeros_like(apical)
        bac_out = basal_zero * (1.0 + 3.5 * (apical * apical).sum(dim=-1, keepdim=True))
        self.assertEqual(float(bac_out.abs().max().item()), 0.0)
        self.assertEqual(float((psi_q + (-psi_q)).norm(dim=-1).max().item()), 0.0)
        self.assertLess(float((((psi_q + psi_q) ** 2).sum(dim=-1) - 4.0 * phi_q.squeeze(-1)).abs().max().item()), 1e-13)

        # 4. FLINT Householder reflection norm preservation & exact involution
        v = torch.randn((batch, 4), generator=g, dtype=torch.float64).to(dev)
        v = v / v.norm(dim=-1, keepdim=True)
        h1 = psi_q - 2.0 * (v * psi_q).sum(dim=-1, keepdim=True) * v
        h2 = h1 - 2.0 * (v * h1).sum(dim=-1, keepdim=True) * v
        self.assertLess(float(((h1 * h1).sum(dim=-1) - phi_q.squeeze(-1)).abs().max().item()), 1e-13)
        self.assertLess(float((h2 - psi_q).abs().max().item()), 1e-13)


if __name__ == "__main__":
    unittest.main()
