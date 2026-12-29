# HolofieldInvariants (Lean 4.14.0)

Self-contained, zero-Mathlib, machine-checked invariant proofs for `Holofield` (`Apache-2.0`, `Copyright 2026 Michael Rainwater`):

- **`SU2CayleyNorm.lean`**: Euler 4-square identity (`qmul_normSq`), exact zero-SFU Cayley rotor unit-sphere invariance (`cayley_rotor_normSq`, `cayley_step_preserves_scaled_norm`), and right `U(1)` Hopf fiber invariance (`hopf_fiber_normSq`).
- **`JointNullspace.lean`**: `AlphaEdit` rank-1 nullspace zero-interference (`alphaedit_zero_interference`) and Dual `GradMax` exact Step-0 zero-shock birth (`dual_gradmax_zero_step0_shock`).
- **`RNSClockPeriod.lean`**: Exact odd-prime clock product and LCM (`111,546,435`) and full CRT collision-freedom across `[0, 111,546,435)` (`rns_crt_collision_free`).
- **`GudermannianBridge.lean`**: Zero-SFU Gudermannian–Cayley `H^3 -> SU(2)` unit-norm identity (`gc_cayley_normSq`) and strict positive tree-depth bound under `c||y||^2 <= 0.995` (`gc_positive_depth_clamp`).
- **`CnoidalQuadrature.lean`**: Flatt zero-SFU stereographic quadrature (`stereographic_quadrature_unit`), particle–wave quadrature circle & endpoints (`quadrature_circle_identity`, `quadrature_vanishes_at_endpoints`, `quadrature_max_at_midpoint`), `(3,4,5)/64` fork rail (`flatt_pythagorean_rail_64`), and single-division radial scale cubic residual & interval trapping (`pade_sqrt_cubic_residual`, `pade_sqrt_growth_trapped`, `pade_sqrt_shrink_trapped`).
- **`DarkSectorAndHolonomy.lean`**: Exact Hopf norm law (`hopfZ_normSq_exact`), `SU(2) -> SO(3)` dark-sector erasure of `Z_2` sign and right `U(1)` fiber (`hopfZ_erases_z2_sign`, `hopfZ_erases_right_u1_fiber`), non-Abelian Cayley commutator (`cayley_xy_commutator`), closed-loop non-identity holonomy (`closed_loop_return_ne_erasure`), and Jia `|theta| <= pi/2 < pi` cone clamp (`jia_cone_half_pi_safe`).
- **`CompetingHazardAndQQ.lean`**: Positive abstention floor (`hazard_denom_positive`), 3-channel simplex conservation & schedule-invariant Born odds (`hazard_three_channel_simplex`), zero-SFU cubic survival bounds (`rational_cubic_survival_bounded`), universal sub-unit Lüders `QQ == 0` (`luders_subunit_qq_zero`), and non-trivial cue-order asymmetry witness (`luders_cue_order_asymmetry_witness`).
- **`BilateralSheafAndBAC.lean`**: Two-sided `SU(2)` callosal sheaf norm preservation (`callosal_two_sided_scales_normSq`), `Z_2`-invariant event-boundary overlap (`event_boundary_overlapSq_sign_invariant`), Korobochka `4g_2 = g_1^2` covariant square completion + `g_2 = 0` negative witness (`covariant_square_completion`, `covariant_omitted_g2_negative_witness`), Meissner antiphase vs. locked screening (`meissner_antiphase_vs_locked`), L5 BAC zero-hallucination (`l5_bac_zero_hallucination`), and `GABA_B` fork-shunt bounds (`gaba_b_fork_shunt_bounds`).
- **`FLINTAndIkedaStencils.lean`**: `FLINT` event Householder norm preservation & exact involution (`householder4_normSq_preserved`, `householder4_involution_exact`) and Ikeda odd-stencil symmetry canceling 1st-order phase drift (`ikeda_odd_stencil_cancels_gradient_bias`).

## Build & Verify Offline

```bash
cd lean/HolofieldInvariants
lake build
```

Zero `sorry`, zero `axiom`, zero `admit`. See `SPEC_LOCK.json` for SHA-256 digests and theorem inventory.
