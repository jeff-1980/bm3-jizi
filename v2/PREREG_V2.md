# Paper 9 v2 Pre-Registration (Committed Before Any v2 GPU Cell)

- **Date**: 2026-11-30
- **Frozen v1 Snapshot**: `bm3-jizi` tag `v1-timc-26-2433` (commit `eb48deb`)
- **v2 Branch**: `v2-attribution-design`
- **Compute Target**: Google Colab (A100/L4, 1,000 compute units/month)

## 1. Gate G1 — Dataset Physical-Unit & Learnability Admission Rule
Candidate datasets (`xjtu_fwd`, `pu_expanded`, `ottawa`, `seu`) are audited for physical bearing disjointness and run for 1 seed × 50 epochs (`bm3` and `s4d`) at `0 dB` and `-6 dB` AWGN.
- **Admission threshold**: `max(BM3, S4D) - chance_macro_F1 >= 15.0 pp` at `0 dB` AND `>= 10.0 pp` at `-6 dB`.
- Datasets failing G1 are recorded honestly in `phase1_g1_audit.json` and excluded from main attribution grids to prevent floor-collapse artifacts (as observed in v1 stage-6 PU real-damage disjoint).

## 2. Primary Hypothesis H1 — Trainability vs. Representation (Phase 2)
Compare **Protocol A (`common_recipe`: lr=3e-4, 50 ep)** vs **Protocol B (`per_arm_tuned`: lr ∈ {1e-4, 3e-4, 1e-3}, 150 ep + 5-ep warmup, selected strictly on 15% source-domain validation split)** on `bm3`, `bm3_frozen_all`, `bm3_frozen_nogate`, `bm3_frozen_add`, `s4d`.
- **Decision tree at `-6 dB`**:
  - If `bm3_frozen_all - bm3_frozen_nogate` shrinks by `> 50%` (or 95% paired CI includes 0) under Protocol B with converged training loss → **Primary mechanism = Trainability / Optimization**.
  - If training loss converges under Protocol B AND `bm3_frozen_all - bm3_frozen_nogate >= 8.0 pp` (95% paired CI excludes 0) AND `bm3_frozen_all - bm3_frozen_add >= 8.0 pp` → **Mechanism = Representation + Multiplicative Inductive Bias**.

## 3. Primary Hypothesis H2 — Cross-Architecture Generalization (Phase 3)
Test `unfrozen`, `frozen-sel` (CSG-SSM), `frozen-nogate`, `frozen+add` across **Mamba-1, Mamba-2, Mamba-3**, plus **S4D** and non-SSM **TCN-GLU / TCN-NoGate / TCN-Add**.
- **Selectivity dispensability holds** for a family if `frozen-sel` retains `>= 80%` of `unfrozen`'s lead over S4D (or `unfrozen - frozen-sel` 95% CI includes 0) on at least 2 of 3 Mamba generations.

## 4. Primary Hypothesis H3 — Noise OOD & CSG-SSM Constructive Payoff (Phases 4–5)
- Evaluate under Matched AWGN, Mismatched-SNR AWGN (`0 dB` or `[-2, 4] dB` → unseen `-6 / -8 dB`), and Non-Gaussian Colored-Impulsive (`pink_impulsive`) noise.
- **CSG-SSM Engineering Payoff**: Quantify parameter reduction (`%`), GPU latency (`ms/window`), and peak memory (`MiB`) vs. deep-noise OOD macro-F1 Pareto frontier.
