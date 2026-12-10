# Gate 1.11: all-row native-FP8 WGMMA discovery with floored R1. Verdict: NO-GO for Gate 2

2026-12-07. Source base `e182b410`. The Gate 1.11 code is uncommitted:
* `experiments/gate1_11_*.py`, with tests in `tests/test_gate1_11_*.py`.
* SHA-256 hashes are in the stage receipts and in `stage3_full_verify/attempt001/frozen_winner_spec.json`.
* Gate 1.6–1.10 modules were imported read-only. No earlier result or source file was edited.

Everything ran on one H100, `GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee`, under one persistent lease.
* The lease ran from 2026-12-07T09:27:45Z to 13:38:55Z: **4.186 GPU-h**. That is inside the 3.5–4.5 target,
  below the 5.0 worker cutoff and below the 5.5 cap.
* The queue was stopped gracefully. No process was signalled.
* Release was verified: compute mode Default (restored), 0 MiB, 0 compute clients, 0 ECC errors
  ([gpu_release_verification.json](gpu_release_verification.json)).

Only the exposed development cohorts were used:
* LLaDA2.2-mini RULER4K (n = 130), HumanEval (164) and RULER32K (26).
* DiffusionGemma (DG) GW-45K (15) and HumanEval (164).
* No Gate 2 reserve was opened, and no third model was used.

The chronological record is in [exploration_log.md](exploration_log.md). It includes every failed attempt,
correction and diagnostic.

## Bottom line

**The frozen method.** `f1:2:fl=q:bos=1:disc=afp8:dm=amax` combines:
* single-launch all-row native-FP8 e4m3 WGMMA discovery: every query row, with per-tile amax and exact BF16
  mandatory tiles;
* floored R1, with floor ⌊B/4⌋, cap 2B and r4 refresh;
* exact `bos_subtract` and the zero-copy BOS-0 fold;
* FoldLists + FoldedSparse;
* zero offline ε.

**Criteria.** The method passes three of the five D-039 criterion groups and fails two:

| D-039 criterion | Result |
|---|---|
| 1. Discovery ≥ 1.4× exact, 0 unseen-length recompiles | **pass** (the tests predate a launch-table retune; see Stage 1) |
| 2. Strictly faster than SplitDenseFused / FA4 and EM@2B | **pass** (DG 45K misses its ≤ 0.44 target by 0.001) |
| 3. Accuracy thresholds, N/C, skip band | **fail**: 4 of 8 cells below threshold |
| 3. Same-discovery Sub-EM | **fail**: HE beats Sub-EM@B, but the CI includes 0 |
| 4. E2E beats dense and EM@2B at 8×64K and 4×128K | **pass**: 1.247× and 1.315× |

**The systems problem from Gates 1.8–1.10 is solved.**
* All-row FP8 discovery is faster than exact BF16 discovery on real masks:
  * LLaDA: 1.95–2.66× at 32K and 2.83–3.50× at 128K;
  * DG: 2.21× at 45K and 2.59× at 128K.
* Gate 1.10's 8-row Q_probe kernel reached only 1.3–1.6×. Its all-row (qp32) variant was slower than exact on LLaDA:
  414 µs vs 181 µs at 32K B = 8.
* What made the difference: Triton emits cp.async pipelining only when tensor strides are allowed to specialize,
  and the earlier kernels had disabled that.
* End to end, in the full 20-layer CUDA-graphed LLaDA2.2-mini batched decode step, the method is faster than EM@2B
  at every batched shape.

**Accuracy is the blocker.**
* Misses:

  | Cell | Score | Threshold |
  |---|---|---|
  | LLaDA HumanEval-50 | 78.66 | 79.5 |
  | RULER32K-97 | 85.64 | 87.5 |
  | RULER4K-97 | 69.58 | 71.5 |
  | DG GW-45K B = 256 | 39.37 | 44.0 |

* Each LLaDA miss is within the paired CI of Gate 1.9's exact-discovery R1 (without the floor):
  * HE: −2.44 [−8.54, +3.66];
  * 32K97: −3.46 [−8.08, +1.15];
  * 4K97: −3.95 [−8.44, +0.40].
* All three point the same way, though.
* The DG B = 256 panel (n = 15) cannot resolve differences of this size. Dense scores 53.05, and the paired CIs
  span ±20–35 points.
* Thresholds that sit 1–2 points below the exact references cannot be cleared reliably at these sample sizes.

## Stage 1: kernel proof

Real masks, CUDA graphs. Attention is amortized over the method's own refresh histogram and compared with fused
SplitDense (LLaDA) or paged split-KV FA4 (DG). EM@2B uses the same accounting. The Stage 3 own-mask latency
leaves are `stage3_full_verify/attempt001/latency_{llada,dg}`.

| State | Discovery vs exact | Attention vs dense | vs EM@2B | Target |
|---|---|---|---|---|
| LLaDA 32K95, B = 1 | 1.95× | 0.757 | — (not gated) | — |
| LLaDA 32K95, B = 4 | 2.54× | 0.550 | 0.752 | ≤ 0.55 met |
| LLaDA 32K95, B = 8 | 2.66× | 0.478 | 0.666 | ≤ 0.55 met |
| LLaDA 128K, B = 1 | 2.83× | 0.702 | — (not gated) | — |
| LLaDA 128K, B = 4 | 3.25× | 0.445 | 0.614 | ≤ 0.55 met |
| LLaDA 128K, B = 8 | 3.50× | 0.419 | 0.540 | ≤ 0.45 met |
| LLaDA 4K95, B = 1 | 0.91× | 0.913 | — (not gated) | — |
| DG GW-45K | 2.21× | 0.441 | 0.843 | ≤ 0.44 **missed by 0.001** |
| DG 128K | 2.59× | 0.272 | 0.795 | ≤ 0.30 met |

* The new kernels use `do_not_specialize` on lengths, tile counts and chunking. They passed 94 tests
  ([kernel_tests.txt](../../stage1_allrow_fp8/attempt001/kernel_tests.txt)), including:
  * 0 recompiles across 5 unseen lengths;
  * one-graph capture of the LLaDA and DG refresh chains;
  * bitwise invariance across launch configurations;
  * bitwise equality with the v1 revision that ran Stage 2 job 100.
* Every Stage 3 clean replay recorded 0 timed captures and 0 timed compiles.
* **Caveat: the tests predate the final launch tables.** The 94 tests ran at 10:21Z on kernel source `281e3c48…`. At
  10:23Z the launch-table constants (`LLADA_CFG`, `LLADA_TABLE`, `DG_CFG`, `DG_TABLE`) were re-tuned from
  `tune_try003_pipelined`, giving `e4fdf1e8…`. That revision is in the frozen spec and ran every job from 103 on.
  * Lengths stay `do_not_specialize`, and the tests assert bitwise-identical outputs across launch configurations.
  * The 5-unseen-length recompile test was not re-run on the new tables before the GPU release.
  * In production, every clean replay leaf recorded 0 compiles.
  * DG audit passes (untimed) recorded a few compiles at later items, for example 4 at gw-630, which runs to the
    32K output limit. The runner does not record kernel names, so these cannot be attributed from the artifacts.

## Stage 2: freeze

The {f1, fm} × {amax, lse} screen was scored under the rule pre-registered before any Stage 2 score, with
addendum001 written before any LLaDA score:

| Panel | f1/amax | fm/amax | f1/lse | fm/lse | Threshold |
|---|---|---|---|---|---|
| RULER4K-97 (screen) | 69.58 | 63.72 | 72.56 | 61.42 | 71.5 |
| HumanEval-50 | 78.66 | 79.88 | — | — | 79.5 |
| DG GW-45K B = 256 | 39.37 | 35.53 | — | — | 44.0 |

* **Step 1 chose amax.** lse gained 2.99 for f1 but lost 2.30 for fm, and the rule requires a gain of at least 2.0
  for both ranks.
* **Step 2 chose f1.** Both amax ranks collapse on some cell, so addendum001 applies. It compares the summed margin
  (accuracy − threshold) over the three cells:
  * f1: −7.40;
  * fm: −15.87.
* fm is significantly worse than f1 on RULER4K-97 (−5.86, CI [−10.26, −1.63]). The floored marginal ranking does not
  transfer to LLaDA.
* The decision is recorded in `stage2_f1_vs_fm/attempt001/freeze_decision_step2.json` and
  `stage3_full_verify/attempt001/frozen_winner_spec.json`.

## Stage 3: accuracy

Official scorers and a 10,000-draw paired stratified bootstrap (seed 1729). The first table gives the frozen
method's score and the first reference; the second gives the frozen method minus each further reference.

| Cell (n) | Mode | Score | Target | Skip | N/C | Frozen − first reference |
|---|---|---|---|---|---|---|
| LLaDA HumanEval-50, non-transductive (164) | full | 78.66 | 79.5 ✗ | 45.7% (band ok) | 3.458 (≤ 1.05× all-kept ok) | FP8 Sub-EM@B 72.56: +6.10 [−0.61, +12.80] ✗ |
| LLaDA RULER32K-95 (26) | full | 89.10 | 89.0 ✓ | 94.9% | 4.100 (ok) | FP8 Sub-EM@B_lat 87.18: +1.92 [−0.77, +4.62] ✓ |
| LLaDA RULER32K-97 (26) | full | 85.64 | 87.5 ✗ | 96.9% | 3.804 | exact R1 89.10: −3.46 [−8.08, +1.15] |
| LLaDA RULER4K-95 (130) | screen | 80.24 | 77.5 ✓ | 95.0% | 4.199 | FP8 Sub-EM@B 71.81: +8.44 [+3.67, +13.24] |
| LLaDA RULER4K-97 (130) | screen | 69.58 | 71.5 ✗ | 96.6% | 4.776 | FP8 Sub-EM@B 46.12: +23.46 [+17.83, +29.30] |
| DG HumanEval-50 (164) | full | 95.12 | 94.5 ✓ | 46.6% | 8.303 | dense 94.51: +0.61 [−3.66, +4.88] |
| DG GW-45K B = 256 (15) | full | 39.37 | 44.0 ✗ | 71.4% | 11.47 | canonical EM@B 48.29: −8.93 [−32.31, +12.73] |
| DG GW-45K B = 64 (15) | full | 45.92 | 42.0 ✓ | 92.5% | 14.45 | FP8 Sub-EM@B_lat 22.61: +23.32 [+0.76, +49.29] ✓ |

| Cell | Further references |
|---|---|
| LLaDA HumanEval-50 | exact R1 81.10: −2.44 [−8.54, +3.66]; EM@2B 81.10: −2.44 [−7.93, +3.05]; G1.10 qp32 79.88: −1.22 |
| LLaDA RULER32K-95 | exact R1 89.49: −0.38 [−0.77, 0.00]; EM@2B 90.26: −1.15 [−2.31, 0.00] |
| LLaDA RULER32K-97 | EM@2B 87.56: −1.92 [−6.92, +3.08]; G1.10 qp8 84.74: +0.90 |
| LLaDA RULER4K-95 | exact R1 77.83: +2.41 [−0.77, +5.73]; EM@2B 80.28: −0.04 [−3.49, +3.24] |
| LLaDA RULER4K-97 | exact R1 73.53: −3.95 [−8.44, +0.40]; EM@2B 72.47: −2.90 [−8.06, +2.04]; G1.10 qp32 72.15: −2.58 [−4.81, −0.81] |
| DG HumanEval-50 | exact R1 95.73: −0.61 [−4.27, +3.05] |
| DG GW-45K B = 256 | dense 53.05: −13.68 [−46.67, +19.31]; EM@2B 47.45: −8.08 [−36.70, +20.54]; G1.10 fm exact 47.96: −8.59 |
| DG GW-45K B = 64 | exact R1 44.03: +1.89 [−21.81, +25.60]; EM@2B 48.12: −2.19 [−21.64, +17.98] |

Each cell is compared with its archived Gate 0/0.5 SOTA rows in [sota_table.csv](sota_table.csv), and every
reference is in [paired_comparisons.json](paired_comparisons.json). The full matrix is in
[stage3_matrix.csv](stage3_matrix.csv).

**The floored residual ranking carries accuracy at 95–97% skip.** Same-discovery FP8 Sub-EM@B loses 8–23 points
on RULER4K.

**Caveat: run-to-run variance is larger than the bootstrap shows.** The frozen method and Gate 1.10's qp32
diagnostic use the same per-row FP8 quantization and differ only in accumulation order. They still differ by 2.58
points on RULER4K-97, with a CI that excludes 0. The item bootstrap does not include trajectory-level variance.

## Stage 3.5: batched E2E

Full-model, CUDA-graphed LLaDA2.2-mini, 20 layers ([batched_serving_probe.csv](batched_serving_probe.csv),
`stage3_5_e2e_verify/attempt001/`):

| Config | Method vs dense | EM@2B vs dense | Method / EM@2B step | Dense attention share |
|---|---|---|---|---|
| 1×32K | 1.027× | 1.039× | 1.011 | 11.6% |
| 4×32K | 1.070× | 1.045× | 0.976 | 18.3% |
| 8×32K | 1.127× | 1.074× | 0.953 | 24.9% |
| 4×64K | 1.133× | 1.093× | 0.964 | 29.6% |
| **8×64K** | **1.247×** | 1.123× | 0.900 [0.891, 0.908] | 38.8% |
| 1×128K | 1.111× | 1.074× | 0.967 | 23.8% |
| **4×128K** | **1.315×** | 1.177× | 0.895 [0.888, 0.901] | 42.1% |

* 16×32K and 8×128K do not fit in 80 GB with the full model.
* **Parity root cause** ([e2e_parity.json](../../stage3_5_e2e_verify/attempt001/parity_smoke/e2e_parity.json)):
  * On real HumanEval prompts, the fused engine has cosine 0.99634 and argmax agreement 1.0 vs HF.
  * On random tokens it has cosine 0.98962. The gap comes from router near-ties that flip MoE expert choices. HF's
    BF16-expert / FP32-sum arithmetic is a minor contributor (0.99243).
* **Correction to Gate 1.10.** Its E2E passed `U × quota` as the per-request budget, so batched requests ran at
  about the 2B cap. Gate 1.11 passes `NH × quota`, so the method keeps B tiles per unit. Gate 1.10's published files
  are unchanged.

## What this means

**What works.** All-row native-FP8 discovery with floored R1 meets every D-039 systems criterion:
* kernel speedup;
* attention strictly below dense and EM@2B;
* 0 recompiles;
* E2E ≥ 1.25× at 8×64K and 4×128K.

It also passes 4 of 8 accuracy cells:
* 32K95, matching Sub-EM@B_lat;
* 4K95;
* DG HE;
* DG GW-64.

**What is unresolved.** The remaining accuracy gaps are within noise of exact-discovery R1 at 97% skip and on
HumanEval, but they point consistently negative.

**Recommendation for a successor.**
* Do not change the selector or the discovery.
* Pre-register a powered accuracy check of this exact rule, so that a ~2-point FP8 effect can be separated from
  trajectory noise:
  * repeated trajectories per item (seeds) on RULER4K-97, RULER32K-97 and HumanEval;
  * a larger DG GraphWalks cohort.
* If the effect is real, test a budget-only adjustment at 97% skip (for example, cap or floor). This is not a
  retired direction.

## Files

| File | Contents |
|---|---|
| [go_no_go.json](go_no_go.json) | mechanical verdict |
| [stage3_matrix.csv](stage3_matrix.csv) | full accuracy matrix |
| [paired_comparisons.json](paired_comparisons.json) | every paired comparison |
| [sota_table.csv](sota_table.csv) | SOTA rows |
| [real_mask_latency_pareto.csv](real_mask_latency_pareto.csv) | real-mask latency Pareto |
| [batched_serving_probe.csv](batched_serving_probe.csv) | batched E2E |
| [gpu_release_verification.json](gpu_release_verification.json) | release verification |
| [exploration_log.md](exploration_log.md) | chronological record |
| `../../stage3_full_verify/attempt001/report_plan.json` | report plan |
| `../../*/attempt001/receipt.json` | stage receipts |
