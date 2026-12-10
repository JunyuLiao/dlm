# Gate 1.10: native-FP8 Q_probe discovery with fast floored R1. Verdict: NO-GO for Gate 2

2026-12-07. Source base `e182b410`. The Gate 1.10 code is uncommitted:
* `experiments/gate1_10_*.py`, with tests in `tests/test_gate1_10_*.py`.
* SHA-256 hashes are in the stage receipts and in `stage3_full_verify/attempt001/frozen_winner_spec.json`.
* Gate 1.7–1.9 modules were imported read-only, and no earlier result or source file was edited.

Everything ran on one H100, `GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee`, under a persistent lease:
* Active from 2026-12-07T00:30:51Z to 04:53:33Z: **4.378 GPU-h**, below the 5.0 worker cutoff and the 5.5 cap.
* Two lease attempts. A SIGKILLed development client tore down MPS at about 00:50, so a new lease was acquired.
  The clock ran on across the gap; see `reservation/attempt001_incident.json`.
* Release was verified: compute mode Default, 0 MiB, 0 compute clients, 0 ECC errors, no MPS daemon
  ([gpu_release_verification.json](gpu_release_verification.json)).

Only the exposed development cohorts were used:
* LLaDA RULER4K (n = 130), HumanEval (164) and RULER32K (26).
* DiffusionGemma (DG) GW-45K (15) and HumanEval (164).
* No Gate 2 reserve was opened.

The chronological record is in [exploration_log.md](exploration_log.md). It includes every failed job and every
diagnostic.

## Bottom line

* **The frozen method fails all six D-037 criterion groups.** It is `f1:2:fl=q:bos=1:disc=fp8:dm=amax`:
  * floored R1, with floor ⌊B/4⌋, cap 2B and r4 refresh;
  * exact bos_subtract and the BOS-0 fold;
  * one-stage native-FP8 e4m3 Q_probe discovery with per-tile amax: 8 rows per head on LLaDA, 32 rows per
    Q128 block on DG;
  * FoldLists + FoldedSparse.
* **The latency targets are out of reach on this consumer.**
  * FP8 Q_probe discovery is only 1.3–1.6× cheaper than exact discovery, not the projected 2.5–3.4×. The
    per-tile epilogue limits it, not HBM.
  * LLaDA batched attention reaches 0.47–0.66× of fused SplitDense; the target is ≤ 0.45.
  * DG reaches 0.49× at 45K; the target is ≤ 0.40.
* **Attention is a minority of the LLaDA2.2-mini decode step.** In the full-model CUDA-graphed engine, dense
  attention is 12–42% of the step. MoE expert-weight reads dominate.
  * The method's end-to-end decode-step speedup is 1.00–1.21×; the target is ≥ 1.30×.
  * EM@2B reaches 1.04–1.17×.
* **Q_probe row subsampling breaks floored R1 on LLaDA at small budgets and on HumanEval.** The same FP8
  discovery is fine for Exact-Mass ranking.
  * Losses vs exact discovery: RULER4K97 **−20.17**, HumanEval **−34.15**, RULER32K97 −4.36.
  * FP8 Sub-EM@B with the same probe scores 70.73 on HumanEval.
  * Diagnostics with all 32 rows as FP8 probes (`qp=32`) recover exact-discovery accuracy:
    * 4K97: 72.15, which is −1.37 [−5.54, +2.68] vs exact.
    * HumanEval: 79.88, which is −1.22 [−6.71, +4.27] vs exact.
  * So FP8 e4m3 keys with fixed first-build scales are nearly lossless; probe subsampling is the failure.
  * But qp32 costs 1.10–1.26× dense on this kernel, so the accuracy-safe configuration has no latency path.
* **The floor fixed DG GW-45K B = 256.** Exact floored R1 scored 32.95, the floored marginal 47.96, and the
  frozen FP8 rule **46.24**, which passes the 44 target. Gate 1.9 scored 19.72. All of these are n = 15 with wide
  intervals.
* **Where the method holds:**
  * RULER32K95 scores 89.10. It passes the threshold and matches the latency-matched same-discovery Sub-EM@B_lat:
    +0.38 [−0.77, +1.54].
  * DG HumanEval scores 95.12.
  * At equal skip with the same FP8 discovery, floored R1 beats Sub-EM@B on RULER4K95 by +7.77
    [+2.59, +12.87].

## GO/NO-GO (computed mechanically: [go_no_go.json](go_no_go.json), `experiments/gate1_10_report.py`)

The amortized latencies are measured on real masks: each LLaDA and DG cell uses the frozen rule's own recorded
maps and refresh histograms.

| Criterion (D-037) | Measured | Pass |
|---|---|---|
| LLaDA 32K–128K B = 4, 8 ≤ 0.45x dense | 32K95 0.662 / 0.573, 32K97 0.553 / 0.472, 128K 0.576 / 0.533 | no |
| DG 45K–128K ≤ 0.40x paged FA4 | 45K 0.494, 128K 0.311 | no (128K only) |
| RULER4K95 ≥ 79.0 | 76.14 | no |
| RULER4K97 ≥ 72.0 | 53.36 | no |
| LLaDA HumanEval-50 ≥ 80.0 at 44–53% skip, N/C ≤ 1.05x all-kept | 46.95 at 45.8%, N/C 4.01 | no |
| RULER32K95 ≥ 89.0 | 89.10, N/C ×1.00 | yes |
| RULER32K97 ≥ 87.5 | 84.74 | no |
| DG HumanEval-50 ≥ 94.5 | 95.12 | yes |
| DG GW-45K B = 256 ≥ 44.0 | 46.24 | yes |
| DG GW-45K B = 64 ≥ 42.0 | 34.86 | no |
| HumanEval beats same-discovery FP8 Sub-EM@B, CI > 0 | −23.78 [−32.93, −14.02] | no |
| Matches FP8 Sub-EM@B_lat on RULER32K95 / DG GW-64 (diff ≥ 0) | +0.38 [−0.77, +1.54] / −12.66 [−44.57, +19.44] | 32K95 only |
| ≥ 25% faster than canonical EM@2B | LLaDA B = 4 / 8: 32K95 +12 / +25%, 32K97 +17 / +27%, 128K +34 / +44%; DG 45K +6%, 128K +11% | no |
| E2E batched decode-step speedup ≥ 1.30x | 4x32K 1.04, 8x32K 1.09, 4x64K 1.10, 8x64K 1.135, 4x128K 1.21 | no |

Transparent rows, not gating: LLaDA B = 1 is 0.788 (32K95), 0.682 (32K97) and 0.805 (128K). 4K95 is 0.974,
where FP8 discovery is slower than exact discovery (0.795).

## Stage 3 matrix (winner minus reference, 10,000-draw paired stratified bootstrap, seed 1729)

| Cell (n) | Winner (skip) | Exact R1 + bos, Gate 1.9 | Same-discovery FP8 Sub-EM | Canonical EM@B / EM@2B | Other |
|---|---|---|---|---|---|
| LLaDA 4K95 (130) | 76.14 (95.0%) | 77.83: −1.69 [−5.17, +1.65] | @B 68.37: **+7.77** [+2.59, +12.87] | 70.94 / 80.28 | lse 72.83; exact fl=m 74.59 |
| LLaDA 4K97 (130) | 53.36 (96.6%) | 73.53: **−20.17** [−25.45, −14.71] | @B 49.37: +3.99 [−2.17, +10.36] | 44.64 / 72.47 | lse 55.27; qp32 diag 72.15 |
| LLaDA HE-50 (164) | 46.95 (45.8%) | 81.10: **−34.15** [−42.68, −25.61] | @B 70.73: **−23.78** [−32.93, −14.02] | 67.07 / 81.10 | lse 42.07; qp32 diag 79.88 |
| LLaDA 32K95 (26) | 89.10 (94.9%) | 89.49: −0.38 [−0.77, 0] | @B_lat=65 88.72: +0.38 [−0.77, +1.54] | 81.79 / 90.26 | lse 85.64 |
| LLaDA 32K97 (26) | 84.74 (96.9%) | 89.10: −4.36 [−9.49, +0.77] | — | 83.33 / 87.56 | all-kept 90.26 |
| DG GW-45K B = 64 (15) | 34.86 (92.3%) | 44.03: −9.17 [−32.2, +12.4] | @B_lat=96 47.52: −12.66 [−44.6, +19.4] | 13.13 / 48.12 | dense 53.05 |
| DG GW-45K B = 256 (15) | 46.24 (71.9%) | 19.72: +26.53 [+6.33, +52.77] | — | 48.29 / 47.45 | exact f1 32.95; exact fm 47.96 |
| DG HE-50 (164) | 95.12 (47.3%) | 95.73: −0.61 [−4.88, +3.66] | — | — / 94.51 | dense 94.51 |

Not every leaf is full mode:
* **Full mode, with audit, clean replay and zero timed captures/compiles:** RULER32K95/97 and all DG cells.
* **Screen mode:** RULER4K95/97 and LLaDA HumanEval-50, to fit the GPU budget. Accuracy is identical to a
  full-mode audit pass, because the inherited runners assert that the replay key matches. No clean timing was
  taken for these leaves.
* **Controls and diagnostics:** screen mode.

The full table, with every Gate 1.6–1.9 reference, is in [stage3_matrix.csv](stage3_matrix.csv) and
[paired_comparisons.json](paired_comparisons.json).

## Stage 1: kernels

* **New kernels:**
  * `_fp8_commit`: e4m3 key copy, bitwise-exact with `div_rn`.
  * `_qprobe_prep`: probe quantization with the scales absorbed into Q, plus the exact BF16 mandatory tiles.
  * `_qprobe_scores`: native FP8 `tl.dot` with a per-tile lse or amax.
  * `_floor_commit`: floored global top-K, using a sort or a 31-step search.
* **Tests:** all `do_not_specialize`, 67/67 CUDA parity tests, 0 recompiles on 5 unseen lengths, and one-graph
  capture safety.
* **Per-kernel cost at 32K B = 1:**
  * FP8 discovery, amax: 21 µs, vs 28 µs exact.
  * Selector: 26 µs. Of that, `_floor_commit` is 13.7 µs; the inherited `_residual_tail` is 37–41 µs at 128K.
  * FP8 discovery wins only 1.3–1.6×.
* **Freeze rule:** pre-registered before any FP8 accuracy existed. lse would be frozen only if it gained ≥ 1.0 pp
  on a powered panel at ≤ +3% median cost.
  * The measured cost was +3.19%, so **amax** was frozen.
  * The lse diagnostics then lost on 4K95 (−3.31), HE (−4.88) and 32K95 (−3.46), and won on 4K97 (+1.91), all
    with CIs spanning 0.

## Stage 3.5: SGLang check and full-model batched decode step

* **SGLang:** 0.5.16 (in `ljy_dlm`, not on the pinned overlay) serves LLaDA2 natively. Attention goes through
  the generic `RadixAttention(ENCODER_ONLY)` backends, with no block-sparse hook. Option A was taken
  ([sglang_check.json](../../stage3_5_batched_e2e/attempt001/sglang_check.json)).
* **The engine:** `experiments/gate1_10_batched_e2e.py`, built from real LLaDA2.2-mini weights.
  * Block-routed MoE, using vLLM 0.30 fused-experts kernels with the tuned H100 config.
  * One CUDA graph per 20-layer step, including the LM head.
* **Parity vs the HF forward at B = 1** (1,056 random token ids, bidirectional):
  * cosine **0.9917**, argmax agreement 29/32, max_abs 3.88 on logits up to 17.4;
  * eager prefill cosine 0.9896.
  * The router weights are BF16, so router dtype is ruled out. The divergence is not root-caused; the
    fused-experts accumulation order and routing near-ties are the likely sources. Parity is weaker than the
    ideal ≥ 0.999. The timing comparison is unaffected, because every arm runs the identical engine.
* **Results:** [batched_serving_probe.csv](batched_serving_probe.csv) holds the E2E rows next to the real-mask
  attention rows. The step uses synthetic prefix K/V, refresh fraction f = 0.353 and N/C 4.02, both measured on
  32K95.

| B × L | Dense step (ms) | Method | EM@2B | Attention share of dense |
|---|---|---|---|---|
| 1 × 32K | 8.15 | 1.00x | 1.04x | 12% |
| 4 × 32K | 11.52 | 1.04x | 1.04x | 18% |
| 8 × 32K | 15.28 | 1.09x | 1.07x | 25% |
| 1 × 64K | 8.52 | 1.00x | 1.04x | 16% |
| 4 × 64K | 13.48 | 1.10x | 1.11x | 28% |
| 8 × 64K | 18.46 | 1.135x | 1.10x | 40% |
| 1 × 128K | 9.63 | 1.09x | 1.07x | 24% |
| 4 × 128K | 17.15 | 1.21x | 1.17x | 42% |

Even free attention would cap the 4 × 128K step at 1.73×.

## Deviations and disclosures

* **DG ran amax only**, since the pre-registered cost rule fixed amax before any results existed.
  RULER32K95 has an lse full-mode leaf; RULER4K95/97 and HumanEval have lse screens.
* **Screen-mode leaves:** RULER4K95/97 and LLaDA HumanEval-50 are screen mode (see above).
* **4K floor:** at B ≤ 3, ⌊B/4⌋ = 0, so the RULER4K cells are FP8 R1 + bos without a floor.
  * Exact `fl=m` scored 74.59 at 4K95, vs 77.83 for floor 0. The floor-0 reference is the Gate 1.9 R1 + bos
    leaf on the same cohort.
* **f1 stayed frozen on DG GW-256.** The floored marginal (`fm`) cleared 44 there on exact discovery. But the
  directive freezes one method for both models, and fm had no LLaDA evidence.
* **Unseen lengths in the recompile test:** the set is 3100, 3500, 33100, 33777 and 67000. An earlier choice,
  65000, crossed a legitimate pow2 bucket of the inherited `_residual_tail`.
* **Diagnostics:** the qp32 runs and their latency are labeled diagnostics. They are not the frozen rule and do
  not enter the verdict.
* **Withdrawn job:** the optional fm-FP8 DG GW-256 diagnostic was withdrawn to fit the budget.
* **Failed attempts kept:**
  * kernel tests try001 and try002;
  * latency try001 (`isfinite` on FP8);
  * DG GW-256 try001 (`Policy110DG` init bug, fixed with a regression test).

## Recommendations for a successor

1. **Do not pursue attention-only speedups for the LLaDA2.2-mini E2E target.** Attention is at most 42% of the
   decode step at 4 × 128K, and MoE weight reads dominate. A ≥ 1.30× E2E speedup needs MoE-side or
   batching work, or a longer context and larger batch.
2. **If R1 stays,** its discovery needs every query row. Make full-row FP8 QK cheap: a fused all-row FP8 score
   with a lean tile epilogue. Alternatively, pair subsampled probes with a pure-ranking selector such as
   Sub-EM, which tolerates them.
3. **The floored marginal (fm) is the leading DG GW-256 candidate.** Pre-register it, with a powered LLaDA check,
   before any freeze.

## Files

* [go_no_go.json](go_no_go.json)
* [stage3_matrix.csv](stage3_matrix.csv)
* [paired_comparisons.json](paired_comparisons.json)
* [real_mask_latency_pareto.csv](real_mask_latency_pareto.csv)
* [batched_serving_probe.csv](batched_serving_probe.csv)
* [exploration_log.md](exploration_log.md)
* [gpu_release_verification.json](gpu_release_verification.json)
* [receipt.json](receipt.json)
* Stage receipts under each `stage*/attempt001/receipt.json`.
