# Gate 1.10 exploration log (chronological, UTC 2026-12-07)

Study root: `results/gate1_10_fp8_floored_r1_20261207/`. Only exposed development cohorts are used: LLaDA
RULER4K n=130, HumanEval n=164 and RULER32K n=26; DiffusionGemma GraphWalks-45K n=15 and HumanEval n=164.
The sealed Gate 2 reserves were never touched.

## Lease
- 00:30:51 Acquired lease attempt001 (EXCLUSIVE_PROCESS plus private MPS).
- ~00:50 A development sweep client was SIGKILLed while the lease was held, and the MPS server tore down
  (error 807). attempt001 was released cleanly at 00:50:54. attempt002 was acquired at 00:51:31.
  `reservation/attempt001_incident.json` records this. The GPU-hour clock keeps running from attempt001.
  Lesson: never hard-kill an MPS client; stop workers gracefully.

## Stage 1: one-stage native-FP8 Q_probe discovery and fast floored R1
- New kernels in `experiments/gate1_10_kernels.py`:
  - `_fp8_commit`: per-(KV, channel) e4m3 key copy; scales are fixed at the request's first build and extended
    as blocks commit.
  - `_qprobe_prep`: quantizes probe rows with the channel scales absorbed into Q, and computes the exact BF16
    mandatory tiles.
  - `_qprobe_scores`: native Hopper FP8 `tl.dot`, then a per-tile lse or amax. No BF16 unpack, no second-stage
    pool.
  - `_floor_commit`: floored R1 commit with a per-unit floor, a 64-bit key sort or a 31-step search, and
    exact-budget ties.
  - Each kernel uses `do_not_specialize` on runtime geometry.
- Kernel development:
  - Tuning sweeps chose tpp=2, tpi=1, 1 warp (LLaDA) and tpp=8, 4 warps (DG).
  - An indicator-MMA tile sum was slower (26 µs vs 18 µs at 32K B=1) and was reverted.
- Kernel tests (`stage1_fp8_fast_r1/attempt001/kernel_tests.txt`): 67/67 pass on CUDA.
  - Coverage: parity against FP32 references, bitwise FP8 commit (after switching to `div_rn`), floored-R1 vs
    reference across lengths, batch, bos and floor, sort == search, marginal and EM.
  - Zero recompiles on 5 unseen lengths.
  - A one-graph refresh + FoldedSparse capture.
  - Two failed runs are kept. In one, the unseen length 65000 crossed a pow2 tile bucket of the inherited
    `_residual_tail` (a legitimate new constexpr bucket). The unseen set was moved to 67000, which is in the same
    bucket as the warm set.
- Real-mask latency grid (`latency_llada/`), measured on Gate 1.9's recorded R1 + bos maps:

  | Cell | Method / dense | EM@B | EM@2B |
  |---|---|---|---|
  | 32K B=1 | 0.80 | 0.64 | 0.70 |
  | 32K B=4 | 0.70 | 0.62 | 0.76 |
  | 32K B=8 | 0.60 | 0.58 | 0.72 |
  | 128K B=4 | 0.61 | 0.63 | 0.78 |
  | 128K B=8 | 0.55 | 0.60 | 0.77 |
  | 4K B=1 | 1.01 | 0.54 | — |

- Per-kernel attribution (`kernel_profile/kernel_attribution.csv`, µs):

  | Kernel | 4K B=1 | 32K B=1 | 32K B=4 | 32K B=8 | 128K B=1 | 128K B=8 |
  |---|---|---|---|---|---|---|
  | FP8 discovery, lse (prep + scores) | 19 | 23 | 72 | 130 | 73 | 477 |
  | FP8 discovery, amax | 18 | 21 | 67 | 119 | 67 | 445 |
  | Exact BF16 discovery | 7.5 | 28 | 96 | 182 | 97 | 720 |
  | Selector, total | 11 | 26 | 26 | 28 | 63 | 77 |
  | Selector: `_floor_commit` | — | 13.7 | 13.8 | 13.8 | 15.8 | 18 |
  | Selector: inherited `_residual_tail` | — | 4.9 | — | — | 37 | 41 |

  - `_qprobe_prep` is a fixed ~6 µs (4 CTAs).
  - `_qprobe_scores` runs at about 1 TB/s: the per-tile epilogue, not HBM, limits it.
  - FP8 discovery is about 1.3–1.6× faster than exact discovery, not the projected 2.5–3.4×.

## Stage 2: floor fix and FP8 lse vs amax
- 01:11 The first DG GW-256 job failed (leaf kept as `s2a_dg_gw45k_256_try001_failed`). The cause was
  `Policy110DG.__init__` calling `p19.p8.Policy.__init__`. The DG runner's `configure()` replaces `p8.Policy`
  with a factory function, so that call became a no-op and `arm` was never set. The fix calls the real base
  class through the MRO, and a CPU regression test was added (`tests/test_gate1_10_policy.py`). The job was
  relaunched as `s2a_dg_gw45k_256_retry001`.
- 01:16 RULER4K95 with exact discovery: `fl=m` (max(1, B//4), which is floor 1 at B=2) scored **74.59%**.
  That is −3.24 pp against the floor-0 rule (Gate 1.9 R1 + bos, 77.83%), and ⌊B/4⌋ = 0 at B=2. The frozen
  floor is therefore `fl=q`. `fl=q` and `fl=m` are identical for B ≥ 4 (unit-tested), which covers RULER32K
  and DG GW.
- 01:27 The freeze rule was pre-registered (`stage2_floor_screen/attempt001/freeze_rule_preregistration.json`)
  before any FP8 accuracy existed. lse is frozen only if (a) it beats amax by ≥1.0 pp on a powered panel AND
  (b) the median cost over the D-037 primary cells is ≤ +3%. Condition (b) measured **+3.19%** (32K B=4/8:
  +2.53/+3.17%; 128K B=4/8: +3.21/+3.31%), so the frozen discovery mode is **amax**. The lse arms are reported
  as diagnostics. To fit the GPU budget, DiffusionGemma runs amax only.
- 01:29 DG GW-45K B=256 with exact discovery (`f1:2:fl=q:bos=1`, floor 64): **32.95%**, n=15, skip 0.709,
  N/C 12.58. That is up from the Gate 1.9 floor-0 result (19.72%) but below the ≥44% target (EM@B 48.3%, W1
  46.2%). The directive's conditional one-arm check, floored marginal `fm:2:fl=q:bos=1` (exact) on DG B=256, was
  queued as job 217.
- 01:32 DG real-mask latency, Stage 1 (`latency_dg/`, Gate 1.9 maps, dm=amax arm, Q_probe=32):
  - GW-45K B=64: method **0.496×** dense (target ≤0.40; EM@B 0.362, EM@2B 0.523). The held consumer alone
    costs 0.345× (425 / 1231 µs).
  - FP8 Q_probe discovery at 45K: 566 µs vs 546 µs exact. Q_probe=32 per Q128 block gives no gain at 45K.
  - 128K stress: **0.312×** (EM@2B 0.342). FP8 discovery 1190 µs vs 1565 µs exact.
  - Same-discovery Sub-EM B_lat at 45K is 96 tiles, which sets the live GW-64 control (job 256).

## Stage 3.5: SGLang check and batched end-to-end engine
- SGLang check (`stage3_5_batched_e2e/attempt001/sglang_check.json`, read-only):
  - SGLang 0.5.16 is installed in the `ljy_dlm` env. It is not on the pinned v31 overlay; the vendored
    `third_party/sglang` is 0.5.6.post2.
  - It has native LLaDA2 dLLM serving: `LLaDA2MoeModelLM`, block 32, low_confidence / joint_threshold, and a
    CUDA-graph scheduler mixin.
  - Attention goes through the generic `RadixAttention(ENCODER_ONLY)` backends. There is no block-sparse map or
    custom-consumer hook. Decision: use PI Option A, the standalone engine.
- Engine: `experiments/gate1_10_batched_e2e.py`.
  - Real LLaDA2.2-mini weights.
  - Graph-safe block routing in torch, plus vLLM 0.30 fused-experts Triton kernels using the tuned H100 E=256,
    N=512 config.
  - One CUDA graph per full 20-layer step, including the LM head.
- Parity at B=1 against the official HF forward: L=1056, random token ids, fully bidirectional, sdpa.
  - Graph step vs HF: cosine **0.9917**, max_abs 3.88 (ref max 17.4), argmax agreement 29/32.
  - Eager prefill vs HF: cosine 0.9896.
  - All checkpoint tensors, router included, are BF16, so router input dtype is not the cause.
  - Not root-caused. Likely sources are the fused-experts accumulation order (weighted sum inside the kernel vs
    HF's BF16 expert outputs then an FP32 weighted sum) and routing near-ties compounding over 19 MoE layers on
    random-token inputs. This is weaker than an ideal ≥0.999 parity.
- E2E decode step (`stage3_5_batched_e2e/attempt001/e2e_try001/`).
  - Setup: f=0.353, N/C=4.02, 95% skip, synthetic prefix K/V, refresh maps from the real chain. Zero timed
    captures/compiles.

  | B × L | Dense step | Method speedup | EM@2B speedup | Attention share of dense step |
  |---|---|---|---|---|
  | 1 × 32K | 8.15 ms | 1.00× | 1.04× | 12% |
  | 4 × 32K | 11.52 ms | 1.04× | 1.04× | 18% |
  | 8 × 32K | 15.28 ms | 1.09× | 1.07× | 25% |
  | 1 × 64K | 8.52 ms | 1.00× | 1.04× | 16% |
  | 4 × 64K | 13.48 ms | 1.10× | 1.11× | 28% |
  | 8 × 64K | 18.46 ms | 1.135× | 1.10× | 40% |
  | 1 × 128K | 9.63 ms | 1.09× | 1.07× | 24% |
  | 4 × 128K | 17.15 ms | 1.21× | 1.17× | 42% |

  - Attention-level ratio (20 layers, amortized): 0.65–0.96 for the method and 0.68–0.84 for EM@2B.
  - The ≥1.30× criterion fails in every batched config. Attention is a minority of the step, and LLaDA2.2-mini's
    MoE expert-weight reads dominate.

## Stage 2 continued and the freeze
- 01:46 DG GW-45K B=256 floored marginal (`fm:2:fl=q:bos=1`, exact): **47.96%** (n=15, skip 0.701, N/C 13.39). That
  is +15.0 pp vs floored R1 (32.95%), with paired CI [−10.7, +41.9] (unpowered), and it clears the 44% target
  (EM@B 48.3%).
- 01:47 Frozen spec written (`stage3_full_verify/attempt001/frozen_winner_spec.json`) before any Stage 3 cell:
  `f1:2:fl=q:bos=1:disc=fp8:dm=amax`, Q_probe 8 (LLaDA) / 32 (DG).
  - f1 stays frozen: one method for both models, fm has no LLaDA evidence, and there is no budget to
    re-verify it there.
  - fm is reported as the leading candidate for the next pre-registration.
- 02:02 RULER32K95 full mode (n=26, skip 0.949):
  - Frozen amax: **89.10%**, N/C 4.08 (all-kept 4.08).
  - lse diagnostic: 85.64%. amax − lse = +3.46 pp, CI [−0.77, +7.69].
  - amax − Gate 1.9 exact R1 + bos (89.49%) = −0.38 pp, CI [−0.77, 0].
- 02:03 Stage 3 real-mask latency (`stage3_full_verify/attempt001/latency_llada_32k95/`).
  Frozen amax rule on its own recorded 32K95 maps and refresh histograms; 128K uses frozen-rule stress maps.

  | State | Batch | Method / dense | 95% CI | EM@2B / dense | EM@2B / method − 1 | B_lat |
  |---|---|---|---|---|---|---|
  | llada_128k_stress | B=1 | 0.805 | [0.792, 0.824] | 0.843 | +4.7% | {'em': 153, 'subem': 153} |
  | llada_128k_stress | B=4 | 0.576 | [0.575, 0.577] | 0.771 | +33.9% | {'em': 51, 'subem': 128} |
  | llada_128k_stress | B=8 | 0.533 | [0.525, 0.539] | 0.766 | +43.9% | {'em': 51, 'subem': 128} |
  | llada_ruler32k_95 | B=1 | 0.788 | [0.786, 0.791] | 0.696 | -11.7% | {'em': 78, 'subem': 65} |
  | llada_ruler32k_95 | B=4 | 0.662 | [0.651, 0.672] | 0.743 | +12.4% | {'em': 33, 'subem': 33} |
  | llada_ruler32k_95 | B=8 | 0.573 | [0.568, 0.573] | 0.718 | +25.4% | {'em': 20, 'subem': 33} |
- 02:07 Live same-discovery FP8 Sub-EM@B_lat on RULER32K95: `sem:1:disc=fp8:qp=8:dm=amax:n=65`, 65 tiles,
  skip 0.869. Accuracy 88.72%. Method − Sub-EM@B_lat = **+0.38 pp**, CI [−0.77, +1.54], N/C ratio 0.95, so the
  method matches the latency-matched control.
- 02:18 RULER4K95 screen (n=130, skip 0.950; B=2, so floor(B/4)=0 and this is FP8 R1 + bos):
  - Frozen amax: **76.14%**, N/C 4.29 (all-kept 3.75, ratio 1.145).
  - lse: 72.83%. lse − amax = −3.31 pp, CI [−7.56, +0.87].
  - amax − Gate 1.9 exact (77.83%) = −1.69 pp, CI [−5.17, +1.65].
  - amax − exact fl=m (74.59%) = +1.55 pp.
- 02:29 RULER4K97 screen (n=130, skip 0.966, B=1 optional tile per unit, floor 0, cap 3):
  - Frozen amax: **53.36%**, N/C 4.86 (all-kept 3.75).
  - lse: 55.27%. lse − amax = +1.91 pp, CI [−3.27, +7.10]. This meets condition (a), but the pre-registered
    cost condition (b) had already failed, so amax stays frozen.
  - amax − Gate 1.9 exact R1 + bos (73.53%) = **−20.17 pp**, CI [−25.45, −14.71].
  - Finding: Q_probe row subsampling (8 of 32 rows per head) is harmless at B=26 (32K95, −0.4 pp) but collapses
    the selection at B=1, where the single optional tile must be the right one. It also costs −1.7 pp at B=2
    (4K95).
- 02:56 LLaDA HumanEval-50 screen (n=164, skip 0.458, strictly non-transductive):
  - Frozen amax: **46.95%**, N/C 4.01. lse: 42.07%, so lse − amax = −4.88 pp, CI [−12.80, +3.05].
  - amax − Gate 1.9 exact R1 + bos (81.10%) = **−34.15 pp**, CI [−42.68, −25.61].
  - amax − Gate 1.9 exact-discovery Sub-EM@B (67.68%) = −20.73 pp.
  - The one-stage FP8 Q_probe discovery breaks HumanEval. There are two candidate causes:
    - probe-row subsampling at small B;
    - the FP8 channel scales fixed at the request's first build. HumanEval prompts are short, so committed
      generated keys can saturate e4m3.
  - Diagnostic queued after the required controls: `qp=32`, all rows as probes, on HumanEval and 4K97. The
    optional fm-FP8 DG diagnostic was withdrawn to fit the budget.
- 03:14 DG GW-45K B=64 full mode (n=15, skip 0.923):
  - Frozen rule (FP8 Q_probe 32, amax): **34.86%**, N/C 10.51.
  - vs Gate 1.9 exact R1 + bos (44.03%): −9.17 pp, CI [−32.2, +12.4] (unpowered). Below the 42% target.
- Budget projection at 03:15 (2.74 GPU-h): the remaining 10 jobs take about 115 min and finish around 05:10Z,
  under the 05:30:51Z worker cutoff. The qp32 diagnostics (260, 262) are the first to withdraw if the queue
  falls behind.
- Note on the FP8 scale policy, from code inspection of `FP8Keys`:
  - Channel scales are `amax/448` over the prefix present at the request's first build.
  - Later committed keys are clamped to ±448 in `_fp8_commit`; scales are never re-derived.
  - On short-prompt panels (HumanEval) the first build sees about 100–200 prompt tokens, so committed generated
    keys with larger channel magnitudes saturate. This is the second candidate cause of the HumanEval collapse,
    beside probe-row subsampling. The qp32 diagnostic separates the two.
- 03:36 DG GW-45K B=256 full mode (n=15, skip 0.719, N/C 12.32): frozen rule (FP8 Q_probe 32, amax) **46.24%**.
  This passes the 44% target.
  - vs exact-discovery floored R1 (32.95%): +13.29 pp, CI [+0.18, +32.76].
  - vs Gate 1.9 exact R1 + bos (19.72%): +26.53 pp, CI [+6.33, +52.77].
  - The FP8 probe changes which tiles win near the threshold. With n=15 and wide intervals, this is a
    fragility signal, not evidence that FP8 discovery is better.
- 03:48 DG HumanEval-50 full mode (n=164, skip 0.473, N/C 8.41): frozen rule **95.12%**, passing the 94.5% target.
  vs Gate 1.9 exact R1 + bos (95.73%): −0.61 pp, CI [−4.88, +3.66].
  - DG's FP8 discovery holds on short prompts here. This is consistent with DG's Q128-block probe of 32 rows,
    which covers a quarter of the queries vs LLaDA's 8 of 32.
- Budget at 03:48: 3.30 GPU-h. Remaining queue is about 73 min, ending around 05:01Z (about 4.5 GPU-h), then release.
- 03:56 RULER32K97 full mode (n=26, skip 0.969, N/C 3.56): frozen rule **84.74%**, below the 87.5% target.
  vs Gate 1.9 exact R1 + bos (89.10%): −4.36 pp, CI [−9.49, +0.77].
- 03:57 DG Stage 3 real-mask latency, frozen rule on its own GW-45K B=64 maps and refresh histogram:
  - dg_128k_stress: method/dense 0.311 [0.308, 0.316], EM@2B/dense 0.344 (EM@2B/method−1 +10.5%), held 687 us, refresh 1427 us, f 0.286, B_lat {'em': 153, 'subem': 204}
  - dg_gw45k_64: method/dense 0.494 [0.493, 0.496], EM@2B/dense 0.523 (EM@2B/method−1 +5.7%), held 424 us, refresh 637 us, f 0.286, B_lat {'em': 96, 'subem': 96}
- 03:58 LLaDA Stage 3 latency, frozen rule on its own 32K97 Stage 3 maps and its own 4K95 Stage 2 maps (`latency_llada_32k97_4k95/`):
  - llada_ruler32k_97 B=1: method/dense 0.682 [0.675, 0.687], EM@2B/method−1 -4.0%, exact-discovery f1 0.749, B_lat {'em': 38, 'subem': 23}
  - llada_ruler32k_97 B=4: method/dense 0.553 [0.548, 0.555], EM@2B/method−1 +17.4%, exact-discovery f1 0.620, B_lat {'em': 15, 'subem': 19}
  - llada_ruler32k_97 B=8: method/dense 0.472 [0.471, 0.473], EM@2B/method−1 +27.3%, exact-discovery f1 0.570, B_lat {'em': 8, 'subem': 15}
  - llada_ruler4k_95 B=1: method/dense 0.974 [0.972, 0.975], EM@2B/method−1 -37.0%, exact-discovery f1 0.795, B_lat {'em': 6, 'subem': None}
  - At 4K the FP8 discovery is slower than exact discovery: 0.974 vs 0.795 of dense. The fixed Q_probe prep and launch costs dominate a 4K prefix.
- 04:12 LLaDA HumanEval-50 same-discovery FP8 Sub-EM@B (`sem:1:disc=fp8:qp=8:dm=amax`, screen, skip 0.459):
  **70.73%**. That is above Gate 1.9's exact-discovery Sub-EM@B (67.68%).
  - Method − FP8 Sub-EM@B = **−23.78 pp**, CI [−32.93, −14.02]. The must-beat-with-CI>0 criterion fails.
  - Diagnosis update: the same FP8 Q_probe scores rank tiles well enough for Exact-Mass selection. So the
    collapse is specific to floored R1 consuming FP8 probe scores. R1's residual accounting mixes the exact
    BF16 mandatory mass (all rows) with optional "mass" from 8 FP8 probe rows (per-tile amax or lse). That
    accounting depends on calibrated per-row probabilities and on the max-over-rows residual, which
    subsampling and a non-mass score break, while a pure ranking does not need them.
- 04:23 RULER4K same-discovery FP8 Sub-EM@B controls (screen, equal skip):
  - 4K95: 68.37% (skip 0.950). Method − control = **+7.77 pp**, CI [+2.59, +12.87].
  - 4K97: 49.37% (skip 0.966). Method − control = +3.99 pp, CI [−2.17, +10.36].
  - At equal skip and with the same FP8 discovery, floored R1 still beats Exact Mass on RULER, but both sit
    well below the exact-discovery levels.
- Budget at 04:24: 3.88 GPU-h. Remaining: DG GW-64 Sub-EM@B_lat, then the 4K97 and HumanEval qp32 diagnostics,
  ending around 05:00Z, then release.
- 04:34 DG GW-45K B=64 same-discovery FP8 Sub-EM@B_lat (`sem:1:disc=fp8:qp=32:dm=amax:n=96`, screen, skip 0.888,
  N/C 10.08): **47.52%**. Method − control = **−12.66 pp**, CI [−44.6, +19.4] (n=15, unpowered). The
  match-or-beat requirement (diff ≥ 0) fails.
- 04:39 Diagnostic (not the frozen rule): RULER4K97 with all 32 rows as FP8 probes (`qp=32`, amax). Result
  **72.15%** (skip 0.966, N/C 4.76).
  - qp32 − qp8 = **+18.79 pp**, CI [+13.71, +23.63].
  - qp32 − Gate 1.9 exact discovery = −1.37 pp, CI [−5.54, +2.68].
  - Probe-row subsampling, not FP8 quantization or the fixed scales, causes the small-budget collapse. FP8 e4m3
    keys with full query rows are within noise of exact discovery at 4K97.
  - The qp32 discovery cost is now queued as a latency diagnostic (job 264, about 1 min of GPU time) to show
    whether qp32 FP8 keeps any advantage over exact BF16 discovery.
- 04:52 Diagnostic (not the frozen rule): LLaDA HumanEval-50 with `qp=32` (screen, skip 0.459, N/C 3.56). Result
  **79.88%**.
  - qp32 − qp8 = **+32.93 pp**, CI [+25.0, +40.9].
  - qp32 − Gate 1.9 exact = −1.22 pp, CI [−6.71, +4.27].
  - qp32 − FP8 Sub-EM@B (qp8) = +9.15 pp, CI [+2.44, +15.85]. That control used qp8; a same-discovery qp32
    Sub-EM was not run.
  - This confirms the 4K97 finding: the HumanEval collapse is probe-row subsampling. With full FP8 rows,
    floored R1 recovers the exact-discovery accuracy. The fixed first-build scales do no measurable harm.

## Stage 4
- 04:53:12 Queue stopped after job 264.
- 04:53:33 Lease attempt002 released and verified (`gpu_release_verification.json`): compute mode Default, 0 MiB,
  0 compute clients, 0 ECC errors, no MPS daemon. Total **4.378 GPU-h**, counted from the attempt001 start
  00:30:51Z with the gap included. That is below the 5.0 worker cutoff and the 5.5 cap.
- 04:53 Diagnostic job 264: qp32 FP8 discovery latency on the frozen rule's 32K95 / 128K maps (`diag_latency_llada_qp32/`).
  - qp32 costs **1.10–1.26× dense**, against exact discovery's 0.66–0.89.
  - The probe kernel was tuned for 8 rows per head; with 32 rows its per-tile epilogue is the bottleneck.
  - So the accuracy-safe qp32 configuration has no latency path on this kernel.
- Report: `experiments/gate1_10_report.py` with `stage3_full_verify/attempt001/report_plan.json`. **NO-GO**:
  all six criterion groups fail.
- Receipts: SHA-256 receipts for stages 1, 2, 3 and 3.5, the queue and the reservation. The privacy scan passes
  everywhere. The reservation's MPS `private/` directories, created by `gpu_reservation.py`, were 0775 and held
  no text; they were set to 0700 before the final receipt.
