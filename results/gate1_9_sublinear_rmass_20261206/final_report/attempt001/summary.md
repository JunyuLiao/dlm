# Gate 1.9: sub-linear discovery and residual-mass selection. Verdict: NO-GO for Gate 2

2026-12-06. Source base `e182b410`. The Gate 1.9 code is uncommitted, in `experiments/gate1_9_*.py` with
tests in `tests/test_gate1_9_*.py`; SHA-256 hashes are in the stage receipts and
`frozen_winner_spec.json`. Gate 1.7 and 1.8 modules were imported read-only, and no earlier result or
source file was edited.

Everything ran on a single H100, `GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee`, under a persistent lease from
2026-12-06T08:17:07Z to 2026-12-06T18:43:40Z: **10.443 GPU-h**. Release was verified: compute mode Default, 0 MiB, 0 compute clients, 0 ECC errors, no MPS daemon
([gpu_release_verification.json](gpu_release_verification.json)). Only the exposed development cohorts were
used: LLaDA RULER4K (n = 130), HumanEval (164) and RULER32K (26); DG GW-45K (15) and HumanEval (164). No
Gate 2 reserve was opened. The chronological record, including every failed job and the session
interruption, is in [exploration_log.md](exploration_log.md).

## Bottom line

* **Stage 1 found no sub-linear discovery** (`branch_decision.json`: none).
  * The A1-FP8 coarse proxy keeps ≥ 95% of R1 retained mass and ≥ 0.90 needle coverage at a x4 pool. But
    the FP8 coarse read plus top-M costs as much as the exp2 exact discovery, so the full A5 refresh is
    1.07–1.94x fused SplitDense at LLaDA 32K / 128K.
  * Direction B, a split-KV dense pass that also stores per-tile summaries, is 1.97–3.06x.
  * Exact discovery plus the held sparse call already costs 0.54x dense at LLaDA 32K batch 1, so the LLaDA
    latency targets were out of reach before any selection rule was chosen.
* **The frozen winner `r1:2:bos=1` is one rule for both models with two knobs.**
  * The rule is R1 residual mass: an exact per-layer budget K = U·ceil(B), cap 2B, r4 refresh, exact
    discovery and zero offline ε.
  * The two knobs are bos_subtract and cap 2B. bos_subtract ranks tile 0 without the BOS token's own mass;
    the consumer still folds BOS-0 exactly.
  * It removes Gate 1.8's ε transfer failure. Non-transductive LLaDA HumanEval-50 scores **81.10 at 46.1%
    skip**, vs 57.32 at 66% for Gate 1.8 W1. Skip is set by the budget on every panel.
  * Stage 3 reproduced every Stage 2 screen output for output.
* **At equal budget R1 beats Exact Mass by wide margins.** At the same skip:
  * +28.88 [+22.67, +35.18] vs canonical EM@B at 4K97;
  * +13.41 [+6.10, +20.73] vs same-discovery Sub-EM@B on HumanEval;
  * +30.90 [+10.81, +54.43] vs canonical EM@B on DG GW-45K B = 64 (n = 15).
* **At equal cost it loses.** The R1 refresh is expensive: 81.7 µs vs 47.5 µs for Gate 1.8's fused EM
  refresh at 32K. As a result:
  * The winner is 0.90–1.05x dense at LLaDA batch 1 and 0.67–0.75x batched; DG is 0.52x at 45K and 0.36x
    at 128K.
  * At the latency-matched budget, the same-discovery Sub-EM is ahead on both powered RULER cells: 4K97
    −3.83 [−7.68, −0.10] and 4K95 −4.55 [−7.64, −1.58].
  * RULER4K95 misses its threshold: 77.83 vs 80.
* **DG GW-45K B = 256 collapses: 19.72** (3 of 15 items), against 48.29 for EM@B at the same skip and 53.05
  dense. This cell was not screened in Stage 2. The recorded masks are well formed, and Gate 1.7 W2, a capped
  exact budget, collapsed on the same cell (19.78). Allocating the budget by mass across units fails here,
  while a uniform per-unit budget does not.

## GO/NO-GO (computed mechanically: [go_no_go.json](go_no_go.json), `experiments/gate1_9_report.py`)

| Criterion (brief) | Measured | Pass |
|---|---|---|
| LLaDA 32K–128K batch 1 ≤ 0.50x fused SplitDense (strict 0.45) | 0.897 (32K95), 1.045 (128K) | no |
| LLaDA batch 4/8 ≤ 0.40x (strict 0.35) | 0.745 / 0.674 (32K95), 0.746 / 0.685 (128K) | no |
| DG 45K–128K ≤ 0.40x paged FA4 | 0.523 (GW-45K B = 64), 0.357 (128K) | no (128K only) |
| RULER4K95 ≥ 80.0 with N/C ≤ 1.05x all-kept | 77.83, N/C ×1.043 | no |
| RULER4K97 ≥ 72.0 | 73.53 | yes |
| RULER32K95 ≥ 89.0 | 89.49 | yes |
| Non-transductive LLaDA HumanEval-50 ≥ 80.0 at 44–53% skip | 81.10 at 46.07% | yes |
| DG HumanEval-50 ≥ 94.5 | 95.73 | yes |
| ≥ 30% faster than canonical EM@2B at 32K–128K (EM@2B / winner − 1) | 32K: −22% / +0.3% / +6.7%, 128K: −17% / +4.7% / +13.8% (batch 1 / 4 / 8) | no |
| Beat Sub-EM@B_lat, paired CI > 0, on ≥ 2 powered cells | HumanEval +13.41 [+6.10, +20.73] (Sub-EM@B); 4K97 −3.83 [−7.68, −0.10]; 4K95 −4.55 [−7.64, −1.58] | no (1 of 3) |

**Verdict: NO-GO.** All six criterion groups fail; the five accuracy thresholds form one group in
`go_no_go.json`, and four of the five pass individually. No Gate 2 reserve was opened, and
`Global_Supervisor/` was not touched.

## Stage 3 accuracy (official scorers, 10,000-draw paired stratified bootstrap, seed 1729)

Every difference is the frozen winner `r1:2:bos=1` minus the reference, in points; RULER strata are tasks.
The winner runs in full mode with clean timing. Gate 1.9 controls run in screen mode; they use the same
harness and native sampler with no timed pass, and accuracy is identical by construction.

Sub-EM is the same-discovery control: the winner's exact discovery, its one-program selector in fixed-count
mode, FoldLists, FoldedSparse and exact BOS-0. EM is the canonical Gate 1.8 fused Exact Mass (live leaves)
or the verified Gate 1.7 archive arm. B_lat comes from the real-mask Pareto below; at 4K it is the 3B grid
maximum, so the true B_lat is at least that. Full tables: [stage3_matrix.csv](stage3_matrix.csv) and
[paired_comparisons.json](paired_comparisons.json).

| Cell (n) | winner | skip % | N/C (× all-kept / dense) | vs Sub-EM@B_lat | vs Sub-EM@B | vs canonical EM@B | vs canonical EM@B_lat | vs EM@2B | vs Gate 1.8 W1 | vs all-kept / dense |
|---|---|---|---|---|---|---|---|---|---|---|
| LLaDA RULER4K97 (130) | 73.53 | 96.65 | 4.939 (×1.318) | @3 77.36: **−3.83 [−7.68, −0.10]** | 46.79: +26.73 [+20.01, +33.56] | 44.64: +28.88 [+22.67, +35.18] | @3 76.83: −3.31 [−7.91, +1.33] | 72.47: +1.05 [−3.12, +5.23] | 73.14: +0.38 [−4.68, +5.26] | 81.63: −8.10 [−12.13, −4.32] |
| LLaDA RULER4K95 (130) | 77.83 | 95.00 | 3.908 (×1.043) | @6 82.38: **−4.55 [−7.64, −1.58]** | — | 70.94: +6.90 [+2.47, +11.35] | @6 80.83: −3.00 [−5.83, −0.14] | 80.28: −2.45 [−5.46, +0.44] | 80.36: −2.53 [−5.06, −0.41] | 81.63: −3.79 [−6.71, −1.03] |
| LLaDA HumanEval-50, non-transductive (164) | 81.10 | 46.07 | 3.515 (×0.982) | B_lat undefined (attention negligible) | 67.68: **+13.41 [+6.10, +20.73]** | 67.07: +14.02 [+6.71, +21.34] | — | 81.10 (7.4% skip): +0.00 [−5.49, +5.49] | 57.32 (66% skip): +23.78 [+15.85, +31.71] | 84.15: −3.05 [−7.93, +1.22] |
| LLaDA RULER32K95 (26) | 89.49 | 94.89 | 4.020 (×0.986) | @65 90.26: −0.77 [−1.54, +0.00] | 89.10: +0.38 [+0.00, +0.77] | 81.79: +7.69 [+1.54, +13.85] | @78 86.79: +2.69 [+0.00, +5.38] | 90.26: −0.77 [−1.54, +0.00] | 89.87: −0.38 [−0.77, +0.00] | 90.26: −0.77 [−0.77, −0.77] |
| LLaDA RULER32K97 (26) | 89.10 | 96.88 | 3.961 (×0.971) | not run | — | 83.33: +5.77 [+1.54, +10.00] | — | 87.56: +1.54 [−1.54, +4.62] | 86.41: +2.69 [+0.00, +5.38] | 90.26: −1.15 [−2.31, +0.00] |
| DG GW-45K B = 64 (15) | 44.03 | 92.22 | 9.764 (×0.654) | @96 26.67: +17.36 [−13.73, +47.96] | — | 13.13: +30.90 [+10.81, +54.43] | @128 live 35.52: +8.51 [−12.88, +31.00] | 48.12: −4.09 [−26.68, +18.60] | 39.64: +4.39 [−15.51, +24.16] | 53.05: −9.02 [−36.39, +17.22] |
| DG GW-45K B = 256 (15) | **19.72** | 71.58 | 14.741 (×0.987) | not run | — | 48.29: **−28.58 [−53.33, −8.51]** | — | 47.45: −27.74 [−52.26, −6.67] | 46.18: −26.46 [−53.45, +0.52] | 53.05: −33.33 [−60.00, −13.33] |
| DG HumanEval-50 (164) | 95.73 | 46.72 | 8.196 (×1.068) | — | — | — | — | 94.51: +1.22 [−2.44, +4.88] | 94.51: +1.22 [−3.05, +5.49] | 94.51: +1.22 [−3.05, +5.49] |

Stage 2 screens of the same rule family in the same cells (winner minus arm):
* 4K97: plain R1 (no bos) +2.24 [−2.12, +6.73]; cap 4B +1.41 [−2.55, +5.53]; A5 pool x4 +1.92 [−2.46, +6.38].
* 32K95: plain R1 +3.46 [+0.00, +6.92]; A5 pool x4 −0.77 [−2.31, +0.77].
* DG GW-45K: plain R1 +17.29 [−7.33, +43.49].
* HumanEval: plain R1 +0.61 [−4.88, +6.10].

## Real-mask latency Pareto (Stage 3, jobs 045 / 053; [real_mask_latency_pareto.csv](real_mask_latency_pareto.csv), [batched_serving_probe.csv](batched_serving_probe.csv))

Each per-layer attention call is timed in CUDA graphs over 20 interleaved rounds x 10 repeats, with `Gate()`
reporting 0 timed captures and 0 compiles. The composites are paired:
* dense: fused split-KV SplitDenseFused (LLaDA) or paged FA4 split-KV (DG);
* held: the sparse consumer on a held map;
* refresh overhead: discovery + selection + packing.

The consumer runs on every call. Amortized cost per call = held + f x refresh overhead, where f is the refresh
fraction of the arm's own run. Winner
maps come from the frozen rule's Stage 2 screens, which use the same code path. Canonical EM (Gate 1.8
fused fixed-count selector) is timed on a budget grid of B/2 to 3B. Sub-EM uses the winner's exact discovery,
the one-program residual selector in fixed-count mode, FoldLists and FoldedSparse. B_lat is the largest grid
budget that is no costlier than the winner.

| State | dense µs | winner held / refresh-overhead µs, f | **winner / dense** | EM@B | EM@2B | Sub-EM@B | B_lat EM / Sub-EM |
|---|---|---|---|---|---|---|---|
| LLaDA RULER4K97, batch 1 | 22.8 | 9.5 / 36.2, 0.323 | **0.929** | 0.511 | 0.538 | 0.826 | 3 / 3 (3B, grid max) |
| LLaDA RULER4K95, batch 1 | 23.1 | 10.0 / 36.5, 0.345 | **0.979** | 0.534 | 0.596 | 0.901 | 6 / 6 (3B, grid max) |
| LLaDA RULER32K95, batch 1 | 51.3 | 17.2 / 81.7, 0.353 | **0.897** | 0.633 | 0.697 | 0.781 | 78 / 65 |
| LLaDA RULER32K95, batch 4 | 114.6 | 30.9 / 154.4, 0.353 | **0.745** | 0.616 | 0.748 | 0.688 | 39 / 33 |
| LLaDA RULER32K95, batch 8 | 202.5 | 50.3 / 244.0, 0.353 | **0.674** | 0.577 | 0.719 | 0.633 | 39 / 26 |
| LLaDA 128K stress, batch 1 | 114.3 | 38.1 / 230.3, 0.353 | **1.045** | 0.741 | 0.864 | 0.864 | 306 / 204 |
| LLaDA 128K stress, batch 4 | 363.9 | 98.4 / 489.8, 0.353 | **0.746** | 0.631 | 0.781 | 0.654 | 153 / 153 |
| LLaDA 128K stress, batch 8 | 703.4 | 177.8 / 860.6, 0.353 | **0.685** | 0.616 | 0.779 | 0.634 | 128 / 128 |
| DG GW-45K B = 64, batch 1 | 1237.1 | 428.0 / 753.6, 0.290 | **0.523** | 0.362 | 0.522 | 0.389 | 128 / 96 |
| DG 128K stress, batch 1 | 3622.2 | 696.5 / 2057.9, 0.290 | **0.357** | 0.246 | 0.343 | 0.263 | 204 / 153 |

Where the winner's cost goes (LLaDA 32K, batch 1):
* Refresh overhead: winner 81.7 µs, Sub-EM 65 µs, canonical EM 47.5 µs.
* Held: winner 17.2 µs, EM@B 15.6 µs, EM@2B 18.7 µs.

Exact discovery is common to all three refresh overheads. The 17 µs between canonical EM and Sub-EM is the selector
implementation: the one-program-per-unit ranking kernel against Gate 1.8's fused selector. The further
16 µs is the R1 rule itself: the global top-K commit plus the BOS logits. The parallel fast path was built
to remove most of the first gap. It was not validated before the freeze, so the frozen winner pays this
cost. Even with selection free, exact discovery plus the held call (16.6 + 0.32 x 28 µs) is 0.54x dense at
32K, as Stage 1 predicted.

## Stages 1 and 2 (details in [exploration_log.md](exploration_log.md))

* **Stage 1, discovery** (`stage1_discovery/attempt001/`): proxy recall (`proxy_recall.csv`), latency v1/v2
  and `branch_decision.json`.
  * The RoPE-safe proxies A2 (block mean) and A3 (stride) fail LLaDA needle recall.
  * A1-FP8 with log-sum-exp row normalisation over all tiles passes recall but not latency.
  * Kernels:
    * new Triton kernels: coarse scores, lse top-M pool, R1 rank/commit, BOS fix, residual tail, dense
      summary;
    * all use `do_not_specialize` geometry;
    * 0 recompiles over 5 unseen lengths;
    * the full refresh chain captures in one CUDA graph.
* **Stage 2, selection screens** (`stage2_rmass_screen/attempt001/`, screen mode, `--record-masks 20`).
  * Rule candidates: R1 (exact per-layer budget), R2 (online cross-layer dual λ), bos_subtract, rc2, cap 4B,
    and A5 sub-discovery as an ablation.
  * Pre-registered freeze rule: the highest screen accuracy at the exact budget.
  * `r1:2:bos=1` won on every panel. R2 lost 9.62 points at 4K97. rc2 raised f from 0.32 to 0.55 for no
    gain.
  * Frozen spec: `stage3_full_verify/attempt001/frozen_winner_spec.json`, 15:45Z, with the source SHA-256 at
    freeze.

## Disclosures

* **Session interruption.** The agent process was killed at about 09:30Z. The queue finished its jobs by
  10:54Z, and the persistent lease then sat with an idle GPU until 15:45Z: about 4.9 of the 10.44 GPU-h ran
  no worker.
  * As a result, Stage 3 was reduced: the controls ran in screen mode, and B_lat controls were not run for
    32K97, DG GW-256 or DG HumanEval.
  * Stage 3.5 (end-to-end probe) was skipped; `stage3_5_e2e_probe/attempt001/` is empty.
* **Selector handicap.**
  * The frozen winner uses the one-program R1 ranking kernel (`FAST_SELECT = False`) that ran every Stage 2
    screen.
  * The parallel fast path gives identical keep maps (074) and would save about 15 µs per refresh at 32K
    batch 1. Even so, the post-freeze estimate is about 0.79x dense, which changes no criterion.
* **Screen vs full mode.** Controls ran in screen mode: the same harness, native sampler and scorer, without
  the timed clean pass. All five winner cells that were screened reproduced output for output in full mode.
* **B_lat at 4K is the 3B grid maximum.** The winner costs more than EM even at 3B there, so the true B_lat
  is larger. This makes the Sub-EM@B_lat losses conservative toward the winner.
* **Refresh fractions.** Sub-EM latency uses the same-discovery EM histogram at 4K97 and the canonical EM
  histograms elsewhere.
* **The DG bench fix applies to the bench only.** It reads BOS keys with `index_select` and changes no
  policy.
* **Small cells.** DG GraphWalks (n = 15, mostly binary items) and RULER32K (n = 26) are not powered.
* **Retained failed attempts** (`queue/failed/`):
  * 031: latency v2 config;
  * 032z: test defect, fixed and re-run in 074;
  * 035: DG HumanEval screen mode is unsupported by the inherited verifier;
  * 040: DG bench capture.

## Files

* [stage3_matrix.csv](stage3_matrix.csv): every arm × cell, with n, accuracy, skip, N, C, N/C, T, S, S/N, W
  and source directory.
* [paired_comparisons.json](paired_comparisons.json): every paired difference and its CI, with source
  `final_complete.json` hashes.
* [real_mask_latency_pareto.csv](real_mask_latency_pareto.csv) and
  [batched_serving_probe.csv](batched_serving_probe.csv): the per-arm amortized latency and its CI.
* [go_no_go.json](go_no_go.json): the mechanical verdict.
* [gpu_release_verification.json](gpu_release_verification.json): the release check.
* `../../stage*/attempt001/receipt.json` and `receipt.json` here: SHA-256 of every artifact and Gate 1.9
  source, plus the privacy scan. Raw prompts, generations and tokens are kept only in `0700` `private/`
  directories.
