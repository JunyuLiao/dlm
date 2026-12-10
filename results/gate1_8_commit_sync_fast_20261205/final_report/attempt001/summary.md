# Gate 1.8: commit-synchronized refresh on fast kernels. Verdict: NO-GO for Gates 2/3

2026-12-06. Source base `e182b410`, with uncommitted Gate 1.8 code in `experiments/gate1_8_*.py` and tests
in `tests/test_gate1_8_*.py` (SHA-256 in `receipt.json`). Single H100, UUID
GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee. The lease ran 2026-12-05T23:06:52Z to 2026-12-06T02:52:18Z:
**3.757 GPU-h**. Release verified: Default, 0 MiB, 0 clients, 0 ECC
([gpu_release_verification.json](gpu_release_verification.json)). Only exposed development cohorts were
used, and the Gate 2 reserves stay sealed. The chronological record, with every failure, is in
[exploration_log.md](exploration_log.md).

## Bottom line

* **Accuracy.** The frozen winner is W1's rule (Wave-QK + exact zero-copy BOS-0 + rc2 full refresh, cap 2B),
  now running on the Gate 1.8 kernels. Every frozen- or transductive-ε cell reproduces Gate 1.7 W1 output
  for output: RULER4K 97/95, RULER32K 95/97, DG GW-45K B = 64/256 and DG HumanEval. The faster kernels
  changed cost, not decisions.
* **LLaDA latency.** The new kernels cut W1's refresh from 73 to 50 µs at 32K, but W1 stays at 0.80 to 0.92×
  fused SplitDense at B = 1 (4K to 32K), 1.19× at 128K, and 0.84 to 1.01× batched. That is far from the
  ≤ 0.55 to 0.70× and ≤ 0.35 to 0.50× targets.
* **Exact Mass baseline.** An equally optimized same-kernel Exact Mass baseline (fused fixed-count
  selection, same packer and consumer) is cheaper than W1 at every LLaDA state, even at 3B. At its
  latency-matched budget it is equal or ahead on accuracy at 4K: W1 − EM@B_lat = −3.69 [−8.10, +0.64]
  at 4K97 and −0.47 [−3.58, +2.71] at 4K95. It uses fewer denoising calls. At 32K95 W1 leads by only
  +3.08 [+0.00, +6.15] (n = 26).
* **Non-transductive HumanEval.** The non-transductive single-knob calibration does not transfer:
  ε = 0.797 gives 50% skip on the 12 calibration prompts but 66% on the 164 eval prompts. Pass@1 is 57.32
  (threshold 80; transductive Gate 1.7 W1: 81.71).
* **DiffusionGemma.** DG is the only place W1 is fast: 0.49× at GW-45K, 0.38× at 128K, inside the lenient
  end. Its GW-45K B = 64 accuracy, 39.64, is unchanged from Gate 1.7, against 53.05 dense and 48.12 for EM@2B
  (n = 15, wide intervals).

## GO/NO-GO (computed mechanically: [go_no_go.json](go_no_go.json), `experiments/gate1_8_verdict.py`)

| Criterion (brief) | Measured | Pass |
|---|---|---|
| LLaDA 32K to 128K B = 1 amortized latency ≤ 0.55 to 0.70× fused SplitDense | 0.922 (32K95), 0.877 (32K97), 1.187 (128K) | no |
| Batched B = 4/8 ≤ 0.35 to 0.50× | 0.888 / 0.843 (32K95), 1.010 / 0.968 (128K) | no |
| DiffusionGemma ≤ 0.35 to 0.50× | 0.490 (GW-45K B = 64), 0.382 (128K stress) | lenient end only |
| RULER4K97 ≥ 72, RULER4K95 ≥ 80, RULER32K95 ≥ 89 | 73.14, 80.36, 89.87 | yes |
| Non-transductive HumanEval 50 ≥ 80 | 57.32 | no |
| N/C ≤ 1.05× all-kept | 4K97 ×1.256 (4.707 vs 3.748); others ×0.62 to ×1.034 | no |
| Clearly beat same-kernel EM@B_lat (paired 95% CI > 0) | 4K97 −3.69, 4K95 −0.47, 32K95 +3.08 [+0.00, +6.15] | no |
| Dominate or match EM@2B at lower latency | W1 costs more than EM@2B at every LLaDA state; DG GW-45K −8.48 points | no |

**Verdict: NO-GO.** No Gate 2 reserve was opened.

## Stage 3 accuracy (full mode, official scorers, 10,000-draw paired stratified bootstrap, seed 1729)

Differences are W1 (frozen winner) minus the reference, in points. EM@B_lat is live, same-kernel, at the
B_lat from the fair-pack latency pass. For DG it is the Gate 1.7 EM@82 reference: the new DG B_lat is 96,
and DG EM@B_lat was not rerun. EM@2B is the verified Gate 1.7 archive arm. Source:
[paired_comparisons.json](paired_comparisons.json), [stage3_matrix.csv](stage3_matrix.csv).

| Cell (n) | W1 | skip % | N/C (× all-kept/dense) | vs Gate 1.7 W1 | vs EM@B_lat | vs EM@2B | vs all-kept / dense |
|---|---|---|---|---|---|---|---|
| LLaDA RULER4K 97 (130) | 73.14 | 96.9 | 4.707 (×1.256) | identical outputs | EM@3 76.83: −3.69 [−8.10, +0.64] | 72.47: +0.67 [−4.35, +5.58] | 81.63: −8.49 [−12.88, −4.23] |
| LLaDA RULER4K 95 (130) | 80.36 | 95.1 | 3.774 (×1.007) | identical outputs | EM@6 80.83: −0.47 [−3.58, +2.71] | 80.28: +0.08 [−1.82, +2.23] | 81.63: −1.27 [−3.04, +0.81] |
| LLaDA RULER32K 95 (26) | 89.87 | 94.6 | 3.980 (×0.976) | identical outputs | EM@78 86.79: +3.08 [+0.00, +6.15] | 90.26: −0.38 [−0.77, +0.00] | 90.26: −0.38 [−0.77, +0.00] |
| LLaDA RULER32K 97 (26) | 86.41 | 97.3 | 3.941 (×0.966) | identical outputs | not run | 87.56: −1.15 [−3.08, +0.77] | 90.26: −3.85 [−5.38, −2.31] |
| LLaDA HumanEval 50, non-transductive ε (164) | 57.32 | 66.0 | 3.624 (×1.012) | transductive W1 81.71: −24.39 [−32.93, −15.85] | not run | 81.10: −23.78 [−31.71, −15.24] | 84.15: −26.83 [−34.76, −18.90] |
| DG GW-45K B = 64 (15) | 39.64 | 92.5 | 9.293 (×0.622) | identical outputs | G1.7 EM@82 46.27: −6.63 [−20.18, +0.46] | 48.12: −8.48 [−31.24, +13.97] | 53.05: −13.41 [−40.00, +13.16] |
| DG GW-45K B = 256 (15) | 46.18 | 68.1 | 10.590 (×0.709) | identical outputs | not run | 47.45: −1.27 [−33.11, +31.95] | 53.05: −6.87 [−33.85, +20.00] |
| DG HumanEval 50 (164) | 94.51 | 32.8 | 7.940 (×1.034) | identical outputs | not run | 94.51: +0.00 [−4.27, +4.27] | 94.51: +0.00 [−4.27, +4.27] |

Every Stage 3 clean replay had 0 timed Triton/CuTe compiles and 0 CUDA graph captures. On DiffusionGemma,
FA4_LOCAL_FIX=1 and FIX_51994=1 are asserted by the runner.

## Real-mask latency Pareto (CUDA graphs, randomized interleaved rounds 20 × 10, medians, 0 timed captures)

Amortized attention cost per denoising call relative to the best fused split-KV dense (SplitDense with the
same one-launch fused combine). Kept maps are real recorded maps. Refresh fractions come from the Stage 3
audit histograms (W1 rc2 refreshes 0.54 to 0.61 of LLaDA calls; Wave r4 and EM 0.36). Source:
[real_mask_latency_pareto.csv](real_mask_latency_pareto.csv). LLaDA rows are from the fair-pack pass
`stage3_full_verify/attempt001/latency_pareto_llada_retry001`; DG rows are from `latency_pareto_dg`.

| State | fused SplitDense µs | W1 (frozen) | Wave r4 | EM@B | EM@2B | EM@B_lat (B_lat) |
|---|---|---|---|---|---|---|
| LLaDA RULER4K 97, B = 1 | 22.6 | 0.803 | 0.645 | 0.507 | 0.537 | 0.566 (3) |
| LLaDA RULER4K 95, B = 1 | 22.3 | 0.845 | 0.656 | 0.530 | 0.600 | 0.666 (6) |
| LLaDA RULER32K 95, B = 1 | 50.5 | 0.922 | 0.673 | 0.636 | 0.696 | 0.749 (78) |
| LLaDA RULER32K 95, B = 4 | 115.8 | 0.888 | 0.618 | 0.613 | 0.740 | 0.843 (78) |
| LLaDA RULER32K 95, B = 8 | 203.1 | 0.843 | 0.575 | 0.576 | 0.719 | 0.839 (78) |
| LLaDA RULER32K 97, B = 1 | 50.7 | 0.877 | 0.624 | 0.592 | 0.649 | 0.685 (45) |
| LLaDA 128K stress, B = 1 | 118.7 | 1.187 | 0.829 | 0.721 | 0.834 | 0.939 (306) |
| LLaDA 128K stress, B = 4 | 365.5 | 1.010 | 0.704 | 0.627 | 0.782 | 0.919 (306) |
| LLaDA 128K stress, B = 8 | 703.7 | 0.968 | 0.672 | 0.610 | 0.770 | 0.937 (306) |
| DG GW-45K B = 64 | 1241.5 | 0.490 | 0.437 | 0.371 | 0.533 | 0.452 (96) |
| DG 128K stress | 3683.9 | 0.382 | 0.332 | 0.253 | 0.348 | 0.348 (204) |

B_lat is the largest grid EM budget (0.5B to 3B) whose amortized cost is at most W1's. Every LLaDA B_lat is
the 3B grid maximum, so the true latency-matched EM budget is larger and the live EM@B_lat runs favour W1.
These are attention-module costs. Gate 1.7 measured LLaDA attention at 0.2 to 0.3% of S/N, so none of these
ratios implies an end-to-end LLaDA speedup.

## Why it fails

* **Refresh costs about one dense call, and rc2 refreshes most calls.** At LLaDA 32K95, B = 1, the held
  sparse call is 16.1 µs (0.32× dense). The full refresh is 50.2 µs: exp2 GQA discovery 28.7 + fused
  Wave selection 19.3 + one-launch pack. rc2 refreshes 61% of calls, so W1 = 16.1 + 0.608 × 50.2 = 46.6 µs
  = 0.92× dense. Without rc2 (Wave r4) it would be 0.67×, but Gate 1.7 showed r4 loses the accuracy rc2
  buys. Discovery is FP32-instruction bound: the exp2 kernel already removed about 17% of it.
* **Exact Mass converts the same time into budget.** EM refreshes only on the r4 schedule, and its
  fixed-count fused selection is cheaper than the Wave prefix. So EM@3B costs less than W1 everywhere
  on LLaDA. At 4K the extra budget recovers more accuracy than rc2 does, at about 30% lower attention cost
  and fewer denoising calls (4K97 N/C 3.636 vs 4.707).
* **Commit-sync variants were not the answer (Stage 2B, pre-registered rule).** rc2-pool, carry-c2 and
  cap 1.5B all change native trajectories and lose 0.4 to 2.5 points on at least one panel. As built,
  rc2-pool also gives no latency gain. Stage 2A showed DG support moves between calls 1 and 2 (Call-1
  recall 0.35), so a cross-model pool or carry rule would cost DG accuracy.
* **ε does not transfer across prompt distributions** (non-transductive HumanEval). A skip or budget
  target set per request would avoid the transfer, but that is a new method and needs its own pre-registration.

## What Stage 1 built (kept: unit-tested, zero recompiles)

* `llada_gqa_exact_discovery`: 4:1 GQA grouping (q loaded once per KV group), `do_not_specialize`, and an
  exp2 variant (frozen by a pre-committed majority rule: wins 5/5 tuned states, −6% at 4K, −16 to −18% at
  ≥ 32K; ≤ 1.4e-6 from FP32). 0 recompiles across unseen lengths.
* `fused_split_merge`: one launch for split-partition LSE combine plus exact zero-copy BOS-0 fold. The
  identical fused combine powers the `SplitDenseFused` baseline, which is 22.9 µs at 4K vs 36.4 µs for
  Gate 1.7's dense fold and raises the bar.
* `pool_exact_discovery`: LLaDA pool/group subsets and DG paged pools, equal to the gathered full result.
* `select_fused`: Wave selection bit-identical to `wave_select_v2` (0/2048 mismatched units at 4 and 8
  warps). Its fixed-count mode is the same-kernel Exact Mass selector: 6 / 21 / 48 µs (4K / 32K / 128K tuning states) vs 48 / 70 / 91 µs
  for the Gate 1 torch selector.
* Stage 1 tables: [stage1_latency_grid.csv](stage1_latency_grid.csv) (component and arm costs, first-pass
  `stage2` kernels and final `v2` kernels) and [batched_serving_probe.csv](batched_serving_probe.csv)
  (LLaDA B = 1, 4, 8, per-request amortized cost).

## Failures and corrections (all failed leaves retained)

* 000: strict 1-ulp folded-consumer test for s ≥ 2 (BF16 double rounding). Re-gated on FP32 < 1e-3; 40 passed.
* 010, 014: `ModuleNotFoundError`. The inherited harness rebinds `experiments` to its snapshot, so the
  fix pre-imports Gate 1.8 modules in `main()`.
* 043: full-mode cells record no maps (the clean replay resets the policy), and the empty-B_lat guard was
  wrong. 0445 used the Stage 2 maps from the same rule.
* 046: no EM budget was cheaper than W1 at 4K97 under the 049-style pack (resolved by 050, below).
* **049 harness fairness defect.** When one split won the EM held call, the EM refresh packed lists with
  the legacy torch argsort (35.7 vs 16.8 µs W1 refresh at 4K). That biased EM cost up and B_lat down at 4K
  and batched B = 8. It was found before any conclusion. The fix is the same one-launch `FoldLists` packer
  that W1 uses, with an output-parity check (`parity.em_s1_list_parity` = true). LLaDA latency was
  re-measured (050) and live EM rerun at the corrected 4K B_lat. This reversed the apparent +28 to +36-point
  W1 advantage over EM@1 at 4K into −3.69 / −0.47 against the correct EM@B_lat. The EM@1 leaves remain as
  `em1_live` references.

## Integrity

* Global_Supervisor/ was not touched. No prior-gate result or experiment file was modified (the Gate 1.7
  analysis, report, release and receipt modules are imported read-only).
* D-033 retired methods (static omitted-tail compensation, value-dispersion ranking) were not used. Every
  arm keeps exact zero-copy BOS-0 only.
* Private generations and maps live under 0700 `private/` directories. Public files carry hashes,
  counters and scores only (privacy scan in `receipt.json`).
* Single worker at a time through a file queue, health checks about every 15 minutes, and a persistent MPS
  lease held for the whole task. The queue was stopped before release.

## Recommendation

Do not open Gate 2 for W1 or its commit-sync variants. On LLaDA the attention module is too small a share
of step time for these ratios to matter end to end. The equally optimized Exact Mass baseline also
dominates W1's cost/accuracy trade-off at 4K. Any successor should:

1. beat EM@3B with r4-schedule refreshes rather than add refreshes;
2. reach a ≥ 2× cheaper refresh, or a refresh fraction ≤ 0.25, before claiming LLaDA latency;
3. replace the transferred ε with a per-request budget rule pre-registered on a non-transductive cohort.

DiffusionGemma is where sparse attention pays (0.38 to 0.49×), but its GraphWalks accuracy gap needs
larger n than 15 to rank methods.
