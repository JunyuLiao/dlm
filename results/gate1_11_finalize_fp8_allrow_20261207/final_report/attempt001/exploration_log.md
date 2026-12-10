# Gate 1.11 exploration log (all attempts, failures and diagnostics)

Study root: `results/gate1_11_finalize_fp8_allrow_20261207/`. Times are UTC on 2026-12-07; GPU hours count from the
lease start (09:27:43Z). Only exposed development cohorts were used; no Gate 2 reserve and no third model was
touched.

## Stage 1: all-row native-FP8 discovery

### Kernel design
* `llada_fp8_allrow_discovery` (`_llada_allrow`): one CTA per (KV head, chunk of `tpp` optional tiles); the 4 GQA
  heads x 32 rows (128 rows) of a KV head form the WGMMA M dimension; the query is multiplied by the per-channel
  key scales, quantized per row in-CTA (`s = amax / 448`, round-to-nearest, saturating), staged through a small
  global scratch so Triton places the e4m3 A operand in shared memory, then streamed against the request's e4m3 key
  copy (`k10.FP8Keys`, fixed first-build per-(KV, channel) scales). Per-tile amax uses the post-max rescale
  (`max(sc) * s * scale * log2e`, exact because the scale is positive); lse uses `exp2` relative to the tile max.
  An extra program computes the mandatory tiles in exact BF16. One launch per refresh.
* `dg_fp8_allrow_discovery` (`_dg_allrow`): D = 512, 128-row tiles of (128 / R) heads x R rows of one Q128 block,
  contiguous FP8 keys gathered from the paged cache once per committed block, writes straight into the
  `[U, T + 1, 128]` phantom buffer that `bos_phantom_inplace` completes (no copy).
* `select_floored_fast`: the floored-marginal (`fm`) path skips Gate 1.9's `_residual_tail` (rank-only sort and
  top-cap), then the Gate 1.10 floor commit; `f1` and fixed-count calls delegate to the Gate 1.10 selector.

### Attempts
1. Kernel tests try001 (`kernel_tests_try001_failed.txt`): 4 recompiles on unseen lengths. Cause: the test's DG
   geometry crossed an inherited selector power-of-two bucket between 3001 and 3500 tokens (not a Gate 1.11
   kernel). Fixed the test geometry (`dl = length + 9000`, fixed DG budget) and logged compile names.
2. Pre-staging kernels (tests try002, `tune_try001`, kernel sha256 `bb44850e...`): the e4m3 A operand came from
   registers; all-row FP8 was no faster than exact BF16 (LLaDA 32K B8 161.7 us vs 180.9 us, 128K B8 596.5 vs
   725.0, 4K B1 12.1 vs 6.4; DG 45K 1222 us vs 591 us).
3. Intermediate revision (`tune_try002`, kernel sha256 `2098eb5a...`, partial sweep) and the q8-through-scratch
   shared-memory staging (tests try003 `kernel_tests_try003_staged_unpipelined.txt`, 92 passed; this staged revision
   is v1 below and ran Stage 2 job 100): still no faster than exact in `tune_try002` (LLaDA 32K B8 172.8 us vs
   180.4 us; DG 45K 1214 us vs 598 us).
4. Offline TTGIR (sm_90, no GPU): zero `async_copy_global_to_local` in every Gate 1.6-1.11 discovery kernel
   compiled with `do_not_specialize` on tensor strides; Triton only emits cp.async (and software pipelining) when
   it can prove 16-byte alignment, which needs the default divisible-by-16 integer specialization. Strides here are
   always multiples of 16 (model dims 128 / 512), so letting them specialize gives one specialization key for all
   lengths. Revision v2: strides specialized (lengths, tile counts and chunking stay `do_not_specialize`),
   mandatory loops single-buffered (`num_stages=1`, they are ~1-4 tiles), DG optional loop as one K = 512 dot per
   key tile (one WGMMA wait instead of four).
5. v1 (the revision that ran Stage 2 job 100) is frozen in `experiments/gate1_11_kernels_v1.py` by exact reverse
   edits; `test_cuda_v2_pipelined_revision_is_bitwise_equal_to_v1` asserts bitwise-equal outputs (LLaDA 4K-128K
   B = 1-8, DG 9K-128K, amax and lse). Final kernel tests: 94 passed (`kernel_tests.txt`), incl. 0 recompiles on 5
   unseen lengths and one-graph capture of the LLaDA and DG refresh chains.
6. `tune_try003_pipelined`: v2 discovery vs exact BF16 discovery (random tensors, CUDA graphs) - LLaDA 32K B1 2.22x,
   B4 2.93x, B8 3.16x; 128K B1 2.98x, B4 3.33x, B8 3.55x; 4K B1 0.93x; DG 45K 2.40x, 128K 2.85x (lse 1.6-2.3x).
   Launch tables re-tuned (outputs are bitwise invariant to the launch config, tested).

## Stage 2: f1 vs fm x amax vs lse
* Freeze rule pre-registered before any Stage 2 score (`freeze_rule_preregistration.json`); addendum001 (written
  after job 100, before any LLaDA score) fixes the case where every candidate of the chosen mode collapses.
* Queue reorder at 10:10Z: per-arm jobs sharing one output directory would have failed on the runners' `mkdir`;
  merged into one multi-arm job per panel (`queue/superseded/`).

### Wave 1 results (all-row FP8, zero offline epsilon, floor floor(B/4), cap 2B, bos_subtract, r = 4)

| Panel | f1/amax | fm/amax | f1/lse | fm/lse | threshold |
|---|---|---|---|---|---|
| LLaDA RULER4K-97 (screen, n = 130) | 69.58 | 63.72 | 72.56 | 61.42 | 71.5 |
| LLaDA HumanEval-50 (full, n = 164) | 78.66 | 79.88 | - | - | 79.5 |
| DG GW-45K B = 256 (full, n = 15) | 39.37 | 35.53 | - | - | 44.0 |

* fm is significantly worse than f1 on RULER4K-97 (amax -5.86, CI [-10.26, -1.63]; lse -11.14). LLaDA needs
  residual ranking; marginal ranking (the Gate 1.10 DG candidate) does not transfer.
* f1/amax on RULER4K-97 is 2.58 below Gate 1.10's f1 with all 32 rows as Q_probe (72.15, CI of the gap
  [0.81, 4.81]) and 3.95 below Gate 1.9 exact discovery (73.53, CI [-0.40, 8.44]). The quantization arithmetic is
  identical to Gate 1.10 qp32 (same per-row amax / 448 scale, `div_rn`, saturation; references equal in
  `test_llada_reference_matches_gate110_qp32_reference`); the kernels differ only in accumulation order. Two
  arithmetically equivalent discoveries therefore differ by 2.58 points with an item-bootstrap CI that excludes 0:
  the paired item bootstrap does not include trajectory-level (rounding-order) variance, so it understates
  run-to-run variation on this cell. This is not evidence of a systematic FP8 loss, and it is also not evidence
  against one.
* DG GW-45K B = 256 is n = 15 with near-binary items: dense 53.05, archived EM@2B 47.45, Gate 1.10 fm exact
  47.96, Gate 1.10 f1 qp32 46.24; solved-item sets differ between almost every pair of arms.
* Mode (step 1): lse - amax = +2.99 (f1), -2.30 (fm) -> amax (the rule needs >= 2.0 for both ranks). f1/lse
  alone would clear RULER4K-97 (72.56) but is not a candidate under the pre-registered rule.
* HumanEval-50 (n = 164): f1/amax 78.66 (skip 0.4574, N/C 3.458), fm/amax 79.88 (0.4599, 3.578). fm - f1 = +1.22
  (CI [-3.66, +6.10]); Gate 1.9 exact R1 81.10 (+2.44 vs f1, CI [-3.66, +8.54]); Gate 1.10 f1 qp32 79.88 (+1.22,
  CI [-3.05, +5.49]). The Gate 1.10 HumanEval collapse (46.95 with 8 probe rows) is gone with all rows.
* Step 2 (addendum001, 11:58Z): both amax ranks collapse somewhere (f1: HE, 4K97, DG256; fm: 4K97, DG256), so the
  rank is the larger sum of (accuracy - threshold) over HE-50, 4K97 and DG256: f1 -7.40 vs fm -15.87 (diff 8.47 >
  1.0) -> **f1**. Frozen arm `f1:2:fl=q:bos=1:disc=afp8:dm=amax` (`stage3_full_verify/attempt001/
  frozen_winner_spec.json`, `stage2_f1_vs_fm/attempt001/freeze_decision_step2.json`).

## Stage 3: controls and full verification (frozen rule)
* HumanEval-50 FP8 Sub-EM@B (same all-row FP8 discovery, `sem:1:disc=afp8:dm=amax`, n = 164): 72.56 (skip 0.4563,
  N/C 3.781). f1/amax - Sub-EM@B = +6.10, CI [-0.61, +12.80], P(diff <= 0) = 0.043: the frozen rule is ahead of
  same-discovery Sub-EM, but the paired CI does not exclude 0 (D-039 requires CI > 0).
* RULER4K FP8 Sub-EM@B (screen, n = 130): 97 -> 46.12 (skip 0.9657), 95 -> 71.81 (skip 0.9499). f1/amax on 4K97 beats
  same-discovery Sub-EM@B by +23.46 (CI [+17.83, +29.30]): the floored residual ranking, not the discovery, carries
  the accuracy at 97 % skip.
* RULER32K-95 (full, n = 26, wave 2 after the freeze): 89.10 (skip 0.9489, N/C 4.100), equal to Gate 1.10 f1 qp8 89.10
  and 0.38 below Gate 1.9 exact R1 (89.49, CI [0.00, +0.77]).
* DG GW-45K B = 64 (full, n = 15, wave 2): 45.92 (skip 0.9253, N/C 14.45) vs Gate 1.9 exact R1 44.03 (N/C 9.76; f1 -
  ref = +1.89, CI [-21.81, +25.60]) and Gate 1.10 f1 qp32 34.86 (+11.06, CI [-14.06, +37.17]). N/C is 1.48x the
  exact-R1 reference on this panel (no N/C gate on DG cells; the D-039 N/C gate covers HE-50 and 32K95).
* RULER4K-95 (screen, n = 130, wave 2): 80.24 (skip 0.9502, N/C 4.199): +8.44 vs same-discovery Sub-EM@B (71.81, CI
  [+3.67, +13.24]) and +2.41 vs Gate 1.9 exact R1 (77.83, CI [-0.77, +5.73]).
* Stage 3 real-mask latency (frozen rule on its own Stage 2 maps / refresh histograms; amortized attention vs fused
  SplitDense / paged FA4; discovery speedup vs exact BF16 in brackets): LLaDA 32K95 B1 0.757 (1.95x), B4 0.550
  (2.54x), B8 0.478 (2.66x); 128K stress B1 0.702 (2.83x), B4 0.445 (3.25x), B8 0.419 (3.50x); 4K95 B1 0.913
  (0.91x, not gating); DG GW-45K 0.441 (2.21x), DG 128K 0.272 (2.59x). The DG 45K target <= 0.44 is missed by 0.001.
  Sub-EM@B_lat tile counts (equal amortized latency): LLaDA 32K95 65, DG GW-64 96.

* RULER32K-97 (full, n = 26, Stage 3): 85.64 (skip 0.9688, N/C 3.804), below the 87.5 threshold; Gate 1.9 exact R1
  89.10 (+3.46, CI [-1.15, +8.08]); Gate 1.10 f1 qp8 84.74 (-0.90, CI [-2.56, +0.77]).
* DG HumanEval-50 (full, n = 164, Stage 3): 95.12 (skip 0.4662, N/C 8.303) >= 94.5; Gate 1.9 exact R1 95.73 (+0.61,
  CI [-3.05, +4.27]); Gate 1.10 f1 qp32 95.12 (0.00, CI [-3.66, +3.66]).
* RULER32K-95 FP8 Sub-EM@B_lat (screen, 65 tiles per unit at equal amortized latency): 87.18 (skip 0.8694); frozen
  rule - Sub-EM@B_lat = +1.92 (CI [-0.77, +4.62]) -> criterion met (diff >= 0).
* DG GW-45K B = 64 FP8 Sub-EM@B_lat (screen, 96 tiles per unit): 22.61 (skip 0.8923); frozen rule - Sub-EM@B_lat =
  +23.32 (CI [+0.76, +49.29]) -> criterion met.

## Stage 3.5: 20-layer CUDA-graphed batched E2E (LLaDA2.2-mini decode step)
* Parity (job 108b, arm independent): random tokens - fused vs HF cosine 0.98962, graph 0.99174, HF-MoE arithmetic
  0.99243, argmax 0.875 / 0.969; real HumanEval prompts 0-7 (truncated to 1056 tokens, no text recorded) - fused
  0.99634, HF-MoE arithmetic 0.9974, argmax 1.0. Root cause of the random-token gap: router near-ties on random
  tokens flip MoE expert choices; the BF16 expert output vs FP32 weighted sum is a minor contributor.
* Gate 1.10's E2E passed `U * quota` as the per-request budget `total`, so batched requests kept up to the 2B cap
  (`kept_optional_per_unit` = EM@2B). Gate 1.11 passes `NH * quota` per request (method 25 / 51 / 102 vs EM@2B
  50 / 102 / 204 tiles per unit at 32K / 64K / 128K). Gate 1.10's batched E2E speedups were therefore measured at
  about 2B, not B.
* Job 305 (frozen rule, refresh fraction f = 0.341 and N/C = 4.1 from the RULER32K-95 leaf; method and EM@2B
  amortized, split counts chosen per config by timing): 1x32K 1.027x (EM@2B 1.039x), 4x32K 1.070x (1.045x), 8x32K
  1.127x (1.074x), 4x64K 1.133x (1.093x), **8x64K 1.247x (1.123x)**, 1x128K 1.111x (1.074x), **4x128K 1.315x
  (1.177x)**; method / EM@2B step ratio at 8x64K 0.900 [0.891, 0.908], at 4x128K 0.895 [0.888, 0.901]. 16x32K and
  8x128K do not fit in 80 GB with the full model. Dense attention share of the step: 11.6 % (1x32K) to 42.1 %
  (4x128K). 0 timed captures / compiles.

## Stage 4 and resources
* Queue jobs (single worker, `queue/run_queue.sh`; all exited 0, none failed). Before the queue (09:27-09:54Z) the
  Stage 1 kernel tests try001-try003 and tuning try001-try002 ran one at a time through `gpu_reservation.py exec`.

| Job | Start (UTC) | Minutes |
|---|---|---|
| 100_s2_dg_gw45k_256_fm_amax_full (kernel v1) | 09:54:45 | 25.2 |
| 100a_s1_kernel_tests_tune (v2: 94 passed, tune_try003) | 10:20:00 | 2.9 |
| 103_s2_ruler4k_97_screen (4 arms) | 10:22:51 | 21.4 |
| 107_s1_latency_llada | 10:44:15 | 1.5 |
| 108_s1_latency_dg | 10:45:45 | 2.6 |
| 108b_s35_parity_and_smoke | 10:48:22 | 0.8 |
| 109_s2_dg_gw45k_256_f1_amax_full | 10:49:12 | 20.6 |
| 110_s2_humaneval_50_full (f1, fm) | 11:09:49 | 48.0 |
| 230_s3_ctrl_humaneval_50_subem_b | 11:57:50 | 13.1 |
| 232_s3_ctrl_ruler4k_subem_b (95, 97) | 12:10:54 | 11.0 |
| 300_s2_ruler32k_95_full | 12:21:53 | 8.4 |
| 301_s2_dg_gw45k_64_full | 12:30:20 | 23.6 |
| 302_s2_ruler4k_95_screen | 12:53:58 | 5.4 |
| 303_s3_latency_llada | 12:59:20 | 0.8 |
| 304_s3_latency_dg | 13:00:09 | 0.8 |
| 305_s35_e2e | 13:00:57 | 0.8 |
| 306_s3_ruler32k_97_full | 13:01:47 | 8.3 |
| 307_s3_dg_humaneval_50_full | 13:10:03 | 11.3 |
| 308_s3_ctrl_ruler32k_95_subem_blat | 13:21:24 | 4.4 |
| 309_s3_ctrl_dg_gw45k_64_subem_blat | 13:25:47 | 12.9 |

* Dropped: `320_diag_humaneval_50_f1_lse` (optional f1/lse HumanEval diagnostic) was moved to `queue/superseded/` at
  13:23Z before it ran; it would have started past its own 4.05 GPU-h guard (`queue/superseded/README.md`).
* Graceful stop: `queue/STOP` touched once job 309 started; the runner logged `queue stop` at 13:38:41Z with no job
  running. No process was signalled; no MPS client was killed.
* Release (`experiments/gate1_11_release.py`, Gate 1.7 verifier): released 13:38:55Z, verified 13:38:56Z; compute
  mode Default (restored), 0 MiB, 0 compute clients, 0 ECC errors; **4.186 GPU-h** from the 09:27:45Z lease start
  (worker cutoff 5.0, hard cap 5.5).
* Hygiene: every clean replay leaf records 0 captures / 0 compiles inside the timed region (`timed_compile_capture`
  all zero; the only in-loop compiles are in the first untimed audit item of each process); DG runtime receipts
  record `fa4_local_fix = 1`, `fix51994 = 1` and the Gate 1.11 source hashes; the E2E records 0 timed captures /
  compiles. Raw prompts, generations and token ids exist only under mode-0700 `private/` directories.

## Deviations and corrections
* Kernel tests vs final launch tables: the 94 kernel tests (`kernel_tests.txt`, 10:21Z) ran on kernel source sha256
  `281e3c48...`; at 10:23Z only the launch-table constants (`LLADA_CFG`, `LLADA_TABLE`, `DG_CFG`, `DG_TABLE`) were
  re-tuned from `tune_try003_pipelined` (sha256 `e4fdf1e8...`, recorded in the frozen spec, used by every job from
  103 on). The tests assert bitwise invariance across launch configs; the 5-unseen-length recompile test was not
  re-run on the new tables before release. Production evidence: 0 compiles in every clean replay; DG audit passes
  (untimed) record a few compiles at later items (e.g. 4 at gw-630, which runs to the 32K output limit), and the
  runner does not record their kernel names.
* RULER4K-95/97 cells are screen-mode leaves (no clean timing; accuracy identical to an audit pass), as allowed by
  the directive and as in Gate 1.10.
* Stage 2 job 100 (DG GW-45K B = 256, fm) ran kernel v1; v1 and v2 produce bitwise-identical discovery outputs
  (tested), so the leaf is valid for v2.
* DG runner leaves before the provenance patch lack `gate111_source_sha256`; from job 109 on, the DG runtime
  receipt records the Gate 1.11 source hashes. Job 100's provenance is the frozen v1 module plus the bitwise test.
* Gate 1.10 E2E per-request budget (`U * quota`) bug, found while porting: recorded above; Gate 1.10 published files
  are unchanged.
