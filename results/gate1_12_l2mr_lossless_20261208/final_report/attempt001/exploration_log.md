# Gate 1.12 exploration log (D-043)

Chronological record of decisions, deviations and clarifications. Times are UTC on 2026-12-08.

## Pre-lease (code, CPU tests)

- New code only in `experiments/gate1_12_*.py`, `tests/test_gate1_12_*.py`. Prior gate files are imported
  read-only. `Global_Supervisor/` is untouched.
- `select_l2mr` (Triton): it reuses the Gate 1.7 normalize / rank kernels, the Gate 1.9 `_bos_fix` and the Gate 1.10
  `_floor_commit` (FLOOR = 0, MARGINAL = False). The new `_l2mr_tail` computes, per sorted rank r:
  - `l2_unit = p_(r) * max_i R_{i,r}`;
  - `l2_rowmax = max_i p (2R - p)`;
  - `l2_rowmean = mean_live p (2R - p)`;
  - then a cummin envelope, so selection stays prefix-closed.
- The Stage 0 candidate discovery kernels `*_t0` (BOS-excluded channel scales + exact BF16 tile 0) were
  written before the lease. That way an adoption would not block Stage 1.
- 62 CPU tests pass, and the 6 kernel-body tests pass under `TRITON_INTERPRET=1`.
- 09:01: `stage3_full_verify/attempt001/frozen_verification_spec.json` (D-043 criteria, sha256 `d8ff4453...`)
  was frozen before any generation.

## Lease and Stage 1

- 09:02:13: one persistent lease was acquired (`reservation/attempt001`, EXCLUSIVE_PROCESS + private MPS). The GPU
  was idle beforehand (Default, 0 MiB, no compute apps). Worker cutoff 20:32, hard cap 21:02.
- 09:04: the Gate 1.12 kernel + policy tests on the H100: 165 passed, 6 skipped. The 6 skipped are the
  `TRITON_INTERPRET` kernel-body tests, which skip on a GPU run by design. They were run separately on CPU
  (`kernel_tests_interpreter_junit.xml`: 6 / 6 passed).
- **Clarification (made before any accuracy result).** `gate1_12_report.kernel_tests` counts those 6 GPU-run skips as
  passed only when the CPU interpreter junit shows them passed. The result is 171 / 171, with 103 / 103 CUDA tests,
  including the 5-unseen-length zero-recompile test and the one-graph LLaDA / DG refresh chains.
- The Stage 0 analysis JSON writer converts non-finite aggregates to null and counts them. `decide` skips nulls.
  Both are robustness edits, made before Stage 0 ran.
- 09:04:58: Stage 1 selector bench (`selector_bench.json`). Worst ratio vs `select_floored_r1` (same log masses,
  cap 2B, total, floor 0):

  | form | worst ratio | within 1.05x? |
  |---|---|---|
  | `l2_unit` | 1.021 | yes |
  | `l2_rowmax` | 1.014 | yes |
  | `l2_rowmean` | 1.216 (DG 45K B = 256), 1.127 (DG 128K) | **no** |

  `l2_rowmean` fails the Stage 1 requirement on DG: its live-row mean pass costs more with 128-row units. It stays a
  Stage 0 diagnostic form. The pre-registered L2 rule already defaults Stage 2 to {l2_unit, l2_rowmax}.
- 09:06: **Amendment to the Stage 0 L2 rule (made before any Stage 0 result).** A form enters Stage 2 only if it also
  meets the Stage 1 selector bound in `selector_bench.json`. As a result `l2_rowmean` can no longer replace
  `l2_unit` / `l2_rowmax`, whatever its Stage 0 score.
- 09:06-09:07: Stage 0 captures for LLaDA RULER32K-95 (5 items over diverse tasks, 848 MB of snapshots) and RULER4K-97
  (5 items, 121 MB). The driver arm `f1:2:fl=q:bos=1:disc=afp8:dm=lse` reproduced the published Gate 1.11B output
  hashes and scores on 10 / 10 items, so the snapshot hooks do not perturb the trajectory. The snapshot dirs are mode
  0700.
- 09:07-09:15: LLaDA HumanEval capture: 5 items, done. DG GW-45K B = 256 capture: 3 items, done.
- The DG HumanEval capture job failed at the inherited post-generation verifier. Screen mode does not write the
  clean-replay files that `verify_generation` needs for DG HumanEval. All 5 items had generated. The snapshots of the
  requests flushed before the failure are kept; the last request's buffer had not been flushed. The failed job is
  retained in `queue/failed/`. A labeled `capture_receipt.json` with `status = partial` and the file hashes was
  written by hand. The Stage 0 analysis uses the flushed requests.

## Stage 0 result (09:16:55, `stage0_forensic/attempt001/stage0_decision.json`)

Events analyzed: 95 / 105 / 60 LLaDA (RULER32K / 4K / HumanEval) and 145 / 130 DG (GW-45K / HumanEval). GLOBAL layers
LLaDA (0, 4, 9, 14, 19) and DG (5, 11, 17, 23, 29). The exact FP32 reference uses production BOS semantics per model.
No values were non-finite.

**FP8 forensic (pooled, lse)**

| variant | LLaDA RMSE | LLaDA top-B IoU | DG RMSE | DG IoU |
|---|---|---|---|---|
| frozen `afp8` (Gate 1.11) | 0.1432 | 0.927 | 0.0578 | 0.945 |
| BOS-excluded scales + exact BF16 tile 0 | 0.1411 (-1.5 %) | 0.942 (+0.014) | 0.0570 (-1.3 %) | 0.946 (+0.001) |
| exact BF16 tile 0 only | 0.1431 | 0.941 | 0.0577 | 0.946 |
| per-tile FP8 scales (emulated) | 0.1653 (**+15 %**) | 0.909 | 0.0562 (-2.7 %) | 0.953 |

- Neither candidate meets the adoption rule. That rule needs either a ≥ 20 % RMSE cut on both models, or an IoU gain
  of ≥ 0.02 together with a retained-mass gain, at ≤ 1.05x latency. Retained mass falls slightly for every candidate.
  The t0 kernel also costs 1.077x on LLaDA 32K B = 1.
- The FP32-accumulation variant equals the WGMMA one (RMSE identical to 4 decimals). So the FP8 error is quantization,
  not accumulation.
- **Decision: `discovery_choice = afp8`.** The frozen `gate1_11_kernels.py` (e4fdf1e8) stays unchanged. `afp8t0` is
  not screened.

**Allocator audit (FP8-lse discovery, E2 = Σ_u R_u², ratio to the Gate 1.11B f1 selector at the same budget)**

- LLaDA RULER4K: L2 forms lower E2 to 0.90-0.93x. Needle recall rises from 0.71 to 0.82-0.83 at 4K-97 and from 0.92
  to 0.98-0.99 at 4K-95.
- LLaDA RULER32K: E2 is 0.98x.
- LLaDA HumanEval and DG HumanEval-50: E2 is about 1.00x.
- DG GW-45K: E2 is 0.986x at B = 64 but 1.025x (`l2_unit`) and 1.031x (`l2_rowmax`) at B = 256. That is a mild
  warning for the w3 bar.
- `l2_rowmean` is the worst L2 form on most cells (geometric mean of the E2 ratio across forms: 1.073 vs 1.003 / 1.002)
  and is in any case ineligible under Stage 1.
- **Decision: `stage2_forms = [l2_unit, l2_rowmax]`.**
- w1 started at 09:16:56 with 4 arms: {l2u, l2x} x {lse, amax}, cap 2.

## Stage 2 screen

**w1, LLaDA RULER32K-95, full n = 26, bar 89.5 (09:16-09:48)**

| arm | score | per-task scores below 100 |
|---|---|---|
| `l2u:2:dm=lse` | 87.95 | cwe 60, fwe 83.3, qa_1 50, qa_2 50 |
| `l2u:2:dm=amax` | **89.87** | cwe 85, fwe 83.3, qa_1 50, qa_2 50 |
| `l2x:2:dm=lse` | **89.87** | |
| `l2x:2:dm=amax` | 88.33 | |

References on the same 26 items:

| reference | score | cwe |
|---|---|---|
| Gate 1.11B f1-lse | 84.10 | 60 (also niah_multikey_3 50) |
| Gate 1.11 f1-amax | 89.10 | 75 |
| Gate 1.9 exact-r1-bos | 89.49 | 80 |

- The arms differ only on cwe, the diffuse-attention task. With two items per task those differences are within noise.
- Survivors by the pre-registered rule: `l2x:2:dm=lse` and `l2u:2:dm=amax`. The tie on mean margin is broken by lse
  first.
- **Disclosure.** The frozen select rule checks `amax >= lse - 1.0` only on the w2 / w3 cells where the same-form lse
  partner ran. `l2u:2:dm=lse` was pruned at w1, so for `l2u:2:dm=amax` that check would pass vacuously. The rule is
  kept as frozen (results are already known). If l2u-amax becomes the winner, this will be reported explicitly.

**w2, LLaDA RULER4K-97, whole cohort n = 130 (screen mode = no clean-timing replay), bar 72.0 (09:48-09:59)**

| arm | score | weakest tasks |
|---|---|---|
| `l2x:2:dm=lse` | 67.82 | cwe 0, fwe 56.7, niah_multikey_3 50, niah_multiquery 87.5, niah_multivalue 67.5, qa_1 60 |
| `l2u:2:dm=amax` | 60.79 | cwe 0, vt 2, niah_multikey_3 40, niah_multivalue 62.5, qa_2 30 |
| Gate 1.11B f1-lse (same items) | 72.56 | cwe 20, niah_multikey_3 70, niah_multiquery 95, niah_multivalue 75 |

- **Neither arm meets the bar.** Both continue to w3 flagged `no_arm_meets_bars`, as the pre-registered survive rule
  says.
- At 4K-97 the budget geometry is identical for f1 and L2 (B = 1 per unit, cap 3, floor 0 for both). The loss
  therefore comes from the allocation key alone.
- The Stage 0 proxy predicted the opposite on 4K-97: E2 0.90x and needle recall 0.71 -> 0.82, computed on 5 items at
  fixed snapshots. Minimizing Σ_u R_u² over a trajectory does not track RULER accuracy at this sparsity. This is a
  negative result for the L2-MR objective at extreme 4K sparsity.

**w3, DG GW-45K B = 256, full n = 15, bar 45.0 (09:58-10:46)**

| arm | score | runaway to the 32,768-token cap |
|---|---|---|
| `l2x:2:dm=lse` | 39.52 | 5 / 15 items |
| `l2u:2:dm=amax` | 25.80 | 5 / 15 items, plus a 0 on gw-615 where f1 scores 0.96 |
| Gate 1.11B f1-lse (same items) | 46.38 | 1 / 15 items |

- Per-item diagnostic. On gw-640 and gw-648, f1-lse finishes correctly in 181 / 136 calls with an output length T of
  2,981 / 2,492 tokens. Both L2 arms run away on those items: T = 32,768, about 1,000-2,100 calls, score 0.
- l2x-lse wins gw-605, where f1 fails. Every other item is unchanged.
- This matches the only Stage 0 warning for this cell: at B = 256, E2 for the L2 forms is 1.025-1.031x f1's. With
  ample budget, the zero-floor convex reallocation pulls tiles away from units that f1's residual rule keeps covered.
- Decision w4: both arms continue, flagged `no_arm_meets_bars`.
  - l2x-lse: mean margin -3.09, minimum -5.48.
  - l2u-amax: mean margin -10.01, minimum -19.20.

**w4, LLaDA HumanEval-50, full n = 164, bar 80.0 (10:46-11:35)**

| arm | score |
|---|---|
| `l2x:2:dm=lse` | 80.49 |
| `l2u:2:dm=amax` | 81.10 |
| Gate 1.11B f1-lse | 79.27 |

**After w4**

| arm | w1 (32K-95) | w2 (4K-97) | w3 (GW-256) | w4 (HE-50) | bars met |
|---|---|---|---|---|---|
| `l2x:2:dm=lse` | 89.87 | 67.82 | 39.52 | 80.49 | 2 / 4 |
| `l2u:2:dm=amax` | 89.87 | 60.79 | 25.80 | 81.10 | 2 / 4 |

- No arm is eligible. By the pre-registered refine rule (most bars met, then mean margin), the single refinement arm
  is `l2x:2:dm=lse:fl=1`. It started r1 (32K-95) at 11:35 and stops at the first missed bar.
- At 4K-97 (B = 1) a one-tile floor uses the whole per-unit budget, so the refinement there reduces to a per-unit
  top-1 by the L2 key order. At 32K-95 (B ≈ 26) and GW-256 the floor is a small perturbation.

**Refinement r1, `l2x:2:dm=lse:fl=1` on 32K-95 (11:35-11:43): 89.49, which misses the 89.5 bar by 0.01**

- The same 26 items scored 89.49 with Gate 1.9 exact-r1-bos.
- The frozen rule stops the refinement at its first missed bar, so r2-r4 ran no arms. The refinement is not eligible.

## Stage 2 freeze (11:43:24, `stage3_full_verify/attempt001/frozen_winner_spec.json`)

- **winner = `l2x:2:dm=lse`, route = `best_complete_no_arm_meets_all_bars`.** It is the best complete arm by bars met
  (2 / 4), then mean margin (-2.20 vs -7.21 for l2u-amax).
- Arm: L2-MR `l2_rowmax`, cap 2B, zero floor, exact BOS subtraction, rank 4, eps = 0, no query subsampling. FP8-lse
  all-row discovery uses the frozen Gate 1.11 kernel.
- Stage 3 reuses 4 leaves of the winner: 32K-95, 4K-97, GW-256 and HE-50, as deterministic replays of the same arm,
  panel, mode and mask recording.
- It runs 6 new cells: 32K-90, 4K-95, HE-35, DG HE-50, 32K-97 and GW-64.
- Sub-EM@B controls for HE-50, 4K-95 and 4K-97 reuse the Gate 1.11B leaves (same FP8-lse discovery, kernel e4fdf1e8
  and budget). The HE-35 control is optional. Sub-EM@B_lat for 32K-95 and GW-64 is reused only if B_lat matches 65 /
  96.
- The winner does not meet the Stage 2 bars on 4K-97 and GW-256, so a D-043 NO-GO is expected. Stage 3 / 4 run as
  pre-registered, to report the honest result together with the latency and E2E evidence.

## Housekeeping

- 11:45: Stage 0 private Q/K snapshots deleted (22 files, 3.7 GB) after checking that names and sizes match
  `capture_receipt.json`. The hashes stay in each `capture_receipt.json`. The Stage 0 receipt was written afterwards.
- **Privacy scan false positive.**
  - What fired: the Gate 1.7 field-name scan flags `stage0_decision.json` because the pre-registered rule descriptions
    sit under a key named `text` (`/fp8_rule/text`, `/l2_rule/text`).
  - Why the file was not changed: its SHA-256 is bound into `screen_plan.json` and `frozen_winner_spec.json`, so it is
    left as is.
  - The fix: `gate1_12_receipts.reviewed_privacy` adds a mechanical exception. It applies only if every forbidden-named
    key in the file sits at a listed path and its value equals the pre-registered constant in `gate1_12_stage0.py`.
  - Receipts keep the raw Gate 1.7 result (`privacy.passed = false`) next to `privacy_reviewed.passed = true`.
- The study-wide scan's only other item is `reservation/attempt001/private` at mode 0775, as created by the shared
  `scripts/gpu_reservation.py`. To avoid touching the live MPS directory, it will be set to 0700 right after release.

## Stage 3 (frozen arm `l2x:2:dm=lse`)

New cells, with the Gate 1.11B f1-lse score on the same items for comparison:

| cell | score | threshold | f1-lse | time (UTC) |
|---|---|---|---|---|
| LLaDA 32K-90 (full, masks 20) | 88.33 | 89.5 | n/a | 11:43-11:51 |
| LLaDA 4K-95 (screen) | 76.44 | 79.5 | 76.41 | 11:51-11:57 |
| DG GW-45K B = 64 (full, masks 20) | 36.91 | 42.0 | 43.09 | 11:57-12:19 |
| LLaDA 32K-97 (full) | **87.95** (pass) | 87.5 | 83.72 | 12:19-12:27 |
| DG HumanEval-50 (full) | **96.95** (pass) | 94.5 | 97.56 | 12:27-12:38 |
| LLaDA HumanEval-35 (full) | 81.71 | 82.5 | n/a | 12:38-13:02 |

- Reused leaves (jobs 046-049 skipped):
  - 32K-95: 89.87, threshold 89.0, pass.
  - 4K-97: 67.82, threshold 71.5, fail.
  - GW-256: 39.52, threshold 44.0, fail.
  - HE-50: 80.49, threshold 79.5, pass.
- **Stage 3 accuracy: 4 / 10 cells pass** (32K-95, HE-50, DG HE-50, 32K-97).
- Sub-EM@B controls for 4K-95, 4K-97 and HE-50: the Gate 1.11B leaves were reused (jobs 050-052 skipped).

## Stage 4 (13:02-13:15)

**Own-mask latency.** Attention-module time of discovery + `select_l2mr` + pack + sparse attention, as a ratio to
dense:

| state | B = 1 | B = 4 | B = 8 |
|---|---|---|---|
| LLaDA 32K-95 | 0.785 | 0.593 | 0.550 |
| LLaDA 128K-95 | 0.757 | 0.510 | 0.461 |
| DG GW-64 | 0.462 | | |
| DG GW-256 | 1.266 | | |
| DG 128K stress | 0.312 | | |

- f1-lse is within ±0.02 of these figures everywhere.
- FP8-lse discovery speedup vs exact: 1.42-2.39x on the gated LLaDA 32K / 128K states, 1.73-2.05x on DG.

**B_lat (own-mask, B = 1, Sub-EM)**
- 32K-95: B_lat = 52, which differs from Gate 1.11B's 65, so job 070 ran a fresh `sem:1:disc=afp8:dm=lse:n=52`.
  It scored 89.10.
- GW-64: B_lat = 96, which matches Gate 1.11B, so that leaf was reused (job 071 skipped).

**Batched E2E** (20-layer LLaDA attention-path probe, no timed captures or compiles). Speedup vs dense:

| skip | 4x32K | 8x32K | 4x64K | 8x64K | 1x128K | 4x128K |
|---|---|---|---|---|---|---|
| 95 % | 1.055 | 1.125 | 1.140 | **1.214** | 1.087 | **1.244** |
| 90 % | | | | | 0.923 (1x32K 0.983) | 1.062 (8x64K 1.136) |

- At 95 %, the targets are 1.15 at 8x64K (met) and 1.25 at 4x128K (missed by 0.006). Gate 1.11B f1-lse measured
  1.231 and 1.292 for the same two configurations. Method / EM@2B at 4x128K is 0.913, against 0.907 for f1-lse.
- The routing is verified by code path. `gate1_11_batched_e2e` resolves `k11.select_floored_fast`,
  `p11.parse_arm111` and `p11.plan` as module attributes at call time, so the patched `select_l2mr` (`rank =
  l2_rowmax`) is the selector in every timed refresh. `gate112_e2e_receipt.json` records the routing.

- **Correction, made at report time.** The w3 runaway counts first entered here (6 / 6 / 2 of 15) were transcribed
  from a per-item listing by eye. A scripted recount of T >= 32,768 gives 5 / 5 / 1, and the table above now shows
  that. At GW-64 the counts are 4 / 15 for both the winner and f1-lse.

## Release and Stage 5 (13:27-13:40)

- 13:27:41: the receipts job finished. The report input check found no problems. `queue/STOP` was touched and the
  runner exited at 13:27:56 with no job running.
- 13:28:04: `gate1_12_release` verified the release: Default, 0 MiB, 0 compute clients, 0 ECC errors, 4.431 GPU-h.
- An independent host check after release showed Default, 0 MiB, 0 uncorrected ECC errors, no compute apps, and no
  MPS or reservation process.
- `reservation/attempt001/private` was set to 0700. The study-wide reviewed privacy scan then passed.
- `gate1_12_report final`: **NO-GO**. Criterion 1 passes; criteria 2-5 fail.
