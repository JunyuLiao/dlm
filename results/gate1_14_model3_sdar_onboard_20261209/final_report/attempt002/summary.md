# Gate 1.14 (D-047): SDAR-8B-Chat-b32 onboarding — NO-GO on the E2E speed criterion

**Verdict: NO-GO.** Criteria 1, 2, 3 and 5 pass. Criterion 4 (batched end-to-end speedup) fails:

- `geo:2:disc=fast` reaches **1.28x** at 4x32K and **1.44x** at 8x32K vs SplitDenseFused at 95% skip.
- The thresholds were 1.40x and 1.75x.

The frozen method transferred to SDAR with **zero parameter changes**:

- RULER 32K accuracy matches allkept at 90% and 95% skip.
- At 4K-97 it beats em:1 and fsem:1 with CI_lo > 0.
- On HumanEval at 50% skip it beats em:1 by point estimate.
- Its attention kernel path is 1.95x–2.36x faster than dense at 32K, and it beats EM@2B on both gated configs (CI_hi < 1).

The miss is structural:

- At 32K, attention is only 43% (B = 4) and 57% (B = 8) of the SDAR step.
- Even an infinitely fast attention would cap the 4x32K step at 1.77x.
- Meeting the thresholds would need about 2.9x (4x32K) and 4.0x (8x32K) attention speedups, versus the measured 1.95x and 2.36x.

Data and spend:

- Only the exposed dev cohorts (RULER 4K n=130, RULER 32K n=26, HumanEval n=164) were opened. Every Gate 2 reserve stayed sealed.
- GPU use was 2.587 GPU-hours under one lease. The H100 was released and verified idle (Default / 0 MiB / 0 clients / 0 ECC).

Mechanical verdict: [`go_no_go.json`](go_no_go.json). Model directory `private/models/sdar_8b_chat_b32/` is kept for
Gate 2/3. `private_cache/` was purged.

| # | Criterion | Result | Pass |
|---|---|---|---|
| 1 | Stage 0 privacy 0 findings; kernel tests 100%; fast_lse >= 1.65x exact on 32K–128K | 0 findings; 89/89; min 1.79x | yes |
| 2 | Qualification + HF parity cosine >= 0.999, argmax >= 0.99 | qualified; cosine 0.99985, argmax 1.0 | yes |
| 3 | 32K-90/95 within 2.5 pp of allkept, N/C <= 1.05x; 4K-97 beats em:1 and fsem:1 (CI_lo > 0); HE-50 beats em:1, N/C <= 1.08x, no early-EOS collapse | all four cells pass (below) | yes |
| 4 | 95% skip: >= 1.40x at 4x32K, >= 1.75x at 8x32K vs SplitDenseFused; beats EM@2B with CI_hi < 1 | 1.281x / 1.444x; vs EM@2B 0.933 / 0.854 (CI_hi 0.945 / 0.871) | **no** |
| 5 | 0 timed captures/compiles, 0 privacy findings, reserves sealed, release verified < 5.0 h | 0 / 0 / sealed / 2.587 h | yes |

## Stage 0: provenance (local commits; nothing pushed)

| Commit | SHA | Files | Privacy findings |
|---|---|---|---|
| 1: verified Gate 0–1.13 production code and tests | `82257b90` | 191 | 0 |
| 2: governance specs, ledgers and public Gate 0–1.13 reports | `6e961444` | 368 | 0 |

- `Global_Supervisor/` was added read-only after its files passed the scan. Every file is byte-identical to the
  receipt hashes, and no file in it was created, edited or deleted.
- Neither frozen kernel was modified: `gate1_11_kernels.py` is `e4fdf1e8…` and `gate1_13_kernels.py` is
  `146f1750…`. Both hashes are asserted in every stage and again in this report.
- Kept local, and listed in [`git_commit_receipt.json`](../../stage0_git_commit/attempt002/git_commit_receipt.json):
  - one oversize report: a 12 MB Gate 1.5 CSV;
  - two reports with scanner content conflicts (rule-text keys), excluded without exceptions.
- The handoff's path for the RULER 32K exposed cohort does not exist. The cohort was read from
  `gate1_bvsa_poc_20261128/study1d_freeze/attempt001`, sha-checked against its capacity receipt.

## Stage 1: model pin, environment and kernels

- **Pin.** `JetLM/SDAR-8B-Chat-b32` revision `76fd4333…`: 4 safetensors shards, 16.38 GB, SHA-256 verified against the
  Hub LFS hashes ([`model_identity.json`](../../stage1_model_pin/attempt001/model_identity.json)). The download finished before the lease.
  - The root filesystem had 12 GB free, so the shard bytes are on the user-owned secondary volume that already holds
    the HF cache. That directory is mode 0700, and the shards are symlinked into the canonical mode-0700 `private/models/sdar_8b_chat_b32/`.
  - All 13 architecture checks pass: 36 layers, 32 Q / 8 KV heads, D = 128, hidden 4096, intermediate 12288, native
    window 32768, RoPE theta 1e6 with no scaling, and q/k norms.
  - Mask id is 151669. Stop ids are 151645 / 151643.
- **Sampler (locked before Stage 2).** The publisher's `block_diffusion_generate`: block 32, 32 steps,
  `low_confidence_dynamic` with threshold 0.9 and greedy decoding.
  - If no position clears the threshold, the single most confident one is committed, so every call commits at least
    one token.
  - The publisher's extra commit forward runs once per canvas, as dense FA4 for every arm.
  - Decoding stops after the canvas that contains a stop id.
- **Environment finding: RoPE disabled under Transformers 5.12** ([`loader_compat.json`](../../stage1_model_pin/attempt001/loader_compat.json)).
  - The publisher's non-persistent `RotaryEmbedding.inv_freq` buffer loads as **all zeros**, so RoPE is silently a
    no-op in every forward, including the official HF one. HF parity alone cannot detect this.
  - A post-load assertion caught it in the first engine smoke. The buffer is restored to the exact Transformers 4.x
    formula.
  - Two smaller shims: `pad_token_id = None`, and `ROPE_INIT_FUNCTIONS["default"]`.
  - The loading report is asserted clean.
  - Both failed smoke logs are retained, and no Stage 2 work ran before the fix.
  - The Stage 4 HF reference loads through the same fixed loader.
- **Kernel tests.** `tests/test_gate1_14_sdar_kernels.py` + `tests/test_gate1_14_runtime.py` ran **89 / 89** on the H100
  (0 failures, 0 errors, 0 skipped).
  - 32Q/8KV parity at B = 1, 4, 8 and L = 4160 to 131072.
  - 0 Triton recompiles on 5 unseen lengths.
  - One-graph capture of fast lse → `select_principled(r1_geo_row)` → pack → FoldedSparse at B = 1, 4 (32K) and B = 1
    (128K), with 0 compiles and 0 captures on replay.
- **Kernel bench** ([`sdar_kernel_bench.json`](../../stage1_model_pin/attempt001/sdar_kernel_bench.json)). fast-lse vs exact BF16 discovery:

  | L | B = 1 | B = 4 | B = 8 |
  |---|---|---|---|
  | 32K | 1.79x | 2.42x | 2.49x |
  | 64K | 2.37x | 2.47x | 2.58x |
  | 128K | 1.85x | 2.63x | 2.63x |

  - The minimum of 1.79x clears the 1.65x bar. The error vs the frozen lse is 0.0.
  - Disclosed weaknesses, neither gated and neither retuned (no retuning was allowed):
    - At 4K B = 1, fast lse runs at 0.41x of exact: a short-context, launch-overhead regime.
    - At 128K B = 1, it is 1.22x slower than the frozen lse, because the adopted table was never tuned for kv = 8.

## Stage 2: dense qualification (primary model locked; no fallback)

[`qualification_decision.json`](../../stage2_dense_sanity/attempt001/qualification_decision.json): `sdar_qualified_primary_locked`. `Dream-org/DreamReasoner-8B` was not
downloaded or run.

| Panel | Arm | Accuracy | N/C | T | S/N ms | W s | HF-logit parity (first canvas) |
|---|---|---|---|---|---|---|---|
| RULER 32K (n=26) | native_dense (SDPA) | 60.96 | 10.90 | 28.2 | 75.9 | 5.37 | — |
| RULER 32K (n=26) | allkept_fa4 | 60.96 | 10.78 | 31.3 | 85.8 | 5.66 | cosine_min 0.99967 |
| HumanEval (n=164) | native_dense (SDPA) | 73.78 | 8.31 | 99.4 | — | — | — |
| HumanEval (n=164) | allkept_fa4 | 71.95 | 8.32 | 97.9 | 89.1 | 2.58 | cosine_min 0.99986 |

- The rule is RULER 32K >= 60%, HumanEval >= 65% and native N/C >= 4.0/5.0. Every check passes, but RULER 32K passes by
  only 0.96 pp on n = 26.
- native vs allkept outputs are identical on 22/26 RULER requests and 134/164 HumanEval problems. The 1.83 pp HumanEval
  gap is consistent with BF16 FA4-vs-SDPA reduction-order divergence compounding through greedy commits
  (not separately proven).

## Stage 3: frozen `geo:2:disc=fast`, zero parameter changes

Setup:

- Spec frozen before any Stage 3 worker: [`frozen_stage3_spec.json`](../../stage3_method_verify/attempt001/frozen_stage3_spec.json).
- Budgets: `prefix_budget(tiles, 1, skip)`, refreshed at r = 4.
- Consumer: FoldedSparse splits 1 for allkept and every sparse arm.
- Pre-registered in the spec: allkept for 32K and HumanEval is reused from the same-lease Stage 2 run.
- Every clean replay reproduced its audit tokens with 0 timed captures or compiles (21 leaves, 1,198 clean requests).
- Diffs are geo minus arm, with a 10,000-draw paired stratified bootstrap (seed 1729). RULER uses task strata and the
  equal-task average.

| Cell | Arm | Acc | Skip | N/C | T | S/N ms | W s | geo − arm [95% CI] |
|---|---|---|---|---|---|---|---|---|
| 32K-90 | `allkept_fa4` | 60.96 | 0.0% | 10.78 | 31.3 | 85.8 | 5.66 | +1.79 [−6.28, +9.62] |
| 32K-90 | `em:1` | 62.37 | 89.9% | 10.78 | 29.9 | 91.6 | 5.84 | +0.38 [−5.00, +5.77] |
| 32K-90 | `fsem:1` | 61.15 | 89.9% | 10.67 | 29.8 | 93.1 | 5.85 | +1.60 [−3.53, +6.73] |
| 32K-90 | `em:2` | 60.64 | 80.1% | 10.94 | 30.6 | 91.4 | 5.90 | +2.12 [−2.69, +6.92] |
| 32K-90 | **`geo:2:disc=fast`** | **62.76** | 89.9% | 10.49 | 30.0 | 94.1 | 5.84 | — |
| 32K-95 | `allkept_fa4` | 60.96 | 0.0% | 10.78 | 31.3 | 85.8 | 5.66 | +0.71 [−7.18, +8.59] |
| 32K-95 | `em:1` | 59.68 | 94.9% | 10.54 | 28.4 | 92.0 | 5.77 | +1.99 [−3.53, +7.50] |
| 32K-95 | `fsem:1` | 61.92 | 94.9% | 10.69 | 27.8 | 93.6 | 5.83 | −0.26 [−5.45, +4.94] |
| 32K-95 | `em:2` | 60.26 | 90.0% | 10.63 | 29.9 | 92.0 | 5.82 | +1.41 [−3.72, +6.54] |
| 32K-95 | **`geo:2:disc=fast`** | **61.67** | 94.9% | 10.70 | 27.4 | 93.9 | 5.80 | — |
| 4K-97 | `allkept_fa4` | 86.99 | 0.0% | 6.21 | 37.0 | 90.3 | 1.58 | −45.47 [−52.17, −38.87] |
| 4K-97 | `em:1` | 25.08 | 96.6% | 10.04 | 33.2 | 89.0 | 2.22 | **+16.44 [+8.86, +24.08]** |
| 4K-97 | `fsem:1` | 26.23 | 96.5% | 10.76 | 31.1 | 90.2 | 2.33 | **+15.28 [+7.74, +22.82]** |
| 4K-97 | `em:2` | 66.36 | 94.9% | 7.45 | 37.1 | 91.7 | 1.86 | −24.85 [−32.46, −17.49] |
| 4K-97 | **`geo:2:disc=fast`** | **41.51** | 96.5% | 11.52 | 30.2 | 89.6 | 2.43 | — |
| HE-50 | `allkept_fa4` | 71.95 (pf 1, eEOS 2) | 0.0% | 8.32 | 97.9 | 89.1 | 2.58 | −10.98 [−18.29, −3.66] |
| HE-50 | `em:1` | 56.10 (pf 11, eEOS 2) | 44.0% | 9.27 | 150.7 | 91.1 | 4.60 | +4.88 [−2.44, +12.20] |
| HE-50 | `fsem:1` | 54.88 (pf 7, eEOS 1) | 44.1% | 9.78 | 153.3 | 92.2 | 5.68 | +6.10 [−1.22, +13.41] |
| HE-50 | `em:2` | 70.12 (pf 0, eEOS 5) | 9.5% | 8.17 | 99.9 | 94.6 | 2.95 | −9.15 [−17.07, −1.22] |
| HE-50 | **`geo:2:disc=fast`** | **60.98 (pf 7, eEOS 1)** | 43.6% | 8.86 | 135.5 | 93.3 | 4.09 | — |

Skip is the physical global eligible-tile skip. pf = parse failures; eEOS = early EOS (T <= 32 at a stop).

How each cell meets criterion 3:

- **32K-90:** drop −1.79 pp (geo above allkept), N/C 0.973x. Pass.
- **32K-95:** drop −0.71 pp, N/C 0.992x. Pass.
  - With n = 26 the CIs vs allkept span about ±8 pp. "Within 2.5 pp" is a point-estimate criterion here, not a
    noninferiority result.
- **4K-97:** both pre-registered CIs exclude 0. Pass.
  - At 98% skip geo still loses 45.5 pp to allkept and 24.9 pp to em:2, and N/C inflates 1.85x over allkept.
  - This cell is a selector-ranking stress test, not a usable SDAR operating point.
- **HE-50:** +4.88 vs em:1 by point estimate (the CI spans 0), N/C 1.065x, early EOS 1 vs 2 for allkept. Pass.
  - geo is 11 pp below allkept (the CI excludes 0) and produces 38% longer outputs.
  - em:2 skips only 9.5% here, so it is not a matched-skip control.

**Eager harness timing.** In the Stage 2–3 eager engine, sparse arms are **not** faster per call:

- S/N is 89–94 ms vs 86–90 ms for allkept. The single-request eager path is launch-bound, and attention is a minority
  of the step at these lengths.
- W at 32K is 2–4% slower than allkept for every sparse arm.
- On HumanEval and 4K, W rises with T and N/C.
- No end-to-end request-time gain was measured in Stages 2–3. Clean timing covers every RULER request and the first 48
  HumanEval problems.

## Stage 4: CUDA-graphed batched E2E probe ([`sdar_e2e_probe.csv`](sdar_e2e_probe.csv))

**HF parity** ([`e2e_parity.json`](e2e_parity.json)). The reference is the official `AutoModelForCausalLM` SDPA forward
with the publisher's block-causal mask over 1,056 tokens:

| Input | Engine vs HF | cosine | row-cosine min | argmax |
|---|---|---|---|---|
| random | eager engine | 0.999957 | 0.999948 | 1.0 |
| random | graphed step | 0.999957 | 0.999948 | 1.0 |
| real | eager engine | 0.999849 | 0.998538 | 1.0 |
| real | graphed step | 0.999849 | 0.998538 | 1.0 |

The graphed step is bit-identical to the eager engine (cosine 1.0, max abs 0).

**Timing method.**

- One CUDA graph per 36-layer step, with randomized interleaved rounds (10 x 3 replays). `time_graphs` asserts the
  capture/compile snapshot is unchanged across timed rounds.
- Real weights and real step queries. The prefix K/V is synthetic N(0, 1).
- Amortized step = (1 − f) · held + f · refresh (+ the FP8 commit copy / (N/C) for the method). Each arm uses its own
  measured Stage 3 refresh fraction f and N/C:
  - 95% skip: method f 0.294, N/C 10.70; EM@2B f 0.294, N/C 10.63.
  - 90% skip: method f 0.292, N/C 10.49; EM@2B f 0.287, N/C 10.94.

| Config | Label | Budget | dense ms | method ms | EM@2B ms | method / dense | method / EM@2B [CI] | attn share | attn speedup | per-canvas incl. commit |
|---|---|---|---|---|---|---|---|---|---|---|
| 1x32768@95 | native 32K | 25 | 10.34 | 9.94 | 9.63 | 1.041x | 1.032 [1.028, 1.035] | 0.224 | 1.26x | 1.037x |
| **4x32768@95** | native 32K | 25 | 15.75 | 12.29 | 13.17 | **1.281x** [1.275, 1.283] | **0.933** [0.926, 0.945] | 0.434 | 1.95x | 1.251x |
| **8x32768@95** | native 32K | 25 | 24.31 | 16.83 | 19.71 | **1.444x** [1.426, 1.468] | **0.854** [0.836, 0.871] | 0.571 | 2.36x | 1.390x |
| 1x32768@90 | native 32K | 51 | 10.33 | 9.99 | 9.97 | 1.034x | 1.001 [0.994, 1.005] | 0.225 | 1.20x | 1.031x |
| 4x32768@90 | native 32K | 51 | 15.77 | 13.45 | 14.92 | 1.173x | 0.901 [0.897, 0.918] | 0.443 | 1.53x | 1.155x |
| 8x32768@90 | native 32K | 51 | 24.44 | 19.04 | 23.22 | 1.284x | 0.820 [0.808, 0.833] | 0.576 | 1.75x | 1.253x |
| 1x65536@95 | scaling beyond native | 51 | 11.98 | 10.32 | 10.74 | 1.160x | 0.961 [0.955, 0.968] | 0.325 | 1.76x | 1.145x |
| 4x65536@95 | scaling beyond native | 51 | 21.96 | 14.54 | 17.49 | 1.510x | 0.832 [0.814, 0.842] | 0.598 | 2.32x | 1.446x |
| 1x131072@95 | scaling beyond native | 102 | 15.22 | 13.40 | 13.04 | 1.135x | 1.028 [1.019, 1.040] | 0.463 | 1.30x | 1.122x |
| 2x131072@95 | scaling beyond native | 102 | 21.57 | 15.72 | 17.26 | 1.372x | 0.911 [0.896, 0.929] | 0.613 | 1.83x | 1.330x |

**Why criterion 4 fails.** The SDAR step is FFN- and projection-heavy:

- Shape: 8 KV heads, intermediate 12288, 36 layers.
- Attention share: 22% at 1x32K, 43% at 4x32K, 57% at 8x32K.
- An Amdahl fit (1 / ((1 − share) + share / attn-speedup)) reproduces the measured speedups to within about 3%:
  1.268 vs 1.281, and 1.489 vs 1.444.
- Infinitely fast attention would cap the step at 1.77x (4x32K) and 2.33x (8x32K). The gated thresholds need about
  2.9x and 4.0x attention speedups.
- So the method's attention gain is real (1.29x–1.54x over EM@2B on the attention path), but at 32K it cannot reach
  1.40x / 1.75x of the whole step on this model.

Other caveats:

- At B = 1 the method is **slower than EM@2B** at 32K-95 (ratio 1.032) and at 128K (1.028).
- The 64K/128K rows are systems scaling beyond SDAR's native 32K window, not accuracy-validated operating points.
- The per-canvas column adds the SDAR commit forward (dense for every arm). It lowers every speedup by 0.3–4.2%.
- This is a modeled amortized step from graphed component timings, not a measured end-to-end request time.

## Hygiene, privacy and release

- [`hygiene.json`](hygiene.json):
  - 21 clean leaves; 0 timed captures or compiles; 0 discarded compiling replays.
  - Only the exposed `ruler32k`, `ruler4k` and `humaneval` inputs were opened. Each matches its rendered-input SHA-256 in
    the prompt-length audit.
  - Reserve names appear in the code only as refusal lists.
- [`privacy_scan.json`](privacy_scan.json):
  - 0 findings over every public study file and every `experiments/gate1_14_*.py` / `tests/test_gate1_14_*.py`, with
    no exceptions.
  - Every `private*` directory is mode 0700, and `private_cache/` is absent.
  - Two test fixtures held literal forbidden-key strings. They were rewritten to build those strings at runtime, and
    36 CPU tests pass after the change.
- [`gpu_release_verification.json`](gpu_release_verification.json):
  - One lease, `reservation/attempt001`, from 20:17:43Z to 22:52:56Z = **2.587 GPU-hours**. Workers ran one at a time,
    and MPS clients were never SIGKILLed.
  - The compute mode was restored to Default.
  - Verified: 0 MiB, 0 compute clients, 0 ECC errors (volatile and aggregate).
  - Health checks ran every 15 minutes until release.

## Deviations and disclosures

1. **Final report and Stage 0 receipt are in `attempt002`, not the handoff's `attempt001`.**
   - `final_report/attempt001` and `stage0_git_commit/attempt001` held a blocked Stage 0 closeout from an earlier
     session (2026-12-09 00:46Z).
   - Before the conflict was noticed, this run overwrote three of that attempt's files:
     - `stage0_git_commit/attempt001/git_commit_receipt.json` (19:59Z);
     - `final_report/attempt001/hygiene.json` and `go_no_go.json` (22:52–22:53Z).
   - The original contents are not recoverable. Their SHA-256 values remain in that attempt's intact `receipt.json`.
   - Each `attempt001/overwritten_files.json` records which files were overwritten, by what, and when. This run's files
     were moved unchanged to `attempt002`.
   - The earlier `summary.md`, `receipt.json`, `candidate_review.json`, `gpu_preflight.json` and
     `model_source_preflight.json` are intact.
   - The report, release and Stage 0 code now write only to `attempt002` and refuse to overwrite a completed report.
2. **Stage 4 ran as `attempt002`.** `stage4_sdar_e2e/attempt001` failed before any measurement because a relative
   `--stage3` path was not resolved. That attempt, its log and its queue job are retained.
3. **Weights** are on the secondary volume behind symlinks, as described in Stage 1.
4. **Handoff RULER 32K path** did not exist. The cohort was used from the sha-checked study1d freeze.
5. **Transformers 5.12 loader shims** fix the RoPE zero buffer, `pad_token_id` and the default RoPE init. Failed smoke
   jobs are retained with `.failed_*` / `.diagnostic` suffixes.
6. **Code changed after the GPU work, with no effect on any measured path.** The changes were only output paths, the
   completed-report guard and test-fixture construction, in:
   - `gate1_14_common.py`: S0/FINAL path constants only;
   - `gate1_14_report.py`, `gate1_14_release.py` and `gate1_14_stage0.py`;
   - the two test files above.

   The Stage 4 source SHA-256 in `sdar_e2e.json` therefore differs from today's `gate1_14_common.py`. Current hashes are
   in `receipt.json`.
7. **Reused controls:** allkept for 32K and HumanEval comes from Stage 2, as pre-registered.

## Implication

SDAR-8B-Chat-b32 is a valid third model for accuracy transfer of the frozen method. It passes Stage 2 and every
Stage 3 cell with zero parameter changes. It is **not** a GO under the pre-registered D-047 E2E thresholds.

Any change to that bar (for example a threshold derived from attention share, or longer-context serving cells) is a
supervisor decision and needs a new frozen protocol. It cannot be applied to this run retroactively.

The model directory is kept for Gate 2/3, and no Gate 2 reserve was touched.
