# Gate 1.11B: single-arm verification of `f1:2:fl=q:bos=1:disc=afp8:dm=lse`. Verdict: NO-GO

2026-12-08. Source base `e182b410`. Directive: D-041, `Global_Supervisor/GATE1_11B_F1_LSE_HANDOFF.md`.

**Code.** The frozen Gate 1.11 code was imported unchanged. `experiments/gate1_11_kernels.py` sha256 is
`e4fdf1e8e2c10324f4066791a68ccf9e01fb495ac0ff12f1ff768e30b5f2e668`; it was asserted in Stage 0 and in every
receipt. The Gate 1.11B code is new, uncommitted, thin wrappers: `experiments/gate1_11b_*.py` and
`tests/test_gate1_11b_wrappers.py` (20 CPU tests). No Gate 0–1.11 source or result was edited; this was verified
against Gate 1.11's receipt.

**Hardware.** One H100, `GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee`, under one persistent lease:
* the lease ran from 2026-12-08T00:25:50Z to 03:00:22Z, **2.576 GPU-h**. That is inside the 2.2–2.7 target, below
  the 3.2 cutoff and below the 3.5 cap;
* one compute worker ran at a time, through `gpu_reservation.py exec`;
* the queue was stopped gracefully with `queue/STOP`, and no process was signalled;
* release was verified: Default, 0 MiB, 0 compute clients, 0 ECC errors
  ([gpu_release_verification.json](gpu_release_verification.json)), and a fresh `nvidia-smi` agreed.

**Data.** Only the exposed development cohorts were used: LLaDA2.2-mini HumanEval (n = 164), RULER32K (26) and
RULER4K (130), and DG GW-45K (15) and HumanEval (164). No Gate 2 reserve was opened, and no third model was used.

**Pre-registration.** The cells, thresholds, comparisons and criterion interpretation were frozen before the lease
in `../../stage1_verify_accuracy/attempt001/frozen_verification_spec.json` (sha256 `0b4b749c…`). Every step,
deviation and correction is in [exploration_log.md](exploration_log.md).

## Bottom line

The pre-registered arm fails three of the five D-041 criterion groups. `amax → lse` is not the fix the directive
expected on LLaDA.

| D-041 criterion | Result |
|---|---|
| 1. 94/94 kernel tests on `e4fdf1e8` + `lse` discovery ≥ 1.4× exact | **pass**: 94/94, incl. 0 recompiles on 5 unseen lengths and the one-graph captures; discovery 1.43–2.42× (LLaDA) and 1.74–2.00× (DG) |
| 2. Attention ≤ per-state dense bound and < EM@2B | **fail**: LLaDA 32K B = 4 is 0.619 (bound 0.60) and LLaDA 128K B = 4 is 0.518 (bound 0.50). The CI-only reading (D-039 style) passes, and every primary state is ≤ 0.85× EM@2B |
| 3. Accuracy, N/C, skip band, DG GW mean | **fail**: 4 of 5 LLaDA cells are below threshold. All 3 DG cells pass, and the GW mean is 44.74 ≥ 42 |
| 4. Same-discovery FP8-LSE Sub-EM | **fail**: HE CI includes 0, 4K95 CI includes 0, and 32K95 loses to Sub-EM@B_lat. 4K97 and DG GW-64 pass |
| 5. Batched E2E ≥ 1.15× (8×64K) / ≥ 1.25× (4×128K) and < EM@2B | **pass**: 1.231× and 1.292×; method / EM@2B 0.909 and 0.907 (CI hi < 1) |

**Why it fails.**
* **Accuracy.** Against Gate 1.11's `f1_amax`, `lse` gains on three cells: RULER4K-97, the cell it was originally
  selected on (+2.99), DG HE (+2.44) and DG GW-256 (+7.02). It is flat on LLaDA HE (+0.61) and loses on three LLaDA
  cells:
  * RULER32K-95: −5.00;
  * RULER4K-95: −3.83;
  * RULER32K-97: −1.92, with CI [−3.08, −0.77], significant.

  On LLaDA, `f1_lse` is below Gate 1.9's exact-discovery R1 on all five cells, by −0.96 to −5.38 points.
* **Latency.** `lse` discovery is about 30% slower than `amax` discovery: 1.78× vs 2.54× exact at LLaDA 32K B = 4.
  That moves LLaDA B = 4 attention just above the D-041 bounds. The `f1_amax` chain on the same `f1_lse` maps would
  meet them (0.569 and 0.477).

## Stage 0: kernel hygiene on the final launch tables

`pytest -q tests/test_gate1_11_kernels.py tests/test_gate1_11_policy.py` passed **94/94** (88 + 6) on `e4fdf1e8`.
The run used private Triton/CUDA caches under the lease
([kernel_tests.txt](../../stage0_kernel_hygiene/attempt001/kernel_tests.txt), junit, receipt). It includes:
* `test_cuda_gate111_zero_recompile_unseen_lengths_and_graph_capture`: 0 recompiles on 5 unseen lengths;
* `test_cuda_dg_refresh_chain_one_graph`.

This closes Gate 1.11's caveat that its tests predated the final launch tables.

## Stage 1: accuracy

Official scorers and a 10,000-draw paired stratified bootstrap (RULER strata = task, seed 1729). The diff is
`f1_lse` minus the reference, in points.

| Cell (n, mode) | f1_lse | Threshold | Skip | N/C | vs FP8-LSE Sub-EM |
|---|---|---|---|---|---|
| LLaDA HumanEval-50 (164, full) | **79.27** ✗ | 79.5 | 46.1% (band ✓) | 3.636 (1.015× all-kept ✓) | @B 75.00: +4.27 [−2.44, +10.98] ✗ |
| LLaDA RULER32K-95 (26, full) | **84.10** ✗ | 89.0 | 94.9% | 3.980 (0.976× all-kept ✓) | @B_lat = 65: 89.87, −5.77 [−11.54, 0.00] ✗ |
| LLaDA RULER32K-97 (26, full) | **83.72** ✗ | 87.5 | 96.9% | 4.380 | — |
| LLaDA RULER4K-95 (130, screen) | **76.41** ✗ | 77.5 | 95.0% | 3.994 | @B 72.00: +4.41 [−0.13, +9.06] ✗ |
| LLaDA RULER4K-97 (130, screen) | **72.56** ✓ | 71.5 | 96.7% | 4.896 | @B 50.38: +22.18 [+15.85, +28.64] ✓ |
| DG HumanEval-50 (164, full) | **97.56** ✓ | 94.5 | 46.8% | 8.049 | — |
| DG GW-45K B = 256 (15, full) | **46.38** ✓ | 38.0 | 70.1% | 13.56 | — |
| DG GW-45K B = 64 (15, full) | **43.09** ✓ | 42.0 | 92.4% | 12.97 | @B_lat = 96: 39.68, +3.41 [−16.70, +23.25] ✓ |
| DG GW-45K mean (B = 64, 256) | **44.74** ✓ | 42.0 | | | |

Head-to-head:

| Cell | vs Gate 1.11 `f1_amax` | vs Gate 1.9 exact R1 |
|---|---|---|
| LLaDA HumanEval-50 | 78.66: +0.61 [−5.49, +6.71] | 81.10: −1.83 [−7.32, +3.66] |
| LLaDA RULER32K-95 | 89.10: −5.00 [−10.00, 0.00] | 89.49: −5.38 [−10.77, 0.00] |
| LLaDA RULER32K-97 | 85.64: **−1.92 [−3.08, −0.77]** | 89.10: **−5.38 [−10.00, −0.77]** |
| LLaDA RULER4K-95 | 80.24: −3.83 [−8.03, +0.12] | 77.83: −1.42 [−4.44, +1.21] |
| LLaDA RULER4K-97 | 69.58: +2.99 [−0.77, +7.01] | 73.53: −0.96 [−3.96, +1.85] |
| DG HumanEval-50 | 95.12: +2.44 [−0.61, +6.10] | 95.73: +1.83 [−0.61, +4.88] |
| DG GW-45K B = 256 | 39.37: +7.02 [−13.29, +27.48] | 19.72 (no floor): **+26.67 [+6.56, +53.16]** |
| DG GW-45K B = 64 | 45.92: −2.83 [−26.39, +20.47] | 44.03: −0.94 [−20.57, +18.89] |

* **RULER4K-97 is reproduced exactly.** Gate 1.11's earlier `f1_lse` leaf and this one agree item for item (paired
  diff 0). The pipeline is deterministic for a fixed method, so differences between methods are not trajectory
  noise. Item-sampling uncertainty remains: n = 26 on RULER32K, where one flipped item moves the score by 3.85
  points, and n = 15 on GW.
* **RULER32K-95's −5.0 comes from two items.** `niah_multikey_3/001` scored 0, where `f1_amax`, exact R1 and all-kept
  all scored 100, and `cwe/000` scored 30 vs 60.
* **DG GW-45K B = 256 confirms the floor removes starvation collapse.** The score is +26.67 over the no-floor Gate 1.9
  R1, CI > 0.
* **SOTA rows** ([sota_table.csv](sota_table.csv)).
  * LLaDA HE: `f1_lse` beats every archived external method (SparseD, MAGE, RISA-plan, Step-dLLM) by 4.3–28.0
    points, and the sealed BLASST-CTI control by 1.2.
  * RULER4K-97: it beats every external method and BLASST-CTI by 20–53 points.
  * RULER4K-95: it beats MAGE / RISA-plan (+2.0) and Step-dLLM (+5.4). It trails SparseD (78.49, at only 69% skip)
    and BLASST-CTI (80.36).
  * DG HE: it trails SparseD (98.17, at 27% skip) by 0.61 and beats the other external methods.

## Stage 2: own-mask real-mask latency and batched E2E

Real-mask states replay the method's own Stage 1 maps. The 128K states replay planted-stress maps from the
`f1_lse` rule. The amortized refresh fraction comes from the method's native histograms, and `Gate()` recorded 0
timed captures and 0 timed compiles.

| State | `lse` disc vs exact | Attention vs dense | Bound | vs EM@2B |
|---|---|---|---|---|
| LLaDA 32K95, B = 1 | 1.43× | 0.796 | — | 1.14 (not gated) |
| LLaDA 32K95, B = 4 | 1.78× | **0.619** ✗ | 0.60 | 0.828 [0.826, 0.830] |
| LLaDA 32K95, B = 8 | 1.76× | 0.559 ✓ | 0.60 | 0.778 |
| LLaDA 128K, B = 1 | 1.90× | 0.773 | — | 0.90 (not gated) |
| LLaDA 128K, B = 4 | 2.35× | **0.518** ✗ | 0.50 | 0.674 |
| LLaDA 128K, B = 8 | 2.42× | 0.467 ✓ | 0.50 | 0.597 |
| LLaDA 4K95, B = 1 | 0.78× | 0.934 | — | 1.53 (not gated) |
| DG GW-45K | 1.74× | 0.444 ✓ | 0.48 | 0.849 |
| DG 128K | 2.00× | 0.287 ✓ | 0.30 | 0.842 |

Every primary state has a CI hi < 1 against both dense and EM@2B, and every primary state is ≤ 0.88× EM@2B. Two LLaDA
B = 4 states exceed their D-041 dense bounds, by 0.019 and 0.018. On the same maps, the timed `f1_amax` chain gives
0.569 and 0.477; `amax` discovery is 2.54× and 3.25× faster than exact. Equal-latency Sub-EM budgets are
B_lat = 65 tiles at 32K95 and 96 tiles at DG GW-45K, the same as in Gate 1.11.

**Batched E2E.** Full 20-layer CUDA-graphed LLaDA2.2-mini, with f = 0.347 and N/C = 3.98 from the method's own
RULER32K-95 histogram ([batched_serving_probe.csv](batched_serving_probe.csv)):

| Config | f1_lse vs dense | EM@2B vs dense | f1_lse / EM@2B step | Dense attention share |
|---|---|---|---|---|
| 1×32K | 1.017× | 1.037× | 1.020 [1.011, 1.033] | 11.6% |
| 4×32K | 1.048× | 1.038× | 0.990 | 19.2% |
| 8×32K | 1.116× | 1.074× | 0.962 | 24.8% |
| 4×64K | 1.145× | 1.109× | 0.969 | 28.3% |
| **8×64K** | **1.231×** ✓ | 1.119× | 0.909 [0.900, 0.913] | 38.6% |
| 1×128K | 1.080× | 1.073× | 0.993 | 23.8% |
| **4×128K** | **1.292×** ✓ | 1.171× | 0.907 [0.898, 0.915] | 42.1% |

These are 1–2% below Gate 1.11's `f1_amax` (1.247× and 1.315×), again because of `lse` discovery cost.

## What this means

**Do not lock `f1_lse`.** The D-041 hypothesis was that `amax` tile-0 erasure, Z distortion and FP8 accumulator
sensitivity cause the LLaDA accuracy drag, and that `lse` removes it. The paired evidence does not support that
hypothesis on LLaDA:
* `lse` gains only on RULER4K-97, the single cell that motivated it, which suggests a selection effect;
* it loses, once significantly (32K97), on three other LLaDA cells;
* it costs about 30% of the discovery speedup.

DG is the exception. There `lse` scores +2.44 on HE, +7.02 on GW-256 and −2.83 on GW-64 vs `amax`, all with
CIs that include 0, and it passes every DG threshold.

**What holds across both modes.**
* The systems result is unchanged: all-row FP8 discovery, attention below EM@2B, E2E ≥ 1.23× at 8×64K and 4×128K, and
  hygiene.
* The floored residual rank is strong at 97% skip: +22 points over same-discovery Sub-EM on RULER4K-97.
* The floor removes DG starvation collapse.

**What remains unresolved.** On LLaDA, the FP8 all-row discovery sits below exact-BF16 R1:
* `f1_lse` is below it on all 5 cells, by −0.96 to −5.38;
* Gate 1.11's `f1_amax` is below it on 4 of 5 cells, by −0.38 to −3.95, and above it on 4K95 (+2.41).

These panels cannot settle `amax` vs `lse`. The two modes score identically on 75–92% of LLaDA items:

| Cell | Same score | `lse` wins | `lse` loses |
|---|---|---|---|
| HE | 137/164 | 14 | 13 |
| 4K95 | 109/130 | 6 | 15 |
| 4K97 | 98/130 | 22 | 10 |
| 32K95 | 24/26 | 0 | 2 |
| 32K97 | 23/26 | 0 | 3 |

A single flipped item decides a RULER32K cell.

**Recommendation for a successor (not run here).**
* Keep Gate 2 sealed.
* Consider a model-scoped discovery mode (`amax` on LLaDA, `lse` on DG) only as a new, separately pre-registered arm.
  The per-model split here comes from these exposed panels and would need fresh confirmation.
* Alternatively, investigate the remaining FP8-vs-exact gap on LLaDA directly: for example, compare FP8 and exact
  discovery maps on the recorded masks, or try exact BF16 tile-0/BOS handling with FP8 elsewhere.
* Any such change is a new method variant with a new name and receipts.

## Files

| File | Contents |
|---|---|
| [go_no_go.json](go_no_go.json) | mechanical D-041 verdict, every criterion value, CI-only reading |
| [stage3_matrix.csv](stage3_matrix.csv) | full accuracy matrix (accuracy, skip, local/overall skip on DG, N, C, N/C, T, S, S/N, W, CIs) |
| [paired_comparisons.json](paired_comparisons.json) | every paired comparison and the head-to-head table |
| [sota_table.csv](sota_table.csv) | archived Gate 0/0.5 SOTA rows with margins |
| [real_mask_latency_pareto.csv](real_mask_latency_pareto.csv) | own-mask latency Pareto, every arm and budget |
| [batched_serving_probe.csv](batched_serving_probe.csv) | batched real-mask states + E2E rows |
| [hygiene.json](hygiene.json) | 0 timed captures / compiles per clean leaf and per timing receipt |
| [gpu_release_verification.json](gpu_release_verification.json) | release verification |
| [report_plan.json](report_plan.json) | resolved leaves (frozen-spec sha256 included) |
| [exploration_log.md](exploration_log.md) | chronological record |
| `../../*/attempt001/receipt.json`, `../../{queue,reservation}/receipt.json` | stage receipts (sha256, privacy scan, frozen kernel hash) |
