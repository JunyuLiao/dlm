# Gate 1.12: unified convex L2-MR selector (D-043). **Verdict: NO-GO.** Gate 2 is still sealed.

Date 2026-12-08. Source base `e182b410` (branch `multi-models`); the Gate 1.12 code is uncommitted:
`experiments/gate1_12_*.py` and `tests/test_gate1_12_*.py`. Prior gate files and `Global_Supervisor/` were imported
read-only and not modified. The frozen Gate 1.11 kernel `gate1_11_kernels.py` (sha256 `e4fdf1e8…`) was asserted in
every stage.

Only the exposed development cohorts were used:

| model | cohort | n |
|---|---|---|
| LLaDA2.2-mini | RULER4K | 130 |
| LLaDA2.2-mini | HumanEval | 164 |
| LLaDA2.2-mini | RULER32K | 26 |
| DiffusionGemma-26B-A4B | GW-45K | 15 |
| DiffusionGemma-26B-A4B | HumanEval | 164 |

No sealed Gate 2 reserve and no third model was touched.

**H100 use.** One persistent lease ran 09:02:13 → 13:28:04 UTC, **4.431 GPU-h**. The release was verified: compute
mode Default, 0 MiB, 0 compute clients, 0 ECC errors, under the 12.0 h cap. The queue ran 39 single-worker jobs:
38 succeeded and 1 failed (labeled below). It was drained gracefully with `queue/STOP`; no process was signalled.
Records: `gpu_release_verification.json`, `../../queue/queue.log`.

## Method tested (frozen as `l2x:2:dm=lse`)

- **Selector.** Parameter-free convex L2 minimum-residual allocation: minimize Σ_u R_u² over units u, where R_u is
  the omitted exact attention mass. The form is `l2_rowmax`: the marginal is max_i p(2R − p) with a cummin envelope,
  so selection is prefix-closed.
- **Fixed settings.** Global top-K commit with cap 2B, zero floor, exact `bos_subtract`, r = 4, ε = 0, no query
  subsampling.
- **Discovery.** All-row native FP8 e4m3 with the per-tile `lse` estimator, using the frozen Gate 1.11 single-launch
  kernel.
- **Unified.** The same arm name, selector, estimator, discovery, cap and floor are used for LLaDA2.2-mini and
  DiffusionGemma-26B-A4B.
- **Implementation.** `select_l2mr` is a new Triton tail (`_l2mr_tail`). It reuses the Gate 1.7 normalize / rank
  kernels, Gate 1.9 `_bos_fix` and Gate 1.10 `_floor_commit`. Gate 1.10 `select_floored_r1` is used as the
  speed / semantic reference.

## Stages

| stage | outcome |
|---|---|
| 0 FP8 forensic + allocator audit | Neither FP8 refinement qualifies, so the frozen discovery is kept (`afp8`). BOS-excluded scales + exact BF16 tile 0 cut RMSE by only 1.5 % (LLaDA) / 1.3 % (DG), against a ≥ 20 % bar, and cost 1.077x discovery latency at LLaDA 32K B = 1. Per-tile scales make LLaDA RMSE **15 % worse**. FP32 accumulation is identical to WGMMA, so the error is quantization. Screened forms: {l2_unit, l2_rowmax}. |
| 1 production kernel | 171 / 171 tests: 165 on the H100 plus the 6 interpreter tests on CPU, including 103 CUDA tests, 0 recompiles on 5 unseen lengths, and one-graph LLaDA / DG refresh chains. Selector speed vs `select_floored_r1`, worst case: l2_unit 1.021x, l2_rowmax 1.014x (≤ 1.05 met). l2_rowmean is 1.216x at DG B = 256 and is excluded. |
| 2 screen (pre-registered `screen_plan.json`) | Results in the next table. No arm met all four bars. The one pre-logged refinement (`l2x:2:dm=lse:fl=1`) scored 89.49 on 32K-95 against the 89.5 bar and stopped. Frozen winner `l2x:2:dm=lse`, route `best_complete_no_arm_meets_all_bars`. |
| 3 full verification | 4 / 10 cells pass their thresholds (Stage 3 tables below). |
| 4 latency + E2E | Own-mask attention and batched E2E, reported below. |
| 5 release / receipts | Release verified. The reviewed privacy scan passes (see Hygiene). Receipts in every stage. Mechanical `go_no_go.json`. |

**Stage 2 screen**

| arm | 32K-95 (bar 89.5) | 4K-97 (bar 72.0) | GW-256 (bar 45.0) | HE-50 (bar 80.0) |
|---|---|---|---|---|
| `l2x:2:dm=lse` | **89.87** | 67.82 | 39.52 | **80.49** |
| `l2u:2:dm=amax` | **89.87** | 60.79 | 25.80 | **81.10** |
| `l2x:2:dm=amax` | 88.33 | – | – | – |
| `l2u:2:dm=lse` | 87.95 | – | – | – |
| Gate 1.11B f1-lse, for reference | 84.10 | 72.56 | 46.38 | 79.27 |

## D-043 criteria (`go_no_go.json`)

| criterion | result |
|---|---|
| 1. Unified arm, clean kernels, discovery ≥ 1.4x exact | **pass**: one arm on both models; 171 / 171 tests; FP8-lse discovery 1.42-2.39x exact on gated LLaDA 32K / 128K states and 1.74-2.05x on DG; selector ≤ 1.05x; hygiene clean |
| 2. Lossless headline accuracy (group 2) | **fail**: 3 / 7 cells pass |
| 3. Extreme sparsity (group 3) | **fail**: 1 / 3 cells pass |
| 4. Attention vs dense and vs EM@2B | **fail**: DG GW-256 B = 1 is 1.266x dense (f1-lse 1.246x); EM@2B target 0.88 missed on DG 128K stress (0.914) and GW-64 (0.887) |
| 5. Batched E2E | **fail**: at 95 %, 8x64K is 1.214 (≥ 1.15 met) but 4x128K is 1.244 (≥ 1.25 missed by 0.006); at 90 %, 4x128K is 1.062 and 8x64K 1.136 (both > 1.0) |

**Stage 3 accuracy.** The winner's paired difference is against the Gate 1.11B f1-lse arm on the same items, with a
10,000-draw stratified bootstrap (95 % CI).

| cell (regime) | winner | threshold | pass | vs f1-lse | vs other matched control |
|---|---|---|---|---|---|
| LLaDA 32K-90 (A) | 88.33 | 89.5 | no | n/a | all-kept FA4 90.26: −1.92 [−4.62, +0.77] |
| LLaDA 32K-95 (A) | 89.87 | 89.0 | yes | +5.77 [0.00, +11.54] | Sub-EM@B_lat = 52 (89.10): +0.77 [−0.77, +2.31], ≥ 0 met |
| LLaDA 4K-95 (A) | 76.44 | 79.5 | no | +0.03 [−3.62, +3.69] | Sub-EM@B (72.00): +4.44 [−0.05, +9.05], CI lower bound > 0 not met |
| LLaDA HE-35 (A) | 81.71 | 82.5 | no | n/a | Sub-EM@B (78.05): +3.66 [−2.44, +9.76] |
| LLaDA HE-50 (A) | 80.49 | 79.5 | threshold yes; cell no | +1.22 [−4.27, +6.71] | Sub-EM@B (75.00): +5.49 [−1.83, +12.80], CI lower bound > 0 not met. Beats all 5 SOTA rows (best: BLASST-CTI 78.05). Skip band met. |
| DG HE-50 (A) | 96.95 | 94.5 | yes | −0.61 [−3.66, +1.83] | dense 94.51: +2.44 [−1.22, +6.10] |
| DG GW-256 (A) | 39.52 | 44.0 | no | −6.86 [−27.27, +13.44] | dense 53.05: −13.52 [−40.15, +12.96] |
| LLaDA 32K-97 (B) | 87.95 | 87.5 | yes | +4.23 [−0.38, +8.85] | Gate 1.9 exact-r1: −1.15 [−3.08, +0.77] |
| LLaDA 4K-97 (B) | 67.82 | 71.5 | no | **−4.74 [−9.22, −0.41]** | Sub-EM@B (50.38): +17.44 [+11.03, +23.91] |
| DG GW-64 (B) | 36.91 | 42.0 | no | −6.18 [−26.14, +13.91] | Sub-EM@B_lat = 96 (39.68): −2.77 [−32.68, +27.15], ≥ 0 not met |

**Metrics per cell** (`stage3_matrix.csv`). S is the generation time and W the request time, per request.

| cell | GLOBAL skip | overall skip | N | N/C | T | S/N (s) | S (s) | W (s) |
|---|---|---|---|---|---|---|---|---|
| LLaDA 32K-90 | 0.899 | n/a | 8.27 | 4.22 | 29.6 | 1.028 | 8.50 | 8.56 |
| LLaDA 32K-95 | 0.949 | n/a | 7.88 | 4.10 | 29.2 | 1.077 | 8.49 | 8.55 |
| LLaDA 32K-97 | 0.969 | n/a | 7.27 | 3.78 | 28.7 | 1.195 | 8.69 | 8.75 |
| LLaDA HE-50 | 0.459 | n/a | 30.4 | 3.55 | 243 | 0.145 | 4.40 | 4.40 |
| DG HE-50 | 0.467 | 0.104 (LOCAL 0) | 50.0 | 8.15 | 1189 | 0.029 | 1.47 | 1.50 |
| DG GW-256 | 0.712 | 0.641 | 1137 | 13.8 | 20727 | 0.034 | 38.5 | 40.1 |
| DG GW-64 | 0.924 | 0.832 | 1217 | 15.2 | 20096 | 0.028 | 34.1 | 35.7 |

- The 4K cells ran in screen mode, which has no clean-timing replay. Their timing columns are instrumented and are
  not used for speed claims.
- S/N is an amortized per-step cost.
- Speed claims rest only on the separate synchronized kernel / attention-module (`real_mask_latency_pareto.csv`) and
  E2E (`batched_serving_probe.csv`) measurements.

**Attention module** (own masks, ratio to dense, with the ratio to EM@2B in brackets):

| state | B = 1 | B = 4 | B = 8 |
|---|---|---|---|
| LLaDA 32K-95 | 0.785 | 0.593 [0.809] | 0.550 [0.767] |
| LLaDA 128K-95 | 0.757 | 0.510 [0.662] | 0.461 [0.594] |
| DG GW-64 | 0.462 [0.887] | | |
| DG GW-256 | 1.266 [0.821] | | |
| DG 128K stress | 0.312 [0.914] | | |

f1-lse is within ±0.02 of every value.

## What we learned

1. **The convex L2 objective improves the proxy but does not preserve accuracy where it matters.** Stage 0 on 105
   RULER4K refresh events (5 items; 535 events in all) predicted gains at 4K-97: E2 0.90x and needle recall
   0.71 → 0.82. The full 130-item cohort lost 4.74 points
   [−9.22, −0.41] against f1-lse at identical budget geometry (B = 1, cap 3, floor 0 for both).
2. **DG GraphWalks failure mode.**
   - At B = 256, on gw-640 and gw-648, f1-lse finishes correctly in under 3K tokens, while both L2 arms run away to
     the 32,768-token cap.
   - At-cap counts at GW-256: l2x-lse 5 / 15, l2u-amax 5 / 15, f1-lse 1 / 15.
   - This was the only cell where Stage 0 flagged the L2 forms as worse (E2 1.03x at B = 256).
   - At GW-64 the at-cap count is equal (4 / 15 for both). The GW-64 loss (−6.18 vs f1-lse) is therefore not
     explained by runaways.
   - With n = 15 the GW CIs are wide.
3. **Where L2-MR helps: LLaDA RULER32K.** 32K-95: +5.77 vs f1-lse; 32K-97: +4.23, the first pass of the 32K-97
   threshold. HE-50 passes its threshold and beats all 5 SOTA rows, but not the Sub-EM@B CI requirement (+5.49 [−1.83, +12.80]). These are exposed development cells only.
4. **`amax` vs `lse`.** No consistent winner (w1: amax helped l2u and hurt l2x). `l2u:2:dm=amax` collapsed on GW-256
   (25.80). `lse` remains the default.
5. **FP8 discovery is not the bottleneck to fix with scale tricks.** Both refinements are far from the 20 % RMSE bar,
   and FP32 accumulation changes nothing.

## Deviations and labels (details in `exploration_log.md`)

- **DG HumanEval Stage 0 capture failed** at the inherited post-generation verifier: screen mode writes no clean
  files. It is labeled `partial` (4 of 5 requests' snapshots). Stage 0 used them; the failed job is in
  `queue/failed/`.
- **Pre-registered amendments** (all made before any accuracy or Stage 0 result):
  - The Stage 0 L2 rule requires the Stage 1 selector bound.
  - The kernel-test count includes the 6 CPU-interpreter tests that are skipped on the H100 by design.
  - Non-finite Stage 0 aggregates are nulled; there were none.
- **Disclosure on the amax rule.** It compares amax only to its same-form lse partner where that partner ran. It was
  not exercised, because no amax arm became the winner.
- **Reuse:**
  - 4 Stage 3 cells are the frozen arm's Stage 2 leaves: deterministic replay, same arm, panel, mode and masks.
  - The Sub-EM@B (HE-50, 4K-95, 4K-97) and GW-64 Sub-EM@B_lat = 96 leaves come from Gate 1.11B: same kernel,
    discovery and budget.
  - The 32K-95 B_lat was 52, not 65, so a fresh Sub-EM@52 was run.
- **Stage 0 private Q/K snapshots** (3.7 GB) were deleted after the Stage 2 freeze. Their hashes are kept in
  `capture_receipt.json`.
- **Privacy.** The Gate 1.7 field-name scan flags `stage0_decision.json` only because the pre-registered rule
  descriptions sit under a key named `text`. A mechanical reviewed exception (value must equal the source constant)
  is recorded next to the raw result. The study-wide reviewed scan passes, and every `private/` directory is 0700.

## Next

- **Do not lock L2-MR.** Keep Gate 2 sealed.
- If a further allocator is tried, it should keep L2-MR's LLaDA-32K gain without the GW runaway and 4K-97 loss. A
  model- or regime-scoped hybrid with f1 is one option. It would be a new, separately pre-registered arm, because
  this split is suggested only by exposed cells.
- A sharper, cheaper pre-screen would be the runaway rate (T at the cap) on DG GW. Stage 0's E2 proxy did not predict
  accuracy.

Files in this directory:

- `go_no_go.json`
- `paired_comparisons.json`
- `stage3_matrix.csv`
- `sota_table.csv`
- `real_mask_latency_pareto.csv`
- `batched_serving_probe.csv`
- `hygiene.json`
- `privacy_scan.json`
- `gpu_release_verification.json`
- `exploration_log.md`
- `report_plan.json`
