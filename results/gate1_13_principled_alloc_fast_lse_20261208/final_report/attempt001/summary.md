# Gate 1.13: principled zero-floor allocation + fast lse (D-045). **Verdict: NO-GO.** Gate 2 is still sealed.

Date 2026-12-08. Source base `e182b410` (branch `multi-models`). The Gate 1.13 code is uncommitted:
`experiments/gate1_13_*.py` and `tests/test_gate1_13_*.py`. Prior gate files and `Global_Supervisor/` were imported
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

No sealed Gate 2 reserve and no third model was touched. `amax` was not used by any Gate 1.13 arm; it appears only
as a frozen historical reference row.

**H100 use.** One persistent lease on GPU-1ef41b0c (EXCLUSIVE_PROCESS + private MPS owner) ran 17:34:05 → 22:08:08
UTC, **4.568 GPU-h**. The release was verified: compute mode Default (restored), 0 MiB, 0 compute clients, 0 ECC errors
(volatile and aggregate), under the 12.0 h cap; the 11.5 h worker cutoff was never approached. An independent
`nvidia-smi` check after release agrees. The single-worker queue ran 44 jobs (45 runs: 44 exit 0, 1 failure, labeled
below). It was drained with `queue/STOP`; no process was signalled. Records: `gpu_release_verification.json`,
`../../queue/queue.log`.

## Method frozen: `geo:2:disc=fast`

- **Selector (`r1_geo_row`, R1-Geo, β = 1/2).** Each optional tile's score is max over rows i of
  R_{i,r} / R0_i^{1/2}, where R_{i,r} = 1 − mand_i − Σ_{m<r} p_{i,m} is the Gate 1.9 residual and R0_i = 1 − mand_i.
  The score is monotone in rank, so the selection is prefix-closed with no cummin. Global top-K commit with cap 2B,
  **zero floor**, exact BOS fix, ε = 0, no query subsampling.
- **Discovery.** All-row native FP8 e4m3, single launch, per-tile `lse` with the adopted fast-lse kernel (split 0:
  `lg2.approx.ftz.f32`, SFU `ex2`, lse-specific launch table). Numerically identical to the `e4fdf1e8` `lse` on all 485
  analyzed real Stage 0 events (max |error| 0.0).
- **Unified.** One arm name, form, discovery, cap and floor for LLaDA2.2-mini and DiffusionGemma-26B-A4B
  (`winner_leaf_arms = [geo:2:disc=fast]` across all 10 cells).
- **Implementation.** `select_principled` is a new Triton tail (`_principled_tail`, 7 modes) on the Gate 1.7
  normalize / rank kernels, Gate 1.9 `_bos_fix` and Gate 1.10 `_floor_commit`; Gate 1.10 `select_floored_r1` is the
  speed / semantic reference.
- **Freeze route.** `no_arm_meets_all_bars`: no Stage 2 arm met all four bars; `geo` was the best arm that completed
  all four cells, so the pre-registered rule froze it (first-principles, zero floor, zero cummin).

## Stages

| stage | outcome |
|---|---|
| 0 forensic | 4 captures (LLaDA 32K-95 / 4K-97 / HE-50, DG GW-45K B = 256; 490 events captured, 485 analyzed). Pre-registered selector-bound eligibility removed `r1_geo_unit` and both `*_wrow` forms (> 1.05x); Stage 2 arms `geo`, `rl1`, `rl2` (+ `gf` probe). R1-Rel did not replace a Renorm form. |
| 1 kernels | 309 / 309 H100 tests + 34 / 34 interpreter tests (173 CUDA; 0 recompiles on 5 unseen lengths; 16 one-graph LLaDA / DG refresh chains). PTX audit 224 / 224 configs, 0 spills. Fast lse adopted (geomean 1.120x). |
| 2 screen | Pre-registered `screen_plan.json`. No arm met all four bars (table below). Refinement skipped (miss not narrow). |
| 3 full verification | 5 / 10 cells pass every check (tables below). |
| 4 latency + E2E | Criteria 4 and 5 pass. |
| 5 release / receipts | Release verified, privacy 0 findings with no exceptions, receipts in every stage, mechanical `go_no_go.json`. |

### Stage 0 (fp8_lse, PRIMARY metrics; lower is better except needle recall)

| metric | r1_geo_row | r1_geo_unit | rn_l1_unit | rn_l1_wrow | rn_l2_unit | rn_l2_wrow | r1_rel_01 | r1_gf_005 | r1_fl0 | f1_flq | l2_rowmax |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4K-97 Rmax | 0.784 | 0.787 | 0.784 | 0.793 | 0.778 | 0.779 | 0.816 | 0.776 | 0.776 | 0.776 | 0.817 |
| 4K-97 Dsum | 41.72 | 41.99 | 41.29 | 39.75 | 41.67 | 40.37 | 47.44 | 41.90 | 41.90 | 41.90 | 70.72 |
| GW-64 Dsum | 80.91 | 80.86 | 80.35 | 71.31 | 79.50 | 71.37 | 82.21 | 79.96 | 81.40 | 79.99 | 93.71 |
| GW-256 Dsum | 19.62 | 19.55 | 19.83 | 17.94 | 19.48 | 17.87 | 19.99 | 19.47 | 19.47 | 19.49 | 20.45 |
| GW-256 zero_active | 5.5e-4 | 2.7e-4 | 0 | 0 | 0 | 0 | 0 | 0 | 8.7e-3 | 0 | 0 |
| GW-256 max_rel_erasure | 0.507 | 0.500 | 0.627 | 0.584 | 0.603 | 0.569 | 0.452 | 0.533 | 0.611 | 0.534 | 0.660 |
| 32K-95 waste_below_005 | 0.045 | 0.042 | 0.070 | 0.074 | 0.046 | 0.050 | 0.129 | 0.037 | 0.036 | 0.052 | 0.053 |
| 32K-97 waste_below_005 | 0.026 | 0.022 | 0.049 | 0.050 | 0.028 | 0.030 | 0.110 | 0.018 | 0.017 | 0.026 | 0.032 |
| 32K-95 needle_recall | 0.9993 | 0.9993 | 1 | 0.9985 | 1 | 0.9985 | 0.980 | 1 | 0.988 | 1 | 1 |

Head-to-heads (1 % relative margin): R1-Geo unit 4 – row 0, Renorm-L1 wrow 4 – unit 3, Renorm-L2 wrow 4 – unit 2. The
amendment written after the Stage 1B bench and before any Stage 0 result requires every candidate to satisfy the D-045
criterion-1 selector bound (≤ 1.05x `select_floored_r1` on every Stage 1B state): `r1_geo_unit` (1.056x),
`renorm_l1_wrow` (1.125x), `renorm_l2_wrow` (1.126x) and `r1_rel_*` (1.131x) are ineligible. The `*_wrow` forms are
also non-monotone in rank (46 % adjacent-rank violations).

### Stage 1

- **Kernel tests** (`stage1_kernels/attempt001/kernel_tests.txt`): 309 passed on the H100 (173 CUDA: select_principled
  parity vs FP64 references for 7 forms x 6 geometries x BOS, DG phantom parity, fast lse vs reference and vs the
  frozen kernel, launch-config invariance, zero recompiles on 5 unseen lengths, 8 LLaDA + 8 DG one-graph refresh
  chains). The 34 TRITON_INTERPRET tests pass on CPU in the pinned env. Run 1 had one infeasible test launch config
  (DG tpi 2 x 3 stages needs 263 KB shared memory > 227 KB); the config was replaced and run 1 is retained
  (`kernel_tests_run1_failed*`).
- **PTX audit** (sm_90a, ptxas -v): 224 / 224 configs compile, 0 spill bytes; `lg2.approx.ftz.f32` on every optional
  tile for all fast variants; `fma.rn.f32` on every polynomial variant; the frozen `lse` uses 4 `__nv_log2f` call sites, which the fast kernels keep only in the mandatory (bitwise) tile program;
  the principled tail has 2 scans (the inherited R1 cumsum) and no cummin.
- **Fast lse** (`fast_lse_bench.json`, `fast_lse_adoption.json`): the FMA-polynomial `exp2` is *slower* than the SFU
  on H100 here (all-polynomial 0.56–0.98x). The gain is from `lg2.approx` plus an lse-specific launch table: split 0
  geomean **1.120x** over the `e4fdf1e8` lse (per state 1.026–1.281x; slowest-state ratio 0.975 ≤ 1.02), max error
  3.8e-6 nat (random) / 0.0 (real events). Adopted under the pre-registered rule. Own-mask Stage 4 states: 1.02x (4K)
  to 1.28x (32K B = 8). Parity on the frozen winner: 4K-97 71.79 vs 71.79, **130 / 130 identical output hashes**.
- **Selector bench** (`selector_bench.json`, worst over 12 states vs `select_floored_r1`): `renorm_l1_unit` 1.007,
  `renorm_l2_unit` 1.006, `r1_gf_005` 1.004, `r1_geo_row` 1.046, `r1_geo_unit` 1.056, `*_wrow` 1.125, `r1_rel_01`
  1.131 (`l2_rowmax` 1.221). The Stage 1B 1.03x target holds only for the unit Renorm forms and `gf`.

### Stage 2 screen

| arm | 4K-97 (bar 71.5) | 32K-95 (bar 89.0) | GW-256 (bar 44.0, ≤ 2/15 runaways) | HE-50 (bar 79.5) |
|---|---|---|---|---|
| `geo:2:disc=fast` | **71.79** | **89.10** | 33.07 (5 / 15) | **81.71** |
| `rl2:2:disc=fast` | **73.09** | 86.79 | – | – |
| `gf:2:disc=fast` (probe) | **72.56** | 87.56 | – | – |
| `rl1:2:disc=fast` | 70.49 | 86.41 | – | – |
| Gate 1.11B f1-lse, for reference | 72.56 | 84.10 | 46.38 | 79.27 |

Survival at W2 is the bar, so only `geo` reached W3 and W4 (W4 filled mechanically, flagged). Refinement: `geo` misses
one bar by 10.93 pp with 5 / 15 runaways (narrow = ≤ 3 pp and ≤ 3 / 15), so no pre-logged point applies.

## Stage 3: 10 cells (winner `geo:2:disc=fast`)

| cell | mode | n | accuracy | bar | pass | skip | N/C | T | S/N (s) | W (s) | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LLaDA 32K-90 | full | 26 | 89.49 | 89.0 | yes | 0.899 | 3.94 | 29.2 | 1.145 | 8.74 | |
| LLaDA 32K-95 | full | 26 | 89.10 | 89.0 | yes | 0.949 | 3.82 | 29.1 | 1.188 | 8.78 | Sub-EM@B_lat (n = 78) 89.10, diff 0.00 |
| LLaDA 4K-95 | screen | 130 | 75.90 | 78.0 | **no** | 0.950 | 3.98 | 44.4 | 0.236 | 2.29 | vs Sub-EM@B +3.90 [−0.69, +8.63] (CI not > 0) |
| LLaDA HE-35 | full | 164 | 79.88 | 82.0 | **no** | 0.283 | 3.37 | 244.0 | 0.143 | 4.17 | Sub-EM@B 78.05 |
| LLaDA HE-50 | full | 164 | 81.71 | 79.5 | yes | 0.457 | 3.45 | 242.1 | 0.148 | 4.36 | vs Sub-EM@B +6.71 [0.00, +13.41]; beats the 5 SOTA rows |
| DG HE-50 | full | 164 | 95.73 | 94.5 | yes | 0.470 | 8.34 | 1185 | 0.029 | 1.53 | |
| DG GW-256 | full | 15 | 33.07 | 44.0 | **no** | 0.723 | 18.67 | 20952 | 0.032 | 51.07 | 5 / 15 runaways (bar ≤ 2) |
| LLaDA 32K-97 | full | 26 | 87.18 | 87.5 | **no** | 0.969 | 3.90 | 29.1 | 1.144 | 8.64 | |
| LLaDA 4K-97 | screen | 130 | 71.79 | 71.5 | yes | 0.967 | 4.77 | 43.0 | 0.218 | 2.52 | vs Sub-EM@B +21.41 [+14.97, +27.90]; beats the SOTA rows |
| DG GW-64 | full | 15 | 43.02 | 42.0 | yes | 0.923 | 10.17 | 19608 | 0.030 | 25.77 | 4 / 15 runaways; Sub-EM@B_lat (n = 96) 39.74 (5 / 15), +3.29; EM@B 13.13 |

Skip is the GLOBAL-layer physical skip. On DG the LOCAL layers stay dense (LOCAL skip 0); the overall DG skip over all
layers is 0.110 (HE-50), 0.654 (GW-256) and 0.830 (GW-64). Accuracy: RULER equal-task score, HumanEval pass@1, GW mean
F1 (official scorers).

**Paired differences, winner − reference** (10,000-draw paired stratified bootstrap, seed 1729; RULER strata =
task):

| cell | vs Gate 1.11B f1-lse | vs Gate 1.12 l2x-lse | vs Gate 1.11 f1-amax | vs EM@2B |
|---|---|---|---|---|
| 32K-95 | +5.00 [−0.77, +10.77] | −0.77 [−1.54, 0.00] | 0.00 [−0.77, +0.77] | −1.15 [−1.54, −0.77] |
| 32K-97 | +3.46 [−0.77, +7.69] | −0.77 [−1.54, 0.00] | +1.54 [−3.08, +6.15] | −0.38 [−2.31, +1.54] |
| 4K-95 | −0.51 [−3.78, +2.76] | −0.54 [−4.04, +2.74] | −4.35 [−7.69, −1.26] | −4.38 [−7.59, −1.53] |
| 4K-97 | −0.77 [−4.71, +3.23] | **+3.97 [+0.21, +7.97]** | +2.22 [−1.15, +5.79] | −0.68 [−5.67, +4.21] |
| HE-50 | +2.44 [−3.05, +7.93] | +1.22 [−3.66, +6.10] | +3.05 [−2.44, +8.54] | +0.61 [−4.27, +6.10] |
| DG HE-50 | −1.83 [−4.88, +0.61] | −1.22 [−4.88, +2.44] | +0.61 [−2.44, +3.66] | +1.22 [−2.44, +4.88] |
| GW-256 | −13.31 [−39.52, +12.90] | −6.45 [−33.30, +20.34] | −6.29 [−19.46, +0.53] | −14.38 [−45.90, +17.14] |
| GW-64 | −0.07 [−26.43, +26.49] | +6.12 [−14.39, +26.82] | −2.90 [−32.61, +26.85] | −5.09 [−27.79, +16.73] |

Nonsignificance is not noninferiority; the DG GW cells (n = 15) are far too small to separate arms.

## Stage 4: latency and E2E

**Own-mask attention latency / dense** (`real_mask_latency_pareto.csv`, CIs in `go_no_go.json`):

| state | B = 1 | B = 4 | B = 8 | EM@2B (B = 1 / 4 / 8) |
|---|---|---|---|---|
| LLaDA 32K-95 | 0.803 | 0.635 | 0.523 | 0.692 / 0.752 / 0.717 |
| LLaDA 128K-95 (stress) | 0.777 | 0.527 | 0.475 | 0.854 / 0.771 / 0.786 |
| LLaDA 32K-90 | 1.013 | 0.850 | 0.727 | 0.851 / 0.947 / 0.953 |
| LLaDA 128K-90 (stress) | 1.395 | 0.873 | 0.753 | 1.059 / 1.029 / 1.075 |
| LLaDA 4K-95 | 0.927 | – | – | 0.612 |
| DG GW-45K B = 64 | 0.446 | | | 0.522 |
| DG GW-45K B = 256 | 1.081 | | | 1.536 |
| DG 128K (stress) | 0.284 | | | 0.343 |

Winner / EM@2B on the criterion-4 states: 0.604–0.855 (target 0.88 met everywhere). Discovery (fast lse) vs exact:
LLaDA 32K 1.65 / 2.02 / 2.25, 128K 2.23 / 2.48 / 2.58 (B = 1 / 4 / 8); DG 45K 1.81, 128K 2.26 (at 4K, B = 1 it is
slower than exact, 0.79x; not a criterion-1 state). Own-mask selector bench (`r1_geo_row` / `select_floored_r1`):
0.966–**1.063** (worst: LLaDA 128K-95 B = 4).

**Batched E2E** (20-layer CUDA-graphed LLaDA2.2-mini decode step, `batched_serving_probe.csv`):

| skip | 1x32K | 4x32K | 8x32K | 4x64K | 8x64K | 1x128K | 4x128K |
|---|---|---|---|---|---|---|---|
| 95 % method | 1.025 | 1.053 | 1.109 | 1.142 | **1.225** | 1.082 | **1.291** |
| 95 % EM@2B | 1.036 | 1.039 | 1.063 | 1.100 | 1.106 | 1.064 | 1.153 |
| 90 % method | 0.989 | 1.014 | 1.056 | 1.069 | 1.138 | 0.953 | 1.100 |

Method / EM@2B at 95 %: 8x64K 0.903 [0.898, 0.907], 4x128K 0.893 [0.888, 0.904].

## D-045 verdict (mechanical, `go_no_go.json`)

| criterion | result |
|---|---|
| 1. Unified first-principles arm, clean kernels, selector ≤ 1.05x, discovery ≥ 1.5x | **fail**: unified, first-principles, 100 % kernel tests, 0 timed captures, 0 privacy findings, discovery 1.64–2.61x; but the selector reaches **1.063x** `select_floored_r1` (Stage 4, LLaDA 128K-95 B = 4; Stage 1 measured 1.046 there) |
| 2. Regime A accuracy | **fail**: passes 32K-90 89.49, 32K-95 89.10 (Sub-EM@B_lat diff 0), HE-50 81.71 (+6.71 vs Sub-EM@B, beats SOTA), DG HE-50 95.73; fails 4K-95 75.90 (78.0; Sub-EM CI not > 0), HE-35 79.88 (82.0), GW-256 33.07 with 5 / 15 runaways |
| 3. Regime B accuracy | **fail**: passes 4K-97 71.79 (Sub-EM CI > 0, beats SOTA), GW-64 43.02 (Sub-EM@B_lat +3.29, beats EM@B); fails 32K-97 87.18 (87.5) |
| 4. Attention latency vs dense and EM@2B | **pass**: all CI_hi < 1 on LLaDA 32K-95 / 128K-95 B = 4, 8, DG 45K B = 64 and DG 128K; DG 45K B = 256 beats EM@2B (0.704) |
| 5. Batched E2E | **pass**: 95 % 8x64K 1.225x (≥ 1.18), 4x128K 1.291x (≥ 1.25), beats EM@2B; 90 % positive at 8x64K / 4x128K |

## Findings

1. **A zero floor fails on DG GW-256 again.** `geo` hits the 32,768-token cap on gw-601/616/630/631/648; f1-lse hits
   it only on gw-630 and solves gw-648 in 2,492 tokens. This repeats the Gate 1.12 L2-MR failure mode
   (5 / 15 vs 1 / 15). A monotone residual normalization (R1 / R0^{1/2}) does not keep budget on heads whose mass is
   late in long BFS traces. The `gf` floor-like probe was not tested on DG: it was pruned at W2 (87.56).
2. **The R1-Geo normalization is a LLaDA RULER gain without being lossless.** It matches f1-amax / exact R1 on 32K
   (89.10 / 89.49) and recovers +3.97 [+0.21, +7.97] over L2-MR on 4K-97, but loses −4.35 [−7.69, −1.26] to
   f1-amax on 4K-95 and misses the 32K-97 bar by 0.32.
3. **The Stage 0 forensic metrics did not rank arms usefully.** The Renorm forms led on 4K-97 Dsum / Rmax and
   zero_active, yet scored 86.4–86.8 on 32K-95 (2.3–2.7 below `geo`). Together with Gate 1.12's needle-recall proxy,
   static allocator metrics on snapshots should not drive arm selection.
4. **Fast lse is a free 1.12x discovery speedup, exactly lossless.** `lg2.approx.ftz` agrees bitwise with the
   libdevice log2 on normal inputs; the polynomial `exp2` does not pay on H100. It can be adopted independently of the
   allocator.
5. **Systems criteria are met.** Attention latency (0.604–0.855x EM@2B) and E2E (1.225x / 1.291x at 95 %) pass with the
   fast discovery. The selector is about 1.05x `select_floored_r1` at LLaDA 128K-95 B = 4: within noise of the bound,
   but over it in the pre-registered worst-state rule.

## Hygiene

- 0 timed captures / compiles in every timing receipt (`hygiene.json`); the 8 full-mode winner leaves record 0
  captures / compiles inside timed requests (the 2 screen-mode RULER4K leaves carry no clean-timing records); `FA4_LOCAL_FIX=1` and `FIX_51994=1` asserted on DG (runtime receipts); official scorers.
- Privacy (`privacy_scan.json`): 0 findings, no reviewed exceptions; a key-level scan of all 627 public JSON / JSONL
  files finds no `text` / `prompt` / `completion` / `answer` / `gold` key. All `private/` dirs are 0700, including
  `reservation/attempt001/private` after release.
- Stage 0 Q/K snapshots (20 files) were deleted after the Stage 2 freeze, each SHA-256-verified against
  `capture_receipt.json` first; per-capture `snapshot_purge_receipt.json` kept.
- Failed attempt retained: Stage 1 kernel-test run 1 (`stage1_kernels/attempt001/kernel_tests_run1_failed*`).
- The study's regenerable compile cache (`private_cache/`, 532 MB) was removed after release.

## Files

- `go_no_go.json` (verdict, criteria, CIs), `paired_comparisons.json`, `stage3_matrix.csv`, `sota_table.csv`,
  `real_mask_latency_pareto.csv`, `batched_serving_probe.csv`, `hygiene.json`, `privacy_scan.json`,
  `gpu_release_verification.json`, `report_plan.json`, `exploration_log.md`, `receipt.json`, `final_complete.json`.
- Frozen specs: `../../stage2_screen/attempt001/screen_plan.json`,
  `../../stage3_full_verify/attempt001/frozen_winner_spec.json`,
  `../../stage3_full_verify/attempt001/frozen_verification_spec.json` (frozen before Stage 2).
