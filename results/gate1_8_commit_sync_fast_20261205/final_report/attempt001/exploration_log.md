# Gate 1.8 exploration log (commit-synchronized refresh, fast kernels)

Chronological record of every Gate 1.8 experiment, including failures and negative results. Times are UTC on
2026-12-05/06; GPU hours are measured from the reservation lease start (2026-12-05T23:06:52Z) on the single
H100 (UUID GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee). Exposed development cohorts only; Gate 2 reserves sealed.
Retired methods (D-033: static omitted-tail compensation, value-dispersion ranking) were not used; every arm
keeps exact zero-copy BOS-0 only.

## Stage 1: hardware unlock (kernels, parity, latency)

### Kernels (experiments/gate1_8_kernels.py)

| Kernel | What it does | Parity / recompile evidence |
|---|---|---|
| `llada_gqa_exact_discovery` | 4:1 GQA-grouped exact tile log-mass (q loaded once per KV group, [128,128] x [128,64] MMA), `do_not_specialize` on every length-dependent scalar | FP32 < 1e-4 and legacy `_summaries` < 1e-5 at L = 3968, 4000, 33856, 33857, 131072; 0 Triton compiles across 5 unseen lengths + graph capture |
| pool / group-subset variants | same kernel over `pool_idx [HK, M]` or a KV-group subset | `torch.equal` to the gathered full result (tpp 1/3/8) |
| `dg_pool_exact_discovery` | DG paged pool discovery (Gate 1.6 kernel body, tile from the pool) | equal to grouped full |
| `fused_split_merge` + `FoldedSparse` / `SplitDenseFused` | one-launch FP32 LSE combine of FA4 split partitions with exact zero-copy BOS-0 fold; identical combine for the split-KV dense baseline | sparse: max abs vs FP32 6.0e-4 to 8.1e-4 (s = 1..8, L = 3968/33856), legacy unsplit 6.4e-4 to 1.6e-3; s = 1 bit-equal to legacy; dense < 1e-3 (s = 1..16) |

Test history: first run (job 000) 34 passed / 6 failed. All 6 failures were the strict 1-ulp
comparison of the s >= 2 folded consumer against the *unsplit* legacy path; the FP32 check passed. Split
partitions round BF16 partial outputs before the merge (double rounding), so the strict ulp bound is not the
right criterion. The test was re-gated on the handoff criterion (max abs vs FP32 < 1e-3, and no worse than
2x the legacy error), keeping the 1-ulp check for s = 1. Rerun (job 013): 40 passed.

### Real-mask latency, first pass (stage1_kernels_latency/attempt001/latency_llada, latency_dg)

Gate 1.7 Stage 1 recorded Wave maps, CUDA graphs, randomized interleaved rounds (20 x 10), medians,
0 timed captures/compiles. The fused split-KV dense baseline is much faster than Gate 1.7's fold:
22.9 us (4K) vs 36.4 us, and 51.2 us (32K95) vs 72.9 us. This raises the bar.

Amortized per-call attention cost / fused dense (B = 1):

| State | dense us | Wave r4 (no rc2) | W1 (rc2 full) | carry-c2 | rc2-pool 4B | EM@B |
|---|---|---|---|---|---|---|
| RULER4K 97 | 22.9 | 0.81 | 1.07 | 0.95 | 1.33 | 1.44 |
| RULER32K 95 | 51.2 | 0.83 | 1.19 | 1.03 | 1.21 | 1.24 |
| 128K stress | 118.5 | 0.89 | 1.30 | 1.11 | 1.27 | 0.95 |
| RULER32K 95, B = 8 | 202.8 | 0.66 | 0.98 | 0.83 | 0.83 | 0.88 |
| DG GW-45K B=64 | 1241.8 | 0.42 | 0.47 | 0.42 | 0.45 (8B: 0.48) | 0.39 |
| DG 128K stress | 3679.6 | 0.33 | 0.38 | 0.33 | 0.35 | 0.26 |

Component breakdown at RULER32K95 B = 1: held sparse call 16.3 us (0.32x dense); full refresh 73.3 us =
discovery 36 + Wave select 24 + fold pack 4 (+ serialization). Diagnosis:

* The held path already wins; the refresh is the bottleneck because rc2 makes refresh frequent
  (f = 0.54 to 0.61 of calls).
* Wave select is a 6 to 7 launch chain (init, normalize, rank, torch.topk, prefix, scatter) at about 3 us per
  launch even under graph replay: 19 us at 4K, 24 us at 32K, 57 us at 128K, nearly independent of the work.
* Discovery is 3.5x its K-read roofline at B = 1 and 2.8x at B = 8 (dense FA4 is about 1.2x there), so
  discovery at B = 8 costs more than dense (234 vs 203 us).
* Pool construction at c = 1 (`group_pool` in torch) adds about 26 us, which cancels the cheaper c = 2 pool
  refresh. rc2-pool is not a latency win as built.
* The Exact Mass refresh used the Gate 1 torch `Selector` (49 to 72 us). An equally optimized EM selector
  is required for a fair same-kernel comparison.

Even ideal kernels would need fewer refreshes or about a 2x cheaper refresh to reach <= 0.70x at LLaDA B = 1.

### Kernel v2 (fused selection, multi-tile discovery)

* `select_fused` = legacy `_normalize_v2` + one fused `_select_tail` launch (rank keys, descending `tl.sort`,
  per-row prefix replayed in the legacy [BC, 4] row blocks, scatter). The max-over-rows score is
  order-independent, so keys and keep maps are bit identical to `wave_select_v2`. Interpreter check on CPU
  (Triton 3.7.1): 24/24 equal to `cpu_wave_select` / the Exact Mass reference. A fixed-count mode gives Exact
  Mass the same two-launch selector.
* `_llada_gqa_discovery_multi`: TPI in {2, 4} tiles per MMA ([128, TPI*64] logits) to raise memory-level
  parallelism.
* CUDA tests and the launch-space tuning (`gate1_8_tune.py`) are job 031 (results below).

## Stage 2A: commit-sync diagnostics (W1 audit runs; stage2_commit_sync/attempt001/stage2a_diagnostics.json)

Runs: LLaDA RULER4K97 (first 40 items, 1800 Call-2 events), RULER32K95 (26 items, 1000 events), DG GW-45K
B=64 (5 items, 2160 events). Two failed launches of the LLaDA diagnostic are retained (jobs 010 and 014,
`ModuleNotFoundError`: the inherited harness rebinds `sys.modules['experiments']` to its archived execution
snapshot, so Gate 1.8 modules imported after worker construction are not found; fixed by binding all
in-forward modules in `main()` before the harness is built, job 015).

| Quantity | LLaDA 4K97 | LLaDA 32K95 | DG GW-45K |
|---|---|---|---|
| Call-1 support recall of the Call-2 Wave keep | 0.725 | 0.660 | 0.350 |
| Call-1 support mass on Call-2 rows (mean / worst-row) | 0.688 / 0.073 | 0.915 / 0.479 | 0.435 / 0.060 |
| Fresh Call-2 Wave retained mass (mean) | 0.727 | 0.922 | 0.487 |
| Pool 4B: size (share of optional), tile recall | 12 (0.22, floor), 0.995 | 99 (0.20), 0.849 | 256 (0.28), 0.578 |
| Pool 4B: pool-Wave retained mass vs full | 0.718 vs 0.727 | 0.911 vs 0.922 | 0.376 vs 0.487 |
| Pool 8B: tile recall; pool-Wave mass vs full | (floor) | 0.958; 0.918 vs 0.922 | 0.795; 0.431 vs 0.487 |
| Drift: within-event CV; top-quarter head share (uniform 0.25) | 0.27; 0.34 | 0.28; 0.34 | 0.14; 0.29 |
| Drift: most-drifted KV group identical across events of a layer | 0.81 | 0.79 | 0.85 |
| Carry (previous canvas + new tiles): tiles / fresh Call-1 keep; coverage; carried mass vs fresh | 2.14; 0.80; 0.773 vs 0.654 | 1.30; 0.56; 0.915 vs 0.920 | 1.27; 0.27; 0.418 vs 0.486 |

Reading:

* **rc2-pool.** Near lossless on LLaDA (pool 8B: 0.918 vs 0.922 at 32K; the 4K pool sits at its 12-tile
  floor), clearly lossy on DiffusionGemma (DG support moves between Call 1 and Call 2: recall 0.35).
  A single cross-model pool rule would cost DG accuracy.
* **rc2-drift.** Weak signal. Drift is only mildly concentrated (top quarter of heads holds 0.34 of the
  drift vs 0.25 uniform; DG 0.29), and the most-drifted group is the same in about 80 percent of a layer's
  events. That points to a persistent per-group query-scale effect rather than an event signal, so drift
  ranking approximates a fixed half of the KV groups. Deprioritized; not screened.
* **carry-c2.** Moderate on LLaDA (0.80 / 0.56 coverage, at 1.3 to 2.1x tiles), poor on DG (0.27).

## Stage 2B: screens

**Winner rule, written 2026-12-05T23:31Z before any Stage 2B accuracy was inspected (only the W1 control
had finished).** Candidates are W1 (rc2 full) and its commit-sync variants (rc2-pool M, carry-c2, cap 1.5B).
A variant replaces W1 only if:
(1) on both RULER4K97 (n = 130) and RULER32K95 (n = 26) its equal-task accuracy is no more than 1.0 point
below the matched W1 control;
(2) its amortized latency under the v2 kernels is lower than W1's at B = 1 and at batched B = 8; and
(3) it is not contradicted on DiffusionGemma, meaning its Stage 2A DG retained mass is within 0.02 of full
Call-2 Wave. A variant failing (3) needs a DG GW-45K screen before it can be frozen.
Otherwise W1's rule is frozen on the Gate 1.8 v2 kernels. Knobs stay at <= 2 (eps from the frozen per-panel
rule or the non-transductive calibration, cap = 2B).


(pending: RULER4K97 n = 130, job 030; RULER32K95 n = 26, job 032)
### Results (audit passes, paired stratified bootstrap 10,000 draws, seed 1729; diff vs the matched W1 control)

Gate 1.8 W1 control (new GQA discovery, Gate 1.8 policy, legacy Wave select): RULER4K97 73.14 and RULER32K95
89.87. On RULER4K97, 130/130 output hashes and kept-tile counts are identical to the Gate 1.7 W1 full-mode
cell, so the Gate 1.8 runtime reproduces W1 exactly.

| Arm | RULER4K97 (n = 130) | N/C ratio | RULER32K95 (n = 26) | N/C ratio | Outcome |
|---|---|---|---|---|---|
| W1 control (rc2 full, cap 2B) | 73.14 | 1 | 89.87 | 1 | reference |
| rc2-pool 4B | 71.90, -1.24 [-4.99, +2.45] | 1.000 | not run (dominated by 8B in 2A) | | fails 4K bar |
| rc2-pool 8B | = pool 4B at the 12-tile floor | | 89.49, -0.38 [-0.77, +0.00] | 0.960 | fails 4K bar |
| carry-c2 | 70.67, -2.47 [-6.86, +1.54] | 1.081 | 89.49, -0.38 [-0.77, +0.00] | 1.010 | fails 4K bar |
| cap 1.5B (rc2 full) | = W1 (cap 3 at B = 1) | | 87.95, -1.92 [-3.08, -0.77] | 0.995 | fails 32K bar |
| rc2-drift | not screened (2A: drift not event-specific) | | | | |

Reading: every commit-sync variant changes native trajectories (49 to 54 of 130 RULER4K outputs differ) and
none matches W1 on both panels. Pool 8B and carry look near-neutral at 32K, consistent with the 2A
diagnostic (Call-1 support keeps 0.915 of Call-2 mass at 32K), but lose 1.2 to 2.5 points at 4K, where the
worst rows lose most of their Call-2 mass under the Call-1 support (worst-row mass 0.073). As built,
rc2-pool also gives no latency gain (c = 1 pool construction about 26 us).

**Decision (2026-12-05T23:58Z, by the pre-registered rule):** freeze W1's rule (Wave-QK + exact BOS-0 +
rc2 full, cap 2B, eps per panel) on the Gate 1.8 kernels. This is a clean negative for the commit-sync
variants at matched accuracy.

## Stage 1 (continued): kernel v2/v3 tuning

v2 tests (job 031): 62 passed, including bit identity of `select_fused` with `wave_select_v2`
(7 tile counts x 8 seeds x 5 eps/cap settings, plus the real discovery output of each tuned state).

v2 tuning (tune_attempt001; medians, us):

| State | Stage 1 default discovery | best discovery (config) | Wave select legacy / fused | EM select legacy / fused |
|---|---|---|---|---|
| 4K (62 tiles) | 8.3 | 8.2 (tpp 1, 8 warps, 4 stages) | 19.2 / 7.4 | 47.8 / 6.1 |
| 32K (529) | 36.3 | 34.5 (tpp 8, 4 warps, 4 stages) | 23.8 / 22.6 | 68.1 / 24.9 |
| 128K (2048) | 119.1 | 116.2 (tpp 8, 8 warps, 4 stages) | 57.6 / 66.5 | 89.5 / 68.5 |
| 32K x B = 8 | 233.9 | 220.6 (tpp 16, 8 warps, 4 stages) | 33.4 / 27.9 | 96.0 / 30.3 |
| 128K x B = 4 | 445.0 | 424.1 (tpp 16, 8 warps, 2 stages) | 73.3 / 74.9 | 143.8 / 73.2 |

Negative results: multi-tile iterations (tpi 2/4) never won; launch tuning gains only 1 to 5 percent.
The fused single-program-per-unit Wave tail is no faster than legacy beyond 4K, because the serial tile loop
and sort inside one CTA replace launch overhead with latency. Diagnosis: discovery is bound by per-logit
FP32 instruction throughput. Precise `libdevice.exp` costs about 15 to 20 instructions per logit, about 139M
logits at 32K x B = 8, which alone is about 90 us of the 220 us.

v3 (job 033): exp2 discovery kernel (max on the raw dot, one FFMA + `ex2.approx` per logit, `log2` once per
row-tile, natural-log output) and a long-context selection path (parallel legacy `_rank_v2` + loop-free
sort/prefix tail, 3 launches; the 2-launch inline-rank tail for <= 256 tiles).

**Pre-committed v3 freezing rule (written before the v3 tuning output):** the exp2 discovery kernel is
frozen globally (all length buckets) iff the v3 tests pass (FP32 < 1e-4, precise < 1e-5, pool/group
equality, 0 recompiles) and its best time beats the precise kernel's best at a majority (>= 3/5) of tuned
states; otherwise the precise kernel is frozen. Per bucket, the fastest (tpp, warps, stages) of the frozen
kernel is used.

v3 results (job 033). Tests: 66 passed. exp2 discovery deviates from FP32 by <= 1.4e-6 and from the precise
kernel by <= 9.5e-7; pool/group results equal; 0 recompiles across 5 unseen lengths covering both selection
paths. Tuning (tune_attempt002, medians in us):

| State | Stage 1 default | precise best | exp2 best (config) | Wave select legacy / fused 4w / fused 8w |
|---|---|---|---|---|
| 4K | 14.0 | 8.10 | 7.57 (tpp 1, 8w, 3s) | 19.2 / 7.4 / 7.6 |
| 32K | 38.1 | 34.5 | 28.8 (tpp 4, 4w, 2s) | 23.9 / 24.8 / 20.0 |
| 128K | 120.7 | 117.6 | 96.8 (tpp 16, 4w, 2s) | 59.1 / 58.1 / 53.9 |
| 32K x B = 8 | 240.3 | 225.3 | 186.6 (tpp 16, 8w, 3s) | 34.4 / 33.7 / 28.6 |
| 128K x B = 4 | 468.6 | 443.7 | 364.2 (tpp 16, 4w, 2s) | 76.8 / 71.3 / 69.2 |

**Freeze (2026-12-06T00:00Z).** exp2 discovery wins at 5/5 states (-6 percent at 4K, -16 to -18 percent at
>= 32K), so by the pre-committed rule it is frozen globally (disc_config.json, buckets by batch x tiles).
Fused selection uses 4 warps at <= 256 tiles (inline rank) and 8 warps above (parallel rank + sorted tail).
Bit identity with `wave_select_v2` is unit-tested at 4 warps; at 8 warps the identity test runs as a Stage 3
entry receipt. Because exp2 discovery already changes log-masses at the 1e-6 level, Stage 3 is a fresh
measurement of the frozen rule on exactly the timed kernels, not a replay of Gate 1.7 outputs.

Remaining gap, stated before Stage 3: even with these kernels the LLaDA B = 1 refresh at 32K costs about
28.8 + 20 + 4.4 = 53 us against a 51 us fused dense call, and rc2 refreshes on about 61 percent of calls.
W1 is therefore expected near 0.9 to 1.0x dense at LLaDA B = 1, well short of the <= 0.55 to 0.70x target.
Wave r4 (no rc2) would be near 0.7x but loses W1's accuracy (Gate 1.7).

## Stage 3: frozen-winner full verification (stage3_full_verify/attempt001)

frozen_winner_spec.json (wave_qk_bos0_rc2_g18k = W1's rule on the Gate 1.8 v3 kernels), queued 00:00Z:
040 entry receipt tests; 041 RULER4K 97/95; 042 RULER32K 95/97; 043 B_lat (v2 latency on the Stage 3
RULER32K95 maps) + live EM@B_lat; 044 non-transductive calibration + LLaDA HumanEval 50; 045 DG GW-45K
B = 64/256 + DG HumanEval 50; 049 final real-mask latency Pareto (B = 1, 4, 8; DG 45K/128K).

Entry receipt (040): 68 passed. `select_fused` matches `wave_select_v2` on 0/2048 mismatched units at both 4
and 8 warps, so the frozen selection is bit identical to Gate 1.7's.

RULER cells (041, 042; full mode, 0 timed compiles/captures in the clean pass):

| Cell | Gate 1.8 frozen winner | Gate 1.7 W1 | Output hashes identical | skip | N/C |
|---|---|---|---|---|---|
| RULER4K 97 (n = 130) | 73.14 | 73.14 | 130/130 | 96.93 | 4.707 |
| RULER4K 95 (n = 130) | 80.36 | 80.36 | 130/130 | 95.09 | 3.774 |
| RULER32K 95 (n = 26) | 89.87 | 89.87 | 26/26 | 94.57 | 3.980 |
| RULER32K 97 (n = 26) | 86.41 | 86.41 | 26/26 | 97.32 | 3.941 |

The exp2 discovery's ~1e-6 log-mass changes altered no generated output on any RULER cell; kept-tile
totals differ in the fourth significant digit at 32K95. Accuracy is therefore exactly W1's; Gate 1.8 changes
only cost.

Failure retained (043, 00:38Z): the B_lat latency job found no recorded maps under the Stage 3 cells. In full
mode the clean replay's per-request policy reset clears the maps recorded during the audit pass, so
`--record-masks` is a no-op in full mode (screen and diagnostic runs record normally). The job's empty-budget
guard (`test != None`) also failed to catch an empty string, so the EM launch failed on `uniform:`.
Fix (0445, retry001): latency plan v2 uses Gate 1.8's own W1 maps from the Stage 2 controls (RULER4K97,
RULER32K95; same rule, outputs identical to Stage 3) and Gate 1.7 Wave maps for RULER4K95/32K97, with
refresh fractions from the Stage 3 audits; the guard rejects empty/None.

LLaDA HumanEval 50, non-transductive (044). Calibration (12 prompts from two code calibration pools, 0
overlap with the 164 eval prompts, target skip 0.50, bisection on ε): ε = 0.796875, calibration skip 0.5003.
On the eval set that ε gives 66.0% skip, not 50%: the calibration prompts do not predict the eval length
or attention-mass distribution. Pass@1 is 57.32, against 81.71 for Gate 1.7 W1 with transductive ε (47.8% skip):
−24.39 [−32.93, −15.85]; N/C 3.624 (×1.012 all-kept 3.581). The frozen rule fails the ≥80% non-transductive
HumanEval criterion. The cause is the ε transfer (skip overshoot), not the kernels: the same rule at the
transductive ε reproduces 81.71 in Gate 1.7. No post-hoc ε change was made; doing so would be transductive.

Same-kernel EM@B_lat at RULER32K95 (0445, v2 kernels, real Stage 2 maps, Stage 3 refresh histogram):

| Arm (B = 1) | amortized µs | vs fused SplitDense | held µs | refresh µs × f |
|---|---|---|---|---|
| fused SplitDense (16 splits) | 50.51 | 1.000 | | |
| W1 rc2 (frozen winner) | 47.27 | 0.936 | 16.21 | 51.08 × 0.608 |
| Wave r4 (no rc2) | 34.43 | 0.682 | 16.21 | 51.08 × 0.357 |
| EM@26 = B | 32.36 | 0.641 | 15.48 | 47.37 × 0.357 |
| EM@52 = 2B | 35.63 | 0.705 | 18.70 | 47.49 × 0.357 |
| EM@78 = 3B (grid max) | 38.80 | 0.768 | 21.81 | 47.56 × 0.357 |

The refresh (exp2 discovery 29 µs + fused select 20 µs + pack) costs about one dense call, so W1's extra
Call-2 refresh dominates its cost. Every EM budget on the grid, up to 3B, is cheaper than W1; B_lat is
therefore ≥ 78 and the grid maximum is used. That is a conservative choice that favours W1.
Live EM@78 (full mode, 0 timed compiles): 86.79, 84.4% skip, N/C 3.961. W1 − EM@78 = +3.08 [+0.00, +6.15],
N/C ×1.005. W1 is ahead on the point estimate, but the interval touches 0 at n = 26 and EM@78 is 18% cheaper
per step. This does not meet "clearly beat EM@B_lat".
Added after this observation (pre-declared here, before launch): same-kernel EM@B_lat at RULER4K97/95 (046,
047) to test the criterion on the larger n = 130 cells.

DiffusionGemma cells (045; FA4_LOCAL_FIX=1, FIX_51994=1 asserted by the runner; full mode; 0 timed
compiles/captures in every clean replay; ε from the frozen Gate 1.6 spec, as in Gate 1.7):

| Cell | Gate 1.8 frozen winner | Gate 1.7 W1 | identical outputs | skip | N/C | archived dense |
|---|---|---|---|---|---|---|
| GW-45K B = 64 (n = 15) | 39.64 | 39.64 | 15/15 | 92.50 | 9.293 | 53.05 (N/C 14.93) |
| GW-45K B = 256 (n = 15) | 46.18 | 46.18 | 15/15 | 68.14 | 10.590 | 53.05 |
| HumanEval 50 (n = 164) | 94.51 | 94.51 | 164/164 | 32.81 | 7.940 | 94.51 (N/C 7.676) |

Every Stage 3 cell that uses a frozen or transductive ε reproduces Gate 1.7 W1 output for output. The v3
kernels change cost, not decisions. The DG GraphWalks accuracy gap against dense (−13.4 at B = 64, −6.9 at
B = 256) is therefore W1's, unchanged from Gate 1.7.

Analysis fix: the frozen `gate1_7_analysis.load` expects `passed` in DG HumanEval official scores, but the DG
decoder writes `correct`. Gate 1.8 analysis/report now use `gate1_7_report.load` (read-only import), the same
adapter Gate 1.7 used for its report.

EM@B_lat at RULER4K (046, 047; v2 kernels, real maps, Stage 3 histograms; B = 1 at 4K97, B = 2 at 4K95):
* 4K97: W1 0.790x dense, EM@1 = B 0.791x, EM@2 0.822x, EM@3 0.856x. No grid budget is cheaper than W1, so
  046 exited with "no feasible B_lat" (code 3, retained). Pre-declared tie rule (048): EM@B_lat = the
  smallest grid budget, EM@1 = B, which costs the same as W1 to within the timing interval.
* 4K95: W1 0.855x, EM@1 0.841x, EM@2 = B 0.869x, so B_lat = 1 (0.5 B). Live EM@1 at 4K95 is 047.

Live EM@1 at RULER4K95 (047): 44.64 (96.6% skip, N/C 5.953). W1 − EM@1 = +35.72 [+30.15, +41.33]. Live EM@1 at
RULER4K97 (048): 130/130 outputs identical to the 4K95 EM@1 leaf, as expected, because `uniform:1` does not
depend on the skip point. W1 − EM@1 = +28.50 [+22.77, +34.46].

Final latency pass (049, v2 kernels, 02:27 to 02:31Z). Amortized W1 vs fused SplitDense: 4K97 0.795,
4K95 0.832, 32K95 0.930 (B = 4: 0.884, B = 8: 0.845), 32K97 0.883, 128K 1.183 (B = 4: 0.974, B = 8: 0.967);
DG GW-45K B = 64: 0.490.

**Harness fairness defect found in 049 (02:31Z), fixed before any conclusion was drawn.** When one split
wins the Exact Mass held call (all 4K budgets, every budget at batched B = 8, and em@8 at 32K97), the EM
refresh packed its FA4 lists with the legacy torch `v27_fa4.block_sparse_tensors` (argsort). Every Wave
refresh uses the one-launch Triton `FoldLists` packer. The EM refresh therefore cost 35.7 us vs W1's
16.7 us at 4K, and 259 vs 217 us at 32K B = 8. That inflates EM cost and biases B_lat low wherever s = 1,
including the 4K EM@B_lat ties of 046 to 048. The 32K95 B = 1 B_lat (78) is unaffected (no s = 1 there).
Fix: for s = 1 the EM held call keeps the same FA4 consumer but reads lists packed by `FoldLists(splits=1)`
(same `BlockSparseTensorsTorch` format: ascending kept tiles, same shapes), with a one-time
`torch.equal` output parity check against the v27 lists recorded in each state (`parity.em_s1_list_parity`).
050 re-measures all LLaDA states into `latency_pareto_llada_retry001` (the 049 leaves are retained and
superseded for EM rows only; W1/dense ops are unchanged) and runs live EM at the corrected 4K B_lat.
Same-kernel DG EM is unaffected (DG EM packs with the same `G.pack` as W1).

Fair-pack latency pass (050, `latency_pareto_llada_retry001`). `parity.em_s1_list_parity` = true in every
state where one split wins. EM refresh at 4K: 15.3 us (was 35.7 us), W1 refresh 16.8 us. W1 and dense
numbers match 049 within about 1 percent. Corrected B_lat: 4K97 = 3 (3 B, grid max; EM@3 0.566x vs W1
0.803x), 4K95 = 6 (3 B, grid max; EM@6 0.666x vs W1 0.845x), 32K95 = 78 (unchanged), 32K97 = 45 (3 B, grid max),
128K = 306 (3 B, grid max). DG GW-45K B = 64 (049; DG EM path unaffected): B_lat = 96 (1.5 B; EM@96 0.452x vs
W1 0.490x).

Live EM at the corrected 4K B_lat (050, full mode, 0 timed compiles):
* 4K97, EM@3: 76.83 (93.3% skip, N/C 3.636, below all-kept 3.748). W1 − EM@3 = −3.69 [−8.10, +0.64],
  N/C ×1.295. The cheaper, equally optimized Exact Mass baseline is ahead of W1 on the point estimate.
* 4K95, EM@6: 80.83 (88.3% skip, N/C 3.533). W1 − EM@6 = −0.47 [−3.58, +2.71], N/C ×1.068.

So the "W1 beats EM@B_lat by +28 to +36 points at 4K" reading from 047/048 came from the packing defect, not
from the method. With equal packing it is reversed. The EM@1 leaves stay in the report as `em1_live`
references.

H100 released at 02:52:18Z after the queue was stopped (02:52:05Z): Default, 0 MiB, 0 clients, 0 ECC,
3.757 GPU-h (below the 4.0 to 5.5 target; 6.0 worker cutoff and 6.5 hard cap both met). No DG live EM@B_lat
was run (not required by the brief). The Gate 1.7 DG EM@82 reference (46.27, below the new B_lat of 96)
already beats W1 (39.64) on the point estimate.

## Verdict (go_no_go.json, computed by experiments/gate1_8_verdict.py)

| Criterion | Result | Pass |
|---|---|---|
| LLaDA 32K to 128K B = 1 latency <= 0.55 to 0.70x | 0.922 / 0.877 / 1.187 | no |
| Batched B = 4/8 latency <= 0.35 to 0.50x | 0.888 / 0.843 (32K95), 1.010 / 0.968 (128K) | no |
| DG latency <= 0.35 to 0.50x | 0.490 (GW-45K), 0.382 (128K) | lenient end only |
| RULER4K97 >= 72 / 4K95 >= 80 / 32K95 >= 89 | 73.14 / 80.36 / 89.87 | yes |
| Non-transductive HumanEval 50 >= 80 | 57.32 | no |
| N/C <= 1.05x all-kept | 4K97 ×1.256; others 0.62 to 1.034 | no (4K97) |
| Clearly beat same-kernel EM@B_lat | 4K97 −3.69, 4K95 −0.47, 32K95 +3.08 [+0.00, +6.15] | no |
| Dominate/match EM@2B at lower latency | W1 is more expensive than EM@2B on every LLaDA cell; DG −8.48 | no |

**NO-GO for Gates 2/3.** Gate 2 reserves stay sealed.
