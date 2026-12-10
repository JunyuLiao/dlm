# Gate 1.13 exploration log (D-045): principled zero-floor allocation + fast lse

All times UTC, 2026-12-08. Lease `reservation/attempt001` held from 17:34:05 on GPU-1ef41b0c (H100 80GB HBM3), one
private MPS owner, EXCLUSIVE_PROCESS; single-worker queue `queue/run_queue.sh`.

## Pre-lease (CPU only, GPUs hidden)

- New code only in `experiments/gate1_13_*.py` and `tests/test_gate1_13_*.py`; prior gate code imported read-only;
  frozen `gate1_11_kernels.py` sha256 `e4fdf1e8…` asserted by `gate1_13_common.configure()`.
- CPU tests: 89 kernel-reference + 45 policy tests pass (base python3); the TRITON_INTERPRET kernel-body tests need
  the pinned env (NumPy in the base env rejects the interpreter's 1-element scalar handles) and pass there (34/34,
  `stage1_kernels/attempt001/kernel_tests_interpreter*.{txt,xml}`).
- Interpreter finding (not a bug): the worst-row renorm forms (`*_wrow`) are ill-conditioned where two rows' residuals
  agree to < FP32 resolution (gap 3.9e-8 near R = 1): FP32 sees a tie and the documented tie rule (largest p) picks
  another row than FP64. The parity tests accept a mismatch only when it is explained this way (top-2 row residual
  gap < 1e-4).
- E2E routing bug found by a CPU test and fixed before any GPU use: the parse wrapper re-entered itself through the
  Gate 1.12 grammar's fallback to the (patched) Gate 1.11 parser; non-principled names now go to the original parser.
- Offline PTX audit (sm_90a, ptxas -v) found a real compile failure before the lease: in `_dg_fast_lse` the name `x`
  was bound to the [128, 128] quantisation tile and re-bound to the [128, TPI, 64] logits inside the tile loop
  (loop-carried type change). Renamed (`xt`); the full audit was re-run on the final kernel: 224/224 configs compile,
  0 spill bytes, lg2.approx.ftz.f32 on every optional tile, fma.rn.f32 on every polynomial variant; the principled
  tail compiles for all 7 modes (0 spills, 2 TTGIR scans = the inherited R1 residual cumsum, no cummin).

## Stage 1 (17:35 – 17:56)

- 000 kernel tests run 1: 307 passed, 1 failed — `test_cuda_dg_fast_launch_config_invariant[cfg1]` requested a DG
  launch (tpi 2 x 3 stages, rows 64) needing 263 KB shared memory (H100 limit 227 KB); the frozen kernel has the same
  footprint. Not a numerical failure: the test config was replaced by the feasible 2-stage variant, the failed
  outputs kept (`*_run1_failed*`), the queue restarted. Run 2: 308 passed (173 CUDA). Job 026 re-ran the suite on the
  final test files (Stage 0 eligibility tests added): 309 passed, 0 failed (173 CUDA incl. the 5-unseen-length zero
  recompile test and 16 one-graph LLaDA / DG refresh chains).
- 010 selector bench (`select_principled` / `select_floored_r1`, worst over 12 states): renorm_l1_unit 1.007,
  renorm_l2_unit 1.006, r1_gf_005 1.004, renorm_l15_unit 1.012, r1_geo_row 1.046, r1_geo_unit 1.056,
  renorm_l1_wrow 1.125, renorm_l2_wrow 1.126, r1_rel_01 1.131 (select_l2mr_rowmax 1.221). The Stage 1B 1.03x target
  holds only for the unit Renorm forms and gf. The worst-row forms pay one more per-row reduction per chunk.
- 015 fast lse bench: Phase A (frozen launch configs): the FMA-polynomial exp2 is slower than the SFU on H100 for
  this kernel (all-poly 0.56–0.98x); the gain is from lg2.approx (all-SFU split 0: 1.02–1.08x). Final paired rounds
  with the lse-specific launch sweep: split 0 geomean 1.120x (min 1.026x at 4K), split 2 deg 2 1.099x. Frozen lse is
  1.45–2.4x faster than exact BF16 discovery at 32K–128K but slower than exact at 4K (exact/lse 1.36).
- Stage 0 real-tensor error: split 0 max |err| = 0.0 on all 485 events (bitwise identical): libdevice's precise
  `__nv_log2f` is a denormal-rescale branch around `lg2.approx.f32`, so `lg2.approx.ftz` agrees on normal inputs.
  The adopted "fast lse" is therefore numerically the e4fdf1e8 lse, faster by the removed branch + the lse-specific
  launch table.
- 027 adoption (pre-registered rule): adopted variant split 0 / deg 3 (polynomial unused), geomean 1.1205x, slowest
  state fast/frozen 0.975 (bar <= 1.02), max error 3.8e-6 (random) / 0.0 (real). Stage 2–4 use disc=fast.

## Stage 0 (17:45 – 17:55)

- Captures: LLaDA RULER32K-95 (95 events), RULER4K-97 (105), HumanEval-50 (60; 55 analyzed), DG GW-45K B=256 (230 events; analysed
  at B = 256 and 64). DG HumanEval skipped per the spec.
- Pre-registered amendment (written after the Stage 1B bench, before any Stage 0 result): family variants must meet the
  D-045 criterion-1 selector bound (<= 1.05x select_floored_r1 on every Stage 1B state; unbenched forms take their
  kernel mode's worst ratio).
- Head-to-heads (PRIMARY metrics, 1 % relative margin): R1-Geo unit 4 – row 0; Renorm-L1 wrow 4 – unit 3; Renorm-L2 wrow 4 –
  unit 2. The bound made every family choice: r1_geo_unit (1.056x) and both wrow forms (1.125x) are ineligible ->
  r1_geo_row, renorm_l1_unit, renorm_l2_unit. The wrow forms are also non-monotone in rank (46 % adjacent-rank
  violations on fp8_lse).
- R1-Rel: r1_rel_02 best of the two, wins 2 – 5 vs r1_geo_row and is selector-ineligible (1.131x): no replacement.
- Stage 2 arms: geo:2:disc=fast, rl1:2:disc=fast, rl2:2:disc=fast + gf:2:disc=fast (probe).

## Stage 2

- W1 LLaDA RULER4K-97 screen (17:56 – 18:18): rl2 73.09, gf 72.56, geo 71.79, rl1 70.49 (all survive the 70.0 prune;
  rl1 misses the 71.5 bar). Reference: Gate 1.12 l2x_lse 67.82.
- W2 LLaDA RULER32K-95 full, masks 20 (18:18 – 18:50): geo 89.10 (passes 89.0), gf 87.56, rl2 86.79, rl1 86.41.
  Pre-registered survival at W2 = the bar, so only geo continues (gf did not survive -> not in W3).
- W3 DG GW-45K B=256 full, masks 20 (18:50 – 19:20): geo 33.07 with 5/15 runaways (bar 44.0, <= 2/15): fails.
  No arm survives W1–W3; W4 is filled mechanically with the only arm that completed W1–W3 (geo), flagged
  fewer_than_2_survivors_filled.
- W4 LLaDA HumanEval-50 full (19:20 – 19:45): geo 81.71 (passes 79.5).
- Refinement r1–r4: SKIP. The best first-principles arm (geo) misses exactly one bar (W3), but the gap is 10.93 pp
  with 5/15 runaways (narrow = <= 3 pp and <= 3/15): no pre-logged point applies.
- Freeze (19:45): eligible = []; route (3) -> geo:2:disc=fast, labeled no_arm_meets_all_bars (first-principles,
  zero floor, zero cummin). Stage 3 reuses its W1/W2/W3/W4 leaves for 4K-97, 32K-95, GW-256 and HE-50.
- GW-256 diagnosis: geo hits the 32,768-token cap on gw-601/616/630/631/648; f1_lse (Gate 1.11B) reaches the cap only on
  gw-630 and solves gw-648 in 2,492 tokens. This repeats the Gate 1.12 L2-MR failure mode (zero floor on DG -> heads
  starved of budget late in long BFS traces).
- Snapshot purge (19:45): 20 Q/K snapshots deleted after per-file SHA-256 verification against capture_receipt.json;
  per-capture snapshot_purge_receipt.json kept.
- Fast-lse parity (19:45 – 19:51): geo:2:dm=lse (frozen e4fdf1e8 lse) on 4K-97 screen = 71.79, 130/130 items with
  identical output SHA-256, T and per-item counts vs geo:2:disc=fast: zero drift.

## Stage 3 (19:51 –)

- 32K-90 89.49 (bar 89.0, pass); 4K-95 75.90 (bar 78.0, fail); DG HE-50 95.73 (bar 94.5, pass); HE-35 79.88 (bar
  82.0, fail; 3 items below HE-50's 81.71 at lower sparsity: trajectory noise at n = 164); 32K-97 87.18 (bar 87.5, fail).
- Reused Stage 2 leaves: 32K-95 89.10, HE-50 81.71, GW-256 33.07 (5/15 runaways), 4K-97 71.79.
- GW-64 (20:48 – 21:05): 43.02 mean F1 (threshold 42.0) with 4/15 runaways (gw-608/616/630/648). GW-64 (fewer
  tiles) scores above GW-256 (33.07): at n = 15 the DG BFS cells are dominated by per-item runaway trajectories.
- Sub-EM@B controls (fsem:1 = same fast-lse discovery, screen): HE-50 75.00, 4K-95 72.00, 4K-97 50.38; optional
  HE-35 78.05.
- Sub-EM@B_lat controls (after Stage 4 fixed B_lat): 32K-95 fsem:1:n=78 89.10 (B_lat = 78 is the top of the latency
  grid, i.e. censored: the true latency-matched budget may be larger); GW-64 fsem:1:n=96 39.74 with 5/15 runaways
  (screen-mode DG leaves keep only audit records; runaways counted from T at the 32,768 cap).

## Stage 4 latency (21:30 – 21:37)

- Own-mask attention latency / dense (B = 1 / 4 / 8): LLaDA 32K-95 0.803 / 0.635 / 0.523 vs EM@2B 0.692 / 0.752 /
  0.717; 128K-95 0.777 / 0.527 / 0.475 vs EM@2B 0.854 / 0.771 / 0.786; 32K-90 1.013 / 0.850 / 0.727; 128K-90
  1.395 / 0.873 / 0.753. DG GW-45K B = 64 0.446 (EM@2B 0.522), B = 256 1.081 (EM@2B 1.536), 128K stress 0.284
  (EM@2B 0.343). 4K-95 B = 1 0.927.
- Discovery speedup vs exact (fast lse): LLaDA 32K 1.65 / 2.02 / 2.25, 128K 2.23 / 2.48 / 2.58; DG 45K 1.81, 128K
  2.26. At 4K B = 1 fast-lse discovery is slower than exact (0.79x; criterion 1 does not include 4K).
- Fast lse vs e4fdf1e8 lse discovery on the own-mask states: 1.02x (4K) – 1.28x (32K B = 8).
- Own-mask selector bench (select_principled r1_geo_row / select_floored_r1): 0.966 – 1.063; worst 1.063 at LLaDA
  128K-95 B = 4 (Stage 1 measured 1.046 at the same geometry): above the 1.05 criterion-1 bound.
- 0 timed captures, 0 timed compiles in both latency receipts.

## Stage 4 batched E2E (21:52 – 21:54, 20-layer CUDA-graphed LLaDA2.2-mini decode step, --skip-parity)

- 95 % skip, speedup vs dense (EM@2B in parentheses): 1x32K 1.025 (1.036), 4x32K 1.053 (1.039), 8x32K 1.109
  (1.063), 4x64K 1.142 (1.100), 8x64K 1.225 (1.106), 1x128K 1.082 (1.064), 4x128K 1.291 (1.153). Method / EM@2B
  8x64K 0.903 [0.898, 0.907], 4x128K 0.893 [0.888, 0.904].
- 90 % skip: 1x32K 0.989, 4x32K 1.014, 8x32K 1.056, 4x64K 1.069, 8x64K 1.138, 1x128K 0.953, 4x128K 1.100. The
  single-request 90 % configs are slower than dense; the pre-registered criterion-5 90 % check (8x64K, 4x128K) passes.

## Stage 5 (22:07 – )

- 085 / 090 done; 44 queue jobs, 45 runs: 44 exit 0, 1 failure (000 run 1, retained under
  stage1_kernels/*_run1_failed* and queue/logs/000_s1_kernel_tests_run1_failed.log; job requeued after the test fix).
- queue/STOP touched 22:07:50; the runner exited between jobs at 22:07:53 (no process signalled).
- Release 22:08:08 via experiments/gate1_13_release.py (gate1_7_release verifier): status verified, Default compute
  mode restored, 0 MiB, 0 compute clients, all ECC counters 0 (volatile + aggregate), 4.568 GPU-h (cap 12.0, worker
  cutoff 11.5 never approached). Independent nvidia-smi check after release: same; no MPS / holder process left.
- reservation/attempt001/private re-chmodded 0700; every private/ dir in the study is 0700.
- The study's compile cache (private_cache/: Triton, Inductor, CUDA, vLLM, FA4 local-fix build, HF modules; 532 MB,
  regenerable, not evidence and not covered by the results/**/private/ ignore rule) was removed after the release.
- Privacy: gate1_7 field scan passes with 0 findings and no reviewed exceptions; a stricter key-level scan of all
  627 public JSON / JSONL files finds no `text` / `prompt` / `completion` / `answer` / `gold` key.
- Report: go_no_go.json -> NO-GO (criteria 1, 2, 3 fail; 4, 5 pass); no resolution problems.
