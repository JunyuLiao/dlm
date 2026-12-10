# Gate 1.9 exploration log (chronological, UTC, 2026-12-06)

Single H100 `GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee`, persistent lease from 08:17:07Z
(`reservation/attempt001`: UUID lock, EXCLUSIVE_PROCESS, private MPS). One worker at a time through the
file queue (`queue/`, `gpu_reservation.py exec`). Only exposed development cohorts: LLaDA RULER4K (n = 130),
HumanEval (164), RULER32K (26); DG GW-45K (15) and HumanEval (164). No Gate 2 reserve was opened.
Retired methods (D-026/030/033/034) were not re-tested; every sparse arm keeps exact zero-copy BOS-0 only.

## Stage 1: snapshots, proxy screen, discovery latency

* **08:17–08:27 snapshots (010, 012).** Real (Q, K) at refresh events: LLaDA RULER4K97 and RULER32K95
  (Gate 1.8 W1 trajectories, screen mode) and DG GW-45K B = 64. Stored only in `0700` `private/`; hashed in
  `stage1_discovery/attempt001/snapshot_receipt.json` (31 files, 5.10 GB) and deleted after the screens.
* **08:27 proxy screen pass 1 (014).** Recall of the RoPE-safe proxies A1–A4 against exact discovery
  (`proxy_recall.csv`). The A2 (block-mean) and A3 (stride sub-sampled) key summaries at <= 1/4 of the key
  bytes fail LLaDA needle recall; the only proxy that keeps >= 95% retained R1 mass on all three panels is
  A1-FP8: an FP8 e4m3 copy of K (per-channel scale amax / 448) read by a probe of Q rows.
* **08:30 pass 2 (016): A5 = A1-FP8 coarse pool + exact pool discovery.** Mandatory-only normalisation
  (`_mandnorm`) loses needle coverage at x4 (LLaDA 32K EM coverage 0.83). Normalising each probe row by its
  log-sum-exp over all tiles, including the exact BF16 mandatory columns, fixes it: A1-FP8 qp8 amax, x4 pool:
  R1 retained-mass ratio 1.0035 / 1.0028 / 1.0162 (LLaDA 4K / 32K / DG qp64), needle EM coverage 0.9997 /
  0.915 / 0.884 (DG all events); x8: 32K 0.981, DG 0.979.
* **08:35–08:47 kernels (020, 022, 024).** Capture-safe Triton kernels with `do_not_specialize` geometry:
  coarse proxy scores (row output), lse-normalised top-M pool, the R1 residual selector (two kernels: per-unit
  candidate ranking, one global exact top-K commit), EM fixed-count mode, Direction B probe
  (`DenseSummary`: split-KV dense with a per-tile summary store). Interpreter + CUDA parity, 0 recompiles
  on 5 unseen lengths, full refresh chain captured in one CUDA graph.
* **Stage 1 latency v1** (CUDA graphs, interleaved rounds; refresh / fused SplitDense):

  | State | dense µs | A5 a1 x4 + R1 | exact disc + R1 | exact disc + EM (G1.8) | Direction B dense+summary |
  |---|---|---|---|---|---|
  | LLaDA 32K, B = 1 | 50.0 | 1.72 | 1.40 | 0.79 | 1.97 |
  | LLaDA 32K, B = 8 | 196.3 | 1.24 | 1.18 | 1.04 | 2.81 |
  | LLaDA 128K, B = 1 | 118.5 | 3.63 | 3.42 | 1.31 | 2.54 |
  | LLaDA 128K, B = 8 | 702.9 | 1.42 | 1.41 | 1.11 | 3.06 |

  DG (paged FA4 split-KV dense): exact GQA discovery 0.44x, pool discovery over an x4 pool 0.165x (45K)
  and 0.058x (128K).
  Diagnosis: the coarse FP8 read runs at about 1/3 of HBM bandwidth and costs as much as exact discovery at
  32K (23 vs 28 µs); `tl.sort`-based selection dominated at 128K (R1 select 180 µs, top-M 80 µs). The sorts
  were replaced by an exact 62-step binary search for the K-th largest unique 64-bit key plus cumsum
  compaction (same kept sets by construction; re-tested in job 031).
* **09:11 job 031 (exit 1, retained).** Kernel tests v3 passed (42 passed; binary-search kernels on CUDA),
  but latency v2 crashed: the pool-discovery config sweep passed `tpi > 1` to the exp2 discovery kernel,
  which takes one tile per iteration. Fixed (`fast = tpi == 1`); retry 031y wrote `latency_v2_retry001`.
* **Latency v2 (binary-search selection).** Exact-discovery R1 refresh: 1.45x / 1.21x / 1.84x / 1.15x dense
  at 32K B = 1 / 32K B = 8 / 128K B = 1 / 128K B = 8 (v1 1.40 / 1.18 / 3.42 / 1.41). The search halves the
  128K selectors (R1 180 -> 96 µs) but is slower at 32K (33 -> 41 µs; top-M 17 -> 38 µs): 62 dependent
  block reductions in one program per unit are latency bound.
* **Stage 1D branch decision (`stage1_discovery/attempt001/branch_decision.json`): none.** Recall passes
  (retained R1 mass >= 0.95 everywhere; needle EM coverage >= 0.90 at x4 on LLaDA 4K / 32K, DG 0.88 x4 /
  0.98 x8). Latency fails both branches: the best A5 chain is 1.07-1.94x dense at LLaDA 32K / 128K, B = 1 / 8
  (bound 0.30x), and Direction B's fused dense-with-summary is 1.97-3.06x (bound 1.25x; the same Triton
  split-KV kernel without the summary store is also slower than `SplitDenseFused`). A5 is not even cheaper
  than exact discovery on LLaDA: the FP8 coarse read (23 µs at 32K) plus top-M exceeds the exp2 exact
  discovery (28 µs). On DG, pool discovery is 0.165x / 0.058x dense against 0.44x for exact discovery, but no
  DG coarse kernel was built because the LLaDA branch gate already failed. Fallback: Stage 2 screens the
  residual-mass rule on exact discovery (primary) and keeps one A5 sub-discovery screen per RULER panel for
  the record; the same-discovery comparator (Sub-EM) is Exact Mass on the winner's discovery, selector and
  consumer. Expected latency verdict: NO-GO. Even with free selection, exact discovery plus the held call
  already exceeds 0.50x at 32K-128K B = 1, e.g. 16.6 + 0.32 x 28.0 µs = 26.6 µs, 0.54x at 32K.

## Stage 2: selection rule screens (screen mode, exposed cohorts, `--record-masks 20`)

* **4K97 (030, n = 130; R1 cap 2B, exact budget B per layer, zero ε).** Equal-task score, physical skip,
  N/C, refresh fraction f; differences use the paired 10,000-draw task-stratified bootstrap, seed 1729:

  | Arm | score | skip | N/C | f | vs G1.8 W1 (73.14) | vs G1.8 EM@B_lat=3 (76.83) |
  |---|---|---|---|---|---|---|
  | `r1:2` (r4) | 71.28 | 96.65% | 5.17 | 0.322 | −1.86 [−6.62, +2.83] | −5.55 [−10.00, −1.17] |
  | `r1:2:bos=1` | **73.53** | 96.65% | 4.94 | 0.323 | +0.38 [−4.63, +5.36] | −3.31 [−7.88, +1.22] |
  | `r1:2:rc2=full` | 70.99 | 96.63% | 4.60 | 0.550 | −2.15 [−6.13, +1.62] | −5.85 [−10.73, −0.96] |
  | `r2:2` (online dual) | 63.91 | 96.62% | 5.04 | 0.320 | −9.23 [−15.29, −3.08] | −12.92 [−18.42, −7.35] |

  R1 + bos vs Gate 1.8 canonical EM@B (`uniform_1`, 44.64, same skip): +28.88 [+22.56, +35.26]; vs archived
  EM@2B (72.47): +1.05 [−3.12, +5.23]; vs all-kept (81.63): −8.10 [−12.13, −4.32]. Retired by the evidence:
  R2 (cross-layer dual control moves budget between layers and loses 9.6 points to R1 + bos) and rc2 for R1
  (no accuracy gain, f 0.32 -> 0.55). bos_subtract frees tile 0 when BOS dominates it; at B = 2 tiles that
  is up to half the optional budget, so it matters most at small B.
* R2 removed from the HumanEval screen; rc2 removed from the 32K95 screen. Canonical EM controls that
  Gate 1.8 already ran live with the same harness (4K97/4K95 `uniform_1`) were withdrawn from the queue
  (`queue/withdrawn/`); same-discovery EM and canonical EM@B_lat run fresh in Stage 3 against the frozen
  winner.
* **09:12 DG smoke (031z, GW-45K B = 256, 1 request).** The Gate 1.8 DG runtime drives `Policy19DG`:
  exact per-layer budget (optional mean 256 = B), f = 0.275, 0 captures inside.
* **bos_subtract on DG.** The inherited DG runtime gives the policy only a `discover` closure; the policy
  reads token 0's keys from the closure's paged cache and page table, computes exact BOS logits, and ranks
  through `bos_phantom` (column 0 loses token 0's weight, a mandatory phantom column carries it; same
  normaliser, same R1 keys up to float rounding; CPU tests against the in-kernel LLaDA path).
* **R1 selector fast path (implementation only, same rule).** Parallel `_normalize_v2` / `_rank_v2`
  launches (Gate 1.7/1.8, read-only), `_bos_fix`, a sort-based `_residual_tail`, and a register-sort commit
  for small requests. It is behind `FAST_SELECT` and stays off for the Stage 2 screens; it is enabled at the
  freeze only if the CUDA parity tests and the selector micro-benchmark (job 032z) pass. The motivation is
  fairness to the method: B_lat is set by the winner's own cost.
* **09:29-10:54 remaining Stage 2 screens.** HumanEval-50 (032), 4K95 + same-discovery EM@B at 4K97 (033),
  32K95 (034), DG (035), A5 sub-discovery and cap 4B (037, 038):

  | Panel (n) | `r1:2` | `r1:2:bos=1` | other arms |
  |---|---|---|---|
  | HumanEval-50, non-transductive (164) | 80.49 (skip 45.7%) | **81.10** (skip 46.1%) | — |
  | RULER4K95 (130) | — | 77.83 (skip 95.0%, N/C 3.91) | — |
  | RULER4K97 (130) | 71.28 | 73.53 | same-discovery EM@B `em:1` 46.79; A5 `r1:2:bos=1:disc=sub:pool=4` 71.60; `em:1:disc=sub` 45.83; cap 4B `r1:4:bos=1` 72.12 |
  | RULER32K95 (26) | 86.03 | **89.49** | A5 R1+bos 90.26; A5 EM@B 89.10 |
  | DG GW-45K B = 64 (15) | 26.74 (N/C 14.4) | **44.03** (N/C 9.76) | — |

  HumanEval: R1 at 46% skip vs archived canonical EM@B at the same skip (67.07): +13.41 [+6.10, +20.73]
  (plain R1); vs archived EM@2B (81.10, skip 7%): −0.61 [−6.10, +4.88]; vs all-kept (84.15): −3.66
  [−9.15, +1.83]; vs Gate 1.8 non-transductive W1 (57.32): +23.17 [+14.63, +31.71]. The exact per-layer
  budget removes the ε transfer failure of Gate 1.8 by construction.
* **035 (exit 1, retained).** The DG GW-45K arms completed; DG HumanEval in screen mode stopped in the
  inherited Gate 1.8 DG verifier, which reads clean-replay files that screen mode does not write. DG HumanEval
  runs in full mode in Stage 3.
* **032z (exit 3, retained).** The fast-path test asserted with `.view` on a non-contiguous slice (a test
  defect). The fast and slow keep maps had already agreed in that test. The fast path was not re-validated
  (see the interruption below), so `FAST_SELECT` stays off.
* **Session interruption.** The agent process was killed at about 09:30Z. The queue drained by 10:54Z and the
  lease was held with an idle GPU from 10:54Z to 15:45Z (about 4.9 GPU-hours with no worker). The persistent-
  reservation rule keeps the lease across idle gaps, so it was not released; the time is counted in the GPU
  budget, and it shortened Stage 3 (below).
* **15:45 freeze (`stage3_full_verify/attempt001/frozen_winner_spec.json`).** `r1:2:bos=1`: R1 residual mass,
  exact per-layer budget B, cap 2B, bos_subtract, r = 4, exact discovery, zero offline ε. Two knobs relative to
  the Gate 1.9 defaults: bos = 1, cap = 2. Pre-registered rule: the highest screen accuracy at the exact
  budget. bos_subtract wins on every screened panel; cap 4B, rc2, R2 and A5 pool x4 do not improve on it.
  `FAST_SELECT = False`: Stage 3 uses the one-program R1 ranking kernel used in every Stage 2 screen. Its
  selector cost (41 µs at 32K, 96 µs at 128K, B = 1) is a disclosed latency handicap for the winner in the
  Pareto and in every B_lat.

## Stage 3 (reduced matrix: about 4 GPU-hours remained at the freeze)

* **Pareto smoke (040).** LLaDA passed. The DG capture failed: the bench's DG BOS key read indexed the paged
  cache with a 0-d tensor, which syncs the host. Fixed in the bench only, with `index_select`, plus a per-op
  capture trace (`traced`). The frozen policy runs eagerly in the DG runtime and is unchanged. Retry 046
  passed.
* **Stage 3 winner, full mode.** 4K97 (050) and 4K95 (052) reproduce their Stage 2 screens output for
  output: 73.53 / 77.83.
* **Real-mask latency Pareto (045 LLaDA, 053 DG; 20 x 10 interleaved rounds, 0 timed captures/compiles).**
  Real winner maps and refresh histograms come from the Stage 2 screens of the frozen rule. Canonical EM
  histograms come from the Gate 1.8 live EM@B_lat leaves; stress states are as in Gate 1.8 (131072 tokens,
  budget 102, seed 11). Winner amortized cost vs fused split-KV dense: 4K97 0.929, 4K95 0.979, 32K95 0.897 /
  0.745 / 0.674 (B = 1 / 4 / 8), 128K 1.045 / 0.746 / 0.685, DG GW-45K 0.523, DG 128K 0.357. B_lat (largest
  grid budget no costlier than the winner): canonical EM 3 / 6 / 78 tiles (3B grid maximum at 4K97 / 4K95 /
  32K95 B = 1), same-discovery EM 3 / 6 / 65; DG 128 / 96.
* **Stage 3 winner, full mode (050–060, 070, 072).** Every cell that has a Stage 2 screen reproduces it
  output for output: 4K97 73.53, 4K95 77.83, 32K95 89.49, HumanEval-50 81.10 (skip 46.1%), DG GW-45K B = 64
  44.03. New cells:
  * DG HumanEval-50: 95.73 at 46.7% skip, N/C 8.20.
  * RULER32K97: 89.10 at 96.88% skip, N/C 3.96 (Gate 1.8 W1 86.41: +2.69 [+0.00, +5.38]).
  * DG GW-45K B = 256: **19.72** at 71.58% skip, N/C 14.74. The winner solved 3 of 15 items; canonical EM@B at the same skip (48.29) solved 7, dense scores 53.05 and Gate 1.8 W1 46.18; winner − EM@B is −28.58 [−53.33, −8.51]. This cell had no Stage 2 screen, only a 1-request smoke. The recorded masks are well formed: the exact budget holds (mean optional tiles per unit = 256), no unit reaches the 512 cap, and up to 22% of the units in layer 29 keep ≤ 1 optional tile, against up to 34% at B = 64, where the rule works. No selection defect was found. Gate 1.7 W2 (capped exact budget) also collapsed on this cell (19.78). With n = 15 binary-outcome items the cause stays open: a mass-allocated budget across units fails here while a uniform per-unit budget does not.
* **Controls at the measured B_lat (screen mode, 062–068).** Same-discovery Sub-EM, `em:1:n=<B_lat>`: the
  winner's exact discovery and one-program selector in fixed-count mode, FoldLists, FoldedSparse and exact
  BOS-0:
  * 4K97 `em:1:n=3`: 77.36 at 93.31% skip, N/C 3.70. Winner − Sub-EM: **−3.83 [−7.68, −0.10]**.
  * 4K95 `em:1:n=6`: 82.38 at 88.26% skip, N/C 3.46. Winner − Sub-EM: **−4.55 [−7.64, −1.58]**.
  * 32K95 `em:1:n=65` and Sub-EM@B `em:1`: 90.26 at 86.92% skip, and Sub-EM@B 89.10 at 94.89% skip. Winner − Sub-EM: −0.77 [−1.54, +0.00] and +0.38 [+0.00, +0.77].
  * HumanEval-50 Sub-EM@B `em:1`: 67.68 at 45.76% skip. Winner − Sub-EM: **+13.41 [+6.10, +20.73]**. At HumanEval lengths attention is negligible and B_lat is not
    defined.
  * DG GW-45K `em:1:n=96`: 26.67 at 88.97% skip. Winner − Sub-EM: +17.36 [−13.73, +47.96].
  * Canonical DG EM@B_lat `uniform:128` (Gate 1.8 policy): 35.52 at 85.22% skip. Winner − EM: +8.51 [−12.88, +31.00].
* **074 kernel tests v5 and selector bench.** Kernel and policy tests on CUDA after the `.reshape` test fix: 59 passed, 8 skipped (the interpreter-only tests). This includes fast/slow/reference parity, the DG phantom-BOS fast path, 0 recompiles over 5 unseen lengths, and graph capture. In the selector bench (`select_bench/`, 0 timed captures/compiles), the fast path's keep maps are identical to the slow path's (0 mismatches at 32K and 128K, batch 1 and 8). R1 + bos selection at 32K batch 1: 45.6 µs slow, 30.2 µs fast (sort commit), against 9.8 µs for Gate 1.8's fused EM selector. At 128K batch 1: 100.3 µs slow, 82.3 µs fast (binary-search commit), against 45.1 µs. Post-freeze estimate: the fast path would cut the 32K batch 1 winner from 0.897x to about 0.79x dense (−15 µs × f 0.353). That is still above EM@2B (0.697x), so the verdict does not change. It was not applied to the frozen winner.
* **18:43 Stage 4.** The queue stopped (`queue/STOP`) after job 074. `experiments.gate1_9_release`
  released the lease at 18:43:40Z after **10.443 GPU-h** and verified compute mode Default, 0 MiB, 0 compute
  clients, 0 ECC errors and no MPS daemon (`gpu_release_verification.json`). Then came the report
  (`experiments.gate1_9_report`, plan `stage3_full_verify/attempt001/report_plan.json`), which gave
  **NO-GO** with all six GO criteria failing, followed by the summary, receipts and documentation (CPU only).
