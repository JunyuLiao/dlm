# Gate 1.11B exploration log (chronological; every step, deviation and correction)

2026-12-08. Branch `multi-models`, base `HEAD` `e182b410`. Directive: `Global_Supervisor/GATE1_11B_F1_LSE_HANDOFF.md`
(D-041), read-only.

## Before the lease (CPU only, sandboxed)

1. **Inputs read.** `AGENTS.md`, the handoff and `docs/GPU_RESERVATION.md`. Also the Gate 1.11 modules:
   * runners: `gate1_11_{llada_runner,dg_runner}`;
   * `gate1_11_{latency,batched_e2e,report,receipts,release,common,policy}`;
   * the inherited Gate 1.8 runners;
   * the Gate 1.7 loaders, bootstrap and release verifier;
   * the Gate 1.11 queue, report plan, summary and exploration log.
2. **Frozen kernel.** `sha256(experiments/gate1_11_kernels.py)` = `e4fdf1e8e2c10324f4066791a68ccf9e01fb495ac0ff12f1ff768e30b5f2e668`.
   It matches, and every Gate 1.11B wrapper asserts it.
3. **Thin wrappers written.** No Gate 0–1.11 file was edited.
   * `gate1_11b_common.py` re-points `gate1_11_common.{STUDY, LEASE, FIRST_LEASE, PRIVATE_CACHE, S1, S2, S3, S35, FINAL}`
     at this study, with `WORKER_CUTOFF_HOURS = 3.2` and `HARD_CAP_HOURS = 3.5`.
   * `gate1_11b_{llada_runner,dg_runner,latency,batched_e2e,release,receipts,report}.py` call the Gate 1.11 modules.
   * The runner wrappers accept only the method arm and its FP8-LSE Sub-EM control.
   * They also accept only the exposed panels, whole cohorts and no `--limit`/`--ids`.
   * They extend the Gate 1.11 `GATE111_SOURCES` tuples so that every `binding.json` and DG `runtime_receipt.json`
     also hashes the Gate 1.11B wrapper files.
4. **CPU checks.**
   * The inherited Gate 1.8 LLaDA and DG runners, once configured, see the new study, lease and 3.2 h cutoff.
   * `tests/test_gate1_11b_wrappers.py`: 19 tests passed.
   * The report pipeline was run on the Gate 1.11 `f1_amax` leaves (`final --validate-g111`, scratch output). It
     reproduced every published Gate 1.11 number:
     * HE 78.66 and exact R1 −2.44 [−8.54, +3.66];
     * latency 0.550 / 0.478 / 0.445 / 0.419 / 0.441 / 0.272;
     * E2E 1.247× and 1.315×.
5. **Pre-registration.** At 00:24Z, before the lease and before any generation,
   `stage1_verify_accuracy/attempt001/frozen_verification_spec.json` (sha256 `0b4b749c…`) was frozen. It holds:
   * the eight cells and their thresholds;
   * the comparisons;
   * the five criterion groups and their interpretation. The per-state dense bounds of criterion 2 and the E2E bars
     of criterion 5 are pass conditions; 0.88× EM@2B is a reported target.
6. **GPU idle check (host).** Default mode, 0 MiB, 0 compute apps, advisory lock free (the stale owner PID was
   dead), no MPS daemon, `sudo -n` available.

## Lease, queue and runs

* **Lease.** `scripts/gpu_reservation.py hold reservation/attempt001` started at **2026-12-08T00:25:50Z**:
  EXCLUSIVE_PROCESS, private MPS, keeper client. Health records were written every 900 s (11 records).
* **Queue.** `queue/run_queue.sh` ran 17 jobs in handoff priority order, one compute worker at a time, each through
  `gpu_reservation.py exec` with `CUDA_VISIBLE_DEVICES` unset. Every job exited 0:

| Job | Start (UTC) | Minutes | Result |
|---|---|---|---|
| `000_s0_kernel_tests` | 00:26:02 | 2.2 | 94 passed (88 kernel + 6 policy) |
| `010_a1_llada_humaneval_50_f1_lse_full` | 00:28:13 | 25.8 | 79.27 |
| `020_a2_llada_humaneval_50_ctrl_subem_lse_b` | 00:54:00 | 13.8 | FP8-LSE Sub-EM@B 75.00 |
| `030_a3_llada_ruler32k_95_f1_lse_full` | 01:07:48 | 8.2 | 84.10 |
| `040_a4_llada_ruler32k_97_f1_lse_full` | 01:16:02 | 8.4 | 83.72 |
| `050_a5_llada_ruler4k_95_f1_lse_screen` | 01:24:28 | 5.5 | 76.41 |
| `051_a5_llada_ruler4k_97_f1_lse_screen` | 01:29:56 | 5.8 | 72.56 |
| `060_b6_latency_llada` | 01:35:43 | 1.8 | own masks; Sub-EM B_lat(32K95, B = 1) = 65 |
| `070_b7_batched_e2e_lse` | 01:37:29 | 0.9 | 8×64K 1.231×, 4×128K 1.292× |
| `080_b8_ctrl_llada_ruler32k_95_subem_lse_blat` | 01:38:23 | 4.4 | FP8-LSE Sub-EM@65 89.87 |
| `090_b9_ctrl_llada_ruler4k_95_subem_lse_b` | 01:42:46 | 5.6 | FP8-LSE Sub-EM@B 72.00 |
| `091_b9_ctrl_llada_ruler4k_97_subem_lse_b` | 01:48:20 | 6.2 | FP8-LSE Sub-EM@B 50.38 |
| `100_c10_dg_gw45k_256_f1_lse_full` | 01:54:30 | 19.6 | 46.38 |
| `110_c11_dg_gw45k_64_f1_lse_full` | 02:14:05 | 21.1 | 43.09 |
| `120_c12_latency_dg` | 02:35:13 | 2.8 | own masks; Sub-EM B_lat(GW-45K B = 64) = 96 |
| `130_c13_dg_humaneval_50_f1_lse_full` | 02:38:02 | 11.2 | 97.56 |
| `140_c14_ctrl_dg_gw45k_64_subem_lse_blat` | 02:49:15 | 10.8 | FP8-LSE Sub-EM@96 39.68 |

Total worker time was 154.1 min. Wave A ran 00:28–01:35, Wave B 01:35–01:54 and Wave C 01:54–03:00.

* **Mid-run observations.** These were recorded as each job finished; nothing was changed in response, because the
  arm and protocol were frozen.
  * LLaDA HE missed 79.5 by 0.23 points. One more passing problem would have scored 79.88.
  * RULER32K-95's −5.0 points vs `f1_amax` comes from two items:
    * `niah_multikey_3/001`: 0 vs 100 for `f1_amax`, exact R1 and all-kept;
    * `cwe/000`: 30 vs 60.

    With 13 tasks × 2 items, one flipped item is 3.85 points.
  * **RULER4K-97 reproduces Gate 1.11's earlier `f1_lse` leaf item for item** (paired diff exactly 0). The LLaDA
    pipeline is deterministic for a fixed method, so trajectory noise does not explain the `lse` vs `amax`
    differences. Item-sampling uncertainty remains.
* **Graceful stop and release.**
  * `queue/STOP` was touched at 02:49:17Z, once the last job had started and `pending/` was empty. The runner logged
    `queue stop` at 03:00:00Z with no job running. No process was signalled, and no MPS client was killed.
  * `experiments/gate1_11b_release.py` (the Gate 1.7 verifier) reported: released 03:00:22Z, verified 03:00:22Z;
    compute mode Default (restored), 0 MiB, 0 compute clients, 0 ECC errors.
  * **2.576 GPU-h**. That is inside the 2.2–2.7 target, below the 3.2 h cutoff and below the 3.5 h cap.
  * A fresh `nvidia-smi` showed the same, and the holder, MPS server and keeper processes were gone.

## Stage 3 (CPU, after release)

1. **Report fix.** `gate1_11b_report check` found 2 matches for the DG Sub-EM@B_lat wildcard. The Gate 1.8 DG runner
   writes a `<leaf>.json` protocol file next to each leaf directory. Leaf resolution now keeps directories only.
   * A regression test was added; 20 tests passed.
   * This changes path resolution only. The frozen SPEC is unchanged, and `final` re-asserts SPEC == the frozen file.
2. **Verdict.** `gate1_11b_report final` wrote `report_plan.json`, the tables, `hygiene.json` and `go_no_go.json`.
   The verdict is **NO-GO**:
   * criteria 1 and 5 pass;
   * criteria 2, 3 and 4 fail;
   * hygiene passes. All clean leaves have 0 timed captures / compiles, and so do the latency and E2E receipts.
3. **Receipts.** Written for stage0, stage1, stage2, queue, reservation and final_report.
   * The reservation's `private/` was created 0775 by `scripts/gpu_reservation.py`, which calls `mkdir` without a
     mode. It holds MPS logs, the keeper log, health records and the client environment. It was set to 0700 after
     release, and the receipt was rewritten; Gate 1.11 had done the same.
   * A study-wide privacy scan passed: 27 `private/` directories, all 0700, and 0 public raw-text findings.
4. **Immutability.** All 14 Gate 1.11 source hashes and all 10 Gate 1.11 final artifacts match Gate 1.11's final
   receipt. No file under `Global_Supervisor/`, `results/gate0_*`..`gate1_11_*` or
   `experiments/gate1_5b_*`..`gate1_11_*.py` changed after the campaign started.

## Deviations, choices and notes

* **Stage 0 test files.** Stage 0 ran `tests/test_gate1_11_kernels.py` (88) **and** `tests/test_gate1_11_policy.py`
  (6). The handoff names only the kernel file, but its "94 tests" is the two files together, which is also how
  Gate 1.11 ran them.
* **`--record-masks`.** 20 for LLaDA HE, all RULER `f1_lse` leaves and DG GW-45K B = 64, as the handoff specifies
  where it names a value; RULER32K-97 and RULER4K-97 used 20 as in Gate 1.11. DG GW-45K B = 256 and DG HE used 5,
  the Gate 1.11 value; the handoff does not specify those. Recording happens only in the untimed audit pass.
* **Latency plans.** The method's own Stage 1 maps and refresh histograms are used (32K95, 4K95, DG GW-45K B = 64).
  The 128K planted-stress maps come from the `f1_lse` rule, and the canonical EM histograms are the Gate 1.11 ones
  (Gate 1.8 / 1.7 EM leaves). Sub-EM@b uses the method's `lse` all-row FP8 discovery.
* **Screen-mode cells.** RULER4K-95/97 are screen-mode leaves (audit pass only, no clean timing), as in
  Gates 1.10 and 1.11.
* **Parity.** E2E used `--skip-parity`. Parity is engine-level and was verified in Gate 1.11
  (`stage3_5_e2e_verify/attempt001/parity_smoke/e2e_parity.json`).
