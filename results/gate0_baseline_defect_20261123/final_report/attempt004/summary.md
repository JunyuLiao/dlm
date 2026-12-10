# Gate 0 Option B · Attempt 004

All 4,904 requests across 44 immutable shards passed integrity checks. The H100 was released and verified in Default mode with 0 MiB used, zero compute clients, and zero uncorrected ECC errors. All eight pinned selector tests passed.

The tables report the 36 external cells. RULER accuracy is equal-task points out of 100. HumanEval and AIME26 report pass or correct counts and percentages. Achieved skip pools physical GLOBAL denoising tiles, including mandatory and dense-seed work. The matrix includes optional, LOCAL, and overall opportunities where recorded. N, C, and T are cohort totals. N/C is pooled. W columns are mean seconds per request. A dash indicates an unavailable or inapplicable measurement.

## B1 · LLaDA2.2-mini RULER4K

| Arm | Target % | GLOBAL skip % | Score | N | C | N/C | T | EOS % | Cap % | Parse fail % | Clean W | Audit W |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sparse_d | 70 | 50.69 | 81.86 | 1,170 | 317 | 3.69 | 5,794 | 84.62 | 15.38 | — | 2.262 | 2.335 |
| sparse_d | 95 | 69.25 | 78.49 | 1,191 | 317 | 3.76 | 5,774 | 84.62 | 15.38 | — | 2.213 | 2.280 |
| sparse_d | 97 | 78.09 | 47.59 | 1,610 | 308 | 5.23 | 5,257 | 86.92 | 13.08 | — | 2.539 | 2.614 |
| mage_sparse_s0 | 70 | 69.09 | 81.78 | 1,131 | 316 | 3.58 | 5,767 | 84.62 | 15.38 | — | 2.231 | 2.293 |
| mage_sparse_s0 | 95 | 93.84 | 74.41 | 1,220 | 318 | 3.84 | 5,666 | 84.62 | 15.38 | — | 2.276 | 2.341 |
| mage_sparse_s0 | 97 | 96.59 | 19.72 | 2,127 | 292 | 7.28 | 4,598 | 89.23 | 10.77 | — | 3.007 | 3.089 |
| risa_plan | 70 | 69.09 | 82.99 | 1,147 | 315 | 3.64 | 5,767 | 84.62 | 15.38 | — | 2.205 | 2.269 |
| risa_plan | 95 | 93.84 | 74.41 | 1,220 | 318 | 3.84 | 5,666 | 84.62 | 15.38 | — | 2.287 | 2.353 |
| risa_plan | 97 | 96.59 | 19.72 | 2,127 | 292 | 7.28 | 4,598 | 89.23 | 10.77 | — | 2.986 | 3.062 |
| step_dllm | 70 | 69.09 | 82.40 | 1,174 | 315 | 3.73 | 5,720 | 84.62 | 15.38 | — | 2.207 | 2.271 |
| step_dllm | 95 | 93.81 | 70.99 | 1,377 | 312 | 4.41 | 5,587 | 85.38 | 14.62 | — | 2.394 | 2.484 |
| step_dllm | 97 | 96.56 | 52.27 | 1,432 | 288 | 4.97 | 4,737 | 93.85 | 6.15 | — | 2.439 | 2.508 |

| Sealed control | Target % | GLOBAL skip % | Score | N/C | Clean W |
| --- | --- | --- | --- | --- | --- |
| allkept_fa4 | 0 | 0.00 | 81.63 | 3.75 | 2.145 |
| mass | 70 | 69.09 | 82.53 | 3.57 | 2.143 |
| blasst_cti | 70 | 68.13 | 81.40 | 3.69 | 2.143 |
| v2_cti | 70 | 69.09 | 81.40 | 3.66 | 2.170 |
| cumulative_d128 | 70 | 69.15 | 81.53 | 3.63 | 2.193 |
| mass | 95 | 94.99 | 74.21 | 3.99 | — |
| blasst_cti | 95 | 94.90 | 80.36 | 3.80 | — |
| v2_cti | 95 | 94.98 | 81.59 | 3.76 | — |
| cumulative_d128 | 95 | 94.75 | 80.35 | 4.04 | — |
| cgate_v2_cti | 95 | 95.02 | 82.44 | 3.79 | — |
| temporal_v2_cti | 95 | 95.07 | 80.76 | 3.74 | — |
| mass | 97 | 97.05 | 33.87 | 7.79 | — |
| blasst_cti | 97 | 97.11 | 26.92 | 5.32 | — |
| v2_cti | 97 | 96.87 | 52.77 | 5.51 | — |
| cumulative_d128 | 97 | 97.07 | 58.00 | 8.05 | — |
| cgate_v2_cti | 97 | 97.00 | 50.19 | 5.55 | — |
| temporal_v2_cti | 97 | 97.04 | 36.74 | 7.00 | — |

Paired score changes in percentage points with pointwise 95% bootstrap intervals.

| Arm | Target % | allkept_fa4 | mass | blasst_cti | v2_cti | cumulative_d128 | cgate_v2_cti | temporal_v2_cti |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sparse_d | 70 | +0.23 [-0.31, +0.77] | -0.67 [-2.44, +0.59] | +0.46 [+0.00, +0.92] | +0.46 [-0.15, +1.08] | +0.33 [-0.31, +1.05] | — | — |
| sparse_d | 95 | -3.14 [-6.14, -0.37] | +4.28 [+0.50, +8.19] | -1.87 [-4.96, +1.09] | -3.10 [-6.30, -0.41] | -1.86 [-5.50, +1.67] | -3.95 [-7.22, -1.19] | -2.27 [-5.72, +0.88] |
| sparse_d | 97 | -34.04 [-40.17, -28.04] | +13.72 [+5.31, +22.00] | +20.67 [+13.94, +27.33] | -5.18 [-12.35, +2.06] | -10.41 [-19.32, -1.76] | -2.60 [-9.58, +4.33] | +10.85 [+3.15, +18.29] |
| mage_sparse_s0 | 70 | +0.15 [-0.85, +1.15] | -0.74 [-2.62, +0.64] | +0.38 [-0.77, +1.54] | +0.38 [-0.69, +1.38] | +0.26 [-0.69, +1.26] | — | — |
| mage_sparse_s0 | 95 | -7.22 [-11.68, -3.06] | +0.20 [-5.10, +5.44] | -5.95 [-10.65, -1.42] | -7.18 [-11.56, -3.01] | -5.94 [-10.26, -1.55] | -8.03 [-12.46, -3.88] | -6.35 [-10.44, -2.54] |
| mage_sparse_s0 | 97 | -61.91 [-67.23, -56.33] | -14.15 [-21.13, -6.87] | -7.21 [-13.24, -0.90] | -33.05 [-40.26, -25.69] | -38.28 [-45.78, -30.86] | -30.47 [-37.50, -23.41] | -17.03 [-23.44, -10.70] |
| risa_plan | 70 | +1.36 [-0.64, +3.82] | +0.46 [-0.85, +2.23] | +1.59 [-0.51, +4.13] | +1.59 [-0.44, +4.05] | +1.46 [-0.46, +3.85] | — | — |
| risa_plan | 95 | -7.22 [-11.68, -3.06] | +0.20 [-5.10, +5.44] | -5.95 [-10.65, -1.42] | -7.18 [-11.56, -3.01] | -5.94 [-10.26, -1.55] | -8.03 [-12.46, -3.88] | -6.35 [-10.44, -2.54] |
| risa_plan | 97 | -61.91 [-67.23, -56.33] | -14.15 [-21.13, -6.87] | -7.21 [-13.24, -0.90] | -33.05 [-40.26, -25.69] | -38.28 [-45.78, -30.86] | -30.47 [-37.50, -23.41] | -17.03 [-23.44, -10.70] |
| step_dllm | 70 | +0.77 [-1.88, +3.46] | -0.13 [-2.46, +2.13] | +1.00 [-1.65, +3.77] | +1.00 [-1.65, +3.77] | +0.87 [-1.81, +3.59] | — | — |
| step_dllm | 95 | -10.64 [-15.45, -6.15] | -3.22 [-8.28, +1.77] | -9.37 [-13.70, -5.40] | -10.60 [-15.28, -6.28] | -9.36 [-14.09, -4.73] | -11.45 [-16.12, -7.13] | -9.77 [-14.29, -5.65] |
| step_dllm | 97 | -29.36 [-35.40, -23.60] | +18.40 [+10.54, +26.01] | +25.35 [+18.26, +32.49] | -0.50 [-8.17, +6.77] | -5.73 [-12.65, +0.99] | +2.08 [-5.44, +9.24] | +15.53 [+7.46, +23.45] |

## B2 · LLaDA2.2-mini HumanEval

| Arm | Target % | GLOBAL skip % | Score | N | C | N/C | T | EOS % | Cap % | Parse fail % | Clean W | Audit W | Replay W |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mage_sparse_s0 | 50 | 46.06 | 84/164 (51.22%) | 6,411 | 1,334 | 4.81 | 37,487 | 99.39 | 0.61 | 26.22 | — | 5.331 | 5.304 |
| mage_sparse_s0 | 70 | 60.75 | 16/164 (9.76%) | 5,948 | 800 | 7.43 | 19,298 | 100.00 | 0.00 | 74.39 | — | 4.601 | 4.577 |
| risa_plan | 50 | 46.06 | 84/164 (51.22%) | 6,411 | 1,334 | 4.81 | 37,487 | 99.39 | 0.61 | 26.22 | — | 5.321 | 5.301 |
| risa_plan | 70 | 60.75 | 16/164 (9.76%) | 5,948 | 800 | 7.43 | 19,298 | 100.00 | 0.00 | 74.39 | — | 4.515 | 4.485 |
| sparse_d | 50 | 33.42 | 120/164 (73.17%) | 4,846 | 1,397 | 3.47 | 39,576 | 100.00 | 0.00 | 10.98 | — | 4.523 | 4.495 |
| sparse_d | 70 | 47.61 | 81/164 (49.39%) | 5,343 | 1,341 | 3.98 | 37,813 | 100.00 | 0.00 | 23.78 | — | 4.705 | 4.679 |
| step_dllm | 50 | 45.83 | 105/164 (64.02%) | 6,836 | 1,397 | 4.89 | 39,508 | 100.00 | 0.00 | 12.80 | — | 5.751 | 5.720 |
| step_dllm | 70 | 61.81 | 38/164 (23.17%) | 7,714 | 1,090 | 7.08 | 29,024 | 98.78 | 1.22 | 58.54 | — | 5.947 | 5.918 |

| Arm | Target % | Missing final | Syntax | Stub | Functional failure | Timeout |
| --- | --- | --- | --- | --- | --- | --- |
| mage_sparse_s0 | 50 | 1 | 41 | 2 | 37 | 0 |
| mage_sparse_s0 | 70 | 15 | 99 | 10 | 26 | 0 |
| risa_plan | 50 | 1 | 41 | 2 | 37 | 0 |
| risa_plan | 70 | 15 | 99 | 10 | 26 | 0 |
| sparse_d | 50 | 0 | 18 | 0 | 26 | 0 |
| sparse_d | 70 | 0 | 34 | 0 | 44 | 0 |
| step_dllm | 50 | 1 | 18 | 2 | 38 | 0 |
| step_dllm | 70 | 15 | 71 | 7 | 30 | 0 |

| Sealed control | Target % | GLOBAL skip % | Score | N/C | Clean W |
| --- | --- | --- | --- | --- | --- |
| native_dense | — | 0.00 | 141/164 (85.98%) | 3.36 | — |
| allkept_fa4 | — | 0.00 | 138/164 (84.15%) | 3.58 | — |
| mass | — | 49.98 | 83/164 (50.61%) | 4.69 | — |
| blasst_cti | — | 50.10 | 128/164 (78.05%) | 3.44 | — |
| v2_cti | — | 55.67 | 119/164 (72.56%) | 3.36 | — |

Paired score changes in percentage points with pointwise 95% bootstrap intervals.

| Arm | Target % | native_dense | allkept_fa4 | mass | blasst_cti | v2_cti |
| --- | --- | --- | --- | --- | --- | --- |
| mage_sparse_s0 | 50 | -34.76 [-42.68, -27.44] | -32.93 [-40.85, -25.00] | +0.61 [-8.54, +9.15] | -26.83 [-35.37, -17.68] | -21.34 [-30.49, -12.20] |
| mage_sparse_s0 | 70 | -76.22 [-82.32, -69.51] | -74.39 [-81.10, -67.07] | -40.85 [-48.78, -32.93] | -68.29 [-76.22, -60.37] | -62.80 [-71.34, -53.66] |
| risa_plan | 50 | -34.76 [-42.68, -27.44] | -32.93 [-40.85, -25.00] | +0.61 [-8.54, +9.15] | -26.83 [-35.37, -17.68] | -21.34 [-30.49, -12.20] |
| risa_plan | 70 | -76.22 [-82.32, -69.51] | -74.39 [-81.10, -67.07] | -40.85 [-48.78, -32.93] | -68.29 [-76.22, -60.37] | -62.80 [-71.34, -53.66] |
| sparse_d | 50 | -12.80 [-18.90, -6.71] | -10.98 [-17.68, -4.88] | +22.56 [+13.41, +31.71] | -4.88 [-12.80, +3.05] | +0.61 [-7.32, +8.54] |
| sparse_d | 70 | -36.59 [-44.51, -28.66] | -34.76 [-42.68, -26.22] | -1.22 [-10.98, +7.93] | -28.66 [-37.80, -19.51] | -23.17 [-32.32, -13.41] |
| step_dllm | 50 | -21.95 [-29.27, -15.24] | -20.12 [-27.44, -12.80] | +13.41 [+4.27, +22.56] | -14.02 [-21.34, -6.71] | -8.54 [-16.46, -0.61] |
| step_dllm | 70 | -62.80 [-70.12, -54.88] | -60.98 [-68.90, -53.05] | -27.44 [-36.59, -18.29] | -54.88 [-62.80, -46.34] | -49.39 [-57.93, -40.85] |

## B3 · DiffusionGemma HumanEval

| Arm | Target % | GLOBAL skip % | Score | N | C | N/C | T | EOS % | Cap % | Parse fail % | Clean W | Audit W |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mage | 50 | 32.06 | 159/164 (96.95%) | 8,218 | 1,029 | 7.99 | 200,499 | 100.00 | 0.00 | 1.83 | — | 1.453 |
| mage | 70 | 46.31 | 160/164 (97.56%) | 8,066 | 1,017 | 7.93 | 196,338 | 100.00 | 0.00 | 1.22 | — | 1.426 |
| risa_plan | 50 | 39.44 | 156/164 (95.12%) | 8,541 | 1,019 | 8.38 | 199,034 | 100.00 | 0.00 | 2.44 | — | 1.523 |
| risa_plan | 70 | 53.49 | 159/164 (96.95%) | 8,626 | 1,012 | 8.52 | 197,534 | 100.00 | 0.00 | 0.61 | — | 1.519 |
| sparse_d | 50 | 27.48 | 161/164 (98.17%) | 7,915 | 1,009 | 7.84 | 194,982 | 100.00 | 0.00 | 0.61 | — | 1.402 |
| sparse_d | 70 | 40.61 | 161/164 (98.17%) | 8,100 | 1,016 | 7.97 | 195,734 | 100.00 | 0.00 | 1.22 | — | 1.421 |
| step_dllm | 50 | 43.39 | 156/164 (95.12%) | 11,535 | 1,130 | 10.21 | 225,065 | 100.00 | 0.00 | 3.66 | — | 2.072 |
| step_dllm | 70 | 57.30 | 153/164 (93.29%) | 10,291 | 1,052 | 9.78 | 205,939 | 100.00 | 0.00 | 5.49 | — | 1.855 |

| Arm | Target % | Missing final | Syntax | Stub | Functional failure | Timeout |
| --- | --- | --- | --- | --- | --- | --- |
| mage | 50 | 0 | 3 | 0 | 2 | 0 |
| mage | 70 | 0 | 2 | 0 | 2 | 0 |
| risa_plan | 50 | 0 | 4 | 0 | 4 | 0 |
| risa_plan | 70 | 0 | 1 | 0 | 4 | 0 |
| sparse_d | 50 | 0 | 1 | 0 | 2 | 0 |
| sparse_d | 70 | 0 | 2 | 0 | 1 | 0 |
| step_dllm | 50 | 1 | 5 | 0 | 2 | 0 |
| step_dllm | 70 | 1 | 8 | 0 | 2 | 0 |

| Sealed control | Target % | GLOBAL skip % | Score | N/C | Clean W |
| --- | --- | --- | --- | --- | --- |
| native_dense | — | 0.00 | 158/164 (96.34%) | 7.59 | — |
| allkept_fa4 | — | 0.00 | 157/164 (95.73%) | 7.78 | — |
| mass | — | 39.53 | 149/164 (90.85%) | 15.64 | — |
| blasst_cti | — | 52.36 | 158/164 (96.34%) | 8.43 | — |
| v2_cti | — | 58.73 | 157/164 (95.73%) | 7.92 | — |

Paired score changes in percentage points with pointwise 95% bootstrap intervals.

| Arm | Target % | native_dense | allkept_fa4 | mass | blasst_cti | v2_cti |
| --- | --- | --- | --- | --- | --- | --- |
| mage | 50 | +0.61 [-3.05, +4.27] | +1.22 [-1.83, +4.27] | +6.10 [+1.83, +10.98] | +0.61 [-1.83, +3.05] | +1.22 [-1.83, +4.88] |
| mage | 70 | +1.22 [-1.83, +4.88] | +1.83 [-1.83, +5.49] | +6.71 [+1.83, +11.59] | +1.22 [-1.83, +4.27] | +1.83 [-1.83, +5.49] |
| risa_plan | 50 | -1.22 [-5.49, +3.05] | -0.61 [-4.27, +3.66] | +4.27 [-0.61, +9.15] | -1.22 [-4.88, +1.83] | -0.61 [-4.88, +3.66] |
| risa_plan | 70 | +0.61 [-3.05, +4.27] | +1.22 [-3.05, +5.49] | +6.10 [+1.22, +10.98] | +0.61 [-2.44, +3.66] | +1.22 [-1.83, +4.88] |
| sparse_d | 50 | +1.83 [-0.61, +4.88] | +2.44 [-1.22, +6.10] | +7.32 [+3.05, +12.20] | +1.83 [-0.61, +4.88] | +2.44 [+0.00, +5.49] |
| sparse_d | 70 | +1.83 [-1.83, +5.49] | +2.44 [+0.61, +4.88] | +7.32 [+3.05, +12.20] | +1.83 [-0.61, +4.88] | +2.44 [-1.22, +6.10] |
| step_dllm | 50 | -1.22 [-4.27, +1.83] | -0.61 [-4.27, +3.05] | +4.27 [-0.61, +9.76] | -1.22 [-4.27, +1.83] | -0.61 [-4.27, +3.05] |
| step_dllm | 70 | -3.05 [-7.32, +1.22] | -2.44 [-6.71, +1.83] | +2.44 [-3.05, +7.93] | -3.05 [-7.32, +0.61] | -2.44 [-6.71, +1.83] |

## B4 · DiffusionGemma AIME26

| Arm | Target % | GLOBAL skip % | Score | N | C | N/C | T | EOS % | Cap % | Parse fail % | Clean W | Audit W |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mage | 50 | 44.75 | 65/90 (72.22%) | 37,523 | 2,695 | 13.92 | 655,341 | 100.00 | 0.00 | 2.22 | — | 11.233 |
| mage | 70 | 62.17 | 63/90 (70.00%) | 39,793 | 2,897 | 13.74 | 705,839 | 100.00 | 0.00 | 1.11 | — | 12.003 |
| risa_plan | 50 | 47.43 | 59/90 (65.56%) | 37,823 | 2,800 | 13.51 | 682,434 | 100.00 | 0.00 | 0.00 | — | 11.447 |
| risa_plan | 70 | 66.64 | 63/90 (70.00%) | 40,691 | 2,917 | 13.95 | 711,752 | 100.00 | 0.00 | 0.00 | — | 12.197 |
| sparse_d | 50 | 41.50 | 55/90 (61.11%) | 40,216 | 2,860 | 14.06 | 696,746 | 100.00 | 0.00 | 2.22 | — | 12.156 |
| sparse_d | 70 | 58.08 | 55/90 (61.11%) | 40,206 | 2,915 | 13.79 | 712,344 | 100.00 | 0.00 | 0.00 | — | 12.106 |
| step_dllm | 50 | 48.80 | 63/90 (70.00%) | 81,013 | 3,524 | 22.99 | 869,054 | 90.00 | 10.00 | 13.33 | — | 25.031 |
| step_dllm | 70 | 68.38 | 58/90 (64.44%) | 87,505 | 3,579 | 24.45 | 882,347 | 87.78 | 12.22 | 17.78 | — | 26.536 |

| Arm | Target % | Seed 42 / 30 | Seed 43 / 30 | Seed 44 / 30 | Missing final | Native cap canvases |
| --- | --- | --- | --- | --- | --- | --- |
| mage | 50 | 23 | 20 | 22 | 1 | 42 |
| mage | 70 | 23 | 20 | 20 | 0 | 2 |
| risa_plan | 50 | 17 | 22 | 20 | 0 | 3 |
| risa_plan | 70 | 22 | 21 | 20 | 0 | 5 |
| sparse_d | 50 | 17 | 19 | 19 | 1 | 3 |
| sparse_d | 70 | 16 | 21 | 18 | 0 | 2 |
| step_dllm | 50 | 22 | 21 | 20 | 11 | 464 |
| step_dllm | 70 | 18 | 19 | 21 | 15 | 577 |

| Sealed control | Target % | GLOBAL skip % | Score | N/C | Clean W |
| --- | --- | --- | --- | --- | --- |
| native_dense | — | 0.00 | 47/90 (52.22%) | 12.73 | — |
| allkept_fa4 | — | 0.00 | 50/90 (55.56%) | 13.07 | — |
| mass | — | 48.93 | 47/90 (52.22%) | 17.21 | — |
| blasst_cti | — | 45.05 | 48/90 (53.33%) | 12.85 | — |
| v2_cti | — | 48.81 | 48/90 (53.33%) | 12.96 | — |
| cumulative_d512 | — | 49.82 | 53/90 (58.89%) | 12.61 | — |

Paired score changes in percentage points with pointwise 95% bootstrap intervals.

| Arm | Target % | native_dense | allkept_fa4 | mass | blasst_cti | v2_cti | cumulative_d512 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mage | 50 | +20.00 [+8.89, +31.11] | +16.67 [+5.56, +27.78] | +20.00 [+8.89, +31.11] | +18.89 [+6.67, +31.11] | +18.89 [+6.67, +32.22] | +13.33 [+3.33, +24.44] |
| mage | 70 | +17.78 [+8.89, +27.78] | +14.44 [+3.33, +25.56] | +17.78 [+6.67, +30.00] | +16.67 [+3.33, +30.00] | +16.67 [+5.56, +27.78] | +11.11 [+1.11, +21.11] |
| risa_plan | 50 | +13.33 [+3.33, +23.33] | +10.00 [+1.11, +18.89] | +13.33 [+3.33, +24.44] | +12.22 [-1.11, +25.56] | +12.22 [+0.00, +25.56] | +6.67 [-4.44, +16.67] |
| risa_plan | 70 | +17.78 [+6.67, +30.00] | +14.44 [+5.56, +24.44] | +17.78 [+7.78, +28.89] | +16.67 [+1.11, +32.22] | +16.67 [+5.56, +28.89] | +11.11 [-3.33, +25.56] |
| sparse_d | 50 | +8.89 [-1.11, +18.89] | +5.56 [-4.44, +16.67] | +8.89 [-3.33, +21.11] | +7.78 [-5.56, +21.11] | +7.78 [-4.44, +20.00] | +2.22 [-7.78, +12.22] |
| sparse_d | 70 | +8.89 [+0.00, +17.78] | +5.56 [-5.56, +16.67] | +8.89 [-2.22, +20.03] | +7.78 [-3.33, +20.00] | +7.78 [-4.44, +21.11] | +2.22 [-8.89, +13.33] |
| step_dllm | 50 | +17.78 [+6.67, +28.89] | +14.44 [+4.44, +25.56] | +17.78 [+5.56, +30.00] | +16.67 [+3.33, +30.00] | +16.67 [+3.33, +31.11] | +11.11 [-1.11, +23.33] |
| step_dllm | 70 | +12.22 [+3.33, +22.22] | +8.89 [-1.11, +20.00] | +12.22 [+1.11, +23.33] | +11.11 [+1.11, +22.22] | +11.11 [-1.11, +23.33] | +5.56 [-5.56, +16.67] |

## Denoising Step Inflation (`N/C`) Analysis

The table compares pooled N/C with the sealed all-kept control and shows the corresponding change in total calls, canvases, and output length. Its intervals use the same paired resamples as the score comparisons. The CSV and paired comparison file include ratios against every applicable control.

| Track | Arm | Target % | N/C ratio [95% CI] | N ratio | C ratio | T ratio |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | sparse_d | 70 | 0.98 [0.96, 1.01] | 0.98 | 1.00 | 1.00 |
| B1 | sparse_d | 95 | 1.00 [0.95, 1.06] | 1.00 | 1.00 | 1.00 |
| B1 | sparse_d | 97 | 1.39 [1.28, 1.52] | 1.36 | 0.97 | 0.91 |
| B1 | mage_sparse_s0 | 70 | 0.96 [0.91, 1.00] | 0.95 | 1.00 | 1.00 |
| B1 | mage_sparse_s0 | 95 | 1.02 [0.95, 1.11] | 1.03 | 1.00 | 0.98 |
| B1 | mage_sparse_s0 | 97 | 1.94 [1.76, 2.15] | 1.79 | 0.92 | 0.79 |
| B1 | risa_plan | 70 | 0.97 [0.92, 1.02] | 0.97 | 0.99 | 1.00 |
| B1 | risa_plan | 95 | 1.02 [0.95, 1.11] | 1.03 | 1.00 | 0.98 |
| B1 | risa_plan | 97 | 1.94 [1.76, 2.15] | 1.79 | 0.92 | 0.79 |
| B1 | step_dllm | 70 | 0.99 [0.94, 1.05] | 0.99 | 0.99 | 0.99 |
| B1 | step_dllm | 95 | 1.18 [1.11, 1.25] | 1.16 | 0.98 | 0.96 |
| B1 | step_dllm | 97 | 1.33 [1.23, 1.43] | 1.21 | 0.91 | 0.82 |
| B2 | mage_sparse_s0 | 50 | 1.34 [1.23, 1.47] | 1.24 | 0.93 | 0.92 |
| B2 | mage_sparse_s0 | 70 | 2.08 [1.81, 2.38] | 1.15 | 0.56 | 0.47 |
| B2 | risa_plan | 50 | 1.34 [1.23, 1.47] | 1.24 | 0.93 | 0.92 |
| B2 | risa_plan | 70 | 2.08 [1.81, 2.38] | 1.15 | 0.56 | 0.47 |
| B2 | sparse_d | 50 | 0.97 [0.87, 1.05] | 0.94 | 0.97 | 0.97 |
| B2 | sparse_d | 70 | 1.11 [0.98, 1.24] | 1.04 | 0.93 | 0.93 |
| B2 | step_dllm | 50 | 1.37 [1.20, 1.52] | 1.33 | 0.97 | 0.97 |
| B2 | step_dllm | 70 | 1.98 [1.74, 2.22] | 1.50 | 0.76 | 0.71 |
| B3 | mage | 50 | 1.03 [0.98, 1.07] | 1.04 | 1.02 | 1.02 |
| B3 | mage | 70 | 1.02 [0.99, 1.05] | 1.02 | 1.00 | 1.00 |
| B3 | risa_plan | 50 | 1.08 [1.02, 1.15] | 1.08 | 1.01 | 1.01 |
| B3 | risa_plan | 70 | 1.10 [1.06, 1.13] | 1.09 | 1.00 | 1.01 |
| B3 | sparse_d | 50 | 1.01 [0.96, 1.06] | 1.00 | 1.00 | 0.99 |
| B3 | sparse_d | 70 | 1.02 [0.99, 1.06] | 1.03 | 1.00 | 1.00 |
| B3 | step_dllm | 50 | 1.31 [1.10, 1.55] | 1.46 | 1.12 | 1.15 |
| B3 | step_dllm | 70 | 1.26 [1.13, 1.41] | 1.31 | 1.04 | 1.05 |
| B4 | mage | 50 | 1.07 [0.98, 1.14] | 1.38 | 1.30 | 1.30 |
| B4 | mage | 70 | 1.05 [1.00, 1.10] | 1.46 | 1.39 | 1.41 |
| B4 | risa_plan | 50 | 1.03 [1.00, 1.06] | 1.39 | 1.35 | 1.36 |
| B4 | risa_plan | 70 | 1.07 [1.02, 1.11] | 1.50 | 1.40 | 1.42 |
| B4 | sparse_d | 50 | 1.08 [1.02, 1.13] | 1.48 | 1.38 | 1.39 |
| B4 | sparse_d | 70 | 1.06 [1.01, 1.09] | 1.48 | 1.40 | 1.42 |
| B4 | step_dllm | 50 | 1.76 [1.35, 2.06] | 2.98 | 1.70 | 1.73 |
| B4 | step_dllm | 70 | 1.87 [1.47, 2.17] | 3.22 | 1.72 | 1.76 |

- B1 at nominal 97%, MAGE sparse step 0 and RISA-plan reached 96.59% physical skip and 7.28 calls per canvas against 3.75 all-kept. Their official score was 19.72 points. At that target, Step-dLLM reached 96.56% skip, 4.97 calls per canvas, and 52.27 points. The sealed V2-CTI and Cumulative D128 curves scored 52.77 and 58.00 at 96.87% and 97.07% physical skip.
- B2 at nominal 70%, MAGE sparse step 0 and RISA-plan used 7.43 calls per canvas and passed 16/164 each. The 3.58 all-kept reference passed 138/164. Read canvas counts and output lengths alongside N/C, since shorter trajectories can still spend more calls per canvas.
- B3 Step-dLLM reached 9.78–10.21 calls per canvas versus 7.78 all-kept. Other external cells ranged from 7.84 to 8.52. Exact Mass reached 15.64 at its sealed operating point.
- B4 Step-dLLM reached 22.99–24.45 calls per canvas versus 13.07 all-kept, with 464–577 native cap canvases. Other external cells ranged from 13.51 to 14.06. The AIME26 comparison is sensitive to the different output caps and RNG derivations, including the sealed FULL control ending at its output cap on 35/90 requests.

## Audit notes

- **B1 scoring and matching.** RULER uses the pinned official metric after benchmark postprocessing. The 10,000 paired resamples draw within each of 13 tasks and preserve equal task weighting. All 12 cells use the same sealed all-kept control. The sparse references come from the sealed 70% panel or the sealed 95% and 97% curve cells by nominal target. The 97% BLASST-CTI point imports its original 98%-labelled sweep run with 97.11% achieved skip. Compare physical skip before interpreting these contrasts. All 1,560 external clean replays had zero captures and matched the audit output and trajectory. The RULER scorer directly measures string matches, with no separate parse status.
- **LLaDA seed-pass accounting.** SparseD and paper-style MAGE share a single dense seed call and static hold on the 32-token LLaDA canvas. MAGE sparse step 0 is the one-shot variant. Dense seed work helps explain SparseD's lower achieved skip at the same target.
- **B2 official repair.** The original inline scorer reported `no_final_response` on all 1,312 outputs. CPU rescoring verifies the retained raw decode against the saved token IDs. It then re-decodes with `skip_special_tokens=True` to match the text persisted by `ModelHarness.generate` in the sealed scoring path, applies `scripts/multi_model_score.py`'s think-block handling and synthetic final-channel prefix, and runs the pinned sandboxed HumanEval check. A parse failure is an extractor rejection. Parsed stubs can also appear among functional failures.
- **B2 selector and timing.** `experiments/gate0_llada_suite_runner.py:58` passed `stats.log_mass` (tile log-sum-exp) to Step-dLLM in place of `stats.maxima`. MAGE sparse step 0 and RISA-plan are equivalent whenever `optional_budget < 10`, because `grace_tiles = 0`. Their output hashes match on 164/164 requests at 50% and 164/164 at 70%. The second B2 timer repeats the same harness and selector counters without an explicit device synchronization or a capture gate. Its W is identified as replay W.
- **B3 and B4 execution.** External receipts bind both `FA4_LOCAL_FIX=1` and `FIX_51994=1`. GLOBAL denoising uses a paged FA4 sparse consumer, and LOCAL, prefill, and commit are dense. These tracks saved instrumented W only. The canonical DiffusionGemma decode retains special tokens. A second decode through Transformers matched every decoded string, and a second sandboxed functional run reproduced every B3 result.
- **B4 pairing and provenance.** Each target pools the seed-42 shard with the seed-43/44 shard and covers all 30 problems by all three seeds exactly once. The numerical scorer consumes final-channel text. Bootstrap resampling draws 30 problem clusters with all three seeds together. B2 and B3 resample 164 paired prompts. The tracked `experiments/diffusiongemma_graphwalks_20261121/runner.py` diff adds an optional seed and `GATE0_SEED_CONTEXT`, with default seed 42 and context `GraphWalks` preserving legacy seed derivation. The older and newer config source hashes are recorded. Observed RNG seeds match the suite-specific derivation for all B3/B4 requests.
- **Historical control comparability.** B3/B4 share prompt-token hashes and nominal seed labels with the sealed controls. External runs use a 32,768-token output cap and suite-specific RNG derivation. The sealed control runs use 8,192 tokens and the fresh-methods RNG derivation. Paired intervals quantify cohort differences under these settings. Achieved skip, consumer paths, cap, and timing differ across some contrasts. The B1 95%/97% curve references have audit timings only. The LLaDA and DiffusionGemma results are previously examined cohorts.

The [baseline matrix](baseline_matrix.csv) has 36 external cells and 33 sealed controls. The [paired comparisons](paired_comparisons.json) have 204 contrasts, including paired correctness counts for HumanEval and AIME26. See the [receipt](receipt.json) and [GPU verification](gpu_release_verification.json) for identities.
