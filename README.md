# `R1-Geo + fast_lse`: Training-Free Block-Sparse Attention for Adaptive Block-Diffusion LLMs

This repository implements **`R1-Geo + fast_lse`** (`geo:2:disc=fast`), a unified, training-free, zero-calibration block-sparse attention algorithm and Hopper (SM90) Triton/FlashAttention-4 kernel stack for modern block-diffusion LLMs under **unchanged native adaptive denoising**:

- **`DiffusionGemma-26B-A4B`** — hybrid 5/30 global-attention MoE (`D = 512`, `16Q / 2KV` GQA 8:1, 256-token canvas),
- **`LLaDA2.2-mini`** — all-global 20/20 MoE (`D = 128`, `16Q / 4KV` GQA 4:1, 32-token block),
- **`SDAR-8B-Chat-b32`** — all-global 36/36 dense `Qwen3-8B` (`D = 128`, `32Q / 8KV` GQA 4:1, 32-token block).

All native model proposal, acceptance, remasking/editing, stopping, and temperature schedules are preserved untouched. Sparsity operates only on committed immutable prefix `KV64` tiles during denoising, with periodic cross-step map reuse (`r = 4`, inherited from the V31 cross-step-reuse baseline) and **zero offline threshold calibration**, **zero retention floor**, **zero `cummin` scan**, and **zero query-row subsampling**.

---

## 1. Method Overview & Key Formulas

### 1.1 Why Adaptive Block-dLLMs Break Naive Sparsity

During block-diffusion decoding, an active canvas of $Q$ tokens performs $N/C \approx 3.4\text{–}15$ iterative denoising passes against an immutable committed KV prefix of length $L$, partitioned into $J = \lceil L / 64 \rceil$ physical `KV64` tiles with mandatory active-canvas interval $M = [m_0, J)$ and optional prefix tiles $\{0, \dots, m_0 - 1\}$.

For a live query row $i$ in scheduling unit $u = (h, b)$ ($Q_B = \lceil Q / 128 \rceil$ `Q128` blocks per head) with omitted optional tiles $D_u$ carrying exact omitted attention mass $R_{i, k} = \sum_{j \in D_u} p_{i, j}$, the sparse attention output perturbation satisfies the exact identity:

$$
\hat{o}_i - o_i = \frac{R_{i, k}}{1 - R_{i, k}}\,\bigl(o_i - \mu_{i, D_u}\bigr), \qquad \|\hat{o}_i - o_i\|_2 \le 2 V_{\max}\,\frac{R_{i, k}}{1 - R_{i, k}},
$$

where $\mu_{i, D_u}$ is the exact attention-weighted mean value over the dropped tiles. Because $\frac{R}{1 - R}$ diverges superlinearly as $R \to 1$:

1. **Uniform per-head budgets (`Exact Mass @ B`)** waste tiles on sharp/local heads ($R_{u, 1} \approx 0.02$) while starving multi-needle/multi-hop heads ($R_u \to 0.85$), inflating adaptive denoising steps $N/C$ or collapsing accuracy.
2. **Marginal-mass competition** (multiplying by tile mass $p$) lets $p$'s $\sim 500\times$ dynamic range overwhelm $R$'s $\sim 5\times$ range, spiking worst-head residual $R_{\max}$.
3. **Unbounded cross-head dynamic budgets** induce $3.5\text{–}3.8\times$ Hopper FA4 CTA wave-skew slowdowns, while **exact BF16 full-KV discovery** costs $1.0\text{–}1.4\times$ dense split-KV FA4 and erases held-step gains.

### 1.2 The Three Components of `R1-Geo + fast_lse`

At each refresh call ($t = 0$ every $r = 4$ denoising calls within a canvas), every global layer executes three hardware-aligned stages and reuses the packed sparse index lists across held calls ($t \in \{1, 2, 3\}$):

#### (1) Single-Launch All-Row Native-FP8 `fast_lse` Discovery

When a canvas commits, its newly immutable prefix keys are quantized once per canvas into per-channel-scaled FP8 `e4m3fn` keys (`FP8Keys`). At refresh, a single Triton kernel folds the per-channel scales into all $G \cdot R$ query rows sharing a KV head, quantizes $Q$ per row to FP8, streams optional `KV64` tiles through SM90 FP8×FP8 WGMMA (`cp.async`-pipelined via stride specialization while keeping sequence lengths `do_not_specialize` for zero unseen-length recompiles), computes mandatory tiles $M$ in exact BF16 in the same launch, and reduces per-tile log-masses with inline PTX `lg2.approx.ftz.f32`:

$$
\ell_{u, j, i} = \operatorname{LSE}_{\tau \in T_j}\!\bigl(s \, q_{h, i}^\top k_{g(h), \tau}\bigr) \approx \ln 2 \cdot \Bigl(m_{i, j} + \operatorname{lg2.approx}\!\sum_{\tau \in T_j} 2^{\,s\,\hat{q}_{h, i}^\top \hat{k}_{g(h), \tau} / \ln 2 - m_{i, j}}\Bigr).
$$

This eliminates Triton's slow `__nv_log2f` libdevice routine, achieving **$0.0$ max absolute error** against the frozen FP8 `lse` reference across 485 real trajectory events (`130/130` identical output hashes on `LLaDA 4K-97`) and **$1.65\text{–}2.63\times$ discovery speedup** over exact BF16 GQA discovery.

#### (2) Parameter-Free $\chi^2$-Normalized Minimax Residual Allocation (`R1-Geo`)

Normalize each live row $i \in I_u$ to tile probabilities $p_{u, j, i}$ with exact logical BOS token `0` subtracted from Tile `0` and accounted into mandatory mass (`bos_subtract`), leaving total optional prefix mass $R_{i, 0} = 1 - P_i^{\text{mand}}$. Sort optional tiles within unit $u$ descending by worst-row tile mass $s_{u, j} = \max_{i \in I_u} p_{u, j, i}$ up to the hardware wave cap $\text{cap} = \min(m_0, \max(3, 2B))$, yielding order $\pi_u(0), \dots, \pi_u(\text{cap} - 1)$ and remaining row residual before rank $r$:

$$
R_{i, r} = R_{i, 0} - \sum_{m=0}^{r-1} p_{u, \pi_u(m), i}.
$$

Assign each candidate `(unit, rank)` pair the parameter-free **`R1-Geo`** priority:

$$
S_{\text{geo}}(u, r) = \max_{i \in I_u \text{ live}} \frac{R_{i, r}}{\sqrt{\max(R_{i, 0},\, 10^{-6})}},
$$

and commit the global top $K = U_{\text{req}} \cdot B$ `(u, r)` pairs per request-layer (**zero floor**, deterministic tie-breaking by lower rank then lower unit).

- **Exact prefix closure (zero `cummin`):** For every fixed row $i$, $R_{i, r}$ is non-increasing in $r$ while $\sqrt{R_{i, 0}}$ is constant in $r$; taking the pointwise maximum over $i$ preserves monotonicity, so any global threshold selects a contiguous prefix $\{0, \dots, k_u - 1\}$ in every unit without an associative `cummin` scan.
- **Exact $\chi^2$ / geometric-mean equilibrium:** At global threshold $\lambda^*$, every uncapped unit satisfies

$$
R_{i, k_u} \le \lambda^* \sqrt{R_{i, 0}} \quad \Longleftrightarrow \quad \sqrt{R_{i, k_u} \cdot \frac{R_{i, k_u}}{R_{i, 0}}} \le \lambda^*,
$$

balancing absolute output residual $R_{i, k_u}$ and relative prefix erasure $R_{i, k_u}/R_{i, 0}$. Sharp high-BOS heads ($R_{i, 0} > (\lambda^*)^2$) keep their critical needle tile without a flat floor, 1-tile needle heads stop immediately once covered, truly local heads ($R_{i, 0} \to 0$) receive $0$ tiles smoothly, and multi-hop heads retain minimax $R_{\max}$ protection.

#### (3) Round-Robin Folded Sparse FA4 Consumer + Zero-Copy BOS-0 Fold

At refresh, `FoldLists.pack(keep)` deals each unit's kept tiles round-robin across `splits` FA4 batch copies in one Triton launch to balance Hopper SM utilization at small $Q = 32$. On every denoising step, SM90 sparse FlashAttention-4 runs with `return_lse=True`, and single-launch `fused_split_merge` merges partitions by exact online softmax while reading $(k_{g(h), 0}, v_{g(h), 0})$ directly from the existing KV cache to fold exact current-query BOS-0 whenever Tile `0` is omitted ($0 \notin K_u$).

---

## 2. Verified Exposed-Dev Results (1× NVIDIA H100 80 GB)

All numbers below are from the verified exposed-dev studies (`results/gate1_13_principled_alloc_fast_lse_20261208/final_report/attempt001/` and `results/gate1_14_model3_sdar_onboard_20261209/final_report/attempt002/`) with **0 timed CUDA-graph captures or Triton compiles** and unchanged native adaptive stopping. One frozen arm (`geo:2:disc=fast`) runs across all three models with zero per-model retuning.

### 2.1 Accuracy & Adaptive-Stopping Stability (`R1-Geo + fast_lse` vs. Controls)

| Model | Exposed-Dev Cell (`n`) | Dense / All-Kept | `EM@B` / `Sub-EM@B` | `EM@2B` | **`R1-Geo + fast_lse`** | Global Skip | `N/C` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LLaDA2.2-mini`** | RULER 32K-90 (`26`) | `90.26` | — | — | **`89.49`** | `89.9%` | `3.94` |
| **`LLaDA2.2-mini`** | RULER 32K-95 (`26`) | `90.26` | `89.10` (`Sub-EM@B_lat`) | `90.26` | **`89.10`** | `94.9%` | `3.82` |
| **`LLaDA2.2-mini`** | HumanEval-50 (`164`) | `85.98 / 84.15` | `75.00` (`Sub-EM@B`) | `81.10` | **`81.71`** | `45.7%` | `3.45` |
| **`LLaDA2.2-mini`** | RULER 4K-97 stress (`130`) | `81.63` | `50.38` (`Sub-EM@B`) | `72.47` | **`71.79`** | `96.7%` | `4.77` |
| **`SDAR-8B-Chat-b32`** | RULER 32K-90 (`26`) | `60.96` | `62.37` / `61.15` | `60.64` | **`62.76`** | `89.9%` | `10.49` |
| **`SDAR-8B-Chat-b32`** | RULER 32K-95 (`26`) | `60.96` | `59.68` / `61.92` | `60.26` | **`61.67`** | `94.9%` | `10.70` |
| **`SDAR-8B-Chat-b32`** | RULER 4K-97 stress (`130`) | `86.99` | `25.08` / `26.23` | `66.36` | **`41.51`** | `96.5%` | `11.52` |
| **`SDAR-8B-Chat-b32`** | HumanEval-50 (`164`) | `73.78 / 71.95` | `56.10` / `54.88` | `70.12` | **`60.98`** | `43.6%` | `8.86` |
| **`DiffusionGemma-26B`** | HumanEval-50 (`164`) | `94.51` | — | `94.51` | **`95.73`** | `47.0%` | `8.34` |
| **`DiffusionGemma-26B`** | GW-45K `B=64` stress (`15`) | `53.05` | `13.13` / `39.74` (`B_lat`) | `48.11` | **`43.02`** | `92.3%` | `10.17` |

### 2.2 Clean CUDA-Graphed Attention-Module & Full-Model Batched E2E Speedups (`95%` Skip)

All decode steps are timed inside full-model CUDA graphs (`SplitDenseFused` split-KV FA4 baseline, real weights, measured native `f` and `N/C`, including amortized FP8 key commits):

| Model & Serving Config | Dense Attn Share | Attention Speedup vs. Dense | Full-Model E2E Speedup vs. Dense | E2E Latency Ratio vs. `EM@2B` `[95% CI]` |
| :--- | :---: | :---: | :---: | :---: |
| **`SDAR-8B-Chat-b32`** `4×32K` (native 32K) | `43.4%` | **`1.95×`** | **`1.281×`** (`12.29 vs 15.75 ms`) | **`0.933`** `[0.926, 0.945]` |
| **`SDAR-8B-Chat-b32`** `8×32K` (native 32K) | `57.1%` | **`2.36×`** | **`1.444×`** (`16.83 vs 24.31 ms`) | **`0.854`** `[0.836, 0.871]` |
| **`SDAR-8B-Chat-b32`** `4×64K` (scaling probe) | `59.8%` | **`2.32×`** | **`1.510×`** (`14.54 vs 21.96 ms`) | **`0.832`** `[0.814, 0.842]` |
| **`LLaDA2.2-mini`** `8×64K` (20L MoE) | `~34%` | **`1.91×`** (`32K B=8`) | **`1.225×`** | **`0.903`** `[0.898, 0.907]` |
| **`LLaDA2.2-mini`** `4×128K` (20L MoE) | `~42%` | **`2.11×`** (`128K B=8`) | **`1.291×`** | **`0.893`** `[0.888, 0.904]` |
| **`DiffusionGemma-26B`** `45K B=64` / `128K` (own-mask attn) | hybrid 5/30 | **`2.24×` / `3.52×`** | *(vLLM resident consumer pending)* | `0.855` / `0.828` (attn) |

**Scope & Honest Disclosures:**
- Results above are on exposed development cohorts; held-out confirmation splits remain separate.
- On `DiffusionGemma` `GW-45K B=256` (`cap = 512 / 704`, where sparse attention is `1.08×` slower than dense), zero-floor cross-head allocation exhibits `5/15` runaways (`33.07%`); DiffusionGemma's physical speedup regime is `B ≤ 128` at `45K` and `128K`.
- On `LLaDA2.2-mini` (MoE weight-bound) and `SDAR-8B` at `32K` (`43–57%` attention share), whole-step E2E speedups follow the Amdahl roofline of non-attention projections/FFNs.
- For `SDAR-8B-Chat-b32` under `transformers >= 5.12`, see [`experiments/gate1_14_sdar_runtime.py`](experiments/gate1_14_sdar_runtime.py) for the post-load `RotaryEmbedding.inv_freq` restoration fix (Transformers 5.12 otherwise materializes the non-persistent RoPE buffer as zeros).

---

## 3. Codebase Map

| Path | Role |
| :--- | :--- |
| [`experiments/gate1_13_kernels.py`](experiments/gate1_13_kernels.py) | **Core production kernels:** zero-`cummin` `select_principled` (`form="r1_geo_row"`) and single-launch FP8 `llada_fp8_fast_lse_discovery` / `dg_fp8_fast_lse_discovery` (`lg2.approx.ftz.f32`). |
| [`experiments/gate1_11_kernels.py`](experiments/gate1_11_kernels.py) | Reference single-launch all-row FP8 WGMMA discovery & scratch buffers (imported read-only by Gate 1.13). |
| [`experiments/gate1_10_kernels.py`](experiments/gate1_10_kernels.py) | Committed `FP8Keys` cache, `FloorWorkspace`, and `_floor_commit` / capture-safe `_floor_commit_torch`. |
| [`experiments/gate1_8_kernels.py`](experiments/gate1_8_kernels.py) | `FoldLists`, `FoldedSparse` (round-robin sparse FA4 + zero-copy BOS-0 merge), `SplitDenseFused`, and exact BF16 GQA discovery baseline. |
| [`experiments/gate1_13_policy.py`](experiments/gate1_13_policy.py) | Unified arm grammar (`geo:2:disc=fast`) and `Policy113` / `Policy113DG` layer policies. |
| [`experiments/gate1_13_batched_e2e.py`](experiments/gate1_13_batched_e2e.py) | Standalone 20-layer CUDA-graphed batched `LLaDA2.2-mini` decode benchmark + HF parity check. |
| [`experiments/gate1_14_sdar_e2e.py`](experiments/gate1_14_sdar_e2e.py) | Standalone 36-layer CUDA-graphed batched `SDAR-8B-Chat-b32` decode benchmark + HF parity check. |
| [`experiments/gate1_14_sdar_runtime.py`](experiments/gate1_14_sdar_runtime.py) | Native `SDAR-8B-Chat-b32` block-diffusion engine (`block_length=32`, `low_confidence_dynamic`, Transformers 5.12 RoPE fix). |
| [`experiments/gate1_13_llada_runner.py`](experiments/gate1_13_llada_runner.py), [`experiments/gate1_13_dg_runner.py`](experiments/gate1_13_dg_runner.py), [`experiments/gate1_14_sdar_runner.py`](experiments/gate1_14_sdar_runner.py) | Per-model accuracy & clean-timing runners (`LLaDA2.2-mini`, `DiffusionGemma-26B-A4B`, `SDAR-8B-Chat-b32`). |
| [`tests/test_gate1_13_kernels.py`](tests/test_gate1_13_kernels.py), [`tests/test_gate1_13_policy.py`](tests/test_gate1_13_policy.py), [`tests/test_gate1_14_sdar_kernels.py`](tests/test_gate1_14_sdar_kernels.py), [`tests/test_gate1_14_runtime.py`](tests/test_gate1_14_runtime.py) | CPU (`TRITON_INTERPRET` / FP64 reference) and H100 CUDA parity, zero-recompile, and 1-graph capture unit tests. |
| [`patches/vllm_0.30.0_fa4_sm90_paged_block_sparse_tma.patch`](patches/vllm_0.30.0_fa4_sm90_paged_block_sparse_tma.patch) | SM90 paged block-sparse TMA fix for vLLM FlashAttention-4 (DiffusionGemma). |
| [`results/gate1_13_principled_alloc_fast_lse_20261208/stage1_kernels/attempt001/fast_lse_adoption.json`](results/gate1_13_principled_alloc_fast_lse_20261208/stage1_kernels/attempt001/fast_lse_adoption.json) | Frozen Hopper `fast_lse` launch table & adoption receipt (`split=0`, `lg2.approx.ftz.f32`). |
| [`results/gate1_13_principled_alloc_fast_lse_20261208/final_report/attempt001/summary.md`](results/gate1_13_principled_alloc_fast_lse_20261208/final_report/attempt001/summary.md) & [`results/gate1_14_model3_sdar_onboard_20261209/final_report/attempt002/summary.md`](results/gate1_14_model3_sdar_onboard_20261209/final_report/attempt002/summary.md) | Complete sanitized receipts, CSVs, paired bootstrap CIs, and hygiene reports. |

Earlier research lines preserved in this repository:
- **General `dllm` framework:** [`src/dllm/`](src/dllm/) (adapters, attention bindings, official RULER scorer).
- **Prior `Gaussian32` / `C_gate` value-direction routing:** [`experiments/value_direction_hopper/`](experiments/value_direction_hopper/).
- **Inherited cross-step reuse / V31 harnesses:** [`experiments/numerical_qk_reuse/`](experiments/numerical_qk_reuse/).

---

## 4. Reproduction Quickstart

### 4.1 Environment & Hardware Prerequisites

- **GPU:** 1× NVIDIA H100 80 GB (SM90 Hopper; required for native FP8 `e4m3fn` WGMMA and FlashAttention-4 CuTe SM90).
- **Software:** Python 3.12, PyTorch with CUDA 12.8+/13.0, Triton 3.x, `transformers`, `safetensors`, and vLLM with SM90 FlashAttention-4 (`FA4_LOCAL_FIX=1`, `FIX_51994=1`, plus [`patches/vllm_0.30.0_fa4_sm90_paged_block_sparse_tma.patch`](patches/vllm_0.30.0_fa4_sm90_paged_block_sparse_tma.patch) for DiffusionGemma paged sparse attention).
- **Models (download locally via HuggingFace Hub; weights and raw benchmark prompts stay private and untracked):**
  - `inclusionAI/LLaDA2.2-mini`
  - `JetLM/SDAR-8B-Chat-b32`
  - `DiffusionGemma-26B-A4B`

Install the local package in editable mode:

```bash
pip install -e .
```

### 4.2 Verify Kernels & Policies (Unit Tests)

Run CPU reference and policy tests (no GPU required for pure-PyTorch reference checks):

```bash
pytest tests/test_gate1_13_policy.py tests/test_gate1_14_report.py
```

Run the full H100 CUDA kernel parity, zero-recompile, and single-CUDA-graph capture test suite:

```bash
pytest tests/test_gate1_13_kernels.py tests/test_gate1_14_sdar_kernels.py tests/test_gate1_14_runtime.py
```

### 4.3 Standalone Operator Microbenchmark (`SDAR` `32Q/8KV` & `LLaDA`/`DG`)

```bash
# SDAR-8B-Chat-b32 geometry (32Q/8KV, R=32, D=128): fast_lse vs exact BF16 + R1-Geo selector
python experiments/gate1_14_kernel_bench.py /tmp/sdar_kernel_bench_out

# LLaDA2.2-mini & DiffusionGemma-26B-A4B fast_lse + allocator microbench
python experiments/gate1_13_stage1_bench.py /tmp/g13_stage1_out
```

### 4.4 Standalone CUDA-Graphed Batched E2E Serving Benchmarks

```bash
# 20-layer CUDA-graphed batched LLaDA2.2-mini decode step + HF logit parity
python experiments/gate1_13_batched_e2e.py /tmp/llada_e2e_out \
  --arm geo:2:disc=fast --skip 0.95

# 36-layer CUDA-graphed batched SDAR-8B-Chat-b32 decode step + HF logit parity
python experiments/gate1_14_sdar_e2e.py /tmp/sdar_e2e_out \
  --stage3 results/gate1_14_model3_sdar_onboard_20261209/stage3_method_verify/attempt001
```

### 4.5 Accuracy Evaluation Runners (Exposed-Dev Cohorts)

```bash
# LLaDA2.2-mini (RULER 32K at 95% skip, or ruler4k / humaneval)
python experiments/gate1_13_llada_runner.py ruler32k 95 /tmp/llada_32k_95 \
  --arms geo:2:disc=fast --mode full

# SDAR-8B-Chat-b32 (RULER 32K at 95% skip, or ruler4k / humaneval)
python experiments/gate1_14_sdar_runner.py ruler32k 95 /tmp/sdar_32k_95 \
  --arms allkept_fa4 em:1 fsem:1 em:2 geo:2:disc=fast

# DiffusionGemma-26B-A4B (GraphWalks 45K B=64 or HumanEval-50; requires vLLM FA4 fixes)
python experiments/gate1_13_dg_runner.py graphwalks45k 64 /tmp/dg_gw64 \
  --arms geo:2:disc=fast --mode full
```

*(Note: The benchmark runners expect local model directories and locally rendered private benchmark JSONs; see the path constants at the top of `experiments/gate1_13_common.py` and `experiments/gate1_14_common.py`. Raw prompts, gold answers, token IDs, and generated text are never committed to this repository.)*

---

## 5. Attribution & License

- **Cross-step map reuse (`r = 4`) and initial V31 DiffusionGemma harness:** inherited from Yuhan's V31 baseline.
- **Prior `Gaussian32` value-direction router & `C_gate` query-sensitivity protection:** preserved in [`experiments/value_direction_hopper/`](experiments/value_direction_hopper/).
- **License:** [Apache-2.0](LICENSE).
