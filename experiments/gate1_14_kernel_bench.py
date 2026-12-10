"""Gate 1.14 Stage 1 kernel microbenchmark on the SDAR geometry (32 query / 8 KV heads per request, 32 rows, D = 128).

``gate1_14_kernel_bench.py <out>`` (host execution through ``scripts/gpu_reservation.py exec``) writes
``sdar_kernel_bench.json``: graph-timed paired interleaved rounds (``gate1_13_stage1_bench.paired``: one CUDA graph of
20 calls per op, 31 shuffled rounds, median) of

* ``exact_bf16``: ``gate1_8_kernels.llada_gqa_exact_discovery`` (Gate 1.8 launch table),
* ``fast_lse``: the adopted Gate 1.13 ``llada_fp8_fast_lse_discovery`` (``fast_lse_adoption.json`` table),
* ``frozen_lse``: the frozen Gate 1.11 ``llada_fp8_allrow_discovery(mode="lse")`` (reference),
* ``select_geo_95`` / ``select_geo_90``: ``select_principled(form="r1_geo_row")`` at cap 2B, zero floor, bos_subtract,
  on the fast-lse log masses (95 % / 90 % skip budgets),

for L in {32768, 65536, 131072} x batch {1, 4, 8} plus L = 4160 batch 1, random tensors (BOS-like token-0 keys, sharp
tiles). Requirement (Stage 1): ``exact_bf16 / fast_lse >= 1.65`` on every 32K-128K state. ``Gate`` asserts zero timed
captures or compiles.
"""
import json
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
STATES = ((4160, 1), (32768, 1), (32768, 4), (32768, 8), (65536, 1), (65536, 4), (65536, 8), (131072, 1),
          (131072, 4), (131072, 8))
REQUIRED = 1.65


def main():
    out = Path(sys.argv[1]).resolve()
    from experiments import gate1_14_common as g
    g.configure()
    os.umask(0o077)
    g.checkpoint()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(g.LEASE))
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    g.bind_caches()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_13_kernels as k13
    from experiments.gate1_13_stage1_bench import paired
    from experiments.gate1_14_policy import disc_table
    from experiments.gate1_bvsa_selectors import prefix_budget
    from scripts.llada_value_compile_gate import Gate
    k13.require_adoption()
    out.mkdir(parents=True, exist_ok=True)
    table = disc_table()
    scale = 128 ** -.5
    gen = torch.Generator(device="cuda").manual_seed(1729)
    states = {}
    started = time.time()
    with Gate() as gate:
        for length, batch in STATES:
            g.checkpoint()
            T = k10.tile_count(length)
            m0 = T - 1
            U, KV = 32 * batch, 8 * batch
            q = torch.randn(U, 32, 128, device="cuda", generator=gen).bfloat16() * 2
            k = torch.randn(KV, length, 128, device="cuda", generator=gen).bfloat16()
            k[:, 0] *= 4
            spike = torch.randint(0, length, (KV, 64), device="cuda", generator=gen)
            k.scatter_(1, spike[..., None].expand(-1, -1, 128), k.gather(1, spike[..., None].expand(-1, -1, 128)) * 3)
            f8 = k10.FP8Keys(KV, length + 64, 128, "cuda").extend(k, 64 * m0)
            lm_e = torch.empty((U, T, 32), device="cuda")
            lm_f = torch.empty_like(lm_e)
            lm_z = torch.empty_like(lm_e)
            cfg = k8.discovery_launch(table, T * batch)
            must = range(m0, T)
            ops = dict(
                exact_bf16=lambda: k8.llada_gqa_exact_discovery(q, k, scale, out=lm_e, **cfg),
                fast_lse=lambda: k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, scale, m0, length, out=lm_f),
                frozen_lse=lambda: k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, scale, m0, length, out=lm_z,
                                                                  mode="lse"))
            k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, scale, m0, length, out=lm_f)
            meta = {}
            for skip in (0.95, 0.90):
                B = prefix_budget(T, 1, skip)
                cap = min(m0, 2 * B)
                ws = k13.FloorWorkspace(U, T, 32, cap, T, "cuda")
                tag = f"select_geo_{int(round(skip * 100))}"
                ops[tag] = (lambda cap=cap, B=B, ws=ws: k13.select_principled(
                    lm_f, must, cap, 32 * B, form="r1_geo_row", tiles=T, mandatory_tiles=must, batch=batch, bos=True,
                    q=q, k=k, scale=scale, workspace=ws, floor=0))
                meta[tag] = dict(budget=B, cap=cap, commit_path="torch" if k10._pow2(32 * batch) * k10._pow2(cap) >
                                 4096 else "triton_single_launch")
            m = paired(ops, gate)
            fin = torch.isfinite(lm_z)
            err = float((lm_f[fin] - lm_z[fin]).abs().max())
            row = dict(length=length, batch=batch, tiles=T, units=U, kv_heads=KV, median_us=m,
                       fast_lse_speedup_vs_exact_bf16=m["exact_bf16"] / m["fast_lse"],
                       fast_lse_speedup_vs_frozen_lse=m["frozen_lse"] / m["fast_lse"],
                       fast_vs_frozen_max_abs_nat=err, selectors=meta,
                       fast_launch=k13.llada_fast_launch(KV, T), exact_launch=cfg)
            states[f"sdar_{length}_b{batch}"] = row
            print(f"sdar_{length}_b{batch}", {k_: round(v, 1) for k_, v in m.items()}, "fast/exact x",
                  round(row["fast_lse_speedup_vs_exact_bf16"], 3), "err", round(err, 5), flush=True)
            del q, k, f8, lm_e, lm_f, lm_z, ops
            torch.cuda.empty_cache()
        final = gate.snapshot()
    gated = {k_: v["fast_lse_speedup_vs_exact_bf16"] for k_, v in states.items() if v["length"] >= 32768}
    doc = dict(geometry="SDAR-8B: 32 query / 8 KV heads per request, 32 rows, D 128; batch flattened into heads",
               states=states, requirement_fast_over_exact_min=REQUIRED,
               min_fast_lse_speedup_32k_128k=min(gated.values()), pass_requirement=min(gated.values()) >= REQUIRED,
               timing="gate1_13_stage1_bench.paired: one CUDA graph of 20 calls per op, 31 shuffled rounds, median",
               gate_final=final, frozen_kernels=g.assert_frozen(), seconds=time.time() - started,
               device=torch.cuda.get_device_name(), torch=torch.__version__,
               source_sha256={p: g.sha(REPO / p) for p in (
                   "experiments/gate1_14_kernel_bench.py", "experiments/gate1_13_kernels.py",
                   "experiments/gate1_11_kernels.py", "experiments/gate1_8_kernels.py",
                   "experiments/gate1_13_stage1_bench.py")},
               adoption_sha256=g.sha(g.FAST_LSE_ADOPTION))
    g.write(out / "sdar_kernel_bench.json", doc, exist_ok=False)
    print("min fast/exact 32K-128K", round(doc["min_fast_lse_speedup_32k_128k"], 3), "pass", doc["pass_requirement"])


if __name__ == "__main__":
    main()
