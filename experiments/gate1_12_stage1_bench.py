"""Gate 1.12 Stage 1 selector bench: graph-timed ``select_l2mr`` (l2_unit / l2_rowmax / l2_rowmean) vs
``gate1_10_kernels.select_floored_r1`` (same log masses, cap 2B, total, floor 0, bos) and vs the frozen Gate 1.11
``select_floored_fast`` (f1, floor q) on LLaDA 32K / 128K at B = 1, 4, 8 (prefix budget at 95 % skip) and DG 45K
(B = 64, 256) / 128K (B = 102) geometries (all-row FP8 lse discovery on random tensors; ``Gate`` asserts zero timed
captures / compiles). Requirement: select_l2mr <= 1.05x select_floored_r1. Writes ``selector_bench.json``.

Usage (host execution through ``scripts/gpu_reservation.py exec``): ``gate1_12_stage1_bench.py <output_dir>``
"""
import json
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def timed(fn, gate, reps=20, rounds=21):
    import torch
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    before = gate.snapshot()
    out = []
    for _ in range(rounds):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1e3 / reps)
    assert gate.snapshot() == before
    out.sort()
    return out[len(out) // 2]


def main():
    out = Path(sys.argv[1]).resolve()
    from experiments import gate1_12_common as g12
    c = g12.configure()
    g12.preimport()
    os.umask(0o077)
    c.checkpoint()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE))
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    c.bind_caches()
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_11_policy as p11
    from experiments import gate1_12_kernels as k12
    from experiments.gate1_bvsa_selectors import prefix_budget
    from scripts.llada_value_compile_gate import Gate
    torch.backends.cuda.matmul.allow_tf32 = False
    out.mkdir(parents=True, exist_ok=True)
    f1 = p11.parse_arm111("f1:2:fl=q:bos=1:disc=afp8:dm=lse")
    res, started = {}, time.time()
    gen = torch.Generator(device="cuda").manual_seed(17)
    with torch.inference_mode(), Gate() as gate:
        for length, batch in ((33856, 1), (33856, 4), (33856, 8), (131072, 1), (131072, 4), (131072, 8)):
            T = k10.tile_count(length)
            m0 = T - 1
            must = range(m0, T)
            B = prefix_budget(T, 1, 0.95)
            cap = min(m0, max(3, 2 * B))
            q = torch.randn(16 * batch, 32, 128, device="cuda", generator=gen).bfloat16() * 2
            k = torch.randn(4 * batch, length, 128, device="cuda", generator=gen).bfloat16()
            k[:, 0] *= 4
            f8 = k10.FP8Keys(4 * batch, length + 64, 128, "cuda").extend(k, 64 * m0)
            lm = k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, 128 ** -.5, m0, length, mode="lse").clone()
            fw = k10.FloorWorkspace(16 * batch, T, 32, cap, T, "cuda")
            q1, c1, fl1 = p11.plan(f1, B, m0)
            fw1 = k10.FloorWorkspace(16 * batch, T, 32, c1, T, "cuda")
            kw = dict(tiles=T, mandatory_tiles=must, batch=batch, bos=True, q=q, k=k, scale=128 ** -.5)
            row = dict(length=length, batch=batch, budget=B, cap=cap)
            row["select_floored_r1_us"] = timed(lambda: k10.select_floored_r1(lm, must, cap, 16 * B, floor=0,
                                                                              workspace=fw, **kw), gate)
            row["select_f1_fast_us"] = timed(lambda: k11.select_floored_fast(lm, must, c1, 16 * q1, floor=fl1,
                                                                             workspace=fw1, rank="residual", **kw),
                                             gate)
            for mode in k12.L2_MODES:
                row[f"{mode}_us"] = timed(lambda: k12.select_l2mr(lm, must, cap, 16 * B, mode=mode, workspace=fw,
                                                                  **kw), gate)
                row[f"{mode}_ratio_vs_r1"] = row[f"{mode}_us"] / row["select_floored_r1_us"]
            res[f"llada_{length}_b{batch}"] = row
            print(f"llada_{length}_b{batch}", {k_: round(v, 3) for k_, v in row.items() if "ratio" in k_}, flush=True)
            del q, k, f8, lm, fw, fw1
        for length, B in ((45056, 64), (45056, 256), (131072, 102)):
            T = k10.tile_count(length)
            m0 = (length - 256) // 64
            must, cols = range(m0, T), range(m0, T + 1)
            cap = min(m0, 2 * B)
            pages = (length + 15) // 16
            cache = torch.randn(pages, 2, 16, 1024, device="cuda", generator=gen).bfloat16() * .2
            table = torch.arange(pages, device="cuda", dtype=torch.int32)
            q = (torch.randn(256, 16, 512, device="cuda", generator=gen).bfloat16() * .2).transpose(0, 1)
            f8 = k10.FP8Keys(2, length + 64, 512, "cuda").extend(cache, 64 * m0, table)
            ext = torch.empty(32, T + 1, 128, device="cuda")
            k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, length, out=ext, mode="lse",
                                        qh=q.stride(0), qr=q.stride(1))
            k11.bos_phantom_inplace(ext, T, ext[:, 1].clone())
            fw = k10.FloorWorkspace(32, T + 1, 128, cap, T, "cuda")
            q1, c1, fl1 = p11.plan(f1, B, m0)
            fw1 = k10.FloorWorkspace(32, T + 1, 128, c1, T, "cuda")
            row = dict(length=length, budget=B, cap=cap)
            row["select_floored_r1_us"] = timed(lambda: k10.select_floored_r1(
                ext, cols, cap, 32 * B, floor=0, tiles=T, mandatory_tiles=must, workspace=fw), gate)
            row["select_f1_fast_us"] = timed(lambda: k11.select_floored_fast(
                ext, cols, c1, 32 * q1, floor=fl1, tiles=T, mandatory_tiles=must, workspace=fw1, rank="residual"),
                gate)
            for mode in k12.L2_MODES:
                row[f"{mode}_us"] = timed(lambda: k12.select_l2mr(ext, cols, cap, 32 * B, mode=mode, tiles=T,
                                                                  mandatory_tiles=must, workspace=fw), gate)
                row[f"{mode}_ratio_vs_r1"] = row[f"{mode}_us"] / row["select_floored_r1_us"]
            res[f"dg_{length}_B{B}"] = row
            print(f"dg_{length}_B{B}", {k_: round(v, 3) for k_, v in row.items() if "ratio" in k_}, flush=True)
            del cache, table, q, f8, ext, fw, fw1
        final_gate = gate.snapshot()
    worst = {m: max(r[f"{m}_ratio_vs_r1"] for r in res.values()) for m in k12.L2_MODES}
    c.write(out / "selector_bench.json", dict(
        states=res, worst_ratio_vs_r1=worst, requirement=1.05, within={m: w <= 1.05 for m, w in worst.items()},
        gate_final=final_gate, timed_captures=0, timed_compiles=0, seconds=time.time() - started,
        device=torch.cuda.get_device_name(), torch=torch.__version__,
        source_sha256={p: c.sha(REPO / p) for p in ("experiments/gate1_12_stage1_bench.py",
                                                    "experiments/gate1_12_kernels.py",
                                                    "experiments/gate1_10_kernels.py",
                                                    "experiments/gate1_11_kernels.py")}))
    print("worst ratio", worst, flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
