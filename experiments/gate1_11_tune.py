"""Gate 1.11 Stage 1 launch-config sweep: single-launch all-row native-FP8 discovery (LLaDA / DiffusionGemma,
amax / lse) against exact BF16 GQA discovery (Gate 1.8 LLaDA frozen launch table; Gate 1.6 DG grouped kernel) and
the Gate 1.10 Q_probe kernel at qp=32 (the accuracy-safe Gate 1.10 diagnostic). Each op is timed as a CUDA graph
of ``reps`` launches (median of ``rounds`` replays). Output: ``tune.json`` with every candidate and the chosen
per-geometry launch table (bitwise-identical outputs across configs are asserted by the kernel tests).
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def timed(fn, reps=20, rounds=15):
    import torch
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    out = []
    for _ in range(rounds):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b) * 1e3 / reps)
    del g
    out.sort()
    return out[len(out) // 2]


def llada(length, batch, args, table):
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    gen = torch.Generator(device="cuda").manual_seed(1729)
    q = torch.randn(16 * batch, 32, 128, device="cuda", generator=gen).bfloat16()
    k = torch.randn(4 * batch, length, 128, device="cuda", generator=gen).bfloat16()
    T = k10.tile_count(length)
    m0 = T - 1
    scale = 128 ** -.5
    f8 = k10.FP8Keys(4 * batch, length + 64, 128, "cuda").extend(k, 64 * m0)
    out = torch.empty(16 * batch, T, 32, device="cuda")
    res = dict(length=length, batch=batch, tiles=T)
    cfg = k8.discovery_launch(table, T * batch)
    res["exact_bf16"] = timed(lambda: k8.llada_gqa_exact_discovery(q, k, scale, out=out, **cfg))
    work = k10.QProbeWork(4 * batch, 4, list(range(32)), 1, 32, T, 128, "cuda")
    res["g110_qp32_amax"] = timed(lambda: k10.fp8_qprobe_discovery(q, k, f8.buf, f8.chan, scale, m0, length,
                                                                    work=work, group=4, mode="amax"))
    work8 = k10.QProbeWork(4 * batch, 4, k10.probe_index(32, 8), 1, 8, T, 128, "cuda")
    res["g110_qp8_amax"] = timed(lambda: k10.fp8_qprobe_discovery(q, k, f8.buf, f8.chan, scale, m0, length,
                                                                   work=work8, group=4, mode="amax"))
    cands = {}
    for tpp, tpi, warps, stages in itertools.product((4, 8, 16, 32, 64, 128), (1, 2, 4), (4, 8), (2, 3, 4)):
        if tpp % tpi:
            continue
        c = dict(tpp=tpp, tpi=tpi, warps=warps, stages=stages)
        key = "tpp{tpp}_tpi{tpi}_w{warps}_s{stages}".format(**c)
        try:
            cands[key] = dict(cfg=c, amax=timed(lambda: k11.llada_fp8_allrow_discovery(
                q, k, f8.buf, f8.chan, scale, m0, length, out=out, mode="amax", cfg=c), reps=10, rounds=7))
        except Exception as e:                                   # resource limits on some configs
            cands[key] = dict(cfg=c, error=repr(e)[:200])
    ok = {kk: v for kk, v in cands.items() if "amax" in v}
    best = sorted(ok, key=lambda kk: ok[kk]["amax"])[:4]
    for kk in best:                                               # re-time the top-4 precisely, both modes
        c = ok[kk]["cfg"]
        ok[kk]["amax_fine"] = timed(lambda: k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, scale, m0, length,
                                                                            out=out, mode="amax", cfg=c))
        ok[kk]["lse_fine"] = timed(lambda: k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, scale, m0, length,
                                                                           out=out, mode="lse", cfg=c))
    win = min(best, key=lambda kk: ok[kk]["amax_fine"] + ok[kk]["lse_fine"])
    res.update(candidates=cands, best=win, best_cfg=ok[win]["cfg"], allrow_amax=ok[win]["amax_fine"],
               allrow_lse=ok[win]["lse_fine"])
    res["speedup_vs_exact_amax"] = res["exact_bf16"] / res["allrow_amax"]
    res["speedup_vs_exact_lse"] = res["exact_bf16"] / res["allrow_lse"]
    res["k8_bytes"] = 4 * batch * 64 * m0 * 128
    res["allrow_amax_tbps"] = res["k8_bytes"] / res["allrow_amax"] / 1e6
    del q, k, f8, out
    torch.cuda.empty_cache()
    return res


def dg(length, args):
    import torch
    from experiments import gate1_6_dg_gqa_discovery as g6
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    from experiments.gate1_8_latency import OPERATOR
    gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
    gen = torch.Generator(device="cuda").manual_seed(1729)
    ps, n = 16, 256
    pages = (length + ps - 1) // ps
    cache = (torch.randn(pages, 2, ps, 1024, device="cuda", generator=gen) * 0.2).bfloat16()
    table = torch.randperm(pages, device="cuda", generator=gen).int()
    query = (torch.randn(n, 16, 512, device="cuda", generator=gen) * 0.2).bfloat16()
    q = query.transpose(0, 1)
    T = k10.tile_count(length)
    m0 = T - 4
    f8 = k10.FP8Keys(2, length + 64, 512, "cuda").extend(cache, 64 * m0, table)
    out = torch.empty(32, T + 1, 128, device="cuda")
    lm = torch.empty(32, T, 128, device="cuda")
    res = dict(length=length, tiles=T, gqa=gqa)
    res["exact_bf16"] = timed(lambda: g6.dg_gqa_exact_discovery(query, cache, table, length, 1., out=lm, **gqa))
    work = k10.QProbeWork(2, 8, k10.unit_probe_rows(n, 32, 128), 2, 32, T, 512, "cuda")
    res["g110_qp32_amax"] = timed(lambda: k10.fp8_qprobe_discovery(q, cache, f8.buf, f8.chan, 1., m0, length,
                                                                    work=work, group=8, mode="amax", table=table,
                                                                    qh=q.stride(0), qr=q.stride(1)))
    cands = {}
    for tpp, tpi, warps, stages, rows in itertools.product((16, 32, 64, 128), (1, 2), (4, 8), (2, 3, 4), (16, 128)):
        if tpp % tpi:
            continue
        c = dict(tpp=tpp, tpi=tpi, warps=warps, stages=stages, rows=rows)
        key = "tpp{tpp}_tpi{tpi}_w{warps}_s{stages}_r{rows}".format(**c)
        try:
            cands[key] = dict(cfg=c, amax=timed(lambda: k11.dg_fp8_allrow_discovery(
                q, cache, table, f8.buf, f8.chan, m0, length, out=out, mode="amax", cfg=c), reps=5, rounds=5))
        except Exception as e:
            cands[key] = dict(cfg=c, error=repr(e)[:200])
    ok = {kk: v for kk, v in cands.items() if "amax" in v}
    best = sorted(ok, key=lambda kk: ok[kk]["amax"])[:4]
    for kk in best:
        c = ok[kk]["cfg"]
        ok[kk]["amax_fine"] = timed(lambda: k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, length,
                                                                         out=out, mode="amax", cfg=c), reps=10)
        ok[kk]["lse_fine"] = timed(lambda: k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, length,
                                                                        out=out, mode="lse", cfg=c), reps=10)
    win = min(best, key=lambda kk: ok[kk]["amax_fine"] + ok[kk]["lse_fine"])
    res.update(candidates=cands, best=win, best_cfg=ok[win]["cfg"], allrow_amax=ok[win]["amax_fine"],
               allrow_lse=ok[win]["lse_fine"])
    res["speedup_vs_exact_amax"] = res["exact_bf16"] / res["allrow_amax"]
    res["speedup_vs_exact_lse"] = res["exact_bf16"] / res["allrow_lse"]
    del cache, query, f8, out, lm
    torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--llada", nargs="*", default=["4096x1", "32768x1", "32768x4", "32768x8", "131072x1",
                                                       "131072x4", "131072x8"])
    parser.add_argument("--dg", nargs="*", type=int, default=[46080, 131072])
    args = parser.parse_args()
    from experiments import gate1_11_common as c
    os.umask(0o077)
    c.checkpoint()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE))
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    c.bind_caches()
    import torch
    table = tuple(c.read(c.G18_DISC_CONFIG)["llada_discovery"])
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rec = dict(llada={}, dg={})
    with torch.inference_mode():
        for spec in args.llada:
            c.checkpoint()
            length, batch = (int(x) for x in spec.split("x"))
            r = llada(length, batch, args, table)
            rec["llada"][spec] = r
            print("llada", spec, "exact", round(r["exact_bf16"], 1), "qp32(g110)", round(r["g110_qp32_amax"], 1),
                  "qp8", round(r["g110_qp8_amax"], 1), "allrow amax", round(r["allrow_amax"], 1), "lse",
                  round(r["allrow_lse"], 1), r["best"], "x", round(r["speedup_vs_exact_amax"], 2),
                  "TB/s", round(r["allrow_amax_tbps"], 2), flush=True)
        for length in args.dg:
            c.checkpoint()
            r = dg(length, args)
            rec["dg"][str(length)] = r
            print("dg", length, "exact", round(r["exact_bf16"], 1), "qp32(g110)", round(r["g110_qp32_amax"], 1),
                  "allrow amax", round(r["allrow_amax"], 1), "lse", round(r["allrow_lse"], 1), r["best"], "x",
                  round(r["speedup_vs_exact_amax"], 2), flush=True)
    rec.update(device=torch.cuda.get_device_name(), torch=torch.__version__,
               source_sha256={p: c.sha(REPO / p) for p in ("experiments/gate1_11_tune.py",
                                                           "experiments/gate1_11_kernels.py")})
    c.write(out / "tune.json", rec)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
