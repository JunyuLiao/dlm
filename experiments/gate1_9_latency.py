"""Gate 1.9 Stage 1C: discovery-refresh latency of the recall-passing coarse-to-fine proxies (Direction A),
the fused dense-with-summary probe (Direction B), and the Gate 1.8 exact GQA discovery, against the fused
split-KV dense baseline (``SplitDenseFused``), in CUDA graphs.

States are synthetic geometries of the exposed panels: LLaDA2.2-mini (16 Q / 4 KV heads, 32-row block
queries, one mandatory KV64 tile) at 4K / 32K / 128K and B = 1, 4, 8 equal-length requests. Q/K/V are random
BF16 tensors of the geometry; every composite runs its real chain (coarse rows -> row-normalized top-M pool
-> pool exact discovery -> R1 / Exact Mass selection -> one-launch fold pack), so data-dependent work
(sorting, pool size, exact keep counts) is real even though values are random.

Ops (per state, randomized interleaved rounds of CUDA-graph replays, ``Gate`` asserts zero timed
captures/compiles):

* ``dense_s{s}``: Gate 1.8 ``SplitDenseFused`` (best split count = the dense baseline).
* ``dirB_s{s}`` / ``dirB_nosum_s{s}``: ``DenseSummary`` with / without the exact tile log-mass store.
* ``disc_v2``: Gate 1.8 frozen exp2 GQA exact discovery (frozen launch table).
* ``coarse_<proxy>_<cfg>``: Direction A coarse rows; ``topm_x{m}``; ``pooldisc_x{m}``; ``sel_*``; ``pack_s*``.
* Phase 2 composites: ``refresh_*`` (the full refresh chain of each arm) and ``held_s*`` (FoldedSparse
  consumer on an exact-count uniform map with ``B`` optional tiles per unit; real maps are timed in Stage 3).

Amortized per-call attention cost (nominal refresh fraction ``f``): Direction A ``held + f * refresh``;
Direction B ``(1 - f) * held + f * (dense_summary + select + pack)`` (a Direction B refresh call is itself an
exact dense call).
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True

LLADA = {"4k": (4064, 0.9805), "32k": (32736, 0.95), "128k": (131040, 0.95)}
F_NOMINAL = {"r4": 0.357, "rc2": 0.575}
COARSE = {
    # name: (summary kind, S, mode, probe rows per head)
    "a1_fp8_qp8_amax": ("fp8", 64, "amax", 8),
    "a1_fp8_qp4_amax": ("fp8", 64, "amax", 4),
    "a3_s32_stride_lse": ("stride", 32, "lse", 32),
    "a3_s16_stride_lse": ("stride", 16, "lse", 32),
    "a2_s8_mean_lse": ("mean", 8, "lse", 32),
}
# (tiles per program, tiles per iteration, warps, stages)
COARSE_CFG = ((8, 1, 4, 3), (16, 1, 4, 3), (16, 2, 4, 3), (32, 2, 4, 3), (32, 4, 8, 3), (16, 1, 8, 2),
              (32, 2, 8, 4), (64, 4, 8, 3), (64, 2, 4, 4))
POOL_CFG = ((1, 1, 4, 2), (2, 1, 4, 2), (2, 2, 4, 3), (4, 1, 4, 3), (4, 2, 8, 3), (4, 4, 8, 3), (8, 2, 8, 3))


def llada_state(label, batch, args, gate, rows):
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_9_kernels as k9
    from experiments.gate1_8_latency import Llada, graph_rounds, med, free, uniform_map
    from experiments.gate1_7_latency import ratio_ci
    from experiments.gate1_bvsa_selectors import prefix_budget

    length, skip = LLADA[label]
    G = Llada(length, batch)
    T, scale = G.tiles, G.scale
    m0 = (length - 32) // 64
    assert T - m0 == 1
    B = prefix_budget(T, T - m0, skip)
    cap = min(m0, max(3, math.ceil(2 * B)))
    total = 16 * B
    U, KV = G.units, G.kv
    must = range(m0, T)
    cfg = k8.discovery_launch(args.disc_table, T * batch)
    pool_cfg = k8.discovery_launch(args.disc_table, T * batch, pool=True)
    ops = {}
    # ---- dense baseline and Direction B
    dense = {s: k8.SplitDenseFused(U, KV, length, s, scale, "cuda") for s in (1, 2, 4, 8, 16, 32)}
    for s, op in dense.items():
        ops[f"dense_s{s}"] = (lambda op=op: op(G.q, G.k, G.v))
    dirb = {s: k9.DenseSummary(U, length, s, scale, "cuda") for s in (4, 8, 16, 32, 64)}
    for s, op in dirb.items():
        ops[f"dirB_s{s}"] = (lambda op=op: op(G.q, G.k, G.v))
    for s in (8, 16, 32):
        op = k9.DenseSummary(U, length, s, scale, "cuda", summary=False)
        ops[f"dirB_nosum_s{s}"] = (lambda op=op: op(G.q, G.k, G.v))
    # ---- exact discovery (Gate 1.8)
    ops["disc_v2"] = lambda: k8.llada_gqa_exact_discovery(G.q, G.k, scale, out=G.lm, **cfg)
    # ---- Direction A coarse summaries (built once at prefill / per commit; build costs recorded)
    k8buf, cs = k9.fp8_keys(G.k[:, :64 * m0])
    summaries = {"fp8": (k8buf, cs)}
    for kind, S in (("stride", 32), ("stride", 16), ("mean", 8)):
        buf = torch.empty((KV, m0 * S, 128), device="cuda", dtype=torch.bfloat16)
        k9.build_summaries(G.k, buf, first_tile=0, tiles=m0, S=S, mode=kind)
        summaries[(kind, S)] = (buf, None)
        ops[f"build_{kind}{S}_commit_tile"] = (lambda buf=buf, kind=kind, S=S: k9.build_summaries(
            G.k, buf, first_tile=m0 - 1, tiles=1, S=S, mode=kind))
    c32 = torch.empty((KV, 32, 128), device="cuda", dtype=torch.float8_e4m3fn)
    ops["build_fp8_commit_block"] = lambda: k9.fp8_keys(G.k[:, length - 64:length - 32], out=c32, chan_scale=cs)
    rowbuf = {p: torch.empty((KV, T, 4 * p), device="cuda").transpose(1, 2) for p in (4, 8, 32)}   # tile-major

    def coarse_op(name, tpp, tpi, warps, stages):
        kind, S, mode, probe = COARSE[name]
        summ, chan = summaries["fp8"] if kind == "fp8" else summaries[(kind, S)]
        return lambda: k9.coarse_scores(G.q, G.k, summ, scale, m0, out=rowbuf[probe], S=S, mode=mode, probe=probe,
                                        chan_scale=chan, tpp=tpp, tpi=tpi, warps=warps, stages=stages, rowout=True)
    for name in COARSE:
        for tpp, tpi, warps, stages in COARSE_CFG:
            S, probe = COARSE[name][1], COARSE[name][3]
            if S * tpi < 16 or (S * tpi > 128 and probe == 32):
                continue
            ops[f"coarse_{name}_c{tpp}x{tpi}w{warps}s{stages}"] = coarse_op(name, tpp, tpi, warps, stages)
    pools = {}
    for mult in (4, 8):
        size = min(m0, max(32, math.ceil(mult * B)))
        idx = torch.empty((KV, size + 1), device="cuda", dtype=torch.int32)
        scratch = torch.empty(KV * k9._pow2(m0), device="cuda", dtype=torch.int64)
        out = torch.empty((U, size + 1, 32), device="cuda")
        k9.coarse_scores(G.q, G.k, k8buf, scale, m0, out=rowbuf[8], S=64, mode="amax", probe=8, chan_scale=cs,
                         rowout=True)
        k9.topm_rownorm(rowbuf[8], m0, size, tiles=T, out=idx, scratch=scratch)
        capp = min(cap, size)
        ws_r1 = k9.ResidualWorkspace(U, size + 1, 32, capp, T, "cuda")
        ws_em = k9.ResidualWorkspace(U, size + 1, 32, min(B, size), T, "cuda")
        pools[mult] = dict(size=size, idx=idx, scratch=scratch, out=out, cap=capp, ws_r1=ws_r1, ws_em=ws_em)
        ops[f"topm_x{mult}"] = (lambda p=pools[mult]: k9.topm_rownorm(rowbuf[8], m0, p["size"], tiles=T, out=p["idx"],
                                                                      scratch=p["scratch"]))
        ops[f"pooldisc_x{mult}"] = (lambda p=pools[mult]: k8.llada_gqa_exact_discovery(
            G.q, G.k, scale, pool_idx=p["idx"], out=p["out"], **pool_cfg))
        for i, (tpp, tpi, warps, stages) in enumerate(POOL_CFG):
            pc = dict(tpp=tpp, tpi=tpi, warps=warps, stages=stages, fast=tpi == 1)   # exp2 kernel: one tile per iteration
            ops[f"pooldisc_x{mult}_p{i}"] = (lambda p=pools[mult], pc=pc: k8.llada_gqa_exact_discovery(
                G.q, G.k, scale, pool_idx=p["idx"], out=p["out"], **pc))
        k8.llada_gqa_exact_discovery(G.q, G.k, scale, pool_idx=idx, out=out, **pool_cfg)
        ops[f"sel_r1_pool_x{mult}"] = (lambda p=pools[mult]: k9.residual_select(
            p["out"], range(p["size"], p["size"] + 1), p["cap"], total, tiles=T, mandatory_tiles=must, batch=batch,
            pool_idx=p["idx"], workspace=p["ws_r1"]))
        ops[f"sel_r1bos_pool_x{mult}"] = (lambda p=pools[mult]: k9.residual_select(
            p["out"], range(p["size"], p["size"] + 1), p["cap"], total, tiles=T, mandatory_tiles=must, batch=batch,
            pool_idx=p["idx"], bos=True, q=G.q, k=G.k, scale=scale, workspace=p["ws_r1"]))
        ops[f"sel_em_pool_x{mult}"] = (lambda p=pools[mult]: k9.residual_select(
            p["out"], range(p["size"], p["size"] + 1), min(B, p["size"]), 0, tiles=T, mandatory_tiles=must,
            batch=batch, pool_idx=p["idx"], fixed=B, workspace=p["ws_em"]))
    # ---- full-mode selection on exact discovery
    k8.llada_gqa_exact_discovery(G.q, G.k, scale, out=G.lm, **cfg)
    ws_full = k9.ResidualWorkspace(U, T, 32, cap, T, "cuda")
    ws_full_em = k9.ResidualWorkspace(U, T, 32, B, T, "cuda")
    ops["sel_r1_full"] = lambda: k9.residual_select(G.lm, must, cap, total, tiles=T, mandatory_tiles=must,
                                                    batch=batch, workspace=ws_full)
    ops["sel_r1bos_full"] = lambda: k9.residual_select(G.lm, must, cap, total, tiles=T, mandatory_tiles=must,
                                                       batch=batch, bos=True, q=G.q, k=G.k, scale=scale,
                                                       workspace=ws_full)
    sw = k8.SelectWorkspace(G.lm, cap)
    ops["sel_wave_fused_g18"] = lambda: k8.select_fused(G.lm, must, 0.5, cap, workspace=sw)
    swe = k8.SelectWorkspace(G.lm, B)
    ops["sel_em_fused_g18"] = lambda: k8.select_fused(G.lm, must, 0., B, fixed=B, workspace=swe)
    ops["sel_em_full_r1kernel"] = lambda: k9.residual_select(G.lm, must, B, 0, tiles=T, mandatory_tiles=must,
                                                             batch=batch, fixed=B, workspace=ws_full_em)
    keep_u = uniform_map(U, T, m0, B, 7).cuda().contiguous()
    lists = {s: k8.FoldLists(1, U, T, s, "cuda") for s in (1, 2, 4, 8)}
    for s, fl in lists.items():
        ops[f"pack_s{s}"] = (lambda fl=fl: fl.pack(keep_u))
    held = {}
    for s in (1, 2, 4, 8):
        c = k8.FoldedSparse(U, T, s, scale, "cuda")
        c.pack(keep_u)
        held[s] = c
        ops[f"held_s{s}"] = (lambda c=c: c(G.q, G.k, G.v))
    samples, untimed1 = graph_rounds(ops, args.rounds, args.repeats, gate)
    m1 = {k: med(v) for k, v in samples.items()}
    for k, v in m1.items():
        rows.append(dict(state=f"llada_{label}", batch=batch, phase=1, op=k, us=v))
    del ops
    free()
    # ---- choices
    s_dense = min(dense, key=lambda s: m1[f"dense_s{s}"])
    s_dirb = min(dirb, key=lambda s: m1[f"dirB_s{s}"])
    s_held = min(held, key=lambda s: m1[f"held_s{s}"])
    best_cfg = {}
    for name in COARSE:
        keys = [k for k in m1 if k.startswith(f"coarse_{name}_c")]
        best = min(keys, key=lambda k: m1[k])
        c = best.rsplit("_c", 1)[1]
        tpp, rest = c.split("x")
        tpi, rest = rest.split("w")
        warps, stages = rest.split("s")
        best_cfg[name] = (int(tpp), int(tpi), int(warps), int(stages))
    best_pool = {}
    for mult in pools:
        cands = {"frozen": pool_cfg}
        for i, (tpp, tpi, warps, stages) in enumerate(POOL_CFG):
            cands[f"p{i}"] = dict(tpp=tpp, tpi=tpi, warps=warps, stages=stages, fast=tpi == 1)
        key = min(cands, key=lambda c: m1[f"pooldisc_x{mult}" if c == "frozen" else f"pooldisc_x{mult}_{c}"])
        best_pool[mult] = cands[key]
    fl = lists[s_held]
    # ---- phase 2: paired composites
    ops = {"dense": (lambda op=dense[s_dense]: op(G.q, G.k, G.v)),
           "held": (lambda c=held[s_held]: c(G.q, G.k, G.v))}

    def dirb_refresh():
        dirb[s_dirb](G.q, G.k, G.v)
        keep = k9.residual_select(dirb[s_dirb].lm, must, cap, total, tiles=T, mandatory_tiles=must, batch=batch,
                                  workspace=ws_full)
        return fl.pack(keep).full_block_cnt
    ops["refresh_dirB_r1"] = dirb_refresh
    ops["dirB"] = (lambda op=dirb[s_dirb]: op(G.q, G.k, G.v))

    def exact_refresh(kind):
        def run():
            lm = k8.llada_gqa_exact_discovery(G.q, G.k, scale, out=G.lm, **cfg)
            if kind == "r1":
                keep = k9.residual_select(lm, must, cap, total, tiles=T, mandatory_tiles=must, batch=batch,
                                          workspace=ws_full)
            elif kind == "r1bos":
                keep = k9.residual_select(lm, must, cap, total, tiles=T, mandatory_tiles=must, batch=batch, bos=True,
                                          q=G.q, k=G.k, scale=scale, workspace=ws_full)
            elif kind == "wave":
                keep = k8.select_fused(lm, must, 0.5, cap, workspace=sw)
            else:
                keep = k8.select_fused(lm, must, 0., B, fixed=B, workspace=swe)
            return fl.pack(keep).full_block_cnt
        return run
    for kind in ("r1", "r1bos", "wave", "em"):
        ops[f"refresh_exact_{kind}"] = exact_refresh(kind)

    def a5_refresh(name, mult, kind):
        kind_s, S, mode, probe = COARSE[name]
        summ, chan = summaries["fp8"] if kind_s == "fp8" else summaries[(kind_s, S)]
        tpp, tpi, warps, stages = best_cfg[name]
        p = pools[mult]
        pc = best_pool[mult]

        def run():
            k9.coarse_scores(G.q, G.k, summ, scale, m0, out=rowbuf[probe], S=S, mode=mode, probe=probe,
                             chan_scale=chan, tpp=tpp, tpi=tpi, warps=warps, stages=stages, rowout=True)
            k9.topm_rownorm(rowbuf[probe], m0, p["size"], tiles=T, out=p["idx"], scratch=p["scratch"])
            lm = k8.llada_gqa_exact_discovery(G.q, G.k, scale, pool_idx=p["idx"], out=p["out"], **pc)
            cols = range(p["size"], p["size"] + 1)
            if kind == "em":
                keep = k9.residual_select(lm, cols, min(B, p["size"]), 0, tiles=T, mandatory_tiles=must, batch=batch,
                                          pool_idx=p["idx"], fixed=B, workspace=p["ws_em"])
            else:
                keep = k9.residual_select(lm, cols, p["cap"], total, tiles=T, mandatory_tiles=must, batch=batch,
                                          pool_idx=p["idx"], bos=kind == "r1bos", q=G.q, k=G.k, scale=scale,
                                          workspace=p["ws_r1"])
            return fl.pack(keep).full_block_cnt
        return run
    for name in COARSE:
        ops[f"refresh_a5_{name}_x4_r1"] = a5_refresh(name, 4, "r1")
    for mult in (4, 8):
        ops[f"refresh_a5_a1_fp8_qp8_amax_x{mult}_r1bos"] = a5_refresh("a1_fp8_qp8_amax", mult, "r1bos")
        ops[f"refresh_a5_a1_fp8_qp8_amax_x{mult}_em"] = a5_refresh("a1_fp8_qp8_amax", mult, "em")
    ops["refresh_a5_a1_fp8_qp8_amax_x8_r1"] = a5_refresh("a1_fp8_qp8_amax", 8, "r1")
    samples2, untimed2 = graph_rounds(ops, args.rounds, args.repeats, gate)
    m2 = {k: med(v) for k, v in samples2.items()}
    for k, v in m2.items():
        rows.append(dict(state=f"llada_{label}", batch=batch, phase=2, op=k, us=v))
    dense_us = m2["dense"]
    ratios = {k: ratio_ci(samples2[k], samples2["dense"]) for k in samples2 if k != "dense"}
    amort = {}
    for sched, f in F_NOMINAL.items():
        for k in m2:
            if not k.startswith("refresh_"):
                continue
            if k == "refresh_dirB_r1":
                cost = (1 - f) * m2["held"] + f * m2[k]
            else:
                cost = m2["held"] + f * m2[k]
            amort[f"{k}@{sched}"] = dict(us=cost, vs_dense=cost / dense_us)
    del ops
    free()
    return dict(state=f"llada_{label}", model="llada", batch=batch, length=length, tiles=T, m0=m0, budget=B, cap=cap,
                skip_target=skip, pool_sizes={m: p["size"] for m, p in pools.items()},
                choices=dict(dense_splits=s_dense, dirB_splits=s_dirb, held_splits=s_held, coarse=best_cfg,
                             disc_v2=cfg, pool_disc_v2=pool_cfg, pool_disc_tuned=best_pool),
                phase1_us=m1, phase2_us=m2, refresh_vs_dense=ratios, amortized_nominal=amort, f_nominal=F_NOMINAL,
                untimed_counters=dict(phase1=untimed1, phase2=untimed2))


def dg_state(label, args, gate, rows):
    """DiffusionGemma GW-like geometry (Gate 1.7 planted-stress Geometry): dense, exact discovery, pool discovery."""
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments.gate1_8_latency import OPERATOR, graph_rounds, med, free
    from experiments.gate1_7_latency import Geometry, ratio_ci

    gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
    length = {"45k": 45000, "128k": 131072}[label]
    tiles = math.ceil(length / 64)
    m0 = tiles - 4
    G = Geometry("diffusiongemma", length, m0, gqa)
    G.plant_stress(11)
    B = 64
    units = G.h * math.ceil(G.n / 128)
    ops = {f"dense_s{s}": (lambda s=s: G.dense(0, s)) for s in (1, 2, 4, 8)}
    ops["disc_exact"] = G.discover
    for mult in (4, 8):
        size = min(m0, max(32, mult * B))
        gen = torch.Generator().manual_seed(mult)
        idx = torch.stack([torch.randperm(m0, generator=gen)[:size] for _ in range(G.hk)])
        idx = torch.cat((idx, torch.arange(m0, tiles).expand(G.hk, -1)), 1).int().cuda().contiguous()
        out = torch.empty((units, idx.shape[1], 128), device="cuda")
        ops[f"pooldisc_x{mult}"] = (lambda idx=idx, out=out: k8.dg_pool_exact_discovery(
            G.raw_q[0], G.cache_native, G.table, G.length, idx, 1., out=out, **gqa))
    samples, untimed = graph_rounds(ops, args.rounds, args.repeats, gate)
    s_dense = min((1, 2, 4, 8), key=lambda s: med(samples[f"dense_s{s}"]))
    samples["dense"] = samples[f"dense_s{s_dense}"]
    m = {k: med(v) for k, v in samples.items()}
    for k, v in m.items():
        rows.append(dict(state=f"dg_{label}", batch=1, phase=2, op=k, us=v))
    ratios = {k: ratio_ci(samples[k], samples["dense"]) for k in samples if not k.startswith("dense")}
    out = dict(state=f"dg_{label}", model="dg", batch=1, length=length, tiles=tiles, m0=m0, budget=B,
               choices=dict(dense_splits=s_dense), phase2_us=m, vs_dense=ratios, untimed_counters=untimed,
               note="Direction A coarse proxy kernels are LLaDA-geometry (128-dim, 4 heads per KV head); the DG "
                    "row records exact and pool discovery against DG dense (paged FA4 split-KV)")
    del ops, G
    free()
    return out


def bench(args):
    import torch
    from experiments import gate1_9_common as c
    from scripts.llada_value_compile_gate import Gate

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.cuda.get_device_capability() == (9, 0)
    rows, results = [], {}
    with torch.inference_mode(), Gate() as gate:
        for spec in args.states:
            c.checkpoint()
            started = time.time()
            model, label, *rest = spec.split(":")
            if model == "llada":
                for batch in (int(x) for x in (rest[0].split(",") if rest else ["1"])):
                    s = llada_state(label, batch, args, gate, rows)
                    s["seconds"] = time.time() - started
                    key = f"{s['state']}_b{batch}"
                    results[key] = s
                    c.write(out / f"state_{key}.json", s)
                    r = s["refresh_vs_dense"]
                    print(key, "dense_us", round(s["phase2_us"]["dense"], 1),
                          {k: round(v["ratio"], 3) for k, v in r.items() if k.startswith("refresh") or k == "dirB"},
                          flush=True)
            else:
                s = dg_state(label, args, gate, rows)
                s["seconds"] = time.time() - started
                results[f"{s['state']}_b1"] = s
                c.write(out / f"state_{s['state']}_b1.json", s)
                print(s["state"], "dense_us", round(s["phase2_us"]["dense"], 1),
                      {k: round(v["ratio"], 3) for k, v in s["vs_dense"].items()}, flush=True)
    name = "discovery_latency_components.csv"
    with (out / name).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["state", "batch", "phase", "op", "us"])
        w.writeheader()
        w.writerows(rows)
    files = sorted(p.name for p in out.glob("state_*.json")) + [name]
    c.write(out / f"receipt_{args.tag}.json", dict(
        status="complete", states=args.states, gate_final=gate.snapshot(), timed_captures=0, timed_compiles=0,
        rounds=args.rounds, repeats=args.repeats, torch=torch.__version__, device=torch.cuda.get_device_name(),
        disc_config=str(args.disc_config), disc_config_sha256=c.sha(args.disc_config),
        source_sha256={str(p.relative_to(REPO)): c.sha(p) for p in (
            Path(__file__), REPO / "experiments/gate1_9_kernels.py", REPO / "experiments/gate1_8_kernels.py",
            REPO / "experiments/gate1_8_latency.py", REPO / "experiments/gate1_7_latency.py")},
        files={f: c.sha(out / f) for f in files},
        method="CUDA graphs per op; randomized interleaved rounds (seed 1729); medians; paired round-bootstrap "
               "(10000) ratio CIs; random BF16 Q/K/V of the panel geometry; composites run the full chain"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--states", nargs="+", required=True, help="llada:<4k|32k|128k>[:1,4,8] or dg:<45k|128k>")
    parser.add_argument("--tag", default="llada")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    from experiments import gate1_9_common as c
    import experiments.gate1_9_kernels  # noqa: F401  (pre-import before any inherited harness)
    args.disc_config = c.G18_DISC_CONFIG
    args.disc_table = tuple(json.loads(Path(args.disc_config).read_text())["llada_discovery"])
    os.umask(0o077)
    c.checkpoint()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE))
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    c.bind_caches()
    if any(s.startswith("dg") for s in args.states):
        if any(s.startswith("llada") for s in args.states):
            raise SystemExit("Time LLaDA and DiffusionGemma states in separate processes")
        from experiments.gate0_diffusiongemma_runner import bind_runtime
        binding = bind_runtime(c.STUDY / "private_cache" / "fa4_local_fix")
        assert binding["FA4_LOCAL_FIX"] == "1" and binding["FIX_51994"] == "1"
    args.output = args.output.resolve()
    bench(args)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
