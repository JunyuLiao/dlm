"""Gate 1.13 own-mask real-mask latency (two-tier), copy-adapted from the Gate 1.12 harness
(``gate1_12_latency.py``, itself on the frozen Gate 1.11 harness, e4fdf1e8 kernels): the frozen Gate 1.13 winner
(single-launch all-row native-FP8 ``lse`` discovery - the Gate 1.13 fast ``lse`` kernel when adopted, else the frozen
e4fdf1e8 ``lse`` - + ``select_principled`` (zero floor, zero cummin, cap 2B) + bos_subtract + FoldLists +
FoldedSparse) against fused split-KV dense, canonical Gate 1.8 Exact Mass (EM@b: exact BF16 discovery, Gate 1.8
fused fixed-count select, pure pruning) and same-discovery all-row FP8 Sub-EM@b (the winner's discovery, the
same-kernel fixed-count commit, the same BOS-0-fold consumer), b on a grid of 0.5..3 x B. The Gate 1.11 ``f1_amax``
and Gate 1.11B ``f1_lse`` refresh chains are timed in the same rounds as references.

Per state: CUDA graphs, randomized interleaved rounds, ``Gate`` asserts zero timed captures / compiles. Held
calls replay the winner's own recorded real layer maps (``masks``) or, on the 128K planted-stress geometry, the
winner rule's own maps; EM / Sub-EM held calls use exact-count uniform maps. Amortized per-call cost = held +
f x refresh + commit / (N/C), f the refresh fraction under r = 4 from native canvas-call histograms, ``commit`` the
FP8 key copy of one committed block. B_lat = the largest grid budget whose amortized cost is <= the winner's.
Kernel components are reported separately: discovery (fast ``lse`` vs e4fdf1e8 ``lse`` vs ``amax`` vs exact BF16)
and selector (``select_principled`` vs ``select_floored_r1`` vs ``select_l2mr`` at the same cap / total / floor 0).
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
GRID = (0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3)
VARIANTS = (("f1", "amax"), ("f1", "lse"))
F1_ARM = "f1:2:fl=q:bos=1:disc=afp8:dm=lse"


def hist_of(leaf):
    from experiments.gate1_9_pareto import hist_of as h
    return h(leaf)


def fraction(hist, arm):
    from experiments.gate1_8_latency import fractions
    f, calls = fractions([h for h in hist if h], arm)
    canvases = sum(len([n for n in h if n]) for h in hist if h)
    return sum(f.values()), calls, calls / max(canvases, 1)


def _commit_op(f8, k, s0, s1, table=None):
    from experiments.gate1_10_latency import _commit_op as c
    return c(f8, k, s0, s1, table)


def _amortizer(samples, m2, nc):
    import numpy as np
    from experiments.gate1_7_latency import ratio_ci
    dense_r = np.asarray(samples["dense"])
    commit = np.asarray(samples["commit_fp8"]) / nc

    def amort(held_op, refresh_op, f, fp8=False):
        r = np.asarray(samples[held_op]) + f * np.asarray(samples[refresh_op]) + (commit if fp8 else 0.)
        return dict(held_us=m2[held_op], refresh_us=m2[refresh_op], f=f,
                    commit_us_per_call=float(np.median(commit)) if fp8 else 0., amortized_us=float(np.median(r)),
                    vs_dense=ratio_ci(r, dense_r), samples=r)
    return amort


def _finish(arms, budgets, B, m0, arm_key):
    ref = arms["winner"]["amortized_us"]
    blat = {fam: max([b for b in budgets if arms[f"{fam}@{b}"]["amortized_us"] <= ref], default=None)
            for fam in ("em", "subem")}
    em2b = arms.get(f"em@{min(m0, 2 * B)}")
    emb = arms.get(f"em@{min(m0, B)}")
    out = dict(b_lat=blat, winner_vs_em2b_speedup=(em2b["amortized_us"] / ref - 1) if em2b else None,
               winner_vs_emb_speedup=(emb["amortized_us"] / ref - 1) if emb else None)
    if em2b is not None:
        from experiments.gate1_7_latency import ratio_ci
        out["winner_vs_em2b_ratio"] = ratio_ci(arms["winner"]["samples"], em2b["samples"])
    for v in arms.values():
        v.pop("samples", None)
    return out


def llada_state(spec, batch, args, gate, rows):
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_11_policy as p11
    from experiments import gate1_12_kernels as k12
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    from experiments.gate1_8_latency import Llada, graph_rounds, med, free, uniform_map
    from experiments.gate1_8_policy import parse_arm as parse18
    from experiments.gate1_7_latency import load_real_masks, unit_stats
    from live_common import tail

    arm = p13.parse_arm113(args.arm)
    assert arm.is_principled and arm.disc in ("afp8", "fast") and arm.dmode == "lse"
    if spec["kind"] == "real":
        everything, chosen, hashes = load_real_masks(spec["masks"], 20)
        ref = chosen[0]
        length, m0, B = ref["length"], ref["m0"], ref["budget"]
        maps1 = [m["keep"] for m in chosen]
        stats = dict(all=unit_stats(everything), timed=unit_stats(chosen))
    else:
        length, B = spec["length"], spec["budget"]
        m0 = math.ceil(length / 64) - 1
        hashes, stats, maps1 = [], None, None
    G = Llada(length, batch)
    T, scale, U, KV = G.tiles, G.scale, G.units, G.kv
    must = range(m0, T)
    quota, cap, floor = p13.plan(arm, B, m0)
    total = 16 * quota
    cfg = k8.discovery_launch(args.disc_table, T * batch)
    if maps1 is None:            # 128K stress: the rule's maps on the Gate 1.7 planted-stress geometry (as Gate 1.9)
        from experiments.gate1_7_latency import Geometry
        from experiments.gate1_8_latency import OPERATOR
        gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
        geo = Geometry("llada22_mini", length, m0, gqa)
        geo.plant_stress(spec.get("seed", 11))
        lm = geo.discover().contiguous()
        keep = k13.select_principled(lm, must, cap, total, form=arm.rank, tiles=T, mandatory_tiles=must,
                                     floor=floor).cpu()
        del geo, lm
        free()
        gen = torch.Generator().manual_seed(5)
        maps1 = [keep] + [keep[torch.randperm(16, generator=gen)] for _ in range(19)]
        stats = dict(all=unit_stats([dict(keep=keep, m0=m0, cap=cap, budget=B)]))
    maps = [torch.cat([maps1[(l + b) % len(maps1)] for b in range(batch)]).cuda().contiguous() for l in range(20)]
    ops = {}
    dense = {s: k8.SplitDenseFused(U, KV, length, s, scale, "cuda") for s in (1, 2, 4, 8, 16, 32)}
    for s, op in dense.items():
        ops[f"dense_s{s}"] = (lambda op=op: op(G.q, G.k, G.v))
    held = {}
    for s in (1, 2, 4, 8):
        cons = []
        for m in maps:
            c = k8.FoldedSparse(U, T, s, scale, "cuda")
            c.pack(m)
            cons.append(c)
        held[s] = cons
        ops[f"held_win_s{s}"] = (lambda cons=cons: [c(G.q, G.k, G.v) for c in cons][-1])
    budgets = sorted({min(m0, max(1, math.ceil(g * B - 1e-9))) for g in GRID})
    em_maps = {b: uniform_map(U, T, m0, b, b).cuda().contiguous() for b in budgets}
    em_lists = {}
    for b, m in em_maps.items():
        fle = k8.FoldLists(1, U, T, 1, "cuda")
        fle.pack(m)
        em_lists[b] = fle
        ops[f"held_em{b}_s1"] = (lambda li=fle.lists: tail.llada_fa4(G.q, G.k, G.v, li, scale, False))
        for s in (1, 2, 4, 8):
            if s > 1:
                c = k8.FoldedSparse(U, T, s, scale, "cuda", bos=False)
                c.pack(m)
                ops[f"held_em{b}_s{s}"] = (lambda c=c: c(G.q, G.k, G.v))
            c2 = k8.FoldedSparse(U, T, s, scale, "cuda")
            c2.pack(m)
            ops[f"held_subem{b}_s{s}"] = (lambda c=c2: c(G.q, G.k, G.v))
    samples1, untimed1 = graph_rounds(ops, args.rounds, args.repeats, gate)
    m1 = {k: med(v) for k, v in samples1.items()}
    for k, v in m1.items():
        rows.append(dict(state=spec["label"], batch=batch, phase=1, op=k,
                         us=v / (20 if k.startswith("held_win") else 1)))
    del ops
    free()
    s_dense = min(dense, key=lambda s: m1[f"dense_s{s}"])
    s_win = min(held, key=lambda s: m1[f"held_win_s{s}"])
    s_em = {b: min((1, 2, 4, 8), key=lambda s: m1[f"held_em{b}_s{s}"]) for b in budgets}
    s_sub = {b: min((1, 2, 4, 8), key=lambda s: m1[f"held_subem{b}_s{s}"]) for b in budgets}
    # ---- phase 2: paired composites
    ops = {"dense": (lambda op=dense[s_dense]: op(G.q, G.k, G.v)),
           "held_win": (lambda cons=held[s_win]: [c(G.q, G.k, G.v) for c in cons][-1])}
    fl = {s: k8.FoldLists(1, U, T, s, "cuda") for s in (1, 2, 4, 8)}
    f8 = k10.FP8Keys(KV, length + 64, 128, "cuda").extend(G.k, 64 * m0)
    f8w = f8
    fast = arm.disc == "fast"

    def discw(q, k, k8, chan, scale_, m0_, length_, *, out=None, mode="lse"):
        if fast:
            return k13.llada_fp8_fast_lse_discovery(q, k, k8, chan, scale_, m0_, length_, out=out)
        return k11.llada_fp8_allrow_discovery(q, k, k8, chan, scale_, m0_, length_, out=out, mode=mode)
    lms = {mode: torch.empty((U, T, 32), device="cuda") for mode in ("amax", "lse")}
    lmw = torch.empty((U, T, 32), device="cuda")
    lmf = torch.empty((U, T, 32), device="cuda")
    fw = k10.FloorWorkspace(U, T, 32, cap, T, "cuda")
    q1, c1, fl1 = p11.plan(p11.parse_arm111(F1_ARM), B, m0)
    fw1 = k10.FloorWorkspace(U, T, 32, c1, T, "cuda")
    ops["commit_fp8"] = _commit_op(f8w, G.k, 64 * m0 - 64, 64 * m0 - 32)

    def disc(mode):
        return lambda: k11.llada_fp8_allrow_discovery(G.q, G.k, f8.buf, f8.chan, scale, m0, length, out=lms[mode],
                                                      mode=mode)

    def refresh_win():
        lm = discw(G.q, G.k, f8w.buf, f8w.chan, scale, m0, length, out=lmw, mode=arm.dmode)
        keep = k13.select_principled(lm, must, cap, total, form=arm.rank, tiles=T, mandatory_tiles=must,
                                     batch=batch, bos=arm.bos, q=G.q, k=G.k, scale=scale, workspace=fw, floor=floor)
        return fl[s_win].pack(keep).full_block_cnt
    ops["refresh_win"] = refresh_win

    def refresh_f1(mode):                     # Gate 1.11 f1_amax / Gate 1.11B f1_lse refresh chains (references)
        def run():
            lm = k11.llada_fp8_allrow_discovery(G.q, G.k, f8.buf, f8.chan, scale, m0, length, out=lms[mode],
                                                mode=mode)
            keep = k11.select_floored_fast(lm, must, c1, 16 * q1, floor=fl1, tiles=T,
                                           mandatory_tiles=must, batch=batch, bos=True, q=G.q, k=G.k, scale=scale,
                                           workspace=fw1, rank="residual")
            return fl[s_win].pack(keep).full_block_cnt
        return run
    for rank, mode in VARIANTS:
        ops[f"refresh_{rank}_{mode}"] = refresh_f1(mode)
    ops["disc_win"] = lambda: discw(G.q, G.k, f8w.buf, f8w.chan, scale, m0, length, out=lmw, mode=arm.dmode)
    ops["disc_afp8_amax"] = disc("amax")
    ops["disc_afp8_lse"] = disc("lse")
    ops["disc_fast_lse"] = lambda: k13.llada_fp8_fast_lse_discovery(G.q, G.k, f8.buf, f8.chan, scale, m0, length,
                                                                    out=lmf)
    ops["disc_exact"] = lambda: k8.llada_gqa_exact_discovery(G.q, G.k, scale, out=G.lm, **cfg)
    lm_fixed = discw(G.q, G.k, f8w.buf, f8w.chan, scale, m0, length, out=torch.empty((U, T, 32), device="cuda"),
                     mode=arm.dmode).clone()
    ops["select_principled"] = lambda: k13.select_principled(lm_fixed, must, cap, total, form=arm.rank, tiles=T,
                                                             mandatory_tiles=must, batch=batch, bos=arm.bos, q=G.q,
                                                             k=G.k, scale=scale, workspace=fw, floor=floor)
    ops["select_l2mr"] = lambda: k12.select_l2mr(lm_fixed, must, cap, total, mode="l2_rowmax", tiles=T,
                                                 mandatory_tiles=must, batch=batch, bos=arm.bos, q=G.q, k=G.k,
                                                 scale=scale, workspace=fw, floor=0)
    ops["select_floored_r1"] = lambda: k10.select_floored_r1(lm_fixed, must, cap, total, floor=0, tiles=T,
                                                             mandatory_tiles=must, batch=batch, bos=arm.bos, q=G.q,
                                                             k=G.k, scale=scale, workspace=fw)
    ops["select_f1_fast"] = lambda: k11.select_floored_fast(lm_fixed, must, c1, 16 * q1, floor=fl1, tiles=T,
                                                            mandatory_tiles=must, batch=batch, bos=True, q=G.q,
                                                            k=G.k, scale=scale, workspace=fw1, rank="residual")
    ops["pack"] = lambda: fl[s_win].pack(fw.keep).full_block_cnt

    def refresh_exact_win():
        lm = k8.llada_gqa_exact_discovery(G.q, G.k, scale, out=G.lm, **cfg)
        keep = k13.select_principled(lm, must, cap, total, form=arm.rank, tiles=T, mandatory_tiles=must,
                                     batch=batch, bos=arm.bos, q=G.q, k=G.k, scale=scale, workspace=fw, floor=floor)
        return fl[s_win].pack(keep).full_block_cnt
    ops["refresh_exact_win"] = refresh_exact_win
    for b in budgets:
        sw = k8.SelectWorkspace(G.lm, b)
        if s_em[b] == 1:
            ops[f"held_em{b}"] = (lambda li=em_lists[b].lists: tail.llada_fa4(G.q, G.k, G.v, li, scale, False))
        else:
            c = k8.FoldedSparse(U, T, s_em[b], scale, "cuda", bos=False)
            c.pack(em_maps[b])
            ops[f"held_em{b}"] = (lambda c=c: c(G.q, G.k, G.v))
        c2 = k8.FoldedSparse(U, T, s_sub[b], scale, "cuda")
        c2.pack(em_maps[b])
        ops[f"held_subem{b}"] = (lambda c=c2: c(G.q, G.k, G.v))

        def refresh_em(b=b, sw=sw):
            lm = k8.llada_gqa_exact_discovery(G.q, G.k, scale, out=G.lm, **cfg)
            keep = k8.select_fused(lm, must, 0., b, fixed=b, workspace=sw)
            return fl[s_em[b]].pack(keep).full_block_cnt
        ops[f"refresh_em{b}"] = refresh_em
        wse = k10.FloorWorkspace(U, T, 32, b, T, "cuda")

        def refresh_subem(b=b, wse=wse):
            lm = discw(G.q, G.k, f8w.buf, f8w.chan, scale, m0, length, out=lmw, mode=arm.dmode)
            keep = k11.select_floored_fast(lm, must, b, 0, tiles=T, mandatory_tiles=must, batch=batch, fixed=b,
                                           workspace=wse)
            return fl[s_sub[b]].pack(keep).full_block_cnt
        ops[f"refresh_subem{b}"] = refresh_subem
    samples, untimed2 = graph_rounds(ops, args.rounds, args.repeats, gate)
    samples["held_win"] = [x / 20 for x in samples["held_win"]]
    m2 = {k: med(v) for k, v in samples.items()}
    for k, v in m2.items():
        rows.append(dict(state=spec["label"], batch=batch, phase=2, op=k, us=v))
    win_hist = hist_of(spec["winner_leaf"]) if spec.get("winner_leaf") else None
    f_win, calls, nc = fraction(win_hist, arm) if win_hist else (spec.get("f_win", 0.353), 0, 4.0)
    em_arm = parse18("uniformx:1")
    f_em = fraction(hist_of(spec["em_leaf"]), em_arm)[0] if spec.get("em_leaf") else f_win
    f_sub = fraction(hist_of(spec["subem_leaf"]), arm)[0] if spec.get("subem_leaf") else f_em
    amort = _amortizer(samples, m2, nc)
    key = f"{arm.rank}_{arm.disc}_{arm.dmode}"
    arms = {"winner": amort("held_win", "refresh_win", f_win, True)}
    for rank, mode in VARIANTS:
        arms[f"{rank}_{mode}"] = amort("held_win", f"refresh_{rank}_{mode}", f_win, True)
    arms["exact_win"] = amort("held_win", "refresh_exact_win", f_win)
    for b in budgets:
        arms[f"em@{b}"] = amort(f"held_em{b}", f"refresh_em{b}", f_em)
        arms[f"subem@{b}"] = amort(f"held_subem{b}", f"refresh_subem{b}", f_sub, True)
    fin = _finish(arms, budgets, B, m0, key)
    sel = dict(select_principled_us=m2["select_principled"], select_floored_r1_us=m2["select_floored_r1"],
               ratio=m2["select_principled"] / m2["select_floored_r1"], select_l2mr_us=m2["select_l2mr"],
               l2mr_ratio=m2["select_l2mr"] / m2["select_floored_r1"], select_f1_fast_us=m2["select_f1_fast"])
    del ops
    free()
    return dict(state=spec["label"], model="llada", selector_bench=sel, batch=batch, length=length, tiles=T, m0=m0, budget=B, cap=cap,
                floor=floor, quota=quota, arm=args.arm, winner_variant=key, budgets=budgets,
                choices=dict(dense_splits=s_dense, winner_splits=s_win, em_splits=s_em, subem_splits=s_sub,
                             disc=cfg, allrow=k11.llada_launch(KV, T), fast=k13.llada_fast_launch(KV, T),
                             fast_numerics=dict(k13.FAST_NUMERICS)),
                f=dict(winner=f_win, em=f_em, subem=f_sub, winner_calls=calls, calls_per_canvas=nc),
                phase1_us=m1, phase2_us=m2, amortized=arms,
                discovery_speedup_vs_exact=dict(win=m2["disc_exact"] / m2["disc_win"],
                                                amax=m2["disc_exact"] / m2["disc_afp8_amax"],
                                                lse=m2["disc_exact"] / m2["disc_afp8_lse"],
                                                fast_lse=m2["disc_exact"] / m2["disc_fast_lse"]),
                fast_lse_speedup_vs_e4fdf1e8_lse=m2["disc_afp8_lse"] / m2["disc_fast_lse"],
                mask_sha256=hashes, unit_stats=stats, untimed_counters=dict(phase1=untimed1, phase2=untimed2), **fin)


def dg_state(spec, args, gate, rows):
    """DiffusionGemma: all-row FP8 discovery (in-place phantom buffer) + principled winner (f1 references) vs canonical
    EM / Sub-EM."""
    import torch
    from experiments import gate1_7_dllm_kernels as g7
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_9_kernels as k9
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_11_policy as p11
    from experiments import gate1_12_kernels as k12
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    from experiments.gate1_8_latency import OPERATOR, graph_rounds, med, free, uniform_map
    from experiments.gate1_8_policy import parse_arm as parse18
    from experiments.gate1_7_latency import Geometry, load_real_masks, unit_stats
    from experiments.gate1_9_pareto import traced

    arm = p13.parse_arm113(args.arm)
    assert arm.is_principled and arm.disc in ("afp8", "fast") and arm.dmode == "lse"
    gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
    if spec["kind"] == "real":
        everything, chosen, hashes = load_real_masks(spec["masks"], 5)
        ref = chosen[0]
        length, m0, B = ref["length"], ref["m0"], ref["budget"]
        G = Geometry("diffusiongemma", length, m0, gqa)
        maps = [m["keep"].cuda() for m in chosen]
        stats = unit_stats(everything)
    else:
        length, B = spec["length"], spec["budget"]
        tiles = math.ceil(length / 64)
        m0 = tiles - 4
        G = Geometry("diffusiongemma", length, m0, gqa)
        G.plant_stress(spec.get("seed", 11))
        lm = G.discover().contiguous()
        q0, c0, f0 = p13.plan(arm, B, m0)
        keep = k13.select_principled(lm, G.mandatory, c0, lm.shape[0] * q0, form=arm.rank, tiles=tiles,
                                     mandatory_tiles=G.mandatory, floor=f0).clone()
        maps = [keep.clone() for _ in range(5)]
        hashes, stats = [], unit_stats([dict(keep=keep.cpu(), m0=m0, cap=c0, budget=B)])
    T, must = G.tiles, G.mandatory
    qb = math.ceil(G.n / 128)
    units = G.h * qb
    quota, cap, floor = p13.plan(arm, B, m0)
    total = units * quota
    ops = {f"dense_s{s}": (lambda s=s: G.dense(0, s)) for s in (1, 2, 4, 8)}
    packed = [G.pack(m) for m in maps]
    work = g7.no_tail(g7.TailWorkspaceV2.allocate(G.q3[0], G.hk, 1))

    def held_step():
        for m, p in zip(maps, packed):
            kept = G.sparse(1, p, True)
            out = g7.bos_merge_v2(G.q3[1], G.cache, m, kept.value, kept.log_z, 1., work, tail=False)
        return out
    ops["held_win"] = held_step
    cache, table = G.cache_native, G.table
    f8 = k10.FP8Keys(G.hk, length + 64, 512, "cuda").extend(cache, 64 * m0, table)
    f8w = f8
    fast = arm.disc == "fast"

    def discw(q, cache_, table_, k8, chan, m0_, length_, *, out=None, mode="lse", qh=None, qr=None):
        if fast:
            return k13.dg_fp8_fast_lse_discovery(q, cache_, table_, k8, chan, m0_, length_, out=out, qh=qh, qr=qr)
        return k11.dg_fp8_allrow_discovery(q, cache_, table_, k8, chan, m0_, length_, out=out, mode=mode, qh=qh,
                                           qr=qr)
    q = G.q3[0]
    exts = {mode: torch.empty((units, T + 1, 128), device="cuda") for mode in ("amax", "lse")}
    extw = torch.empty((units, T + 1, 128), device="cuda")
    extx = torch.empty((units, T + 1, 128), device="cuda")
    extf = torch.empty((units, T + 1, 128), device="cuda")
    fw = k10.FloorWorkspace(units, T + 1, 128, cap, T, "cuda")
    q1, c1, fl1 = p11.plan(p11.parse_arm111(F1_ARM), B, m0)
    fw1 = k10.FloorWorkspace(units, T + 1, 128, c1, T, "cuda")
    cols = range(m0, T + 1)
    bos_buf = torch.full((G.h, qb * 128), -float("inf"), device="cuda")
    ops["commit_fp8"] = _commit_op(f8w, cache, 64 * m0 - 256, 64 * m0, table)

    def k0():
        return cache.index_select(0, table[:1].long())[0, :, 0, :512].float()          # no host sync

    def bos_logits():
        bos_buf[:, :G.n] = torch.einsum("hrd,hd->hr", q.float(), k0().repeat_interleave(G.h // G.hk, 0))
        return bos_buf.view(units, 128)

    def disc(mode):
        return lambda: k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, length, out=exts[mode],
                                                   mode=mode, qh=q.stride(0), qr=q.stride(1))

    def refresh_win():
        discw(q, cache, table, f8w.buf, f8w.chan, m0, length, out=extw, mode=arm.dmode, qh=q.stride(0),
              qr=q.stride(1))
        k11.bos_phantom_inplace(extw, T, bos_logits())
        keep = k13.select_principled(extw, cols, cap, total, form=arm.rank, tiles=T, mandatory_tiles=must,
                                     workspace=fw, floor=floor)
        return G.pack(keep)[0][1]
    ops["refresh_win"] = refresh_win

    def refresh_f1(mode):                     # Gate 1.11 f1_amax / Gate 1.11B f1_lse refresh chains (references)
        def run():
            x = exts[mode]
            k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, length, out=x, mode=mode,
                                        qh=q.stride(0), qr=q.stride(1))
            k11.bos_phantom_inplace(x, T, bos_logits())
            keep = k11.select_floored_fast(x, cols, c1, units * q1, floor=fl1, tiles=T, mandatory_tiles=must,
                                           workspace=fw1, rank="residual")
            return G.pack(keep)[0][1]
        return run
    for rank, mode in VARIANTS:
        ops[f"refresh_{rank}_{mode}"] = refresh_f1(mode)
    ops["disc_win"] = lambda: discw(q, cache, table, f8w.buf, f8w.chan, m0, length, out=extw, mode=arm.dmode,
                                    qh=q.stride(0), qr=q.stride(1))
    ops["disc_afp8_amax"] = disc("amax")
    ops["disc_afp8_lse"] = disc("lse")
    ops["disc_fast_lse"] = lambda: k13.dg_fp8_fast_lse_discovery(q, cache, table, f8.buf, f8.chan, m0, length,
                                                                 out=extf, qh=q.stride(0), qr=q.stride(1))
    ops["disc_exact"] = G.discover
    xf = discw(q, cache, table, f8w.buf, f8w.chan, m0, length, mode=arm.dmode,
               out=torch.empty((units, T + 1, 128), device="cuda"), qh=q.stride(0), qr=q.stride(1))
    k11.bos_phantom_inplace(xf, T, bos_logits())
    ops["select_principled"] = lambda: k13.select_principled(xf, cols, cap, total, form=arm.rank, tiles=T,
                                                             mandatory_tiles=must, workspace=fw, floor=floor)
    ops["select_l2mr"] = lambda: k12.select_l2mr(xf, cols, cap, total, mode="l2_rowmax", tiles=T,
                                                 mandatory_tiles=must, workspace=fw, floor=0)
    ops["select_floored_r1"] = lambda: k10.select_floored_r1(xf, cols, cap, total, floor=0, tiles=T,
                                                             mandatory_tiles=must, workspace=fw)
    ops["select_f1_fast"] = lambda: k11.select_floored_fast(xf, cols, c1, units * q1, floor=fl1, tiles=T,
                                                            mandatory_tiles=must, workspace=fw1, rank="residual")
    ops["bos_phantom_inplace"] = lambda: k11.bos_phantom_inplace(exts["amax"], T, bos_logits())

    def refresh_exact_win():
        x = G.discover()
        x = k9.bos_phantom(x, bos_logits(), out=extx)
        keep = k13.select_principled(x, cols, cap, total, form=arm.rank, tiles=T, mandatory_tiles=must,
                                     workspace=fw, floor=floor)
        return G.pack(keep)[0][1]
    ops["refresh_exact_win"] = refresh_exact_win
    lm0 = G.discover()
    budgets = sorted({min(m0, max(1, math.ceil(g * B - 1e-9))) for g in GRID})
    for b in budgets:
        em_map = uniform_map(units, T, m0, b, b).cuda()
        p = G.pack(em_map)
        ops[f"held_em{b}"] = (lambda p=p: G.sparse(1, p, False))
        sw = k8.SelectWorkspace(lm0, b)

        def refresh_em(b=b, sw=sw, em_map=em_map):
            x = G.discover()
            k8.select_fused(x, must, 0., b, fixed=b, workspace=sw)
            return G.pack(em_map)[0][1]
        ops[f"refresh_em{b}"] = refresh_em

        def held_subem(em_map=em_map, p=p):
            kept = G.sparse(1, p, True)
            return g7.bos_merge_v2(G.q3[1], G.cache, em_map, kept.value, kept.log_z, 1., work, tail=False)
        ops[f"held_subem{b}"] = held_subem
        wse = k10.FloorWorkspace(units, T, 128, b, T, "cuda")
        xs = torch.empty((units, T, 128), device="cuda")

        def refresh_subem(b=b, wse=wse, xs=xs):
            discw(q, cache, table, f8w.buf, f8w.chan, m0, length, out=xs, mode=arm.dmode, qh=q.stride(0),
                  qr=q.stride(1))
            keep = k11.select_floored_fast(xs, must, b, 0, tiles=T, mandatory_tiles=must, fixed=b, workspace=wse)
            return G.pack(keep)[0][1]
        ops[f"refresh_subem{b}"] = refresh_subem
    samples, untimed = graph_rounds(traced(ops), args.rounds, args.repeats, gate)
    s_dense = min((1, 2, 4, 8), key=lambda s: med(samples[f"dense_s{s}"]))
    samples["dense"] = samples[f"dense_s{s_dense}"]
    samples["held_win"] = [x / len(maps) for x in samples["held_win"]]
    m2 = {k: med(v) for k, v in samples.items()}
    for k, v in m2.items():
        rows.append(dict(state=spec["label"], batch=1, phase=2, op=k, us=v))
    win_hist = hist_of(spec["winner_leaf"]) if spec.get("winner_leaf") else None
    f_win, calls, nc = fraction(win_hist, arm) if win_hist else (0.29, 0, 10.0)
    f_em = fraction(hist_of(spec["em_leaf"]), parse18("uniformx:1"))[0] if spec.get("em_leaf") else f_win
    f_sub = fraction(hist_of(spec["subem_leaf"]), arm)[0] if spec.get("subem_leaf") else f_em
    amort = _amortizer(samples, m2, nc)
    key = f"{arm.rank}_{arm.disc}_{arm.dmode}"
    arms = {"winner": amort("held_win", "refresh_win", f_win, True)}
    for rank, mode in VARIANTS:
        arms[f"{rank}_{mode}"] = amort("held_win", f"refresh_{rank}_{mode}", f_win, True)
    arms["exact_win"] = amort("held_win", "refresh_exact_win", f_win)
    for b in budgets:
        arms[f"em@{b}"] = amort(f"held_em{b}", f"refresh_em{b}", f_em)
        arms[f"subem@{b}"] = amort(f"held_subem{b}", f"refresh_subem{b}", f_sub, True)
    fin = _finish(arms, budgets, B, m0, key)
    sel = dict(select_principled_us=m2["select_principled"], select_floored_r1_us=m2["select_floored_r1"],
               ratio=m2["select_principled"] / m2["select_floored_r1"], select_l2mr_us=m2["select_l2mr"],
               l2mr_ratio=m2["select_l2mr"] / m2["select_floored_r1"], select_f1_fast_us=m2["select_f1_fast"])
    out = dict(state=spec["label"], model="dg", selector_bench=sel, batch=1, length=length, tiles=T, m0=m0, budget=B, cap=cap,
               floor=floor, quota=quota, arm=args.arm, winner_variant=key, budgets=budgets,
               choices=dict(dense_splits=s_dense, allrow=k11.dg_launch(T), fast=k13.dg_fast_launch(T),
                            fast_numerics=dict(k13.FAST_NUMERICS)),
               f=dict(winner=f_win, em=f_em, subem=f_sub, winner_calls=calls, calls_per_canvas=nc),
               phase2_us=m2, amortized=arms,
               discovery_speedup_vs_exact=dict(win=m2["disc_exact"] / m2["disc_win"],
                                               amax=m2["disc_exact"] / m2["disc_afp8_amax"],
                                               lse=m2["disc_exact"] / m2["disc_afp8_lse"],
                                               fast_lse=m2["disc_exact"] / m2["disc_fast_lse"]),
               fast_lse_speedup_vs_e4fdf1e8_lse=m2["disc_afp8_lse"] / m2["disc_fast_lse"],
               mask_sha256=hashes, unit_stats=stats, untimed_counters=untimed, **fin)
    del ops, G
    free()
    return out


def k13_adoption():
    from experiments import gate1_13_kernels as k13
    a = k13.ADOPTION
    return None if a is None else dict(adopted=a.get("adopted"), variant=a.get("variant"),
                                       numerics=a.get("numerics"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", type=Path, required=True, help="JSON {label: state spec}")
    parser.add_argument("--states", nargs="+", required=True)
    parser.add_argument("--arm", required=True, help="frozen Gate 1.13 principled arm (geo|rl1|rl2|...:2:...)")
    parser.add_argument("--tag", default="llada")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--batched-states", nargs="*", default=[])
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    from experiments import gate1_13_common as g13
    c = g13.configure()
    g13.preimport()
    args.disc_table = tuple(json.loads(Path(c.G18_DISC_CONFIG).read_text())["llada_discovery"])
    plan = json.loads(args.plan.read_text())
    os.umask(0o077)
    c.checkpoint()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE))
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    c.bind_caches()
    models = {plan[s]["model"] for s in args.states}
    binding = None
    if "dg" in models:
        assert models == {"dg"}, "time LLaDA and DiffusionGemma in separate processes"
        from experiments.gate0_diffusiongemma_runner import bind_runtime
        binding = bind_runtime(c.STUDY / "private_cache" / "fa4_local_fix")
        assert binding["FA4_LOCAL_FIX"] == "1" and binding["FIX_51994"] == "1"
    import torch
    from scripts.llada_value_compile_gate import Gate
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    with torch.inference_mode(), Gate() as gate:
        for label in args.states:
            c.checkpoint()
            spec = dict(plan[label], label=label)
            started = time.time()
            if spec["model"] == "dg":
                s = dg_state(spec, args, gate, rows)
                s["seconds"] = time.time() - started
                c.write(out / f"state_{label}_b1.json", s)
                print(label, "disc x", {k: round(v, 2) for k, v in s["discovery_speedup_vs_exact"].items()},
                      {k: round(v["vs_dense"]["ratio"], 3) for k, v in s["amortized"].items()
                       if not k.startswith(("em@", "subem@")) or k in (f"em@{s['budget']}",
                                                                         f"em@{min(s['m0'], 2 * s['budget'])}")},
                      s["b_lat"], flush=True)
                continue
            for batch in (args.batches if label in args.batched_states else (1,)):
                s = llada_state(spec, batch, args, gate, rows)
                s["seconds"] = time.time() - started
                c.write(out / f"state_{label}_b{batch}.json", s)
                print(label, batch, "dense", round(s["phase2_us"]["dense"], 1), "disc x",
                      {k: round(v, 2) for k, v in s["discovery_speedup_vs_exact"].items()},
                      {k: round(v["vs_dense"]["ratio"], 3) for k, v in s["amortized"].items()
                       if not k.startswith(("em@", "subem@")) or k in (f"em@{s['budget']}",
                                                                         f"em@{min(s['m0'], 2 * s['budget'])}")},
                      "B_lat", s["b_lat"], flush=True)
    name = f"latency_components_{args.tag}.csv"
    with (out / name).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["state", "batch", "phase", "op", "us"])
        w.writeheader()
        w.writerows(rows)
    files = sorted(p.name for p in out.glob("state_*.json")) + [name]
    c.write(out / f"receipt_{args.tag}.json", dict(
        status="complete", states=args.states, arm=args.arm, plan=str(args.plan), plan_sha256=c.sha(args.plan),
        gate_final=gate.snapshot(), timed_captures=0, timed_compiles=0, rounds=args.rounds, repeats=args.repeats,
        torch=torch.__version__, device=torch.cuda.get_device_name(), fa4_binding=binding,
        fast_lse_adoption=None if k13_adoption() is None else k13_adoption(),
        source_sha256={str(p.relative_to(REPO)): c.sha(p) for p in (
            Path(__file__), REPO / "experiments/gate1_13_kernels.py", REPO / "experiments/gate1_13_policy.py",
            REPO / "experiments/gate1_13_common.py", REPO / "experiments/gate1_12_kernels.py",
            REPO / "experiments/gate1_12_latency.py", REPO / "experiments/gate1_11_latency.py",
            REPO / "experiments/gate1_11_kernels.py", REPO / "experiments/gate1_11_policy.py",
            REPO / "experiments/gate1_10_kernels.py", REPO / "experiments/gate1_8_kernels.py",
            REPO / "experiments/gate1_8_latency.py", REPO / "experiments/gate1_9_kernels.py")},
        files={f: c.sha(out / f) for f in files}, method=__doc__.strip().splitlines()[0]))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
