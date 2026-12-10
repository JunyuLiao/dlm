"""Gate 1.9 Stage 3 real-mask latency Pareto: the frozen winner against fused split-KV dense, canonical Gate 1.8
Exact Mass (EM@b: exact discovery, Gate 1.8 fused fixed-count select, pure pruning) and same-discovery Exact
Mass (Sub-EM@b: the winner's discovery chain, the Gate 1.9 fixed-count select, the same BOS-0-fold consumer),
over a budget grid b in {0.5, ..., 3} x B, at B = 1 and batched serving.

Per state: CUDA graphs, randomized interleaved rounds, ``Gate`` asserts zero timed captures / compiles.
Winner held calls replay the 20 real recorded layer maps of the winner's Stage 3 leaf (longest first event;
128K uses R1 maps selected on a planted-stress geometry); EM / Sub-EM held calls use exact-count uniform maps.
Every refresh composite runs its full chain on random-valued tensors of the geometry. Amortized per-call
attention cost = held + f * refresh with f = the arm's refresh fraction measured from native canvas-call
histograms (the arm's own Stage 3 leaf when given, else the winner's histograms under the arm's schedule).
B_lat = the largest grid budget whose amortized cost is <= the winner's.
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


def hist_of(leaf):
    """Native per-request canvas-call histograms of a RULER (``audit.jsonl``) or DiffusionGemma leaf."""
    from experiments.gate1_8_latency import dg_histograms, llada_histograms
    leaf = REPO / leaf
    if (leaf / "audit.jsonl").exists():
        return llada_histograms(leaf / "audit.jsonl")
    hist = dg_histograms(leaf)
    if not hist:
        raise FileNotFoundError(f"no canvas-call histograms under {leaf}")
    return hist


def refresh_fraction(hist, arm):
    from experiments.gate1_8_latency import fractions
    f, calls = fractions([h for h in hist if h], arm)
    return sum(f.values()), calls


def llada_state(spec, batch, args, gate, rows):
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_9_kernels as k9
    from experiments import gate1_9_policy as p19
    from experiments.gate1_8_policy import parse_arm as parse18
    from experiments.gate1_8_latency import Llada, graph_rounds, med, free, uniform_map
    from experiments.gate1_7_latency import load_real_masks, ratio_ci, unit_stats
    from live_common import tail                     # on sys.path via gate1_8_latency (Gate 1.5b reference)

    win = p19.parse_arm19(args.winner)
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
    cap = min(m0, max(3, math.ceil(win.cap * B)))
    total = 16 * min(m0, math.ceil(win.budget * B - 1e-9))
    cfg = k8.discovery_launch(args.disc_table, T * batch)
    pool_cfg = k8.discovery_launch(args.disc_table, T * batch, pool=True)
    if maps1 is None:            # 128K stress: winner maps on the Gate 1.7 planted-stress geometry (as Gate 1.8)
        from experiments.gate1_7_latency import Geometry
        from experiments.gate1_8_latency import OPERATOR
        gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
        geo = Geometry("llada22_mini", length, m0, gqa)
        geo.plant_stress(spec.get("seed", 11))
        lm = geo.discover().contiguous()
        keep = k9.residual_select(lm, must, cap, total, tiles=T, mandatory_tiles=must).cpu()
        del geo, lm
        free()
        gen = torch.Generator().manual_seed(5)
        maps1 = [keep] + [keep[torch.randperm(16, generator=gen)] for _ in range(19)]     # head-permuted copies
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
        # canonical EM held call as Gate 1.8: s = 1 is plain FA4 on one-launch FoldLists lists (pure pruning, no
        # BOS fold, no LSE); s >= 2 is the folded split consumer without the BOS fold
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
        rows.append(dict(state=spec["label"], batch=batch, phase=1, op=k, us=v / (20 if k.startswith("held_win") else 1)))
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
    sub = win.disc == "sub"
    size = p19.sub_pool_size(win, B, m0) if sub else m0
    sub = sub and size < m0
    k8buf, chan = k9.fp8_keys(G.k[:, :64 * m0])
    rowbuf = torch.empty((KV, T, 4 * win.probe), device="cuda").transpose(1, 2)
    idx = torch.empty((KV, size + 1), device="cuda", dtype=torch.int32)
    scratch = torch.empty(KV * k9._pow2(m0), device="cuda", dtype=torch.int64)
    lmp = torch.empty((U, size + 1, 32), device="cuda")

    def discovery():
        if sub:
            k9.coarse_scores(G.q, G.k, k8buf, scale, m0, out=rowbuf, S=64, mode="amax", probe=win.probe,
                             chan_scale=chan, tpp=args.coarse_tpp, rowout=True)
            k9.topm_rownorm(rowbuf, m0, size, tiles=T, out=idx, scratch=scratch)
            return k8.llada_gqa_exact_discovery(G.q, G.k, scale, pool_idx=idx, out=lmp, **pool_cfg), \
                range(size, size + 1), idx
        return k8.llada_gqa_exact_discovery(G.q, G.k, scale, out=G.lm, **cfg), must, None

    width = size + 1 if sub else T
    ws_win = k9.ResidualWorkspace(U, width, 32, min(cap, size), T, "cuda")

    def refresh_win():
        lm, cols, pidx = discovery()
        keep = k9.residual_select(lm, cols, min(cap, size), total, tiles=T, mandatory_tiles=must, batch=batch,
                                  pool_idx=pidx, bos=win.bos, q=G.q, k=G.k, scale=scale, workspace=ws_win,
                                  fast=p19.FAST_SELECT)
        return fl[s_win].pack(keep).full_block_cnt
    ops["refresh_win"] = refresh_win
    for b in budgets:
        sw = k8.SelectWorkspace(G.lm, b)
        if s_em[b] == 1:
            ops[f"held_em{b}"] = (lambda li=em_lists[b].lists: tail.llada_fa4(G.q, G.k, G.v, li, scale, False))
        else:
            ops[f"held_em{b}"] = (lambda c=ops_held(G, U, T, em_maps[b], s_em[b], scale, False): c(G.q, G.k, G.v))
        ops[f"held_subem{b}"] = (lambda c=ops_held(G, U, T, em_maps[b], s_sub[b], scale, True): c(G.q, G.k, G.v))

        def refresh_em(b=b, sw=sw):
            lm = k8.llada_gqa_exact_discovery(G.q, G.k, scale, out=G.lm, **cfg)
            keep = k8.select_fused(lm, must, 0., b, fixed=b, workspace=sw)
            return fl[s_em[b]].pack(keep).full_block_cnt
        ops[f"refresh_em{b}"] = refresh_em
        wse = k9.ResidualWorkspace(U, width, 32, min(b, size), T, "cuda")

        def refresh_subem(b=b, wse=wse):
            lm, cols, pidx = discovery()
            keep = k9.residual_select(lm, cols, min(b, size), 0, tiles=T, mandatory_tiles=must, batch=batch,
                                      pool_idx=pidx, fixed=b, workspace=wse, fast=p19.FAST_SELECT)
            return fl[s_sub[b]].pack(keep).full_block_cnt
        ops[f"refresh_subem{b}"] = refresh_subem
    samples, untimed2 = graph_rounds(ops, args.rounds, args.repeats, gate)
    samples["held_win"] = [x / 20 for x in samples["held_win"]]
    m2 = {k: med(v) for k, v in samples.items()}
    for k, v in m2.items():
        rows.append(dict(state=spec["label"], batch=batch, phase=2, op=k, us=v))
    # ---- amortization
    win_hist = hist_of(spec["winner_leaf"]) if spec.get("winner_leaf") else None
    f_win, calls = refresh_fraction(win_hist, win) if win_hist else (spec.get("f_win", 0.357), 0)
    em_arm = parse18("uniformx:1")
    f_em = None
    if spec.get("em_leaf"):
        f_em, _ = refresh_fraction(hist_of(spec["em_leaf"]), em_arm)
    elif win_hist:
        f_em, _ = refresh_fraction(win_hist, em_arm)
    f_em = f_em if f_em is not None else 0.357
    f_sub = f_em
    if spec.get("subem_leaf"):
        f_sub, _ = refresh_fraction(hist_of(spec["subem_leaf"]), p19.parse_arm19("em:1"))
    import numpy as np
    dense_r = np.asarray(samples["dense"])

    def amort(held_op, refresh_op, f):
        r = np.asarray(samples[held_op]) + f * np.asarray(samples[refresh_op])
        return dict(held_us=m2[held_op], refresh_us=m2[refresh_op], f=f, amortized_us=float(np.median(r)),
                    vs_dense=ratio_ci(r, dense_r))
    arms = {"winner": amort("held_win", "refresh_win", f_win)}
    for b in budgets:
        arms[f"em@{b}"] = amort(f"held_em{b}", f"refresh_em{b}", f_em)
        arms[f"subem@{b}"] = amort(f"held_subem{b}", f"refresh_subem{b}", f_sub)
    ref = arms["winner"]["amortized_us"]
    blat = {fam: max([b for b in budgets if arms[f"{fam}@{b}"]["amortized_us"] <= ref], default=None)
            for fam in ("em", "subem")}
    two_b = min(m0, 2 * B)
    em2b = arms.get(f"em@{two_b}")
    del ops
    free()
    return dict(state=spec["label"], model="llada", batch=batch, length=length, tiles=T, m0=m0, budget=B, cap=cap,
                winner=args.winner, winner_discovery="sub" if sub else "exact", pool_size=size if sub else None,
                budgets=budgets, choices=dict(dense_splits=s_dense, winner_splits=s_win, em_splits=s_em,
                                              subem_splits=s_sub, disc=cfg, pool_disc=pool_cfg),
                f=dict(winner=f_win, em=f_em, subem=f_sub, winner_calls=calls), phase1_us=m1, phase2_us=m2,
                amortized=arms, b_lat=blat,
                winner_vs_em2b_speedup=(em2b["amortized_us"] / ref - 1) if em2b else None,
                mask_sha256=hashes, unit_stats=stats, untimed_counters=dict(phase1=untimed1, phase2=untimed2))


def traced(ops):
    """Name each op on its first call under stream capture (diagnoses an invalidated capture)."""
    import torch
    out = {}
    for name, op in ops.items():
        def run(name=name, op=op, seen=[False]):
            if not seen[0] and torch.cuda.is_current_stream_capturing():
                seen[0] = True
                print("capturing", name, flush=True)
            return op()
        out[name] = run
    return out


def ops_held(G, U, T, keep, s, scale, bos):
    from experiments import gate1_8_kernels as k8
    c = k8.FoldedSparse(U, T, s, scale, "cuda", bos=bos)
    c.pack(keep)
    return c


def dg_state(spec, args, gate, rows):
    """DiffusionGemma: winner (exact discovery + R1) vs canonical EM grid; real winner maps at GW-45K."""
    import torch
    import numpy as np
    from experiments import gate1_7_dllm_kernels as g7
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_9_kernels as k9
    from experiments import gate1_9_policy as p19
    from experiments.gate1_8_latency import OPERATOR, graph_rounds, med, free, uniform_map
    from experiments.gate1_8_policy import parse_arm as parse18
    from experiments.gate1_7_latency import Geometry, load_real_masks, ratio_ci, unit_stats

    win = p19.parse_arm19(args.winner)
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
        lm = G.discover()
        cap0 = min(m0, max(3, math.ceil(win.cap * B)))
        units = lm.shape[0]
        keep = k9.residual_select(lm.contiguous(), G.mandatory, cap0, units * min(m0, B), tiles=tiles,
                                  mandatory_tiles=G.mandatory, units_per_group=units // 2).clone()
        maps = [keep.clone() for _ in range(5)]
        hashes, stats = [], unit_stats([dict(keep=keep.cpu(), m0=m0, cap=cap0, budget=B)])
    T, must = G.tiles, G.mandatory
    units = G.h * math.ceil(G.n / 128)
    cap = min(m0, max(3, math.ceil(win.cap * B)))
    total = units * min(m0, math.ceil(win.budget * B - 1e-9))
    ops = {f"dense_s{s}": (lambda s=s: G.dense(0, s)) for s in (1, 2, 4, 8)}
    packed = [G.pack(m) for m in maps]
    work = g7.no_tail(g7.TailWorkspaceV2.allocate(G.q3[0], G.hk, 1))

    def held_step():
        for m, p in zip(maps, packed):
            kept = G.sparse(1, p, True)
            out = g7.bos_merge_v2(G.q3[1], G.cache, m, kept.value, kept.log_z, 1., work, tail=False)
        return out
    ops["held_win"] = held_step
    lm0 = G.discover()
    ws = k9.ResidualWorkspace(units, T, lm0.shape[2], cap, T, "cuda")

    if win.bos:                                   # bos_subtract on DG: token-0 keys from the paged cache + phantom column
        blocks = (G.n + 127) // 128
        bos_buf = torch.full((G.h, blocks * 128), -float("inf"), device="cuda")
        ext = torch.empty((units, T + 1, lm0.shape[2]), device="cuda")
        ws = k9.ResidualWorkspace(units, T + 1, lm0.shape[2], cap, T, "cuda")
        cols = range(m0, T + 1)
    else:
        cols = must

    def refresh_win():
        x = G.discover()
        if win.bos:
            k0 = G.cache_native.index_select(0, G.table[:1].long())[0, :, 0, :512].float()   # no host sync
            q = G.raw_q[0].transpose(0, 1).float()
            bos_buf[:, :G.n] = torch.einsum("hrd,hd->hr", q, k0.repeat_interleave(G.h // G.hk, 0))
            x = k9.bos_phantom(x, bos_buf.view(units, 128), out=ext)
        keep = k9.residual_select(x, cols, cap, total, tiles=T, mandatory_tiles=must,
                                  units_per_group=units // 2, workspace=ws, fast=p19.FAST_SELECT)
        return G.pack(keep)[0][1]
    ops["refresh_win"] = refresh_win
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

        def held_subem(em_map=em_map, p=p):                 # same-discovery EM: the winner's BOS-0-fold consumer
            kept = G.sparse(1, p, True)
            return g7.bos_merge_v2(G.q3[1], G.cache, em_map, kept.value, kept.log_z, 1., work, tail=False)
        ops[f"held_subem{b}"] = held_subem
        wse = k9.ResidualWorkspace(units, T, lm0.shape[2], b, T, "cuda")

        def refresh_subem(b=b, wse=wse):
            x = G.discover()
            keep = k9.residual_select(x, must, b, 0, tiles=T, mandatory_tiles=must, units_per_group=units // 2,
                                      fixed=b, workspace=wse, fast=p19.FAST_SELECT)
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
    f_win = refresh_fraction(win_hist, win)[0] if win_hist else 0.357
    f_em = refresh_fraction(hist_of(spec["em_leaf"]), parse18("uniformx:1"))[0] if spec.get("em_leaf") else (
        refresh_fraction(win_hist, parse18("uniformx:1"))[0] if win_hist else 0.357)
    dense_r = np.asarray(samples["dense"])

    def amort(held_op, refresh_op, f):
        r = np.asarray(samples[held_op]) + f * np.asarray(samples[refresh_op])
        return dict(held_us=m2[held_op], refresh_us=m2[refresh_op], f=f, amortized_us=float(np.median(r)),
                    vs_dense=ratio_ci(r, dense_r))
    arms = {"winner": amort("held_win", "refresh_win", f_win)}
    for b in budgets:
        arms[f"em@{b}"] = amort(f"held_em{b}", f"refresh_em{b}", f_em)
        arms[f"subem@{b}"] = amort(f"held_subem{b}", f"refresh_subem{b}", f_em)
    ref = arms["winner"]["amortized_us"]
    blat = {fam: max([b for b in budgets if arms[f"{fam}@{b}"]["amortized_us"] <= ref], default=None)
            for fam in ("em", "subem")}
    out = dict(state=spec["label"], model="dg", batch=1, length=length, tiles=T, m0=m0, budget=B, cap=cap,
               winner=args.winner, budgets=budgets, choices=dict(dense_splits=s_dense),
               f=dict(winner=f_win, em=f_em, subem=f_em),
               phase2_us=m2, amortized=arms, b_lat=blat, mask_sha256=hashes, unit_stats=stats,
               untimed_counters=untimed)
    del ops, G
    free()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", type=Path, required=True, help="JSON {label: state spec}")
    parser.add_argument("--states", nargs="+", required=True)
    parser.add_argument("--winner", required=True)
    parser.add_argument("--tag", default="llada")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--batched-states", nargs="*", default=[])
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--coarse-tpp", type=int, default=16)
    args = parser.parse_args()
    from experiments import gate1_9_common as c
    import experiments.gate1_9_kernels  # noqa: F401
    import experiments.gate1_9_policy  # noqa: F401
    args.disc_table = tuple(json.loads(Path(c.G18_DISC_CONFIG).read_text())["llada_discovery"])
    plan = json.loads(args.plan.read_text())
    os.umask(0o077)
    c.checkpoint()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE))
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    c.bind_caches()
    models = {plan[s]["model"] for s in args.states}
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
                print(label, {k: round(v["vs_dense"]["ratio"], 3) for k, v in s["amortized"].items()}, s["b_lat"],
                      flush=True)
                continue
            for batch in (args.batches if label in args.batched_states else (1,)):
                s = llada_state(spec, batch, args, gate, rows)
                s["seconds"] = time.time() - started
                c.write(out / f"state_{label}_b{batch}.json", s)
                print(label, batch, "dense", round(s["phase2_us"]["dense"], 1),
                      {k: round(v["vs_dense"]["ratio"], 3) for k, v in s["amortized"].items()}, "B_lat", s["b_lat"],
                      flush=True)
    name = f"pareto_components_{args.tag}.csv"
    with (out / name).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["state", "batch", "phase", "op", "us"])
        w.writeheader()
        w.writerows(rows)
    files = sorted(p.name for p in out.glob("state_*.json")) + [name]
    c.write(out / f"receipt_{args.tag}.json", dict(
        status="complete", states=args.states, winner=args.winner, plan=str(args.plan), plan_sha256=c.sha(args.plan),
        gate_final=gate.snapshot(), timed_captures=0, timed_compiles=0, rounds=args.rounds, repeats=args.repeats,
        torch=torch.__version__, device=torch.cuda.get_device_name(),
        source_sha256={str(p.relative_to(REPO)): c.sha(p) for p in (
            Path(__file__), REPO / "experiments/gate1_9_kernels.py", REPO / "experiments/gate1_9_policy.py",
            REPO / "experiments/gate1_8_kernels.py", REPO / "experiments/gate1_8_latency.py")},
        files={f: c.sha(out / f) for f in files}, method=__doc__.strip().splitlines()[0]))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
