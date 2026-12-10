"""Gate 1.8 real-mask latency: fused split-KV dense vs same-kernel sparse arms, B = 1 and batched serving.

Every state is one model geometry at one KV length with real recorded keep
maps (or the Gate 1.7 synthetic attention-level stress state). Q/K/V are
random tensors of the recorded geometry: FA4, discovery and selection costs
depend on geometry and support counts, not values. Each refresh runs the
arm's full selection on the random log-masses and then packs the recorded
map (``force``), so held calls reflect real support.

All sparse arms and Exact Mass share the same kernels: GQA-grouped exact
discovery (``gate1_8_kernels``), the Wave or Exact Mass selector, one-launch
fold packing and the folded FA4 consumer with the fused split combine (BOS-0
fold for Wave arms). The dense baseline gets the same fused split combine.
Kernel choices (``tpp``, ``s``) are tuned per state for every arm.

Phase 1 times components (CUDA graphs, randomized interleaved rounds, Gate
counters assert zero timed captures/compiles). Phase 2 re-times, in one
paired interleaved set, the best dense op, each arm's held call and each
refresh composite; amortized per-call attention cost is
``held + sum_k f_k * refresh_k`` with refresh fractions ``f`` measured from
native trajectories (canvas call histograms) of the arm.

LLaDA has 20 GLOBAL layers per step, DiffusionGemma 5 GLOBAL layers (LOCAL
layers are dense in every arm and excluded).
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate1_8_commit_sync_fast_20261205"
LEASE = STUDY / "reservation/attempt001"
G17 = REPO / "results/gate1_7_dllm_native_alg_20261205"
G17S1 = G17 / "stage1_attribution_latency/attempt001"
G17S3 = G17 / "stage3_full_verify/attempt001"
REF15B = REPO / "results/gate1_5b_jdtc_val_20261203/step2_exposed_dev/attempt001"
OPERATOR = REPO / "results/gate1_6_wave_jdtc_20261203/stage1_kernels_r4/attempt001"
LAYERS = {"llada": 20, "dg": 5}
sys.dont_write_bytecode = True
if str(REF15B) not in sys.path:
    sys.path.append(str(REF15B))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- refresh fractions

def llada_histograms(audit_path):
    rows = [json.loads(x) for x in Path(audit_path).read_text().splitlines()]
    return [r["block_calls"] for r in rows]


def dg_histograms(leaf):
    return [json.loads(p.read_text())["canvas_calls"] for p in sorted(Path(leaf).glob("*_audit.json"))]


def fractions(histograms, arm):
    """Per-call event fractions of ``arm`` over native canvas-call histograms (one list per request)."""
    events = dict(full=0, pool=0, drift=0, carry=0)
    calls = 0
    for request in histograms:
        for canvas, n in enumerate(request):
            calls += n
            for c in range(1, n + 1):
                kind = arm.event(c, canvas > 0)
                if kind is not None:
                    events[kind] += 1
    return {k: v / calls for k, v in events.items()}, calls


# ---------------------------------------------------------------- shared timing

def graph_rounds(ops, rounds, repeats, gate):
    from experiments.gate1_7_latency import time_graphs
    samples, graphs, untimed = time_graphs(ops, rounds, repeats, gate)
    del graphs
    return samples, untimed


def med(x):
    from experiments.gate1_7_latency import median
    return median(x)


def free():
    import torch
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- LLaDA states

class Llada:
    """Batched LLaDA geometry: ``B`` equal-length requests flattened into heads."""

    def __init__(self, length, batch, seed=1729):
        import torch
        gen = torch.Generator(device="cuda").manual_seed(seed)
        bf = torch.bfloat16
        self.length, self.batch = length, batch
        self.tiles = math.ceil(length / 64)
        self.units, self.kv = 16 * batch, 4 * batch
        self.q = torch.randn(self.units, 32, 128, device="cuda", dtype=bf, generator=gen)
        self.k = torch.randn(self.kv, length, 128, device="cuda", dtype=bf, generator=gen)
        self.v = torch.randn(self.kv, length, 128, device="cuda", dtype=bf, generator=gen)
        self.scale = 128 ** -.5
        self.lm = torch.empty((self.units, self.tiles, 32), device="cuda")


def uniform_map(units, tiles, m0, b, seed):
    import torch
    gen = torch.Generator().manual_seed(seed)
    keep = torch.zeros(units, tiles, dtype=torch.bool)
    keep[:, m0:] = True
    for u in range(units):
        keep[u, torch.randperm(m0, generator=gen)[:b]] = True
    return keep


def llada_maps(spec):
    """Real recorded maps (Gate 1.7 or Gate 1.8 runs) or the Gate 1.7 128K stress state."""
    from experiments.gate1_7_latency import Geometry, bisect_eps, load_real_masks, unit_stats
    if spec["kind"] == "real":
        everything, chosen, hashes = load_real_masks(spec["masks"], 20)
        ref = chosen[0]
        return dict(maps=[m["keep"] for m in chosen], length=ref["length"], m0=ref["m0"], budget=ref["budget"],
                    cap=ref["cap"], unit_stats=unit_stats(everything), unit_stats_timed=unit_stats(chosen),
                    mask_sha256=hashes, eps=spec["eps"])
    import torch
    gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
    length, budget = spec["length"], spec["budget"]
    tiles = math.ceil(length / 64)
    geo = Geometry("llada22_mini", length, tiles - 1, gqa)
    geo.plant_stress(spec.get("seed", 11))
    cap = min(tiles - 1, max(3, math.ceil(2 * budget)))
    eps, mean, keep = bisect_eps(geo, budget, cap)
    keep = keep.cpu()
    gen = torch.Generator().manual_seed(5)
    maps = [keep] + [keep[torch.randperm(16, generator=gen)] for _ in range(19)]     # head-permuted copies
    stats = unit_stats([dict(keep=keep, m0=tiles - 1, cap=cap, budget=budget)])
    del geo
    free()
    return dict(maps=maps, length=length, m0=tiles - 1, budget=budget, cap=cap, unit_stats=stats,
                unit_stats_timed=stats, mask_sha256=[], eps=eps, stress_mean_optional=mean)


def llada_bench(label, spec, batch, args, gate, rows):
    import torch
    from experiments import gate1_7_dllm_kernels as g7
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_8_policy as p8
    from experiments.gate1_5b_jdtc_kernels import KVCache
    from experiments.gate1_bvsa_selectors import Selector
    from experiments.llada22_ruler4k_20261120 import kernels as legacy
    from experiments.numerical_qk_reuse import v27_fa4
    from live_common import tail

    info = spec["_maps"]
    G = Llada(info["length"], batch)
    T, m0, B = G.tiles, info["m0"], info["budget"]
    must = range(m0, T)
    optional = m0
    eps = info["eps"]
    cap = min(optional, max(3, math.ceil(2 * B)))
    cap15 = min(optional, max(3, math.ceil(1.5 * B)))
    v2 = args.kernels == "v2"
    table = args.disc_table if v2 else ()
    # launch table keyed by batch x tiles (the discovery grid scales with both); the live runner is B = 1
    cfg, pool_cfg = k8.discovery_launch(table, T * batch), k8.discovery_launch(table, T * batch, pool=True)
    maps = [torch.cat([info["maps"][(l + b) % len(info["maps"])] for b in range(batch)]).cuda().contiguous()
            for l in range(20)]
    scale = G.scale
    ops = {}
    # ---- dense: FA4 unsplit and fused split-KV
    dense = {s: k8.SplitDenseFused(G.units, G.kv, G.length, s, scale, "cuda") for s in (1, 2, 4, 8, 16, 32)}
    for s, op in dense.items():
        ops[f"dense_fused_s{s}"] = (lambda op=op: op(G.q, G.k, G.v))
    if batch == 1:
        from experiments.gate1_7_split_dense import SplitDense
        q4, k4, v4 = G.q[None], G.k[None], G.v[None]
        for s in (8, 16):
            op = SplitDense(q4, k4, v4, scale, s, "fold")
            ops[f"dense_g17fold_s{s}"] = (lambda op=op: op(q4))
    # ---- discovery
    if batch == 1:
        ws = legacy.Workspace()
        ops["disc_legacy"] = lambda: legacy.summaries(G.q[None], G.k[None], None, scale, ws).log_mass
    for tpp in (1, 2, 4, 8, 16):
        ops[f"disc_gqa_tpp{tpp}"] = (lambda tpp=tpp: k8.llada_gqa_exact_discovery(G.q, G.k, scale, out=G.lm, tpp=tpp))
    pools = {}
    for mult in (4, 8):
        size = min(optional, max(p8.POOL_FLOOR, math.ceil(mult * B)))
        gen = torch.Generator().manual_seed(mult)
        idx = torch.stack([torch.randperm(optional, generator=gen)[:size] for _ in range(G.kv)])
        idx = torch.cat((idx, torch.full((G.kv, 1), m0)), 1).int().cuda().contiguous()
        out = torch.empty((G.units, size + 1, 32), device="cuda")
        pools[mult] = (idx, out, size)
        for tpp in (1, 2, 4):
            ops[f"disc_pool{mult}B_tpp{tpp}"] = (lambda idx=idx, out=out, tpp=tpp: k8.llada_gqa_exact_discovery(
                G.q, G.k, scale, pool_idx=idx, out=out, tpp=tpp))
    # ---- held consumers over the 20 recorded layer maps (one step / 20)
    cache = KVCache(G.k, G.v)
    if batch == 1:
        lists = [v27_fa4.block_sparse_tensors(m[None, :, None]) for m in maps]
        work = g7.no_tail(g7.TailWorkspaceV2.allocate(G.q, G.kv, 1))

        def legacy_step():
            for m, li in zip(maps, lists):
                kept = tail.llada_fa4(G.q, G.k, G.v, li, scale, True)
                out = g7.bos_merge_v2(G.q, cache, m, kept.value, kept.log_z, scale, work, tail=False)
            return out
        ops["held_wave_legacy"] = legacy_step
        from experiments.gate1_7_sparse_fold import FoldedSparse as G17Fold
        for s in (4, 8):
            folds = [G17Fold(m, s, scale) for m in maps]
            ops[f"held_wave_g17fold_s{s}"] = (lambda folds=folds: [f(G.q, G.k, G.v) for f in folds][-1])
    consumers = {}
    for s in (1, 2, 4, 8):
        cons = []
        for m in maps:
            c = k8.FoldedSparse(G.units, T, s, scale, "cuda")
            c.pack(m)
            cons.append(c)
        consumers[s] = cons
        ops[f"held_wave_fused_s{s}"] = (lambda cons=cons: [c(G.q, G.k, G.v) for c in cons][-1])
    # ---- Exact Mass held calls on exact-count uniform maps (pure pruning: no BOS, no LSE at s=1)
    em_budgets = sorted({min(optional, max(1, math.ceil(f * B))) for f in (0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3)})
    em_maps = {b: uniform_map(G.units, T, m0, b, b).cuda() for b in em_budgets}
    em_cons = {}
    for b, m in em_maps.items():
        li = v27_fa4.block_sparse_tensors(m[None, :, None])
        ops[f"held_em{b}_s1"] = (lambda li=li: tail.llada_fa4(G.q, G.k, G.v, li, scale, False))
        for s in (2, 4, 8):
            c = k8.FoldedSparse(G.units, T, s, scale, "cuda", bos=False)
            c.pack(m)
            em_cons[(b, s)] = c
            ops[f"held_em{b}_s{s}"] = (lambda c=c: c(G.q, G.k, G.v))
    # ---- selection and packing components
    ww = g7.WaveWorkspaceV2.allocate(G.lm, cap)
    k8.llada_gqa_exact_discovery(G.q, G.k, scale, out=G.lm)
    ops["select_wave"] = lambda: g7.wave_select_v2(G.lm, must, eps, cap, workspace=ww)
    ops["pack_legacy"] = lambda: v27_fa4.block_sparse_tensors(maps[0][None, :, None])
    fold_lists = {s: k8.FoldLists(1, G.units, T, s, "cuda") for s in (1, 2, 4, 8)}
    for s, fl in fold_lists.items():
        ops[f"pack_fold_s{s}"] = (lambda fl=fl: fl.pack(maps[0]))
    selector = Selector("exact_mass_b")
    for b in (em_budgets[0], em_budgets[-1]):
        ops[f"select_em{b}"] = (lambda b=b: selector.select(G.lm, must, b))
    if v2:
        ops["disc_v2"] = lambda: k8.llada_gqa_exact_discovery(G.q, G.k, scale, out=G.lm, **cfg)
        sw = k8.SelectWorkspace(G.lm, cap)
        ops["select_wave_fused"] = lambda: k8.select_fused(G.lm, must, eps, cap, workspace=sw)
        for b in (em_budgets[0], em_budgets[-1]):
            swe = k8.SelectWorkspace(G.lm, b)
            ops[f"select_em{b}_fused"] = (lambda b=b, swe=swe: k8.select_fused(G.lm, must, 0., b, fixed=b,
                                                                               workspace=swe))
    samples, untimed1 = graph_rounds(ops, args.rounds, args.repeats, gate)
    m1 = {k: med(v) for k, v in samples.items()}
    for k, v in m1.items():
        per = 20 if k.startswith("held_wave") else 1
        rows.append(dict(state=label, batch=batch, phase=1, op=k, us=v / per))
    del ops
    free()
    # ---- choices (per state, per arm family)
    tpp = min((1, 2, 4, 8, 16), key=lambda t: m1[f"disc_gqa_tpp{t}"])
    dense_best = min(dense, key=lambda s: m1[f"dense_fused_s{s}"])
    s_wave = min((1, 2, 4, 8), key=lambda s: m1[f"held_wave_fused_s{s}"])
    pool_tpp = {mult: min((1, 2, 4), key=lambda t: m1[f"disc_pool{mult}B_tpp{t}"]) for mult in pools}
    s_em = {b: min((1, 2, 4, 8), key=lambda s: m1[f"held_em{b}_s{s}"]) for b in em_budgets}
    # ---- phase 2: paired composites
    ops = {"dense_best": (lambda op=dense[dense_best]: op(G.q, G.k, G.v))}
    ops["held_wave"] = (lambda cons=consumers[s_wave]: [c(G.q, G.k, G.v) for c in cons][-1])
    fl = k8.FoldLists(1, G.units, T, s_wave, "cuda")

    def disc(out=None, idx=None, t=None):
        if v2:
            return k8.llada_gqa_exact_discovery(G.q, G.k, scale, out=G.lm if out is None else out, pool_idx=idx,
                                                **(pool_cfg if idx is not None else cfg))
        return k8.llada_gqa_exact_discovery(G.q, G.k, scale, out=G.lm if out is None else out, pool_idx=idx,
                                            tpp=tpp if t is None else t)

    def wave(lm, mandatory, cap_, work):
        if v2:
            return k8.select_fused(lm, mandatory, eps, cap_, workspace=work)
        return g7.wave_select_v2(lm, mandatory, eps, cap_, workspace=work)

    def workspace(lm, cap_):
        return k8.SelectWorkspace(lm, max(cap_, 1)) if v2 else g7.WaveWorkspaceV2.allocate(lm, cap_)

    def refresh_full(with_pool=None, cap_=cap):
        def run():
            lm = disc()
            wave(lm, must, cap_, ww15 if cap_ == cap15 else ww)
            if with_pool:
                p8.group_pool(ww.scores, G.kv, must, with_pool)
            return fl.pack(maps[0]).full_block_cnt
        return run
    ww, ww15 = workspace(G.lm, cap), workspace(G.lm, cap15)
    ops["refresh_full"] = refresh_full()
    ops["refresh_full_cap15"] = refresh_full(cap_=cap15)
    for mult, (idx, out, size) in pools.items():
        ops[f"refresh_full_pool{mult}B"] = refresh_full(with_pool=size)
        wwc = workspace(out, min(cap, size))
        unit_idx = p8.unit_pool(idx, G.units)
        keep_buf = torch.zeros((G.units, T), device="cuda", dtype=torch.bool)

        def refresh_pool(idx=idx, out=out, size=size, wwc=wwc, unit_idx=unit_idx, keep_buf=keep_buf, t=pool_tpp[mult]):
            lm = disc(out, idx, t)
            kc = wave(lm, range(size, size + 1), min(cap, size), wwc)
            keep_buf.zero_()
            keep_buf.scatter_(1, unit_idx, kc)
            return fl.pack(maps[0]).full_block_cnt
        ops[f"refresh_pool{mult}B"] = refresh_pool
    prev = maps[1].clone()
    carry_buf = torch.zeros((G.units, T), device="cuda", dtype=torch.bool)

    def refresh_carry():
        carry_buf.copy_(prev)
        carry_buf[:, m0:] = True
        return fl.pack(carry_buf).full_block_cnt
    ops["refresh_carry"] = refresh_carry
    parity = {}
    for b in em_budgets:
        s = s_em[b]
        if s == 1:
            # Same FA4 consumer as phase 1, but the lists are packed by the one-launch Triton packer that every
            # Wave refresh uses (FoldLists, splits = 1: ascending kept tiles, the v27 list format). The legacy
            # torch argsort pack (~19 us at 4K) penalized Exact Mass in the first 049 pass.
            fle = k8.FoldLists(1, G.units, T, 1, "cuda")
            fle.pack(em_maps[b])
            li = fle.lists
            if "em_s1_list_parity" not in parity:
                ref = tail.llada_fa4(G.q, G.k, G.v, v27_fa4.block_sparse_tensors(em_maps[b][None, :, None]), scale,
                                     False)
                got = tail.llada_fa4(G.q, G.k, G.v, li, scale, False)
                parity["em_s1_list_parity"] = bool(torch.equal(ref, got))
                if not parity["em_s1_list_parity"]:
                    raise RuntimeError("FoldLists s=1 lists do not reproduce the v27 FA4 output")
            ops[f"held_em{b}"] = (lambda li=li: tail.llada_fa4(G.q, G.k, G.v, li, scale, False))
            pack = lambda fle=fle, m=em_maps[b]: fle.pack(m).full_block_cnt
        else:
            c = em_cons[(b, s)]
            ops[f"held_em{b}"] = (lambda c=c: c(G.q, G.k, G.v))
            fle = k8.FoldLists(1, G.units, T, s, "cuda")
            pack = lambda fle=fle, m=em_maps[b]: fle.pack(m).full_block_cnt

        swe = k8.SelectWorkspace(G.lm, b) if v2 else None

        def refresh_em(b=b, pack=pack, swe=swe):
            lm = disc()
            if v2:
                k8.select_fused(lm, must, 0., b, fixed=b, workspace=swe)
            else:
                selector.select(lm, must, b)
            return pack()
        ops[f"refresh_em{b}"] = refresh_em
    samples2, untimed2 = graph_rounds(ops, args.rounds, args.repeats, gate)
    m2 = {k: med(v) for k, v in samples2.items()}
    samples2["held_wave"] = [x / 20 for x in samples2["held_wave"]]
    m2["held_wave"] = med(samples2["held_wave"])
    for k, v in m2.items():
        rows.append(dict(state=label, batch=batch, phase=2, op=k, us=v))
    del ops
    free()
    summary = dict(state=label, model="llada", batch=batch, length=G.length, tiles=T, m0=m0, budget=B, cap=cap,
                   cap15=cap15, eps=eps, unit_stats=info["unit_stats"], unit_stats_timed=info["unit_stats_timed"],
                   mask_sha256=info["mask_sha256"], choices=dict(tpp=tpp, disc_v2=cfg if v2 else None, pool_disc_v2=pool_cfg if v2 else None,
                                                                 kernels=args.kernels, dense_splits=dense_best, wave_splits=s_wave,
                                                                pool_tpp=pool_tpp, em_splits=s_em),
                   pool_sizes={m: p[2] for m, p in pools.items()}, em_budgets=em_budgets,
                   phase1_us={k: (v / 20 if k.startswith("held_wave") else v) for k, v in m1.items()},
                   phase2_us=m2, untimed_counters=dict(phase1=untimed1, phase2=untimed2), parity=parity,
                   em_s1_pack="FoldLists(splits=1) one-launch Triton pack")
    return summary, samples2


# ---------------------------------------------------------------- DiffusionGemma states

def dg_bench(label, spec, args, gate, rows):
    import torch
    from experiments import gate1_7_dllm_kernels as g7
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_8_policy as p8
    from experiments.gate1_7_latency import Geometry, bisect_eps, load_real_masks, unit_stats
    from experiments.gate1_bvsa_selectors import Selector
    from live_common import tail

    gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
    if spec["kind"] == "real":
        everything, chosen, hashes = load_real_masks(spec["masks"], 5)
        ref = chosen[0]
        length, m0, B = ref["length"], ref["m0"], ref["budget"]
        G = Geometry("diffusiongemma", length, m0, gqa)
        maps = [m["keep"].cuda() for m in chosen]
        eps = spec["eps"]
        stats, stats_t = unit_stats(everything), unit_stats(chosen)
    else:
        length, B = spec["length"], spec["budget"]
        tiles = math.ceil(length / 64)
        m0 = tiles - 4
        G = Geometry("diffusiongemma", length, m0, gqa)
        G.plant_stress(spec.get("seed", 11))
        cap0 = min(m0, max(3, math.ceil(2 * B)))
        eps, _, keep = bisect_eps(G, B, cap0)
        maps = [keep.clone() for _ in range(5)]
        hashes = []
        stats = stats_t = unit_stats([dict(keep=keep.cpu(), m0=m0, cap=cap0, budget=B)])
    T = G.tiles
    must = G.mandatory
    optional = m0
    cap = min(optional, max(3, math.ceil(2 * B)))
    cap15 = min(optional, max(3, math.ceil(1.5 * B)))
    units = G.h * math.ceil(G.n / 128)
    ops = {}
    for s in (1, 2, 4, 8):
        ops[f"dense_s{s}"] = (lambda s=s: G.dense(0, s))
    ops["disc_gqa"] = G.discover
    pools = {}
    for mult in (4, 8):
        size = min(optional, max(p8.POOL_FLOOR, math.ceil(mult * B)))
        gen = torch.Generator().manual_seed(mult)
        idx = torch.stack([torch.randperm(optional, generator=gen)[:size] for _ in range(G.hk)])
        idx = torch.cat((idx, torch.arange(m0, T).expand(G.hk, -1)), 1).int().cuda().contiguous()
        out = torch.empty((units, idx.shape[1], 128), device="cuda")
        pools[mult] = (idx, out, size)
        ops[f"disc_pool{mult}B"] = (lambda idx=idx, out=out: k8.dg_pool_exact_discovery(
            G.raw_q[0], G.cache_native, G.table, G.length, idx, 1., out=out, **gqa))
    packed = [G.pack(m) for m in maps]
    work = g7.no_tail(g7.TailWorkspaceV2.allocate(G.q3[0], G.hk, 1))

    def held_step():
        for m, p in zip(maps, packed):
            kept = G.sparse(1, p, True)
            out = g7.bos_merge_v2(G.q3[1], G.cache, m, kept.value, kept.log_z, 1., work, tail=False)
        return out
    ops["held_wave"] = held_step
    em_budgets = sorted({min(optional, max(1, math.ceil(f * B))) for f in (0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3)})
    em_maps = {b: uniform_map(units, T, m0, b, b).cuda() for b in em_budgets}
    em_packed = {b: G.pack(m) for b, m in em_maps.items()}
    for b in em_budgets:
        ops[f"held_em{b}"] = (lambda p=em_packed[b]: G.sparse(1, p, False))
    lm = G.discover()
    v2 = args.kernels == "v2"

    def wave(x, mandatory, cap_, work):
        if v2:
            return k8.select_fused(x, mandatory, eps, cap_, workspace=work)
        return g7.wave_select_v2(x, mandatory, eps, cap_, workspace=work)

    def workspace(x, cap_):
        return k8.SelectWorkspace(x, max(cap_, 1)) if v2 else g7.WaveWorkspaceV2.allocate(x, cap_)
    ww, ww15 = workspace(lm, cap), workspace(lm, cap15)
    selector = Selector("exact_mass_b")
    if v2:                                           # selection components (legacy vs fused) for the record
        wl, sw = g7.WaveWorkspaceV2.allocate(lm, cap), k8.SelectWorkspace(lm, cap)
        ops["select_wave_legacy"] = lambda: g7.wave_select_v2(lm, must, eps, cap, workspace=wl)
        ops["select_wave_fused"] = lambda: k8.select_fused(lm, must, eps, cap, workspace=sw)

    def refresh_full(pool=None, cap_=cap):
        def run():
            x = G.discover()
            wave(x, must, cap_, ww15 if cap_ == cap15 else ww)
            if pool:
                p8.group_pool(ww.scores, G.hk, must, pool)
            return G.pack(maps[0])[0][1]
        return run
    ops["refresh_full"] = refresh_full()
    ops["refresh_full_cap15"] = refresh_full(cap_=cap15)
    for mult, (idx, out, size) in pools.items():
        ops[f"refresh_full_pool{mult}B"] = refresh_full(pool=size)
        wwc = workspace(out, min(cap, size))
        unit_idx = p8.unit_pool(idx, units)
        keep_buf = torch.zeros((units, T), device="cuda", dtype=torch.bool)

        def refresh_pool(idx=idx, out=out, size=size, wwc=wwc, unit_idx=unit_idx, keep_buf=keep_buf):
            x = k8.dg_pool_exact_discovery(G.raw_q[0], G.cache_native, G.table, G.length, idx, 1., out=out, **gqa)
            kc = wave(x, range(size, idx.shape[1]), min(cap, size), wwc)
            keep_buf.zero_()
            keep_buf.scatter_(1, unit_idx, kc)
            return G.pack(maps[0])[0][1]
        ops[f"refresh_pool{mult}B"] = refresh_pool
    prev = maps[1].clone()
    carry_buf = torch.zeros_like(prev)

    def refresh_carry():
        carry_buf.copy_(prev)
        carry_buf[:, m0:] = True
        return G.pack(carry_buf)[0][1]
    ops["refresh_carry"] = refresh_carry
    for b in em_budgets:
        swe = k8.SelectWorkspace(lm, b) if v2 else None

        def refresh_em(b=b, swe=swe):
            x = G.discover()
            if v2:
                k8.select_fused(x, must, 0., b, fixed=b, workspace=swe)
            else:
                selector.select(x, must, b)
            return G.pack(em_maps[b])[0][1]
        ops[f"refresh_em{b}"] = refresh_em
    samples, untimed = graph_rounds(ops, args.rounds, args.repeats, gate)
    dense_best = min((1, 2, 4, 8), key=lambda s: med(samples[f"dense_s{s}"]))
    samples["dense_best"] = samples[f"dense_s{dense_best}"]
    samples["held_wave"] = [x / len(maps) for x in samples["held_wave"]]
    m = {k: med(v) for k, v in samples.items()}
    for k, v in m.items():
        rows.append(dict(state=label, batch=1, phase=2, op=k, us=v))
    summary = dict(state=label, model="dg", batch=1, length=length, tiles=T, m0=m0, budget=B, cap=cap, cap15=cap15,
                   eps=eps, unit_stats=stats, unit_stats_timed=stats_t, mask_sha256=hashes,
                   choices=dict(dense_splits=dense_best, native_splits=G.native_splits),
                   pool_sizes={k: p[2] for k, p in pools.items()}, em_budgets=em_budgets, phase2_us=m,
                   untimed_counters=dict(phase2=untimed))
    del ops, G
    free()
    return summary, samples


# ---------------------------------------------------------------- amortized costs

def amortize(summary, samples, arms):
    """Per-call amortized attention latency per arm with round-paired 95% CIs vs dense."""
    import numpy as np
    from experiments.gate1_7_latency import ratio_ci
    layers = LAYERS[summary["model"]]
    dense = np.asarray(samples["dense_best"])
    out = dict(dense_us=float(np.median(dense)), dense_step_ms=layers * float(np.median(dense)) / 1000)
    for name, arm in arms.items():
        f = arm["f"]
        if arm["held"] not in samples:
            continue
        rounds = np.asarray(samples[arm["held"]], dtype=float).copy()
        for kind, op in arm["refresh"].items():
            if op not in samples:
                break
            rounds += f.get(kind, 0.) * np.asarray(samples[op])
        else:
            r = ratio_ci(rounds, dense)
            out[name] = dict(held_us=med(samples[arm["held"]]),
                             refresh_us={k: med(samples[op]) for k, op in arm["refresh"].items()},
                             f=f, amortized_us=float(np.median(rounds)), vs_dense=r,
                             step_ms=layers * float(np.median(rounds)) / 1000, score=arm.get("score"),
                             note=arm.get("note"))
    return out


def arm_table(summary, hist, extra=None):
    """Arm -> held op, refresh ops and event fractions (from the given native histograms)."""
    from experiments.gate1_8_policy import parse_arm
    B = summary["budget"]
    em = summary["em_budgets"]
    pools = summary["pool_sizes"]
    table = {}
    specs = {
        "wave_r4": ("wave:frozen:2", "held_wave", dict(full="refresh_full")),
        "w1_rc2_full": ("wave:frozen:2:rc2=full", "held_wave", dict(full="refresh_full")),
        "wave_cap15_rc2_full": ("wave:frozen:1.5:rc2=full", "held_wave", dict(full="refresh_full_cap15")),
        "carry_c2": ("wave:frozen:2:rc2=carry", "held_wave", dict(full="refresh_full", carry="refresh_carry")),
    }
    for mult in pools:
        specs[f"rc2_pool{mult}B"] = (f"wave:frozen:2:rc2=pool:pool={mult}", "held_wave",
                                     dict(full=f"refresh_full_pool{mult}B", pool=f"refresh_pool{mult}B"))
    for b in em:
        specs[f"em@{b}"] = ("uniform:%d" % b, f"held_em{b}", dict(full=f"refresh_em{b}"))
    for name, (arm_name, held, refresh) in specs.items():
        f, _ = fractions(hist, parse_arm(arm_name))
        table[name] = dict(arm=arm_name, held=held, refresh=refresh, f=f)
    for name, value in (extra or {}).items():
        table[name] = value
    return table


def b_lat(summary, amort, reference):
    """Largest Exact Mass budget whose amortized per-call latency is <= the reference arm's."""
    ref = amort.get(reference)
    if ref is None:
        return None
    feasible = [b for b in summary["em_budgets"] if f"em@{b}" in amort and amort[f"em@{b}"]["amortized_us"]
                <= ref["amortized_us"]]
    return max(feasible) if feasible else None


# ---------------------------------------------------------------- states

STATES = {
    "llada_ruler4k_97": dict(model="llada", kind="real", eps=0.875,
                             masks=str(G17S1 / "llada_ruler4k_97_masks/wave_static_bos0_v2"),
                             hist=str(G17S3 / "llada_ruler4k_97/wave_frozen_2_none_rc2/audit.jsonl")),
    "llada_ruler4k_95": dict(model="llada", kind="real", eps=0.5,
                             masks=str(G17S1 / "llada_ruler4k_95_masks/wave_static_bos0_v2"),
                             hist=str(G17S3 / "llada_ruler4k_95/wave_frozen_2_none_rc2/audit.jsonl")),
    "llada_ruler32k_95": dict(model="llada", kind="real", eps=0.125,
                              masks=str(G17S1 / "llada_ruler32k_95/wave_static_bos0_v2"),
                              hist=str(G17S3 / "llada_ruler32k_95/wave_frozen_2_none_rc2/audit.jsonl")),
    "llada_ruler32k_97": dict(model="llada", kind="real", eps=0.25,
                              masks=str(G17S1 / "llada_ruler32k_97/wave_static_bos0_v2"),
                              hist=str(G17S3 / "llada_ruler32k_97/wave_frozen_2_none_rc2/audit.jsonl")),
    "llada_128k_stress": dict(model="llada", kind="stress", length=131072, budget=102, seed=11,
                              hist=str(G17S3 / "llada_ruler32k_95/wave_frozen_2_none_rc2/audit.jsonl")),
    "dg_gw45k_b64": dict(model="dg", kind="real", eps=0.78125,
                         masks=str(G17S1 / "dg_graphwalks45k_64/wave_static_bos0_v2"),
                         hist_dg=str(G17S3 / "dg_graphwalks45k_64_retry001/wave_frozen_2_none_rc2")),
    "dg_128k_stress": dict(model="dg", kind="stress", length=131072, budget=102, seed=11,
                           hist_dg=str(G17S3 / "dg_graphwalks45k_64_retry001/wave_frozen_2_none_rc2")),
}


def write_json(path, value):
    from experiments.gate1_7_latency import write_json as w
    w(path, value)


def bench(args):
    import torch
    from scripts.llada_value_compile_gate import Gate

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.cuda.get_device_capability() == (9, 0)
    states = dict(STATES)
    if args.plan:
        states.update(json.loads(Path(args.plan).read_text()))
    rows, results = [], {}
    with torch.inference_mode(), Gate() as gate:
        for label in args.states:
            spec = dict(states[label])
            started = time.time()
            hist = dg_histograms(spec["hist_dg"]) if "hist_dg" in spec else llada_histograms(spec["hist"])
            if spec["model"] == "llada":
                spec["_maps"] = llada_maps(spec)
                for batch in (args.batches if label in args.batched_states else (1,)):
                    summary, samples = llada_bench(label, spec, batch, args, gate, rows)
                    summary["amortized"] = amortize(summary, samples, arm_table(summary, hist))
                    summary["b_lat_vs_w1"] = b_lat(summary, summary["amortized"], "w1_rc2_full")
                    summary["hist_source"] = spec.get("hist")
                    key = f"{label}_b{batch}"
                    summary["seconds"] = time.time() - started
                    results[key] = summary
                    write_json(out / f"state_{key}.json", summary)
                    a = summary["amortized"]
                    print(key, "dense", round(a["dense_us"], 1), {k: round(v["vs_dense"]["ratio"], 3) for k, v in a.items()
                                                                  if isinstance(v, dict) and "vs_dense" in v},
                          "choices", summary["choices"], flush=True)
            else:
                summary, samples = dg_bench(label, spec, args, gate, rows)
                summary["amortized"] = amortize(summary, samples, arm_table(summary, hist))
                summary["b_lat_vs_w1"] = b_lat(summary, summary["amortized"], "w1_rc2_full")
                summary["hist_source"] = spec.get("hist_dg")
                summary["seconds"] = time.time() - started
                results[f"{label}_b1"] = summary
                write_json(out / f"state_{label}_b1.json", summary)
                a = summary["amortized"]
                print(label, "dense", round(a["dense_us"], 1), {k: round(v["vs_dense"]["ratio"], 3) for k, v in a.items()
                                                                if isinstance(v, dict) and "vs_dense" in v}, flush=True)
            spec.pop("_maps", None)
    with (out / "latency_components.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["state", "batch", "phase", "op", "us"])
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    files = sorted(p.name for p in out.glob("state_*.json")) + ["latency_components.csv"]
    write_json(out / "receipt.json", dict(
        status="complete", states=args.states, batches=args.batches, batched_states=args.batched_states,
        kernels=args.kernels, disc_config=args.disc_config,
        disc_config_sha256=sha(args.disc_config) if args.disc_config else None,
        gate_final=gate.snapshot(), timed_captures=0, timed_compiles=0, rounds=args.rounds, repeats=args.repeats,
        torch=torch.__version__, device=torch.cuda.get_device_name(),
        source_sha256={str(p.relative_to(REPO)): sha(p) for p in (
            Path(__file__), REPO / "experiments/gate1_8_kernels.py", REPO / "experiments/gate1_8_policy.py",
            REPO / "experiments/gate1_7_dllm_kernels.py", REPO / "experiments/gate1_7_latency.py")},
        files={f: sha(out / f) for f in files},
        method="CUDA graphs per op; randomized interleaved rounds; medians; round-bootstrap (10000) ratio CIs; "
               "real keep maps packed after full live selection on random-valued tensors of the recorded geometry"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--states", nargs="+", required=True)
    parser.add_argument("--plan")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--batched-states", nargs="*", default=["llada_ruler32k_95", "llada_128k_stress"])
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--kernels", choices=("stage2", "v2"), default="stage2",
                        help="v2: fused selection for Wave and Exact Mass + frozen discovery launch table")
    parser.add_argument("--disc-config", help="frozen discovery launch table (with --kernels v2)")
    args = parser.parse_args()
    args.disc_table = ()
    if args.kernels == "v2":
        if not args.disc_config:
            parser.error("--kernels v2 requires --disc-config")
        args.disc_table = tuple(json.loads(Path(args.disc_config).read_text())["llada_discovery"])
    os.umask(0o077)
    from scripts.gpu_reservation import environment
    os.environ.update(environment(LEASE))
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    cache = STUDY / "private_cache"
    for name, leaf in (("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "cuda")):
        os.environ[name] = str(cache / leaf)
    states = dict(STATES)
    if args.plan:
        states.update(json.loads(Path(args.plan).read_text()))
    models = {states[s]["model"] for s in args.states}
    if "dg" in models:
        if len(models) != 1:
            raise SystemExit("Time LLaDA and DiffusionGemma states in separate processes")
        from experiments.gate0_diffusiongemma_runner import bind_runtime
        binding = bind_runtime(cache / "fa4_local_fix")
        assert binding["FA4_LOCAL_FIX"] == "1" and binding["FIX_51994"] == "1"
    args.output = args.output.resolve()
    bench(args)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
