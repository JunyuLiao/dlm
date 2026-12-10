"""Gate 1.7 real-mask r=4 latency: split-KV dense parity, component costs and B_lat.

A *state* is one model geometry at one KV length with a set of keep maps:
recorded real maps from exposed-dev trajectories, or a synthetic
attention-level stress state. The stress state uses random tensors with
planted needles and a diffuse-to-concentrated temperature grid over units;
its maps come from the live Wave rule at a bisected epsilon whose mean
optional count equals B_ref, so it contains capped (cap-hit) units.

FA4, discovery and tail costs depend on geometry and support counts, not on
values. Random-valued Q/K/V of the recorded geometry are therefore timed with
the recorded keep map substituted *after* the arm's own fully executed
selection (``Policy.force_keep``), so every cycle runs the runtime code path.

Timed ops (CUDA graphs, randomized interleaved rounds; Gate counters assert
zero timed captures and compiles):
  dense_s<k>        4 dense FA4 calls with num_splits=k (k in 1,2,4,8,16)
  <arm>@<i>         full r=4 cycle of one layer: amortized commit + refresh
                    (discovery, selection, pack, tail) + 4 x (FA4 [+LSE] + merge)
  fa4@<i>           kernel level: one sparse FA4 call with LSE on map i
  em@<B>            Exact Mass, uniform B optional tiles: discovery + top-B + pack + 4 x FA4
"""
import argparse
from collections import defaultdict
import csv
import gc
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate1_7_dllm_native_alg_20261205"
LEASE = STUDY / "reservation/attempt001"
REF15B = REPO / "results/gate1_5b_jdtc_val_20261203/step2_exposed_dev/attempt001"
OPERATOR = REPO / "results/gate1_6_wave_jdtc_20261203/stage1_kernels_r4/attempt001"
DENSE_SPLITS = (1, 2, 4, 8, 16)
FOLD_SPLITS = (2, 4, 8, 16, 32)   # LLaDA split-KV dense via zero-copy KV folding (gate1_7_split_dense)
LAYERS = {"llada22_mini": 20, "diffusiongemma": 5}
sys.dont_write_bytecode = True
if str(REF15B) not in sys.path:
    sys.path.append(str(REF15B))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def unit_stats(masks):
    """Per-unit optional-tile distribution over recorded maps."""
    import torch
    counts, hits = [], 0
    for m in masks:
        c = m["keep"][:, :m["m0"]].sum(1).double()
        counts.append(c)
        hits += int((c >= m["cap"]).sum())
    c = torch.cat(counts)
    return dict(units=int(c.numel()), maps=len(masks), min=float(c.min()), mean=float(c.mean()),
                p90=float(c.quantile(.9)), max=float(c.max()), cap_hit_rate=hits / c.numel(),
                cap=[int(x) for x in sorted({m["cap"] for m in masks})],
                budget=[int(x) for x in sorted({m["budget"] for m in masks})])


class Geometry:
    def __init__(self, model, length, m0, gqa, seed=1729):
        import torch
        from experiments.diffusiongemma_graphwalks_20261121.native_splits import native_global_splits
        from experiments.diffusiongemma_longbench_20261117 import kernels as dg
        from experiments.gate1_5b_jdtc_kernels import KVCache
        from experiments.llada22_ruler4k_20261120 import kernels as llada
        from experiments.numerical_qk_reuse import v27_fa4
        from scripts.gate0_full_layer_microbench import GEOMETRIES as shapes
        from types import SimpleNamespace

        g = shapes[model]
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.model, self.paged, self.length = model, model == "diffusiongemma", length
        self.h, self.hk, self.n, self.dim = g["heads"], g["kv_heads"], g["q_rows"], g["dim"]
        self.tiles = math.ceil(length / 64)
        self.mandatory = range(m0, self.tiles)
        self.scale = 1. if self.paged else self.dim ** -.5
        self.dg, self.llada, self.fa4 = dg, llada, v27_fa4
        self.gqa = gqa
        v27_fa4.load()
        bf = torch.bfloat16
        randn = lambda *s: torch.randn(*s, device="cuda", dtype=bf, generator=gen)
        if self.paged:
            padded = math.ceil(length / 32) * 32
            k, v = randn(padded, self.hk, self.dim), randn(padded, self.hk, self.dim)
            self.pages = torch.cat((k, v), -1).reshape(-1, 32, self.hk, 2 * self.dim)
            self.cache_native = self.pages.transpose(1, 2)
            self.table = torch.arange(padded // 32, device="cuda", dtype=torch.int32)
            self.cache = KVCache(self.pages[..., :self.dim], self.pages[..., self.dim:], self.table)
            q0 = randn(self.n, self.h, self.dim) * self.dim ** -.5
            self.base_q = q0
            self.cuq = torch.tensor([0, self.n], dtype=torch.int32, device="cuda")
            self.seq_lens = torch.tensor([length], dtype=torch.int32, device="cuda")
            self.dense_flags = torch.zeros(1, dtype=torch.int32, device="cuda")
            self.native_splits = native_global_splits(
                SimpleNamespace(head_size=self.dim, num_heads=self.h, num_kv_heads=self.hk), q0,
                SimpleNamespace(max_query_len=self.n, max_seq_len=length, query_start_loc=self.cuq, max_num_splits=0))
            self.lm_out = torch.empty((self.h * math.ceil(self.n / 128), self.tiles, 128), device="cuda")
            self.sparse_flags = {}
        else:
            self.k, self.v = randn(1, self.hk, length, self.dim), randn(1, self.hk, length, self.dim)
            self.cache = KVCache(self.k[0], self.v[0])
            self.base_q = randn(1, self.h, self.n, self.dim)
            self.workspace = llada.Workspace()
            self.native_splits = 1
        self.set_queries(self.base_q)

    def set_queries(self, q0):
        import torch
        gen = torch.Generator(device="cuda").manual_seed(7)
        noise = [torch.randn(q0.shape, device="cuda", dtype=q0.dtype, generator=gen) * q0.float().std() * d
                 for d in (.01, .02, .03)]
        self.raw_q = [q0] + [(q0 + e).contiguous() for e in noise]
        # Runtime layouts: LLaDA route sees q[0] [H, 32, D]; DG sees query[:n].transpose(0, 1).
        self.q3 = [q.transpose(0, 1) if self.paged else q[0] for q in self.raw_q]

    # runtime pieces -------------------------------------------------------
    def discover(self):
        from experiments.gate1_6_dg_gqa_discovery import dg_gqa_exact_discovery
        if self.paged:
            return dg_gqa_exact_discovery(self.raw_q[0], self.cache_native, self.table, self.length, 1.,
                                          out=self.lm_out, **self.gqa)
        return self.llada.summaries(self.raw_q[0], self.k, None, self.scale, self.workspace).log_mass

    def pack(self, keep):
        import torch
        if self.paged:
            layout = self.dg.fa4_layout(self.cache_native, self.table, self.length, self.dg.make_lists(keep),
                                        self.n, self.h)
            units = layout[2].numel() - 1
            if units not in self.sparse_flags:
                self.sparse_flags[units] = torch.zeros(units, device="cuda", dtype=torch.int32)
            return layout, self.sparse_flags[units]
        return self.fa4.block_sparse_tensors(keep[None, :, None])

    def sparse(self, i, packed, lse, splits=None):
        from live_common import tail
        if self.paged:
            layout, flags = packed
            return tail.paged_fa4(self.q3[i], self.cache_native, layout, self.length, 1.,
                                  self.native_splits if splits is None else splits, flags, lse)
        if splits in (None, 1):
            return tail.llada_fa4(self.q3[i], self.k[0], self.v[0], packed, self.scale, lse)
        from experiments.gate1_5_tail_comp import Partition
        from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd
        q, k, v = self.q3[i], self.k[0], self.v[0]
        out, z, *_ = _flash_attn_fwd(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                                     softmax_scale=self.scale, causal=False, block_sparse_tensors=packed,
                                     tile_mn=(128, 64), return_lse=lse, num_splits=splits)
        out = out[0].transpose(0, 1)
        return Partition(z[0], out) if lse else out

    def dense(self, i, splits):
        from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd
        if self.paged:
            return _flash_attn_fwd(
                self.raw_q[i], self.pages[..., :self.dim], self.pages[..., self.dim:], cu_seqlens_q=self.cuq,
                seqused_k=self.seq_lens, max_seqlen_q=self.n, max_seqlen_k=self.length, page_table=self.table[None],
                softmax_scale=1., causal=True, dynamic_causal=self.dense_flags, pack_gqa=True, num_splits=splits)[0]
        qs, ks, vs = self.fa4._layout(self.raw_q[i], self.k, self.v)
        return _flash_attn_fwd(qs, ks, vs, softmax_scale=self.scale, causal=False, num_splits=splits)[0]

    def plant_stress(self, seed):
        """Bimodal multi-needle stress: 25% near-uniform units (logit std 0.08) and 75% needle-
        concentrated units (logit std 6..16, log-spaced); 16 planted needle keys per KV head."""
        import torch
        gen = torch.Generator(device="cuda").manual_seed(seed)
        group = self.h // self.hk
        blocks = math.ceil(self.n / 128) if self.paged else 1
        units = self.h * blocks
        perm = torch.randperm(units, device="cuda", generator=gen)
        std = torch.empty(units, device="cuda")
        diffuse = units // 4
        std[perm[:diffuse]] = .08
        std[perm[diffuse:]] = torch.logspace(math.log10(6.), math.log10(16.), units - diffuse, device="cuda")
        std = std.view(self.h, blocks)
        # base_q has unit logit std under the model scale (LLaDA: N(0,1) with s=D^-1/2; DG: N(0,1/D), s=1)
        if self.paged:
            rows = torch.arange(self.n, device="cuda") // 128
            q = self.base_q.float() * std[:, rows].T[:, :, None]             # [n, H, D]
            direction = q.view(self.n, self.hk, group, self.dim).mean((0, 2))
        else:
            q = self.base_q.float() * std[None, :, 0, None, None]            # [1, H, 32, D]
            direction = q[0].view(self.hk, group, self.n, self.dim).mean((1, 2))
        direction = direction / direction.norm(dim=-1, keepdim=True)
        needles = torch.randint(1, self.mandatory.start * 64, (self.hk, 16), device="cuda", generator=gen)
        for head in range(self.hk):
            vec = (direction[head] * 6 * self.dim ** .5).to(torch.bfloat16)
            for pos in needles[head].tolist():
                if self.paged:
                    self.pages[pos // 32, pos % 32, head, :self.dim] = vec
                else:
                    self.k[0, head, pos] = vec
        self.base_q = q.to(torch.bfloat16).contiguous()
        self.set_queries(self.base_q)


def bisect_eps(geometry, budget, cap):
    """Epsilon whose live Wave map has mean optional count closest to ``budget``."""
    from experiments.gate1_7_dllm_kernels import wave_select_v2
    lm = geometry.discover().clone()
    m = geometry.mandatory
    lo, hi, best = 0., 1., None
    for _ in range(40):
        eps = (lo + hi) / 2
        keep = wave_select_v2(lm, m, eps, cap)
        mean = float(keep[:, :m.start].sum(1).double().mean())
        if best is None or abs(mean - budget) < abs(best[1] - budget):
            best = (eps, mean, keep.clone())
        if abs(mean - budget) < 1e-9:
            break
        lo, hi = (eps, hi) if mean > budget else (lo, eps)
    return best


def make_cycle(geometry, arm, *, budget, eps, mask=None, layer=0, commit_tiles=0):
    from experiments.gate1_7_dllm_kernels import update_tile_metadata_v2
    from experiments.gate1_7_policy import Policy

    policy = Policy(arm, kv_heads=geometry.hk, capacity_tiles=geometry.tiles + 8)
    policy.force_keep = mask
    G, m = geometry, geometry.mandatory

    def cycle():
        if commit_tiles and layer in policy.committed:
            update_tile_metadata_v2(G.cache, policy.committed[layer].storage, length=G.length,
                                    first=max(0, m.start - commit_tiles), stop=m.start)
        keep, _ = policy.refresh(layer, G.q3[0], G.cache, G.length, m, budget, G.scale, G.discover,
                                 eps=eps, instrument=False)
        packed = G.pack(keep)
        for i in range(4):
            if arm.tail == "plain":
                out = G.sparse(i, packed, False)
            else:
                kept = G.sparse(i, packed, True)
                out = policy.merge(layer, G.q3[i], G.cache, kept.value, kept.log_z, G.scale)
        return out

    def refresh_only():
        keep, _ = policy.refresh(layer, G.q3[0], G.cache, G.length, m, budget, G.scale, G.discover,
                                 eps=eps, instrument=False)
        return keep

    def merge_only(kept):
        return policy.merge(layer, G.q3[1], G.cache, kept.value, kept.log_z, G.scale)

    return cycle, refresh_only, merge_only, policy


def time_graphs(ops, rounds, repeats, gate):
    """Capture every op once, then time randomized interleaved replays."""
    import torch
    graphs = {}
    for key, op in ops.items():
        for _ in range(2):
            op()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = op()
        graph.replay()
        torch.cuda.synchronize()
        if isinstance(result, torch.Tensor) and result.is_floating_point():
            assert bool(result.isfinite().all()), key
        graphs[key] = (graph, result)
    before = gate.snapshot()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = defaultdict(list)
    order = list(graphs)
    rng = random.Random(1729)
    for _ in range(rounds):
        rng.shuffle(order)
        for key in order:
            graph = graphs[key][0]
            start.record()
            for _ in range(repeats):
                graph.replay()
            end.record()
            end.synchronize()
            samples[key].append(start.elapsed_time(end) * 1000 / repeats)
    after = gate.snapshot()
    assert before == after, (before, after)
    return samples, graphs, before


def median(x):
    import numpy as np
    return float(np.median(np.asarray(x)))


def ratio_ci(num_rounds, den_rounds, draws=10000, seed=1729):
    """Median ratio with a round-bootstrap 95% interval (paired rounds)."""
    import numpy as np
    a, d = np.asarray(num_rounds), np.asarray(den_rounds)
    idx = np.random.default_rng(seed).integers(0, len(a), (draws, len(a)))
    boot = np.median(a[idx], 1) / np.median(d[idx], 1)
    lo, hi = np.quantile(boot, (.025, .975))
    return dict(ratio=float(np.median(a) / np.median(d)), ci_lo=float(lo), ci_hi=float(hi))


def load_real_masks(directory, layers, select="longest_first_event"):
    import torch
    files = sorted(glob.glob(str(Path(directory) / "private/masks_*.pt")))
    if not files:
        raise FileNotFoundError(f"No recorded maps under {directory}")
    everything, events = [], []
    for f in files:
        masks = torch.load(f)
        everything.extend(masks)
        first = masks[:layers]
        if len(first) == layers and len({m["length"] for m in first}) == 1:
            events.append(first)
    events.sort(key=lambda e: e[0]["length"])
    chosen = events[-1] if select == "longest_first_event" else events[len(events) // 2]
    return everything, chosen, [sha(f) for f in files]


def bench_state(state, out_dir, args, gate, gqa):
    """Time one state; returns a JSON-able summary and per-op sample rows."""
    import torch
    from experiments.gate1_7_policy import parse_arm

    model = state["model"]
    layers = LAYERS[model]
    commit_tiles = 4 if model == "diffusiongemma" else 1
    summary = dict(state=state["label"], model=model, kind=state["kind"])
    mask_sets = {}
    if state["kind"] == "real":
        for arm_name, directory in state["masks"].items():
            everything, chosen, hashes = load_real_masks(directory, layers)
            mask_sets[arm_name] = chosen
            summary.setdefault("unit_stats", {})[arm_name] = unit_stats(everything)
            summary.setdefault("unit_stats_timed_event", {})[arm_name] = unit_stats(chosen)
            summary.setdefault("mask_files_sha256", {})[arm_name] = hashes
        ref = next(iter(mask_sets.values()))[0]
        length, m0, budget = ref["length"], ref["m0"], ref["budget"]
        geometry = Geometry(model, length, m0, gqa)
        eps = state["eps"]
    else:
        length = state["length"]
        tiles = math.ceil(length / 64)
        canvas_tiles = 4 if model == "diffusiongemma" else 1
        m0 = tiles - canvas_tiles
        budget = state["budget"]
        geometry = Geometry(model, length, m0, gqa)
        geometry.plant_stress(state.get("seed", 11))
        cap = min(tiles - canvas_tiles, max(3, math.ceil(2 * budget)))
        eps, mean, keep = bisect_eps(geometry, budget, cap)
        masks = [dict(layer=0, length=length, m0=m0, budget=budget, cap=cap, keep=keep.cpu())]
        mask_sets["wave_static_bos0_v2"] = masks
        summary["unit_stats"] = {"wave_static_bos0_v2": unit_stats(masks)}
        summary["stress"] = dict(bound_eps=eps, mean_optional=mean, cap=cap, seed=state.get("seed", 11),
                                 construction="bimodal: 25% units logit-std 0.08, 75% logit-std logspace(6,16); 16 needles per KV head")
        if summary["unit_stats"]["wave_static_bos0_v2"]["cap_hit_rate"] <= 0:
            raise ValueError("Stress state has no capped unit")
    G = geometry
    optional = G.tiles - len(G.mandatory)
    summary.update(length=length, tiles=G.tiles, m0=m0, mandatory=len(G.mandatory), budget=budget, eps=eps,
                   native_splits=G.native_splits, layers_per_step=layers)

    ops, meta = {}, {}
    dense_ops = {f"dense_s{s}": (lambda s=s: [G.dense(i, s) for i in range(4)][-1]) for s in DENSE_SPLITS}
    if not G.paged:
        # FA4 SM90 num_splits is inert for this layout (llada_dense_split_probe.json); exact split-KV
        # dense is formed by folding the KV range into varlen chunks of the unmodified cache.
        from experiments.gate1_7_split_dense import SplitDense
        for s in FOLD_SPLITS:
            folds = [SplitDense(G.raw_q[i], G.k, G.v, G.scale, s, "fold") for i in range(4)]
            dense_ops[f"densefold_s{s}"] = (lambda folds=folds: [f(G.raw_q[i]) for i, f in enumerate(folds)][-1])
    ops.update(dense_ops)
    # sparse-split support probe (kernel level) on the first real map
    first_arm = next(iter(mask_sets))
    first_keep = mask_sets[first_arm][0]["keep"].cuda()
    packed0 = G.pack(first_keep)
    reference = G.sparse(1, packed0, True)
    split_support = {}
    for s in (DENSE_SPLITS if args.sparse_splits else ()):
        try:
            got = G.sparse(1, packed0, True, splits=s)
            torch.cuda.synchronize()
            err = float((got.value.float() - reference.value.float()).abs().max())
            split_support[s] = dict(ok=err < 2e-2, max_abs=err)
        except Exception as exc:                       # noqa: BLE001 - record unsupported configurations
            split_support[s] = dict(ok=False, error=f"{type(exc).__name__}: {str(exc)[:200]}")
    summary["sparse_split_support"] = split_support
    for s, rec in split_support.items():
        if rec["ok"] and args.sparse_splits:
            ops[f"fa4split_s{s}@0"] = (lambda s=s: G.sparse(1, packed0, True, splits=s))
    # real/stress maps: per-arm full cycles and kernel-level FA4
    for arm_name, masks in mask_sets.items():
        for idx, m in enumerate(masks):
            keep = m["keep"].cuda()
            for timed_arm in [arm_name] + list(state.get("same_map_arms", {}).get(arm_name, [])):
                arm = parse_arm(timed_arm)
                cycle, refresh_once, merge_once, _ = make_cycle(G, arm, budget=budget, eps=eps, mask=keep,
                                                                layer=idx, commit_tiles=commit_tiles)
                ops[f"{timed_arm}@{idx}"] = cycle
                # one held call (FA4 on the arm's own map + merge) for amortized per-call costing
                refresh_once()
                packed_arm = G.pack(keep)
                if arm.tail == "plain":
                    ops[f"call|{timed_arm}@{idx}"] = (lambda p=packed_arm: G.sparse(1, p, False))
                else:
                    ops[f"call|{timed_arm}@{idx}"] = (lambda p=packed_arm, mo=merge_once: mo(G.sparse(1, p, True)))
            if arm_name == first_arm:
                packed = G.pack(keep)
                ops[f"fa4@{idx}"] = (lambda packed=packed: G.sparse(1, packed, True))
                ops[f"fa4plain@{idx}"] = (lambda packed=packed: G.sparse(1, packed, False))
    # component breakdown on map 0 of the first arm
    arm0 = parse_arm(first_arm)
    _, refresh_only, merge_only, _ = make_cycle(G, arm0, budget=budget, eps=eps, mask=first_keep, layer=999)
    kept0 = G.sparse(1, packed0, True)
    ops["comp_discovery"] = G.discover
    ops["comp_refresh_no_pack"] = refresh_only
    ops["comp_pack"] = lambda: G.pack(first_keep)
    ops["comp_merge"] = lambda: merge_only(kept0)
    # Exact Mass uniform grid (coarse)
    coarse = sorted({min(optional, max(1, math.ceil(f * budget))) for f in
                     (.5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 6, 8, 12, 16)} | {optional})
    for b in coarse:
        cycle, *_ = make_cycle(G, parse_arm(f"uniform:{b}:plain"), budget=budget, eps=eps, layer=2000 + b)
        ops[f"em@{b}"] = cycle

    samples, graphs, untimed = time_graphs(ops, args.rounds, args.repeats, gate)
    rows = [dict(state=state["label"], phase="coarse", op=k, round=i, us=u)
            for k, v in samples.items() for i, u in enumerate(v)]
    med = {k: median(v) for k, v in samples.items()}
    arm_rounds = {}
    for arm_name in {k.split("@")[0] for k in samples if "@" in k and not k.startswith(("em@", "fa4", "call|"))}:
        keys = [k for k in samples if k.split("@")[0] == arm_name]
        arm_rounds[arm_name] = [sum(samples[k][r] for k in keys) / len(keys) for r in range(args.rounds)]
    dense_best = min(dense_ops, key=lambda name: med[name])
    jtc = arm_rounds[first_arm]
    w_jtc = median(jtc)
    bracket_lo = max([b for b in coarse if med[f"em@{b}"] <= w_jtc], default=0)
    bracket_hi = min([b for b in coarse if med[f"em@{b}"] > w_jtc], default=optional)
    del graphs, ops
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    # fine grid re-timed together with the arm cycles (same interleaved rounds)
    fine = sorted({int(round(x)) for x in torch.linspace(bracket_lo, bracket_hi, 9).tolist()} - {0})
    ops2 = {dense_best: dense_ops[dense_best]}
    for idx, m in enumerate(mask_sets[first_arm]):
        cycle, *_ = make_cycle(G, arm0, budget=budget, eps=eps, mask=m["keep"].cuda(), layer=idx,
                               commit_tiles=commit_tiles)
        ops2[f"{first_arm}@{idx}"] = cycle
    for b in fine:
        cycle, *_ = make_cycle(G, parse_arm(f"uniform:{b}:plain"), budget=budget, eps=eps, layer=3000 + b)
        ops2[f"em@{b}"] = cycle
    samples2, graphs2, untimed2 = time_graphs(ops2, args.rounds, args.repeats, gate)
    rows += [dict(state=state["label"], phase="fine", op=k, round=i, us=u)
             for k, v in samples2.items() for i, u in enumerate(v)]
    med2 = {k: median(v) for k, v in samples2.items()}
    keys = [k for k in samples2 if k.split("@")[0] == first_arm]
    jtc2 = [sum(samples2[k][r] for k in keys) / len(keys) for r in range(args.rounds)]
    w_jtc2 = median(jtc2)
    feasible = [b for b in fine if med2[f"em@{b}"] <= w_jtc2]
    b_lat = max(feasible) if feasible else (bracket_lo if bracket_lo else None)
    del graphs2, ops2
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    dense4 = samples[dense_best]
    summary.update(
        dense_cycle_us={name: med[name] for name in dense_ops}, dense_best_splits=dense_best,
        dense_fa4_native_best=min((n for n in dense_ops if n.startswith("dense_s")), key=lambda n: med[n]),
        dense_default_splits=1 if model != "diffusiongemma" else G.native_splits,
        arm_cycle_us_per_layer={a: median(r) for a, r in arm_rounds.items()},
        arm_call_us_per_layer={a: median([med[k] for k in med if k.startswith(f"call|{a}@")])
                               for a in arm_rounds if any(k.startswith(f"call|{a}@") for k in med)},
        arm_vs_dense_best={a: ratio_ci(r, dense4) for a, r in arm_rounds.items()},
        arm_vs_dense_s1={a: ratio_ci(r, samples["dense_s1"]) for a, r in arm_rounds.items()},
        kernel_fa4_lse_us=median([med[k] for k in med if k.startswith("fa4@")]),
        kernel_fa4_plain_us=median([med[k] for k in med if k.startswith("fa4plain@")]),
        kernel_fa4_split_us={k: v for k, v in med.items() if k.startswith("fa4split")},
        components_us={k[5:]: v for k, v in med.items() if k.startswith("comp_")},
        em_cycle_us={int(k[3:]): v for k, v in med.items() if k.startswith("em@")},
        em_fine_cycle_us={int(k[3:]): v for k, v in med2.items() if k.startswith("em@")},
        jtc_cycle_us_coarse=w_jtc, jtc_cycle_us_fine=w_jtc2,
        b_lat=b_lat, b_lat_over_b=(b_lat / budget) if b_lat else None,
        b_lat_skip=(1 - (len(G.mandatory) + b_lat) / G.tiles) if b_lat else None,
        em_b_vs_dense_best=ratio_ci(samples[f"em@{min(optional, budget)}"], dense4)
        if f"em@{min(optional, budget)}" in samples else None,
        step_attention_ms=dict(
            dense_best=layers * med[dense_best] / 4 / 1000,
            dense_s1=layers * med["dense_s1"] / 4 / 1000,
            **{a: layers * median(r) / 4 / 1000 for a, r in arm_rounds.items()}),
        untimed_counters=dict(coarse=untimed, fine=untimed2), timed_captures=0, timed_compiles=0,
        rounds=args.rounds, repeats=args.repeats)
    return summary, rows


STATES = {
    "llada_ruler4k_97": dict(model="llada22_mini", kind="real", eps=0.875,
                             masks={"wave_static_bos0_v2": "stage1_attribution_latency/attempt001/llada_ruler4k_97_masks/wave_static_bos0_v2"},
                             same_map_arms={"wave_static_bos0_v2": ["wave_qk_bos0"]}),
    "llada_ruler4k_95": dict(model="llada22_mini", kind="real", eps=0.5,
                             masks={"wave_static_bos0_v2": "stage1_attribution_latency/attempt001/llada_ruler4k_95_masks/wave_static_bos0_v2"},
                             same_map_arms={"wave_static_bos0_v2": ["wave_qk_bos0"]}),
    "llada_ruler32k_95": dict(model="llada22_mini", kind="real", eps=0.125,
                              masks={"wave_static_bos0_v2": "stage1_attribution_latency/attempt001/llada_ruler32k_95/wave_static_bos0_v2"},
                              same_map_arms={"wave_static_bos0_v2": ["wave_qk_bos0"]}),
    "llada_ruler32k_97": dict(model="llada22_mini", kind="real", eps=0.25,
                              masks={"wave_static_bos0_v2": "stage1_attribution_latency/attempt001/llada_ruler32k_97/wave_static_bos0_v2"},
                              same_map_arms={"wave_static_bos0_v2": ["wave_qk_bos0"]}),
    "llada_128k_stress": dict(model="llada22_mini", kind="stress", length=131072, budget=102, seed=11),
    "dg_gw45k_b64": dict(model="diffusiongemma", kind="real", eps=0.78125,
                         masks={"wave_static_bos0_v2": "stage1_attribution_latency/attempt001/dg_graphwalks45k_64/wave_static_bos0_v2"},
                         same_map_arms={"wave_static_bos0_v2": ["wave_qk_bos0"]}),
    "dg_128k_stress": dict(model="diffusiongemma", kind="stress", length=131072, budget=102, seed=11),
}


def capture_safe_budget_select():
    """CUDA-graph-capturable copy of ``gate1_7_dllm_kernels.budget_select`` (timing harness only).

    The frozen selector ends with ``chosen[idx] = True``: advanced-index assignment of a Python
    scalar copies a CPU value, which CUDA graph capture forbids. This copy differs only in that
    line (``index_fill_``) and is checked bit-for-bit against the frozen selector before timing.
    """
    import torch

    def budget_select(scores, mandatory, total, cap):
        units, tiles = scores.shape
        optional = tiles - len(mandatory)
        keep = torch.zeros((units, tiles), dtype=torch.bool, device=scores.device)
        keep[:, mandatory.start:mandatory.stop] = True
        cap = min(cap, optional)
        total = min(total, units * cap)
        if total <= 0 or cap <= 0:
            return keep
        canonical = scores.float().nan_to_num(0., 0., 0.).clamp_min(0) + 0.
        bits = canonical.contiguous().view(torch.int32).to(torch.int64) << 32
        tie = (torch.arange(tiles - 1, -1, -1, device=scores.device)[None, :] * units
               + torch.arange(units - 1, -1, -1, device=scores.device)[:, None])
        key = (bits | tie).masked_fill(keep, -1)
        values, ids = key.topk(cap, dim=1, sorted=True)
        chosen = torch.zeros(units * cap, dtype=torch.bool, device=scores.device)
        chosen.index_fill_(0, values.flatten().topk(total, sorted=False).indices, True)
        keep.scatter_(1, ids, chosen.view(units, cap) | keep.gather(1, ids))
        return keep
    return budget_select


def install_capture_safe_budget_select(device="cuda", trials=64):
    """Patch the selector used by the policy after verifying bit-identity on random inputs."""
    import torch
    from experiments import gate1_7_dllm_kernels as g
    frozen, safe = g.budget_select, capture_safe_budget_select()
    gen = torch.Generator(device="cpu").manual_seed(7)
    for t in range(trials):
        units, tiles = 1 + t % 16, 4 + (t * 7) % 300
        start = min(tiles - 1, (t * 3) % 5)
        scores = torch.rand((units, tiles), generator=gen)
        if t % 3 == 0:
            scores = (scores * 4).floor()                   # ties
        mandatory = range(tiles - start, tiles)
        for total, cap in ((units * 2, 3), (units, 1), (units * tiles, tiles), (0, 3)):
            a = frozen(scores.to(device), mandatory, total, cap)
            b = safe(scores.to(device), mandatory, total, cap)
            assert torch.equal(a, b), (t, total, cap)
    g.budget_select = safe
    return dict(frozen="gate1_7_dllm_kernels.budget_select", patched="capture_safe_budget_select (index_fill_)",
                trials=trials, bit_identical=True)


def bench(args):
    import torch
    from scripts.llada_value_compile_gate import Gate

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())
    assert gqa["qualified"] and gqa["source_sha256"] == sha(REPO / "experiments/gate1_6_dg_gqa_discovery.py")
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.cuda.get_device_capability() == (9, 0)
    selector_patch = install_capture_safe_budget_select("cuda")
    (out / "budget_select_patch.json").write_text(json.dumps(selector_patch, indent=2) + "\n")
    states = dict(STATES)
    if args.plan:
        states.update(json.loads(Path(args.plan).read_text()))
    results, all_rows = {}, []
    with torch.inference_mode(), Gate() as gate:
        for label in args.states:
            st = dict(states[label], label=label)
            if st["kind"] == "real":
                st["masks"] = {a: str(STUDY / d) for a, d in st["masks"].items()}
            started = time.time()
            summary, rows = bench_state(st, out, args, gate, gqa["config"])
            summary["seconds"] = time.time() - started
            results[label] = summary
            all_rows += rows
            write_json(out / f"state_{label}.json", summary)
            print(label, "dense_best", summary["dense_best_splits"], {k: round(v["ratio"], 3) for k, v in
                  summary["arm_vs_dense_best"].items()}, "B", summary["budget"], "B_lat", summary["b_lat"],
                  "units", summary["unit_stats"], flush=True)
    with (out / "latency_samples.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["state", "phase", "op", "round", "us"])
        w.writeheader()
        w.writerows(all_rows)
        f.flush()
        os.fsync(f.fileno())
    files = sorted(p.name for p in out.glob("state_*.json")) + ["latency_samples.csv"]
    write_json(out / "receipt.json", dict(
        status="complete", states=args.states, gate_final=gate.snapshot(), timed_captures=0, timed_compiles=0,
        rounds=args.rounds, repeats=args.repeats, torch=torch.__version__,
        source_sha256={str(p.relative_to(REPO)): sha(p) for p in (
            Path(__file__), REPO / "experiments/gate1_7_policy.py", REPO / "experiments/gate1_7_dllm_kernels.py",
            REF15B / "live_common.py")},
        files={f: sha(out / f) for f in files},
        method="CUDA graphs per op; randomized interleaved rounds; median per op; round-bootstrap (10000) "
               "ratio CIs; real keep maps substituted after full live selection; random-valued tensors "
               "of the recorded geometry"))


def probe(args):
    """Exit-134 teardown probe: capture FA4 + Triton graphs, then exit by the chosen route."""
    import torch
    from experiments.gate1_7_policy import parse_arm
    from scripts.llada_value_compile_gate import Gate

    gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
    with torch.inference_mode(), Gate() as gate:
        graphs = []
        for model, length, m0 in (("llada22_mini", 32768, 511), ("diffusiongemma", 46080, 716)):
            G = Geometry(model, length, m0, gqa)
            cycle, *_ = make_cycle(G, parse_arm("wave_static_bos0_v2"), budget=40, eps=.5, layer=0, commit_tiles=1)
            dense = lambda G=G: G.dense(0, 4)
            for op in (cycle, dense):
                for _ in range(2):
                    op()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    op()
                for _ in range(3):
                    graph.replay()
                torch.cuda.synchronize()
                graphs.append((graph, G))
        snap = gate.snapshot()
    record = dict(exit_mode=args.exit_mode, graphs=len(graphs), gate=snap, pid=os.getpid(),
                  utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    write_json(args.output, record)
    print("probe receipt written", args.exit_mode, flush=True)
    if args.exit_mode == "explicit":
        graphs.clear()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    if args.exit_mode == "release_graphs":
        graphs.clear()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
    # "normal": fall through to interpreter teardown with live graphs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("output", type=Path)
    b.add_argument("--states", nargs="+", required=True)
    b.add_argument("--plan")
    b.add_argument("--rounds", type=int, default=24)
    b.add_argument("--repeats", type=int, default=8)
    b.add_argument("--sparse-splits", action="store_true", help="probe and time sparse FA4 with num_splits")
    p = sub.add_parser("probe")
    p.add_argument("output", type=Path)
    p.add_argument("--exit-mode", choices=("normal", "release_graphs", "explicit"), default="normal")
    args = parser.parse_args()
    os.umask(0o077)
    from scripts.gpu_reservation import environment
    os.environ.update(environment(LEASE))
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    cache = STUDY / "private_cache"
    for name, leaf in (("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "cuda")):
        os.environ[name] = str(cache / leaf)
    # DiffusionGemma uses the patched FA4 (FA4_LOCAL_FIX=1, FIX_51994=1) exactly as its live runtime;
    # LLaDA's live runtime does not bind it, so one process times one model family.
    known = dict(STATES)
    if getattr(args, "plan", None):
        known.update(json.loads(Path(args.plan).read_text()))
    models = {"probe"} if args.cmd == "probe" else {known[s]["model"] for s in args.states}
    if args.cmd == "probe" or "diffusiongemma" in models:
        if args.cmd == "bench" and len(models) != 1:
            raise SystemExit("Time LLaDA and DiffusionGemma states in separate processes")
        from experiments.gate0_diffusiongemma_runner import bind_runtime
        binding = bind_runtime(cache / "fa4_local_fix")
        assert binding["FA4_LOCAL_FIX"] == "1" and binding["FIX_51994"] == "1"
    if args.cmd == "probe":
        probe(args)
        return
    args.output = args.output.resolve()
    bench(args)
    # Receipts are fsynced above; skip interpreter teardown of live CuTe/graph state (exit-134 hygiene).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
