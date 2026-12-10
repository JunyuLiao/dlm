"""Gate 1.13 Stage 1 benches, PTX audit and the fast-``lse`` adoption rule.

``selector <out>`` (H100)
    Graph-timed, paired interleaved rounds: ``select_principled`` (every Stage 0 / Stage 2 form) vs
    ``gate1_10_kernels.select_floored_r1`` (same log masses, cap 2B, total, floor 0, bos), the Gate 1.12
    ``select_l2mr`` (``l2_rowmax``) and the frozen Gate 1.11 ``select_floored_fast`` (f1, floor q) on LLaDA 32K
    B = 1, 4, 8 (95 %), LLaDA 128K B = 1, 4, 8 (95 % and 90 %) and DG 45K (B = 64, 256) / 128K (B = 102), all-row FP8
    ``lse`` log masses of random tensors. Stage 1B requirement <= 1.03x (D-045 GO: <= 1.05x) on every state.
    ``Gate`` asserts zero timed captures / compiles. Writes ``selector_bench.json``.
``fast <out>`` (H100)
    Phase A: every numerics variant (``split`` in {0 SFU, 1 = 25 %, 2 = 50 %, 4 = 100 % FMA polynomial} x degree
    {2, 3}) at the frozen Gate 1.11 launch config of each state, vs the frozen ``e4fdf1e8`` ``lse`` (same e4m3
    inputs): time and max abs error. Phase B: the two fastest error-passing variants sweep ``(tpp, tpi, warps,
    stages[, rows])`` per state. Final: paired interleaved timing of the frozen ``lse`` (its table), the best fast
    configuration of each phase-B variant, the frozen ``amax`` and (LLaDA) the exact BF16 discovery. States:
    LLaDA 4K B = 1, 32K / 128K B = 1, 4, 8; DG 45K and 128K. Writes ``fast_lse_bench.json``.
``ptx <out>`` (CPU, offline ``sm_90a`` compile)
    PTX / SASS-resource audit of the frozen ``lse`` kernels and every fast variant at every phase-B constexpr
    combination: ``lg2.approx.ftz.f32``, ``fma.rn.f32``, ``ex2.approx`` and ``__nv_log2f`` counts, ``ptxas -v``
    registers and spill bytes. Writes ``ptx_audit.json``.
``adopt <out>`` (CPU)
    The pre-registered adoption rule (``ADOPTION_RULE``) on ``fast_lse_bench.json``, Stage 0
    ``fast_lse_real_error.json`` (real Q/K) and ``ptx_audit.json``; writes ``fast_lse_adoption.json`` (write-once).
"""
import itertools
import json
import math
import os
from pathlib import Path
import random
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
VARIANTS = ((0, 3), (1, 2), (1, 3), (2, 2), (2, 3), (4, 2), (4, 3))          # (split, deg)
LLADA_STATES = ((4160, 1), (33856, 1), (33856, 4), (33856, 8), (131072, 1), (131072, 4), (131072, 8))
DG_STATES = (45056, 131072)
LLADA_SWEEP = dict(tpp=(4, 8, 16, 32, 64, 128, 256), tpi=(1, 2, 4), warps=(4, 8), stages=(2, 3))
DG_SWEEP = dict(tpp=(16, 32, 64, 128, 256), tpi=(1, 2), warps=(8,), stages=(2, 3), rows=(16, 32, 64, 128))
ERROR_LIMIT = 0.005
ADOPTION_RULE = dict(
    description="Pre-registered (D-045 Stage 1A). A numerics variant is eligible if its max abs error vs the frozen "
                "e4fdf1e8 lse is < 0.005 nat on every random state (fast_lse_bench.json) AND on every real Stage 0 "
                "snapshot event of both models (fast_lse_real_error.json), the infinity pattern and the mandatory "
                "tiles are identical, and its audited PTX contains lg2.approx.ftz.f32 with zero ptxas spill bytes (and "
                "fma.rn.f32 when it evaluates any polynomial). Per state the variant uses its fastest phase-B "
                "launch config (phase-A frozen config if not swept); speedup = frozen-lse time / fast time from the "
                "final paired interleaved rounds. Adopt the eligible variant with the highest geometric-mean speedup "
                "over all benched states if that geomean is >= 1.08 and no state is slower than 1.02x the frozen "
                "lse (fast / frozen <= 1.02); otherwise keep the frozen e4fdf1e8 lse untouched. The PTX condition is "
                "checked on the selected per-state launch configs (every audited config is reported).",
    error_limit_nat=ERROR_LIMIT, geomean_min=1.08, worst_ratio_max=1.02)


def setup():
    from experiments import gate1_13_common as g13
    c = g13.configure()
    g13.preimport()
    os.umask(0o077)
    c.checkpoint()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE))
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    c.bind_caches()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    return c


def paired(ops, gate, reps=20, rounds=31, seed=5):
    """Median us per call of every op: one CUDA graph of ``reps`` calls per op, rounds in shuffled order."""
    import torch
    graphs = {}
    for name, fn in ops.items():
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(reps):
                fn()
        g.replay()
        torch.cuda.synchronize()
        graphs[name] = g
    before = gate.snapshot()
    rng = random.Random(seed)
    samples = {k: [] for k in ops}
    names = list(ops)
    for _ in range(rounds):
        rng.shuffle(names)
        for name in names:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graphs[name].replay()
            b.record()
            torch.cuda.synchronize()
            samples[name].append(a.elapsed_time(b) * 1e3 / reps)
    assert gate.snapshot() == before, "timed rounds captured or compiled"
    del graphs
    return {k: sorted(v)[len(v) // 2] for k, v in samples.items()}


# ----------------------------------------------------------------------------- selector bench

def selector(out):
    c = setup()
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_11_policy as p11
    from experiments import gate1_12_kernels as k12
    from experiments import gate1_13_kernels as k13
    from experiments.gate1_bvsa_selectors import prefix_budget
    from scripts.llada_value_compile_gate import Gate
    forms = ("r1_geo_row", "r1_geo_unit", "renorm_l1_unit", "renorm_l1_wrow", "renorm_l2_unit", "renorm_l2_wrow",
             "renorm_l15_unit", "r1_rel_01", "r1_gf_005")
    out.mkdir(parents=True, exist_ok=True)
    f1 = p11.parse_arm111("f1:2:fl=q:bos=1:disc=afp8:dm=lse")
    res, started = {}, time.time()
    gen = torch.Generator(device="cuda").manual_seed(17)
    with torch.inference_mode(), Gate() as gate:
        for length, batch, skip in ((33856, 1, .95), (33856, 4, .95), (33856, 8, .95), (131072, 1, .95),
                                    (131072, 4, .95), (131072, 8, .95), (131072, 1, .90), (131072, 4, .90),
                                    (131072, 8, .90)):
            c.checkpoint()
            T = k10.tile_count(length)
            m0 = T - 1
            must = range(m0, T)
            B = prefix_budget(T, 1, skip)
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
            ops = {"select_floored_r1": lambda: k10.select_floored_r1(lm, must, cap, 16 * B, floor=0, workspace=fw,
                                                                      **kw),
                   "select_l2mr_rowmax": lambda: k12.select_l2mr(lm, must, cap, 16 * B, mode="l2_rowmax",
                                                                 workspace=fw, **kw),
                   "select_f1_fast": lambda: k11.select_floored_fast(lm, must, c1, 16 * q1, floor=fl1, workspace=fw1,
                                                                     rank="residual", **kw)}
            for form in forms:
                fl = k13.form_floor(form, B)
                ops[form] = (lambda form=form, fl=fl: k13.select_principled(lm, must, cap, 16 * B, form=form,
                                                                            workspace=fw, floor=fl, **kw))
            m = paired(ops, gate)
            row = dict(length=length, batch=batch, skip=skip, budget=B, cap=cap, us=m,
                       ratio_vs_r1={f: m[f] / m["select_floored_r1"] for f in forms + ("select_l2mr_rowmax",)})
            name = f"llada_{length}_b{batch}_s{int(round(skip * 100))}"
            res[name] = row
            print(name, {k_: round(v, 3) for k_, v in row["ratio_vs_r1"].items()}, flush=True)
            del q, k, f8, lm, fw, fw1, ops
        for length, B in ((45056, 64), (45056, 256), (131072, 102)):
            c.checkpoint()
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
            ops = {"select_floored_r1": lambda: k10.select_floored_r1(ext, cols, cap, 32 * B, floor=0, tiles=T,
                                                                      mandatory_tiles=must, workspace=fw),
                   "select_l2mr_rowmax": lambda: k12.select_l2mr(ext, cols, cap, 32 * B, mode="l2_rowmax", tiles=T,
                                                                 mandatory_tiles=must, workspace=fw),
                   "select_f1_fast": lambda: k11.select_floored_fast(ext, cols, c1, 32 * q1, floor=fl1, tiles=T,
                                                                     mandatory_tiles=must, workspace=fw1,
                                                                     rank="residual")}
            for form in forms:
                fl = k13.form_floor(form, B)
                ops[form] = (lambda form=form, fl=fl: k13.select_principled(ext, cols, cap, 32 * B, form=form,
                                                                            tiles=T, mandatory_tiles=must,
                                                                            workspace=fw, floor=fl))
            m = paired(ops, gate)
            row = dict(length=length, budget=B, cap=cap, us=m,
                       ratio_vs_r1={f: m[f] / m["select_floored_r1"] for f in forms + ("select_l2mr_rowmax",)})
            res[f"dg_{length}_B{B}"] = row
            print(f"dg_{length}_B{B}", {k_: round(v, 3) for k_, v in row["ratio_vs_r1"].items()}, flush=True)
            del cache, table, q, f8, ext, fw, fw1, ops
        final_gate = gate.snapshot()
    worst = {f: max(r["ratio_vs_r1"][f] for r in res.values()) for f in forms + ("select_l2mr_rowmax",)}
    c.write(out / "selector_bench.json", dict(
        states=res, worst_ratio_vs_r1=worst, requirement_stage1b=1.03, requirement_go=1.05,
        within_103={f: w <= 1.03 for f, w in worst.items()}, within_105={f: w <= 1.05 for f, w in worst.items()},
        timing="CUDA graph of 20 calls per op, 31 shuffled interleaved rounds, median per call",
        gate_final=final_gate, timed_captures=0, timed_compiles=0, seconds=time.time() - started,
        device=torch.cuda.get_device_name(), torch=torch.__version__,
        source_sha256={p: c.sha(REPO / p) for p in ("experiments/gate1_13_stage1_bench.py",
                                                    "experiments/gate1_13_kernels.py",
                                                    "experiments/gate1_12_kernels.py",
                                                    "experiments/gate1_10_kernels.py",
                                                    "experiments/gate1_11_kernels.py")}))
    print("worst ratio", {k_: round(v, 3) for k_, v in worst.items()}, flush=True)
    sys.stdout.flush()
    os._exit(0)


# ----------------------------------------------------------------------------- fast lse bench

class _State:
    """Random discovery inputs of one benched geometry (frozen + fast + reference callables)."""

    def __init__(self, model, length, batch, gen):
        import torch
        from experiments import gate1_10_kernels as k10
        self.model, self.length, self.batch = model, length, batch
        self.T = k10.tile_count(length)
        if model == "llada":
            self.label = f"llada_{length}_b{batch}"
            self.m0 = self.T - 1
            self.kv = 4 * batch
            self.q = torch.randn(16 * batch, 32, 128, device="cuda", generator=gen).bfloat16() * 2
            self.k = torch.randn(self.kv, length, 128, device="cuda", generator=gen).bfloat16()
            self.k[:, 0] *= 4
            spike = torch.randint(0, length, (self.kv, 64), device="cuda", generator=gen)
            self.k.scatter_(1, spike[..., None].expand(-1, -1, 128), self.k.gather(
                1, spike[..., None].expand(-1, -1, 128)) * 3)            # sharp tiles (large-logit outliers)
            self.f8 = k10.FP8Keys(self.kv, length + 64, 128, "cuda").extend(self.k, 64 * self.m0)
            self.out = torch.empty((16 * batch, self.T, 32), device="cuda")
            self.out2 = torch.empty_like(self.out)
        else:
            self.label = f"dg_{length}"
            self.m0 = (length - 256) // 64
            self.kv = 2
            pages = (length + 15) // 16
            self.cache = torch.randn(pages, 2, 16, 1024, device="cuda", generator=gen).bfloat16() * .2
            self.table = torch.arange(pages, device="cuda", dtype=torch.int32)
            self.q = (torch.randn(256, 16, 512, device="cuda", generator=gen).bfloat16() * .25).transpose(0, 1)
            self.f8 = k10.FP8Keys(2, length + 64, 512, "cuda").extend(self.cache, 64 * self.m0, self.table)
            self.out = torch.empty((32, self.T, 128), device="cuda")
            self.out2 = torch.empty_like(self.out)

    def frozen(self, mode="lse", out=None):
        from experiments import gate1_11_kernels as k11
        out = self.out if out is None else out
        if self.model == "llada":
            return lambda: k11.llada_fp8_allrow_discovery(self.q, self.k, self.f8.buf, self.f8.chan, 128 ** -.5,
                                                          self.m0, self.length, out=out, mode=mode)
        return lambda: k11.dg_fp8_allrow_discovery(self.q, self.cache, self.table, self.f8.buf, self.f8.chan,
                                                   self.m0, self.length, out=out, mode=mode,
                                                   qh=self.q.stride(0), qr=self.q.stride(1))

    def fast(self, variant, cfg, out=None):
        from experiments import gate1_13_kernels as k13
        out = self.out2 if out is None else out
        num = dict(split=variant[0], deg=variant[1])
        if self.model == "llada":
            return lambda: k13.llada_fp8_fast_lse_discovery(self.q, self.k, self.f8.buf, self.f8.chan, 128 ** -.5,
                                                            self.m0, self.length, out=out, cfg=cfg, numerics=num)
        return lambda: k13.dg_fp8_fast_lse_discovery(self.q, self.cache, self.table, self.f8.buf, self.f8.chan,
                                                     self.m0, self.length, out=out, cfg=cfg, numerics=num,
                                                     qh=self.q.stride(0), qr=self.q.stride(1))

    def frozen_cfg(self):
        from experiments import gate1_11_kernels as k11
        return k11.llada_launch(self.kv, self.T) if self.model == "llada" else k11.dg_launch(self.T)

    def error(self, variant, cfg):
        """(max abs error on optional tiles, inf pattern equal, mandatory bitwise equal) vs the frozen lse."""
        import torch
        self.frozen("lse", self.out)()
        self.fast(variant, cfg, self.out2)()
        torch.cuda.synchronize()
        a, b = self.out2[:, :self.m0], self.out[:, :self.m0]
        ok = torch.isfinite(a) & torch.isfinite(b)
        d = (a - b)[ok].abs()
        return dict(max_abs=float(d.max()) if d.numel() else 0., mean_abs=float(d.mean()) if d.numel() else 0.,
                    inf_pattern_equal=bool(torch.equal(torch.isfinite(self.out2[:, :self.T]),
                                                       torch.isfinite(self.out[:, :self.T]))),
                    mandatory_bitwise_equal=bool(torch.equal(self.out2[:, self.m0:self.T],
                                                             self.out[:, self.m0:self.T])))


def _cfg_key(cfg):
    return ",".join(f"{k}={cfg[k]}" for k in sorted(cfg))


def sweep_configs(state):
    """Phase-B candidate launch configs of one state (tpp near the frozen value; constexpr grid)."""
    base = state.frozen_cfg()
    space = LLADA_SWEEP if state.model == "llada" else DG_SWEEP
    tpps = [t for t in space["tpp"] if base["tpp"] / 4 <= t <= base["tpp"] * 4 and t <= max(state.m0, 4)]
    out = []
    keys = [k for k in space if k != "tpp"]
    for tpp in tpps:
        for combo in itertools.product(*(space[k] for k in keys)):
            cfg = dict(tpp=tpp, **dict(zip(keys, combo)))
            if tpp % cfg["tpi"]:
                continue
            out.append(cfg)
    if not any(all(cfg[k] == base[k] for k in base) for cfg in out):
        out.append(dict(base))
    return out


def geomean(xs):
    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def fast(out):
    c = setup()
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_13_kernels as k13
    from scripts.llada_value_compile_gate import Gate
    out.mkdir(parents=True, exist_ok=True)
    disc_table = tuple(json.loads(Path(c.G18_DISC_CONFIG).read_text())["llada_discovery"])
    gen = torch.Generator(device="cuda").manual_seed(23)
    started = time.time()
    doc = dict(variants=[list(v) for v in VARIANTS], states={}, phase_a={}, phase_b={}, final={}, errors={},
               rule=ADOPTION_RULE)
    states = [("llada", L, b) for L, b in LLADA_STATES] + [("dg", L, 1) for L in DG_STATES]
    with torch.inference_mode(), Gate() as gate:
        # ---- phase A: numerics variants at the frozen launch config
        for model, length, batch in states:
            c.checkpoint()
            st = _State(model, length, batch, gen)
            base = st.frozen_cfg()
            doc["states"][st.label] = dict(model=model, length=length, batch=batch, tiles=st.T, m0=st.m0,
                                           kv=st.kv, frozen_cfg=base)
            errs = {f"{v[0]}_{v[1]}": st.error(v, base) for v in VARIANTS}
            doc["errors"][st.label] = errs
            ops = {"frozen_lse": st.frozen("lse"), "frozen_amax": st.frozen("amax")}
            for v in VARIANTS:
                ops[f"fast_{v[0]}_{v[1]}"] = st.fast(v, base)
            m = paired(ops, gate, reps=10, rounds=11)
            doc["phase_a"][st.label] = m
            print("A", st.label, {k: round(m["frozen_lse"] / v, 3) for k, v in m.items()},
                  "maxerr", max(e["max_abs"] for e in errs.values()), flush=True)
            del st, ops
            torch.cuda.empty_cache()
        ok_random = [v for v in VARIANTS if all(doc["errors"][s][f"{v[0]}_{v[1]}"]["max_abs"] < ERROR_LIMIT
                                                and doc["errors"][s][f"{v[0]}_{v[1]}"]["inf_pattern_equal"]
                                                and doc["errors"][s][f"{v[0]}_{v[1]}"]["mandatory_bitwise_equal"]
                                                for s in doc["states"])]
        gm_a = {f"{v[0]}_{v[1]}": geomean(doc["phase_a"][s]["frozen_lse"] / doc["phase_a"][s][f"fast_{v[0]}_{v[1]}"]
                                          for s in doc["states"]) for v in VARIANTS}
        top = sorted(ok_random, key=lambda v: -gm_a[f"{v[0]}_{v[1]}"])[:2]
        doc["phase_a_geomean"] = gm_a
        doc["phase_b_variants"] = [list(v) for v in top]
        # ---- phase B: lse-specific launch configs for the two fastest error-passing variants
        best = {}
        for model, length, batch in states:
            c.checkpoint()
            st = _State(model, length, batch, gen)
            cands = sweep_configs(st)
            rowb = {}
            for v in top:
                ops = {}
                for cfg in cands:
                    try:
                        st.fast(v, cfg)()
                        torch.cuda.synchronize()
                    except Exception as exc:                       # e.g. shared-memory out of resources
                        rowb[f"{v[0]}_{v[1]}|{_cfg_key(cfg)}"] = dict(error=type(exc).__name__)
                        continue
                    ops[f"{v[0]}_{v[1]}|{_cfg_key(cfg)}"] = st.fast(v, cfg)
                m = paired(ops, gate, reps=10, rounds=7)
                rowb.update({k: dict(us=x) for k, x in m.items()})
                vk = f"{v[0]}_{v[1]}"
                timed_cfgs = [cfg for cfg in cands if "us" in rowb.get(f"{vk}|{_cfg_key(cfg)}", {})]
                bcfg = min(timed_cfgs, key=lambda cfg: rowb[f"{vk}|{_cfg_key(cfg)}"]["us"])
                best[(st.label, vk)] = bcfg
                del ops
            doc["phase_b"][st.label] = rowb
            print("B", st.label, {f"{v[0]}_{v[1]}": best[(st.label, f"{v[0]}_{v[1]}")] for v in top}, flush=True)
            del st
            torch.cuda.empty_cache()
        # ---- final: paired interleaved frozen lse vs best fast configs vs amax (vs exact BF16 on LLaDA)
        for model, length, batch in states:
            c.checkpoint()
            st = _State(model, length, batch, gen)
            ops = {"frozen_lse": st.frozen("lse"), "frozen_amax": st.frozen("amax")}
            cfgs = {}
            for v in top:
                vk = f"{v[0]}_{v[1]}"
                cfg = best[(st.label, vk)]
                cfgs[vk] = cfg
                ops[f"fast_{vk}"] = st.fast(v, cfg)
                doc["errors"][st.label][f"{vk}|best_cfg"] = st.error(v, cfg)
            if model == "llada":
                cfg8 = k8.discovery_launch(disc_table, st.T * batch)
                lmx = torch.empty((16 * batch, st.T, 32), device="cuda")
                ops["exact_bf16"] = lambda st=st, lmx=lmx, cfg8=cfg8: k8.llada_gqa_exact_discovery(
                    st.q, st.k, 128 ** -.5, out=lmx, **cfg8)
            m = paired(ops, gate, reps=20, rounds=31)
            doc["final"][st.label] = dict(us=m, best_cfg=cfgs,
                                          speedup_vs_frozen_lse={k: m["frozen_lse"] / x for k, x in m.items()},
                                          speedup_vs_exact={k: m["exact_bf16"] / x for k, x in m.items()}
                                          if "exact_bf16" in m else None)
            print("F", st.label, {k: round(m["frozen_lse"] / x, 3) for k, x in m.items()}, flush=True)
            del st, ops
            torch.cuda.empty_cache()
        doc["gate_final"] = gate.snapshot()
    gm = {vk: geomean(doc["final"][s]["speedup_vs_frozen_lse"][f"fast_{vk}"] for s in doc["final"])
          for vk in (f"{v[0]}_{v[1]}" for v in top)}
    doc.update(final_geomean_vs_frozen_lse=gm, timed_captures=0, timed_compiles=0, seconds=time.time() - started,
               device=torch.cuda.get_device_name(), torch=torch.__version__,
               timing="phase A: graph of 10 calls x 11 shuffled rounds; phase B: 10 x 7; final: 20 x 31 (median)",
               random_inputs="BF16 N(0,1) queries x2 (LLaDA) / x0.25 (DG); keys N(0,1) with token-0 x4 and 64 "
                             "x3 outlier keys per KV head (LLaDA), paged N(0,0.2) keys (DG)",
               source_sha256={p: c.sha(REPO / p) for p in ("experiments/gate1_13_stage1_bench.py",
                                                           "experiments/gate1_13_kernels.py",
                                                           "experiments/gate1_11_kernels.py")})
    c.write(out / "fast_lse_bench.json", doc)
    print("geomean", gm, flush=True)
    sys.stdout.flush()
    os._exit(0)


# ----------------------------------------------------------------------------- PTX audit (offline)

def _compile(fn, consts, ptrs, warps, stages, strides):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    sig, attrs = {}, {}
    for i, n in enumerate(fn.arg_names):
        if n in consts:
            sig[n] = "constexpr"
        elif n in ptrs:
            sig[n] = ptrs[n]
            attrs[(i,)] = [["tt.divisibility", 16]]
        elif n == "SCALE2":
            sig[n] = "fp32"
        else:
            sig[n] = "i32"
            if n in strides:
                attrs[(i,)] = [["tt.divisibility", 16]]
    src = ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs)
    return triton.compile(src, target=GPUTarget("cuda", 90, 32), options=dict(num_warps=warps, num_stages=stages))


def _ptx_stats(compiled, workdir, tag):
    import re
    import subprocess
    import triton
    ptx = compiled.asm["ptx"]
    path = Path(workdir) / f"{tag}.ptx"
    path.write_text(ptx)
    ptxas = Path(triton.__file__).parent / "backends/nvidia/bin/ptxas"
    r = subprocess.run([str(ptxas), "-arch=sm_90a", "-v", str(path), "-o", "/dev/null"], capture_output=True,
                       text=True)
    path.unlink()
    regs = [int(x) for x in re.findall(r"Used (\d+) registers", r.stderr)]
    spills = [int(a) + int(b) for a, b in re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads",
                                                     r.stderr)]
    return dict(lg2_approx_ftz_f32=ptx.count("lg2.approx.ftz.f32"), fma_rn_f32=ptx.count("fma.rn.f32"),
                ex2_approx=ptx.count("ex2.approx"), nv_log2f_calls=ptx.count("__nv_log2f"),
                local_memory=ptx.count(".local"), registers=max(regs) if regs else None,
                spill_bytes=sum(spills), ptxas_ok=r.returncode == 0)


def ptx(out):
    import tempfile
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_13_common as g13
    from experiments import gate1_13_kernels as k13
    out.mkdir(parents=True, exist_ok=True)
    work = tempfile.mkdtemp(prefix="g113ptx_", dir=os.environ.get("TMPDIR"))
    lp = {"Q": "*bf16", "K": "*bf16", "K8": "*fp8e4nv", "Chan": "*fp32", "Out": "*fp32", "Scr": "*fp8e4nv"}
    ls = ("QH", "QR", "KH", "KT", "K8H", "K8T", "CS", "OH")
    dp = dict(lp, Table="*i32")
    ds = ("QH", "QR", "KS0", "KS1", "KS2", "PS", "K8H", "K8T", "CS", "OU", "OT")
    res = {}
    started = time.time()
    for tpi in LLADA_SWEEP["tpi"]:
        for warps in LLADA_SWEEP["warps"]:
            for stages in LLADA_SWEEP["stages"]:
                cfg = f"tpi={tpi},warps={warps},stages={stages}"
                base = dict(GROUP=4, R=32, D=128, TPI=tpi)
                res[f"llada|frozen_lse|{cfg}"] = _ptx_stats(
                    _compile(k11._llada_allrow, dict(base, MODE=1), lp, warps, stages, ls), work, "f")
                for v in VARIANTS:
                    res[f"llada|fast_{v[0]}_{v[1]}|{cfg}"] = _ptx_stats(
                        _compile(k13._llada_fast_lse, dict(base, SPLIT=v[0], DEG=v[1], ASM=True), lp, warps, stages,
                                 ls), work, "x")
                print(cfg, round(time.time() - started), flush=True)
    for rows in DG_SWEEP["rows"]:
        for tpi in DG_SWEEP["tpi"]:
            for warps in DG_SWEEP["warps"]:
                for stages in DG_SWEEP["stages"]:
                    cfg = f"rows={rows},tpi={tpi},warps={warps},stages={stages}"
                    base = dict(GROUP=8, R=rows, TPI=tpi)
                    try:
                        res[f"dg|frozen_lse|{cfg}"] = _ptx_stats(
                            _compile(k11._dg_allrow, dict(base, MODE=1), dp, warps, stages, ds), work, "f")
                    except Exception as exc:
                        res[f"dg|frozen_lse|{cfg}"] = dict(compile_error=type(exc).__name__)
                    for v in VARIANTS:
                        try:
                            res[f"dg|fast_{v[0]}_{v[1]}|{cfg}"] = _ptx_stats(
                                _compile(k13._dg_fast_lse, dict(base, SPLIT=v[0], DEG=v[1], ASM=True), dp, warps,
                                         stages, ds), work, "x")
                        except Exception as exc:
                            res[f"dg|fast_{v[0]}_{v[1]}|{cfg}"] = dict(compile_error=type(exc).__name__)
                    print(cfg, round(time.time() - started), flush=True)
    tail = {}
    tp = {n: "*fp32" for n in ("LM", "Total", "Mandatory", "Pbos", "Rmat")}
    tp.update(Scores="*i64", Sorted="*i64", Ids="*i32")
    for mode in range(7):
        for qc in ((0, 1, 2) if mode in (k13.M_RENORM_UNIT, k13.M_RENORM_WROW) else (0,)):
            for bt, bc, warps in ((1024, 64, 8), (2048, 256, 8), (128, 16, 4)):
                key = f"mode={mode},qc={qc},bt={bt},bc={bc},warps={warps}"
                try:
                    import triton
                    from triton.backends.compiler import GPUTarget
                    from triton.compiler import ASTSource
                    sig, attrs = {}, {}
                    consts = dict(BT=bt, BC=bc, BR=32, RB=4, BOS=True, MODE=mode, QC=qc)
                    for i, n in enumerate(k13._principled_tail.arg_names):
                        if n in consts:
                            sig[n] = "constexpr"
                        elif n in tp:
                            sig[n] = tp[n]
                            attrs[(i,)] = [["tt.divisibility", 16]]
                        elif n in ("BETA", "CREL", "TAU"):
                            sig[n] = "fp32"
                        else:
                            sig[n] = "i32"
                    comp = triton.compile(ASTSource(fn=k13._principled_tail, signature=sig, constexprs=consts,
                                                    attrs=attrs), target=GPUTarget("cuda", 90, 32),
                                          options=dict(num_warps=warps, num_stages=1))
                    st = _ptx_stats(comp, work, "t")
                    ttgir = comp.asm["ttgir"]
                    tail[key] = dict(registers=st["registers"], spill_bytes=st["spill_bytes"], ptxas_ok=st["ptxas_ok"],
                                     tt_scan=ttgir.count("tt.scan"), tt_sort_or_bitonic=ttgir.count("tt.sort"),
                                     cummin_ops=ttgir.count("minimumf") + ttgir.count("minnumf"))
                except Exception as exc:
                    tail[key] = dict(compile_error=f"{type(exc).__name__}: {str(exc)[:160]}")
    os.rmdir(work)
    per_variant = {}
    for v in VARIANTS:
        vk = f"fast_{v[0]}_{v[1]}"
        rows_ = [r for k, r in res.items() if k.split("|")[1] == vk and "compile_error" not in r]
        per_variant[vk] = dict(
            configs=len(rows_), lg2_approx_everywhere=all(r["lg2_approx_ftz_f32"] > 0 for r in rows_),
            nv_log2f_in_optional_path=max(r["nv_log2f_calls"] for r in rows_),
            fma_rn_f32_everywhere=all(r["fma_rn_f32"] > 0 for r in rows_),
            zero_spills=all(r["spill_bytes"] == 0 for r in rows_),
            ptxas_ok=all(r["ptxas_ok"] for r in rows_),
            ex2_approx_min=min(r["ex2_approx"] for r in rows_), max_registers=max(r["registers"] for r in rows_))
    frozen = [r for k, r in res.items() if "frozen_lse" in k and "compile_error" not in r]
    doc = dict(configs=res, per_variant=per_variant,
               frozen_lse=dict(lg2_approx_total=sum(r["lg2_approx_ftz_f32"] for r in frozen),
                               nv_log2f_min=min(r["nv_log2f_calls"] for r in frozen),
                               zero_spills=all(r["spill_bytes"] == 0 for r in frozen)),
               note="offline Triton compile for sm_90a (GPUTarget cuda 90, warp 32) with 16-divisible pointer / "
                    "stride specialisation as at runtime; ptxas -v of the generated PTX. The fast kernels keep the "
                    "frozen mandatory program (its exact __nv_log2f path stays: nv_log2f_in_optional_path counts "
                    "that program's call sites); lg2.approx.ftz.f32 replaces it on every optional tile.",
               principled_tail=dict(configs=tail, note="the tail's only scan is the inherited Gate 1.9 R1 residual "
                                    "cumsum over the sorted ranks (sum_{m<r} p, identical for every mode incl. r1); "
                                    "no cummin envelope or associative min-scan over ranks (cummin_ops counts every "
                                    "FP min in the TTGIR, incl. the scalar clamps of the priority formulas)"),
               seconds=time.time() - started,
               source_sha256={p: g13.sha(REPO / p) for p in ("experiments/gate1_13_kernels.py",
                                                            "experiments/gate1_11_kernels.py",
                                                            "experiments/gate1_13_stage1_bench.py")})
    path = out / "ptx_audit.json"
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps(per_variant, indent=1))


# ----------------------------------------------------------------------------- adoption

def llada_table(best_by_state, states_doc):
    """(table, default) keyed by (KV heads, tile bin) from the per-state best configs (nearest benched state for
    grid cells without one)."""
    from experiments import gate1_13_kernels as k13
    bins = k13.TILE_BINS
    by = {}
    for label, cfg in best_by_state.items():
        s = states_doc[label]
        if s["model"] != "llada":
            continue
        b = next(i for i, x in enumerate(bins) if s["tiles"] <= x)
        by[(s["kv"], b)] = {k: int(cfg[k]) for k in ("tpp", "tpi", "warps", "stages")}
    kvs = sorted({kv for kv, _ in by})
    table = []
    for kv in kvs:
        for b in range(len(bins)):
            if (kv, b) in by:
                cfg = by[(kv, b)]
            else:
                near = min((x for x in by if x[0] == kv), key=lambda x: abs(x[1] - b))
                cfg = by[near]
            table.append(dict(max_kv=kv, max_tiles=bins[b], **cfg))
    default = table[-1]
    return table[:-1], {k: default[k] for k in ("tpp", "tpi", "warps", "stages")}


def adopt(out):
    from experiments import gate1_13_common as g13
    bench = json.loads((g13.S1 / "fast_lse_bench.json").read_text())
    real = json.loads((g13.S0 / "fast_lse_real_error.json").read_text())
    audit = json.loads((g13.S1 / "ptx_audit.json").read_text())
    if audit["source_sha256"]["experiments/gate1_13_kernels.py"] != g13.sha(REPO / "experiments/gate1_13_kernels.py"):
        raise SystemExit("ptx_audit.json was produced from a different gate1_13_kernels.py: re-run the PTX audit")
    cand = {}
    for v in bench["phase_b_variants"]:
        vk = f"{v[0]}_{v[1]}"
        rnd = [e for s in bench["errors"].values() for k, e in s.items() if k.split("|")[0] == vk]
        rl = [e for k, e in real["variants"].items() if k.endswith(f"split{v[0]}_deg{v[1]}")]
        pv = audit["per_variant"][f"fast_{vk}"]
        sel = {}
        for s_, f in bench["final"].items():
            cfg = f["best_cfg"][vk]
            model = bench["states"][s_]["model"]
            key = (f"llada|fast_{vk}|tpi={cfg['tpi']},warps={cfg['warps']},stages={cfg['stages']}" if model == "llada"
                   else f"dg|fast_{vk}|rows={cfg['rows']},tpi={cfg['tpi']},warps={cfg['warps']},stages={cfg['stages']}")
            sel[s_] = dict(key=key, **audit["configs"].get(key, dict(missing=True)))
        sel_ok = all(not x.get("missing") and "compile_error" not in x and x["spill_bytes"] == 0
                     and x["lg2_approx_ftz_f32"] > 0 and x["ptxas_ok"]
                     and (v[0] == 0 or x["fma_rn_f32"] > 0) for x in sel.values())
        err_random = max(e["max_abs"] for e in rnd)
        err_real = max(e["max_abs"] for e in rl) if rl else None
        patterns = all(e["inf_pattern_equal"] and e["mandatory_bitwise_equal"] for e in rnd + rl)
        ptx_ok = sel_ok
        sp = {s: f["speedup_vs_frozen_lse"][f"fast_{vk}"] for s, f in bench["final"].items()}
        gm = geomean(sp.values())
        worst = max(1 / x for x in sp.values())
        eligible = err_random < ERROR_LIMIT and err_real is not None and err_real < ERROR_LIMIT and patterns and \
            ptx_ok
        cand[vk] = dict(split=v[0], deg=v[1], max_abs_error_random=err_random, max_abs_error_real=err_real,
                        real_events=sum(e["events"] for e in rl), patterns_equal=patterns, ptx_ok=ptx_ok,
                        ptx_selected_configs=sel, ptx_all_configs=pv,
                        eligible=eligible, speedup_vs_frozen_lse=sp, geomean=gm, worst_fast_over_frozen=worst,
                        meets_speed=gm >= ADOPTION_RULE["geomean_min"] and worst <= ADOPTION_RULE["worst_ratio_max"])
    ok = [vk for vk, x in cand.items() if x["eligible"] and x["meets_speed"]]
    pick = max(ok, key=lambda vk: cand[vk]["geomean"]) if ok else None
    doc = dict(rule=ADOPTION_RULE, candidates=cand, adopted=pick is not None, variant=pick,
               bench_sha256=g13.sha(g13.S1 / "fast_lse_bench.json"),
               real_error_sha256=g13.sha(g13.S0 / "fast_lse_real_error.json"),
               ptx_audit_sha256=g13.sha(g13.S1 / "ptx_audit.json"),
               kernel_sha256=g13.sha(REPO / "experiments/gate1_13_kernels.py"))
    if pick is not None:
        x = cand[pick]
        best = {s: f["best_cfg"][pick] for s, f in bench["final"].items()}
        table, default = llada_table(best, bench["states"])
        dgb = {bench["states"][s]["tiles"]: cfg for s, cfg in best.items() if bench["states"][s]["model"] == "dg"}
        t45, t128 = sorted(dgb)
        dg_table = [dict(max_work=int(math.sqrt(t45 * t128)), **{k: int(dgb[t45][k]) for k in
                                                                 ("tpp", "tpi", "warps", "stages", "rows")})]
        doc.update(numerics=dict(split=x["split"], deg=x["deg"]), llada_table=table, llada_default=default,
                   dg_table=dg_table, dg_default={k: int(dgb[t128][k]) for k in ("tpp", "tpi", "warps", "stages",
                                                                                 "rows")},
                   per_state_best_cfg=best, geomean_speedup=x["geomean"])
    path = out / "fast_lse_adoption.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(dict(adopted=doc["adopted"], variant=pick,
                          candidates={k: dict(geomean=v["geomean"], worst=v["worst_fast_over_frozen"],
                                              err_random=v["max_abs_error_random"],
                                              err_real=v["max_abs_error_real"], eligible=v["eligible"])
                                      for k, v in cand.items()}), indent=1))


def main():
    cmd, out = sys.argv[1], Path(sys.argv[2]).resolve()
    dict(selector=selector, fast=fast, ptx=ptx, adopt=adopt)[cmd](out)


if __name__ == "__main__":
    main()
