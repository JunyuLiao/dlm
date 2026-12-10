"""Gate 1.14 Stage 4: standalone 36-layer CUDA-graphed batched SDAR-8B-Chat-b32 decode step and HF parity proof.

Engine: the publisher's loaded HF submodules (embeddings, SDAR RMSNorms, q/k/v/o projections, q/k norms, RoPE,
SwiGLU MLPs, final norm, LM head) with static batched K/V ``[B * 8, L, 128]`` per layer and a pluggable attention
``attn(l, q [B * 32, 32, D], K_l, V_l) -> [32, B * 32, D]``; one CUDA graph per 36-layer step (LM head included).

Parity (``e2e_parity.json``; B = 1, L = 1056 = 33 blocks, the publisher's block-causal mask): the official
``AutoModelForCausalLM(..., attn_implementation="sdpa", torch_dtype=bfloat16)`` forward over all 1056 tokens vs
(a) the Gate 1.14 runtime engine used in Stages 2-3 (eager block-causal prefill of 1024 tokens, then the last block as
a denoising call with dense FA4) and (b) this file's CUDA-graphed step (SplitDenseFused) over the K/V of that prefill.
Inputs: random token ids in [1000, 150000) (seed 1729) and real exposed-dev HumanEval chat-rendered prompt tokens
(cohort order, concatenated, truncated to 1056; no text or id is written). Metrics on the last 32 rows.

Benchmark (``sdar_e2e_probe.csv`` + ``sdar_e2e.json``): real weights, synthetic N(0, 1) prefix K/V (the step's own
block K/V is real), real selection masks from the step's queries; ``dense`` = SplitDenseFused (best of splits
{1, 2, 4, 8, 16, 32}), ``em2b`` = canonical Exact Mass at 2B (exact BF16 GQA discovery + fused fixed-count select +
FoldedSparse without BOS fold), ``method`` = frozen ``geo:2:disc=fast`` (adopted fast-lse FP8 discovery +
``select_principled(form="r1_geo_row")`` cap 2B, zero floor, exact bos_subtract + FoldedSparse with the BOS-0 fold);
refresh steps run discovery + selection + pack, held steps reuse the maps; the method adds one committed block's FP8 key
copy per canvas. Amortized step = (1 - f) x held + f x refresh (+ fp8_commit / (N/C) for the method) with each arm's
own measured Stage 3 refresh fraction ``f`` and ``N/C``. The SDAR sampler's extra commit forward per canvas (dense for
every arm) is disclosed as a secondary per-canvas figure: (N/C x step + step_dense) per canvas.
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
NH, NKV, D, BLOCK, LAYERS = 32, 8, 128, 32, 36
SOURCES = ("experiments/gate1_14_sdar_e2e.py", "experiments/gate1_14_sdar_runtime.py", "experiments/gate1_14_common.py",
           "experiments/gate1_14_policy.py", "experiments/gate1_13_kernels.py", "experiments/gate1_13_policy.py",
           "experiments/gate1_11_kernels.py", "experiments/gate1_10_kernels.py", "experiments/gate1_10_latency.py",
           "experiments/gate1_8_kernels.py", "experiments/gate1_7_latency.py")
NATIVE = ("1x32768", "4x32768", "8x32768")
SCALING = ("1x65536", "4x65536", "1x131072", "2x131072")


class Step:
    """Batched 36-layer SDAR decode step over the HF submodules (graph-capturable)."""

    def __init__(self, model):
        import inspect
        import torch
        self.model, self.core = model, model.model
        self.layers = list(self.core.layers)
        self.source = inspect.getmodule(type(self.layers[0].self_attn))
        self.rot = self.core.rotary_emb
        self.torch = torch

    def cos_sin(self, start, n):
        torch = self.torch
        pos = torch.arange(start, start + n, device="cuda", dtype=torch.float32)
        freqs = torch.outer(pos, self.rot.inv_freq.to("cuda").float())
        emb = torch.cat((freqs, freqs), -1)
        s = self.rot.attention_scaling
        return (emb.cos() * s).to(torch.bfloat16)[None], (emb.sin() * s).to(torch.bfloat16)[None]

    def make(self, batch, length, K, V, attn):
        torch = self.torch
        ids = torch.zeros((batch, BLOCK), dtype=torch.long, device="cuda")
        cos, sin = self.cos_sin(length - BLOCK, BLOCK)

        def step():
            h = self.core.embed_tokens(ids)
            for l, layer in enumerate(self.layers):
                a = layer.self_attn
                r = layer.input_layernorm(h)
                q = a.q_norm(a.q_proj(r).view(batch, BLOCK, NH, D)).transpose(1, 2)
                k = a.k_norm(a.k_proj(r).view(batch, BLOCK, NKV, D)).transpose(1, 2)
                v = a.v_proj(r).view(batch, BLOCK, NKV, D).transpose(1, 2)
                q, k = self.source.apply_rotary_pos_emb(q, k, cos, sin)
                K[l].view(batch, NKV, length, D)[:, :, length - BLOCK:].copy_(k)
                V[l].view(batch, NKV, length, D)[:, :, length - BLOCK:].copy_(v)
                o = attn(l, q.reshape(batch * NH, BLOCK, D), K[l], V[l])
                o = o.reshape(BLOCK, batch, NH * D).transpose(0, 1)
                h = h + a.o_proj(o)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            return self.model.lm_head(self.core.norm(h))
        return step, ids


def compare(a, b):
    import torch
    a, b = a.float(), b.float()
    rows = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    fa, fb = a.flatten(), b.flatten()
    return dict(cosine=float(torch.nn.functional.cosine_similarity(fa, fb, 0)), row_cosine_min=float(rows.min()),
                argmax_agreement=float((a.argmax(-1) == b.argmax(-1)).float().mean()),
                max_abs=float((fa - fb).abs().max()), mean_abs=float((fa - fb).abs().mean()),
                ref_abs_max=float(fb.abs().max()))


def parity(model, step_builder, out, g):
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_14_sdar_runtime as rt
    n = 1056
    gen = torch.Generator().manual_seed(1729)
    rand_ids = torch.randint(1000, 150000, (n,), generator=gen)
    rows = g.read(g.PRIVATE / "rendered" / "humaneval.json")
    ids, used = [], 0
    for r in rows:
        ids += r["ids"]
        used += 1
        if len(ids) >= n:
            break
    real_ids = torch.tensor(ids[:n])
    pos = torch.arange(n, device="cuda") // BLOCK
    mask = (pos[None, :] <= pos[:, None])[None, None]
    res = dict(length=n, hf=("AutoModelForCausalLM (trust_remote_code, attn_implementation='sdpa', bf16), "
                             "publisher block-causal 4D mask over all 1056 tokens (SDPA prefill branch)"),
               engine_eager="Gate 1.14 runtime engine: 1024-token block-causal prefill + last block as a dense FA4 "
                            "denoising call (the Stage 2-3 path)",
               engine_graph="this file's 36-layer CUDA-graphed step (SplitDenseFused, splits 1) over the prefill K/V",
               real_input=f"exposed-dev HumanEval chat-rendered prompts 0..{used - 1} concatenated, truncated to {n} "
                          "tokens (no text / ids recorded)",
               random_input="random token ids in [1000, 150000), seed 1729", inputs={})
    engine = rt.Engine(model, n)
    for name, x in (("random", rand_ids), ("real", real_ids)):
        x = x.cuda()
        with torch.inference_mode():
            ref = model(input_ids=x[None], attention_mask=mask, use_cache=False).logits[0, -BLOCK:].float()
        engine.prefill(x, n - BLOCK)

        class Dense:
            def __call__(self, i, q, k, v):
                return engine.dense(q, k, v)
        eager = engine.forward(x[-BLOCK:], n - BLOCK, "denoise", Dense())
        K = [engine.kv.k[l, :, :n].clone() for l in range(LAYERS)]
        V = [engine.kv.v[l, :, :n].clone() for l in range(LAYERS)]
        dense = k8.SplitDenseFused(NH, NKV, n, 1, D ** -.5, "cuda")
        step, sids = step_builder.make(1, n, K, V, lambda l, q, k, v: dense(q, k, v))
        sids.copy_(x[-BLOCK:].view(1, BLOCK))
        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = step()
        graph.replay()
        torch.cuda.synchronize()
        res["inputs"][name] = dict(engine_eager_vs_hf=compare(eager, ref), engine_graph_step_vs_hf=compare(logits[0],
                                                                                                        ref),
                                   graph_vs_eager=compare(logits[0], eager))
        print("parity", name, {k: (round(v["cosine"], 6), round(v["argmax_agreement"], 4))
                               for k, v in res["inputs"][name].items()}, flush=True)
        del K, V, graph, logits, step, dense
        torch.cuda.empty_cache()
    del engine
    torch.cuda.empty_cache()
    checks = [res["inputs"][i][m] for i in ("random", "real") for m in ("engine_eager_vs_hf", "engine_graph_step_vs_hf")]
    res.update(cosine_min=min(c["cosine"] for c in checks), argmax_min=min(c["argmax_agreement"] for c in checks),
               row_cosine_min=min(c["row_cosine_min"] for c in checks))
    res["pass"] = res["cosine_min"] >= 0.999 and res["argmax_min"] >= 0.99
    g.write(out / "e2e_parity.json", res)
    return res


def measured(leaf, arm):
    """(f, N/C, canvases, calls) of ``arm`` from a Stage 3 leaf's records (refresh calls 1, 5, 9, ... per canvas)."""
    calls = refresh = canvases = 0
    for line in (Path(leaf) / "records.jsonl").read_text().splitlines():
        r = json.loads(line)
        for n in r["block_calls"]:
            calls += n
            refresh += math.ceil(n / 4)
            canvases += 1
    return refresh / calls, calls / canvases, canvases, calls


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--stage3", type=Path, required=True, help="stage3_method_verify/attempt001 directory")
    ap.add_argument("--configs", nargs="+", default=[f"{c}@0.95" for c in NATIVE + SCALING] +
                    [f"{c}@0.90" for c in NATIVE])
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--stop-hours", type=float, default=4.5)
    args = ap.parse_args()
    from experiments import gate1_14_common as g
    g.configure()
    os.umask(0o077)
    g.checkpoint(args.stop_hours)
    from scripts.gpu_reservation import environment
    os.environ.update(environment(g.LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    g.bind_caches()
    import numpy as np
    import torch
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    from experiments import gate1_14_sdar_runtime as rt
    from experiments.gate1_14_policy import disc_table
    from experiments.gate1_7_latency import median, ratio_ci, time_graphs
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_bvsa_selectors import prefix_budget
    from scripts.llada_value_compile_gate import Gate
    out = args.output.resolve()
    args.stage3 = args.stage3.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    arm = p13.parse_arm113("geo:2:disc=fast")
    k13.require_adoption()
    table = disc_table()
    leaves = {0.95: args.stage3 / "ruler32k_95", 0.90: args.stage3 / "ruler32k_90"}
    rates = {}
    for skip, leaf in leaves.items():
        fm, ncm, cm, nm = measured(leaf / "geo_2_disc-fast", "geo:2:disc=fast")
        fe, nce, ce, ne = measured(leaf / "em_2", "em:2")
        rates[skip] = dict(method=dict(f=fm, calls_per_canvas=ncm, canvases=cm, calls=nm,
                                       leaf=str((leaf / "geo_2_disc-fast").relative_to(REPO))),
                           em2b=dict(f=fe, calls_per_canvas=nce, canvases=ce, calls=ne,
                                     leaf=str((leaf / "em_2").relative_to(REPO))))
    model, _ = rt.load_model(str(g.SDAR_DIR))
    builder = Step(model)
    record = dict(method="geo:2:disc=fast (frozen, zero changes)", rates=rates, configs={},
                  kv_contents="synthetic N(0,1) prefix K/V; the current block's K/V from the real step",
                  timing="CUDA-graph replays, randomized interleaved rounds (gate1_7_latency.time_graphs), "
                         f"{args.rounds} rounds x {args.repeats} replays", model_identity_sha256=g.sha(
                      g.S1 / "model_identity.json"))
    if not args.skip_parity:
        record["parity"] = parity(model, builder, out, g)
    rows = []
    with Gate() as gate:
        for item in args.configs:
            g.checkpoint(args.stop_hours)
            spec, skip = item.split("@")
            skip = float(skip)
            batch, length = (int(x) for x in spec.split("x"))
            label = "native_32k" if length <= 32768 else "systems_scaling_beyond_native_32k"
            key = f"{spec}@{int(round(skip * 100))}"
            t0 = time.time()
            T = math.ceil(length / 64)
            m0 = T - 1
            must = range(m0, T)
            U, KV, scale = batch * NH, batch * NKV, D ** -.5
            B = prefix_budget(T, 1, skip)
            quota, cap, floor = p13.plan(arm, B, m0)
            b2 = min(m0, 2 * B)
            rt_m, rt_e = rates[skip if skip in rates else 0.95]["method"], rates[skip if skip in rates else 0.95]["em2b"]
            fm, ncm, fe = rt_m["f"], rt_m["calls_per_canvas"], rt_e["f"]
            try:
                gen = torch.Generator(device="cuda").manual_seed(11)
                K = [torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen)
                     for _ in range(LAYERS)]
                V = [torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen)
                     for _ in range(LAYERS)]
                f8 = [k10.FP8Keys(KV, length + 64, D, "cuda").extend(K[l], 64 * m0) for l in range(LAYERS)]
            except torch.OutOfMemoryError:
                K = V = f8 = None
                torch.cuda.empty_cache()
                record["configs"][key] = dict(batch=batch, length=length, skip=skip, label=label,
                                              status="does not fit in 80 GB")
                print(key, "does not fit", flush=True)
                continue
            try:
                lm8 = torch.empty((U, T, 32), device="cuda")
                fws = [k13.FloorWorkspace(U, T, 32, cap, T, "cuda") for _ in range(LAYERS)]
                lm = torch.empty((U, T, 32), device="cuda")
                cfg = k8.discovery_launch(table, T * batch)
                sws = [k8.SelectWorkspace(lm, b2) for _ in range(LAYERS)]
                qs = torch.randn((U, BLOCK, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3

                def select(lmx, q, k, ws):            # per-request total: 32 heads x quota
                    return k13.select_principled(lmx, must, cap, NH * quota, form=arm.rank, tiles=T,
                                                 mandatory_tiles=must, batch=batch, bos=arm.bos, q=q, k=k,
                                                 scale=scale, workspace=ws, floor=floor)
                k13.llada_fp8_fast_lse_discovery(qs, K[0], f8[0].buf, f8[0].chan, scale, m0, length, out=lm8)
                keep0 = select(lm8, qs, K[0], fws[0]).clone()
                keep_em = k8.select_fused(k8.llada_gqa_exact_discovery(qs, K[0], scale, out=lm, **cfg), must, 0., b2,
                                          fixed=b2, workspace=sws[0]).clone()
                cand, dense = {}, {s: k8.SplitDenseFused(U, KV, length, s, scale, "cuda") for s in (1, 2, 4, 8, 16, 32)}
                for s, op in dense.items():
                    cand[f"dense_s{s}"] = (lambda op=op: op(qs, K[0], V[0]))
                for s in (1, 2, 4, 8):
                    cw = k8.FoldedSparse(U, T, s, scale, "cuda")
                    cw.pack(keep0)
                    cand[f"win_s{s}"] = (lambda cw=cw: cw(qs, K[0], V[0]))
                    ce = k8.FoldedSparse(U, T, s, scale, "cuda", bos=False)
                    ce.pack(keep_em)
                    cand[f"em_s{s}"] = (lambda ce=ce: ce(qs, K[0], V[0]))
                samples, graphs, _ = time_graphs(cand, 5, 5, gate)
                del graphs
                mc = {k: median(v) for k, v in samples.items()}
                sd = min((1, 2, 4, 8, 16, 32), key=lambda s: mc[f"dense_s{s}"])
                sw = min((1, 2, 4, 8), key=lambda s: mc[f"win_s{s}"])
                se = min((1, 2, 4, 8), key=lambda s: mc[f"em_s{s}"])
                del cand, samples
                dense_op = dense[sd]
                win = [k8.FoldedSparse(U, T, sw, scale, "cuda") for _ in range(LAYERS)]
                em = [k8.FoldedSparse(U, T, se, scale, "cuda", bos=False) for _ in range(LAYERS)]

                def a_dense(l, q, k, v):
                    return dense_op(q, k, v)

                def a_win_held(l, q, k, v):
                    return win[l](q, k, v)

                def a_win_refresh(l, q, k, v):
                    lmx = k13.llada_fp8_fast_lse_discovery(q, k, f8[l].buf, f8[l].chan, scale, m0, length, out=lm8)
                    win[l].pack(select(lmx, q, k, fws[l]))
                    return win[l](q, k, v)

                def a_em_held(l, q, k, v):
                    return em[l](q, k, v)

                def a_em_refresh(l, q, k, v):
                    x = k8.llada_gqa_exact_discovery(q, k, scale, out=lm, **cfg)
                    em[l].pack(k8.select_fused(x, must, 0., b2, fixed=b2, workspace=sws[l]))
                    return em[l](q, k, v)
                fns = (("dense", a_dense), ("method_refresh", a_win_refresh), ("method_held", a_win_held),
                       ("em2b_refresh", a_em_refresh), ("em2b_held", a_em_held))
                ops = {}
                ids0 = torch.randint(1000, 150000, (batch, BLOCK), device="cuda", generator=gen)
                for name, fn in fns:
                    st, sid = builder.make(batch, length, K, V, fn)
                    sid.copy_(ids0)
                    ops[f"step_{name}"] = st
                ops["step_method_refresh"]()
                ops["step_em2b_refresh"]()
                for name, fn in fns:
                    ops[f"attn36_{name}"] = (lambda fn=fn: [fn(l, qs, K[l], V[l]) for l in range(LAYERS)][-1])
                commits = [_commit_op(f8[l], K[l], 64 * m0 - 64, 64 * m0 - 32) for l in range(LAYERS)]
                ops["fp8_commit36"] = lambda: [cm() for cm in commits][-1]
                samples, graphs, untimed = time_graphs(ops, args.rounds, args.repeats, gate)
                del graphs
            except torch.OutOfMemoryError:
                record["configs"][key] = dict(batch=batch, length=length, skip=skip, label=label,
                                              status="graph capture does not fit in 80 GB")
                print(key, "graphs do not fit", flush=True)
                K = V = f8 = fws = sws = win = em = ops = dense = dense_op = lm = lm8 = commits = None
                cand = samples = graphs = keep0 = keep_em = qs = st = sid = cw = ce = op = fns = fn = None
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                continue
            m = {k: median(v) for k, v in samples.items()}
            for k, v in m.items():
                rows.append(dict(config=key, label=label, batch=batch, length=length, skip=skip, op=k, us=v))
            r = {k: np.asarray(v) for k, v in samples.items()}
            dense_r = r["step_dense"]
            method = (1 - fm) * r["step_method_held"] + fm * r["step_method_refresh"] + r["fp8_commit36"] / ncm
            em2b = (1 - fe) * r["step_em2b_held"] + fe * r["step_em2b_refresh"]
            attn_dense = r["attn36_dense"]
            attn_method = (1 - fm) * r["attn36_method_held"] + fm * r["attn36_method_refresh"] + r["fp8_commit36"] / ncm
            attn_em = (1 - fe) * r["attn36_em2b_held"] + fe * r["attn36_em2b_refresh"]
            nce = rt_e["calls_per_canvas"]
            canvas_dense = (ncm + 1) * dense_r            # dense pays N/C denoising steps + one commit forward
            canvas_method = ncm * method + dense_r
            canvas_dense_e = (nce + 1) * dense_r
            canvas_em = nce * em2b + dense_r
            res = dict(
                status="complete", label=label, batch=batch, length=length, skip=skip, tiles=T, m0=m0, budget=B,
                quota=quota, cap=cap, floor=floor, em2b_tiles=b2, f_method=fm, f_em2b=fe, calls_per_canvas_method=ncm,
                calls_per_canvas_em2b=nce,
                kept_optional_per_unit=dict(method=float(keep0[:, :m0].sum()) / U, em2b=float(keep_em[:, :m0].sum()) / U),
                splits=dict(dense=sd, method=sw, em2b=se), split_candidates_us=mc, median_us=m,
                step_ms=dict(dense=m["step_dense"] / 1e3, method_amortized=float(np.median(method)) / 1e3,
                             em2b_amortized=float(np.median(em2b)) / 1e3),
                dense_attention_share=m["attn36_dense"] / m["step_dense"],
                attention_ms=dict(dense=m["attn36_dense"] / 1e3, method_amortized=float(np.median(attn_method)) / 1e3,
                                  em2b_amortized=float(np.median(attn_em)) / 1e3),
                attention_speedup=dict(method_vs_dense=float(np.median(attn_dense) / np.median(attn_method)),
                                       em2b_vs_dense=float(np.median(attn_dense) / np.median(attn_em)),
                                       method_vs_em2b=float(np.median(attn_em) / np.median(attn_method))),
                attention_ratio_ci=dict(method_over_dense=ratio_ci(attn_method, attn_dense),
                                        method_over_em2b=ratio_ci(attn_method, attn_em)),
                speedup_vs_dense=dict(method=float(np.median(dense_r) / np.median(method)),
                                      em2b=float(np.median(dense_r) / np.median(em2b))),
                ratio_vs_dense=dict(method=ratio_ci(method, dense_r), em2b=ratio_ci(em2b, dense_r)),
                method_vs_em2b_step=ratio_ci(method, em2b),
                per_canvas_incl_commit_forward=dict(
                    method_speedup_vs_dense=float(np.median(canvas_dense) / np.median(canvas_method)),
                    em2b_speedup_vs_dense=float(np.median(canvas_dense_e) / np.median(canvas_em)),
                    method_over_dense=ratio_ci(canvas_method, canvas_dense)),
                untimed_counters=untimed, peak_memory_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                seconds=time.time() - t0)
            record["configs"][key] = res
            print(key, label, "B", B, "splits", res["splits"], "step ms",
                  {k: round(v, 3) for k, v in res["step_ms"].items()},
                  "speedup", {k: round(v, 3) for k, v in res["speedup_vs_dense"].items()},
                  "m/em", round(res["method_vs_em2b_step"]["ratio"], 3), "ci_hi",
                  round(res["method_vs_em2b_step"]["ci_hi"], 3), "attn share", round(res["dense_attention_share"], 3),
                  flush=True)
            # drop every reference to this config's K / V (step closures, loop variables) before the next one
            K = V = f8 = fws = sws = win = em = ops = samples = dense = dense_op = lm = lm8 = commits = None
            st = sid = cw = ce = op = keep0 = keep_em = qs = fns = fn = r = None
            method = em2b = attn_dense = attn_method = attn_em = dense_r = None
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        record["gate_final"] = gate.snapshot()
    record.update(seconds=time.time() - started, torch=torch.__version__, device=torch.cuda.get_device_name(),
                  status="complete", frozen_kernels=g.assert_frozen(),
                  source_sha256={p: g.sha(REPO / p) for p in SOURCES})
    with (out / "sdar_e2e_probe.csv").open("x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", "label", "batch", "length", "skip", "op", "us"])
        w.writeheader()
        w.writerows(rows)
    record["files"] = {"sdar_e2e_probe.csv": g.sha(out / "sdar_e2e_probe.csv")}
    g.write(out / "sdar_e2e.json", record)
    g.write(out / "final_complete.json", dict(status="complete", files={
        f: g.sha(out / f) for f in ("sdar_e2e_probe.csv", "sdar_e2e.json") + (
            () if args.skip_parity else ("e2e_parity.json",))}))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
