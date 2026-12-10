"""Gate 1.11 Stage 3.5: full 20-layer CUDA-graphed batched LLaDA2.2-mini decode step (the Gate 1.10 engine,
imported read-only) with the finalized Gate 1.11 method, plus the B = 1 parity root-cause check.

Parity (B = 1, L = 1056, fully bidirectional, eager prefill vs the official HF forward):
* inputs: (a) random token ids (the Gate 1.10 setup) and (b) real exposed-dev HumanEval prompt tokens (prompts
  concatenated in cohort order and truncated to L; no text, token id or prompt is written, only counts);
* engine MoE paths: (i) vLLM fused-experts (routing weight applied and the top-k summed inside the kernel, BF16),
  (ii) the HF arithmetic (each expert output rounded to BF16, then the routing-weighted top-k sum in FP32).

Decode step variants (one CUDA graph per 20-layer step, LM head included; real weights; synthetic N(0,1) prefix
K/V, the step's own block K/V real):
* ``dense``: SplitDenseFused (split-KV FA4 + fused combine) in every layer;
* ``em2b``: canonical Gate 1.8 Exact Mass at 2B, r = 4 (exact BF16 GQA discovery + fused fixed-count select +
  FoldLists + pure-pruning consumer on refresh steps; held steps reuse the maps);
* ``method``: the frozen Gate 1.11 rule, r = 4 (exact budget K = 16 x ceil(B) per request; Gate 1.10's E2E passed
  ``U x quota`` as the per-request total, so at B > 1 its method kept up to the 2B cap in every unit): refresh steps run the single-launch all-row native-FP8 discovery
  + the frozen floored selector + bos_subtract + FoldLists + FoldedSparse (exact BOS-0 fold); held steps reuse the
  maps; the FP8 key copy of each committed block is added once per canvas.
Amortized step = (1 - f) x held + f x refresh (+ commit / (N/C) for the method).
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


def ffn_hf(engine, l, h):
    """The HF ``LLaDA2MoeSparseMoeBlock.moe_infer`` arithmetic on the engine's weights: block routing as HF, each
    selected expert's output in BF16, then the FP32 routing-weighted top-k sum, cast to BF16, plus the shared
    expert (eager; parity only)."""
    import torch
    import torch.nn.functional as F
    from experiments.gate1_10_batched_e2e import BLOCK, CAPACITY, EXPERTS, TOPK
    p = engine.L[l]
    if l == 0:
        return engine.ffn(l, h)
    n = h.shape[0]
    logits = F.linear(h.float(), p["gate"])
    scores = torch.sigmoid(logits)
    sr = scores + p["bias"]
    nb = n // BLOCK
    _, bidx = sr.view(nb, BLOCK, EXPERTS).amax(1).topk(CAPACITY, dim=-1)
    allowed = torch.zeros((nb, EXPERTS), dtype=torch.bool, device=h.device).scatter_(1, bidx, True)
    allowed = allowed[:, None, :].expand(nb, BLOCK, EXPERTS).reshape(n, EXPERTS)
    _, tid = sr.masked_fill(~allowed, -float("inf")).topk(TOPK, dim=-1)
    w = scores.gather(1, tid)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * 2.5
    outs = torch.empty((n, TOPK, h.shape[1]), device=h.device, dtype=h.dtype)
    flat = tid.view(-1)
    tok = torch.arange(n, device=h.device).repeat_interleave(TOPK)
    slot = torch.arange(TOPK, device=h.device).repeat(n)
    for e in torch.unique(flat).tolist():
        sel = flat == e
        x = h[tok[sel]]
        g, u = (x @ engine.w1[l][e, :512].T, x @ engine.w1[l][e, 512:].T)
        outs[tok[sel], slot[sel]] = (F.silu(g) * u) @ engine.w2[l][e].T
    y = (outs.float() * w[..., None]).sum(1).to(h.dtype)
    g, u = (h @ p["sw13"].T).chunk(2, -1)
    return y + (F.silu(g) * u) @ p["sw2"].T


def prefill_hf_moe(engine, ids, K, V):
    """``Engine.prefill`` with the HF MoE arithmetic (eager, B = 1)."""
    import torch.nn.functional as F
    from experiments.gate1_10_batched_e2e import D, H, rms
    n = ids.numel()
    cos, sin = engine.cos_sin(0, n)
    x = engine.embed[ids]
    for l in range(20):
        q, k, v = engine.qkv(l, x, cos, sin, 1, n)
        K[l][:, :n].copy_(k[0].transpose(0, 1))
        V[l][:, :n].copy_(v[0].transpose(0, 1))
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=D ** -.5,
                                           enable_gqa=True)
        x = x + o.transpose(1, 2).reshape(n, H) @ engine.L[l]["attention.dense.weight"].T
        x = x + ffn_hf(engine, l, rms(x, engine.L[l]["post_attention_layernorm.weight"]))
    return rms(x, engine.norm) @ engine.lm.T


def real_prompt_ids(path, n):
    """Exposed-dev HumanEval prompt tokens (cohort order, concatenated, truncated to ``n``); text never leaves
    memory. Returns (ids, number of prompts used)."""
    import torch
    from transformers import AutoTokenizer
    from experiments.gate0_llada_suite_runner import DATA_ROOT
    rows = json.loads((DATA_ROOT / "humaneval.json").read_text())
    assert len(rows) == 164
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    ids, used = [], 0
    for r in rows:
        ids += tok(r["prompt"], add_special_tokens=False)["input_ids"]
        used += 1
        if len(ids) >= n:
            break
    return torch.tensor(ids[:n]), used


def hf_logits(path, inputs):
    import gc
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    import transformers.utils as hf_utils
    from experiments.gate1_10_batched_e2e import BLOCK
    if not hasattr(hf_utils, "LossKwargs"):
        from typing import TypedDict
        hf_utils.LossKwargs = TypedDict("LossKwargs", {}, total=False)
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(path, config=config, trust_remote_code=True,
                                                 torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map="cuda").eval()
    out = {}
    with torch.inference_mode():
        for name, ids in inputs.items():
            out[name] = model(input_ids=ids[None].cuda()).logits[0, -BLOCK:].float().cpu()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", required=True, help="frozen Gate 1.11 arm (disc=afp8)")
    parser.add_argument("--configs", nargs="+", default=["1x32768", "4x32768", "8x32768", "4x65536", "8x65536",
                                                         "1x131072", "4x131072", "16x32768", "8x131072"])
    parser.add_argument("--skip", type=float, default=0.95)
    parser.add_argument("--winner-leaf", type=Path, default=None, help="leaf whose native histogram gives f, N/C")
    parser.add_argument("--f", type=float, default=0.353)
    parser.add_argument("--calls-per-canvas", type=float, default=4.02)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args()
    from experiments import gate1_11_common as c
    import experiments.gate1_11_kernels  # noqa: F401
    import experiments.gate1_11_policy  # noqa: F401
    os.umask(0o077)
    c.checkpoint()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    c.bind_caches()
    import numpy as np
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_11_policy as p11
    from experiments.gate1_10_batched_e2e import BLOCK, D, MODEL, NH, NKV, Engine, compare
    from experiments.gate1_8_latency import graph_rounds, med
    from experiments.gate1_7_latency import ratio_ci
    from experiments.gate1_bvsa_selectors import prefix_budget
    from experiments.gate1_10_latency import _commit_op
    from scripts.llada_value_compile_gate import Gate
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    table = tuple(json.loads(Path(c.G18_DISC_CONFIG).read_text())["llada_discovery"])
    arm = p11.parse_arm111(args.arm)
    assert arm.disc == "afp8"
    f, nc = args.f, args.calls_per_canvas
    source = "argument"
    if args.winner_leaf is not None:
        from experiments.gate1_11_latency import fraction, hist_of
        f, _, nc = fraction(hist_of(args.winner_leaf), arm)
        source = str(args.winner_leaf.relative_to(REPO)) if args.winner_leaf.is_absolute() else str(args.winner_leaf)
    started = time.time()
    record = dict(arm=args.arm, f=f, calls_per_canvas=nc, f_source=source, skip=args.skip,
                  model=str(MODEL.relative_to(REPO)),
                  kv_contents="synthetic N(0,1) prefix K/V (current block K/V from the real step)", configs={})
    rows = []
    n = 1056
    if not args.skip_parity:
        gen = torch.Generator().manual_seed(1729)
        rand_ids = torch.randint(1000, 150000, (n,), generator=gen)
        real_ids, used = real_prompt_ids(MODEL, n)
        assert real_ids.numel() == n
        ref = hf_logits(MODEL, {"random": rand_ids, "real": real_ids})
        record["parity_hf_seconds"] = time.time() - started
    engine = Engine(MODEL)
    record["load_seconds"] = time.time() - started
    with torch.inference_mode():
        if not args.skip_parity:
            par = dict(length=n, hf="AutoModelForCausalLM (trust_remote_code, sdpa, bf16), no mask (bidirectional)",
                       real_input=f"exposed-dev HumanEval prompts 0..{used - 1} concatenated, truncated to {n} tokens "
                                  "(no text / ids recorded)",
                       random_input="random token ids in [1000, 150000), seed 1729")
            for name, ids in (("random", rand_ids), ("real", real_ids)):
                K = [torch.zeros((NKV, n, D), device="cuda", dtype=torch.bfloat16) for _ in range(20)]
                V = [torch.zeros_like(x) for x in K]
                fused = engine.prefill(ids.cuda(), K, V)[-BLOCK:].float().cpu()
                dense = k8.SplitDenseFused(NH, NKV, n, 1, D ** -.5, "cuda")
                step, sids = engine.make_step(1, n, K, V, lambda l, q, k, v: dense(q, k, v))
                sids.copy_(ids[-BLOCK:].view(1, BLOCK).cuda())
                step()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    logits = step()
                g.replay()
                torch.cuda.synchronize()
                graph = logits.float().cpu()
                K2 = [torch.zeros_like(x) for x in K]
                V2 = [torch.zeros_like(x) for x in K]
                hfm = prefill_hf_moe(engine, ids.cuda(), K2, V2)[-BLOCK:].float().cpu()
                r = ref[name]
                par[name] = dict(
                    engine_fused_experts_prefill_vs_hf=compare(fused, r),
                    engine_graph_step_vs_hf=compare(graph, r),
                    engine_hf_moe_arithmetic_prefill_vs_hf=compare(hfm, r),
                    fused_vs_hf_moe_arithmetic=compare(fused, hfm),
                    argmax_agreement=dict(fused=float((fused.argmax(-1) == r.argmax(-1)).float().mean()),
                                          graph=float((graph.argmax(-1) == r.argmax(-1)).float().mean()),
                                          hf_moe=float((hfm.argmax(-1) == r.argmax(-1)).float().mean())))
                print("parity", name, {k: (round(v["cosine"], 5) if isinstance(v, dict) and "cosine" in v else v)
                                       for k, v in par[name].items()}, flush=True)
                del K, V, K2, V2, g, logits, dense, step
                torch.cuda.empty_cache()
            c.write(out / "e2e_parity.json", par)
            record["parity"] = par
        with Gate() as gate:
            for spec in args.configs:
                c.checkpoint()
                batch, length = (int(x) for x in spec.split("x"))
                t0 = time.time()
                T = math.ceil(length / 64)
                m0 = T - 1
                must = range(m0, T)
                U, KV, scale = batch * NH, batch * NKV, D ** -.5
                B = prefix_budget(T, 1, args.skip)
                quota, cap, floor = p11.plan(arm, B, m0)
                b2 = min(m0, 2 * B)
                try:
                    gen = torch.Generator(device="cuda").manual_seed(11)
                    K = [torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen)
                         for _ in range(20)]
                    V = [torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen)
                         for _ in range(20)]
                    f8 = [k10.FP8Keys(KV, length + 64, D, "cuda").extend(K[l], 64 * m0) for l in range(20)]
                except torch.OutOfMemoryError:
                    K = V = f8 = None
                    torch.cuda.empty_cache()
                    record["configs"][spec] = dict(batch=batch, length=length, status="does not fit in 80 GB")
                    print(spec, "does not fit", flush=True)
                    continue
                lm8 = torch.empty((U, T, 32), device="cuda")
                fws = [k10.FloorWorkspace(U, T, 32, cap, T, "cuda") for _ in range(20)]
                lm = torch.empty((U, T, 32), device="cuda")
                cfg = k8.discovery_launch(table, T * batch)
                sws = [k8.SelectWorkspace(lm, b2) for _ in range(20)]
                qs = torch.randn((U, BLOCK, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
                cand = {}
                dense = {s: k8.SplitDenseFused(U, KV, length, s, scale, "cuda") for s in (1, 2, 4, 8, 16, 32)}
                for s, op in dense.items():
                    cand[f"dense_s{s}"] = (lambda op=op: op(qs, K[0], V[0]))

                def select(lmx, q, k, ws):            # ``total`` is per request (batch group): 16 heads x quota
                    return k11.select_floored_fast(lmx, must, cap, NH * quota, floor=floor, tiles=T,
                                                   mandatory_tiles=must, batch=batch, bos=arm.bos, q=q, k=k,
                                                   scale=scale, workspace=ws, rank=arm.rank)
                k11.llada_fp8_allrow_discovery(qs, K[0], f8[0].buf, f8[0].chan, scale, m0, length, out=lm8,
                                               mode=arm.dmode)
                keep0 = select(lm8, qs, K[0], fws[0]).clone()
                keep_em = k8.select_fused(k8.llada_gqa_exact_discovery(qs, K[0], scale, out=lm, **cfg), must, 0., b2,
                                          fixed=b2, workspace=sws[0]).clone()
                for s in (1, 2, 4, 8):
                    cw = k8.FoldedSparse(U, T, s, scale, "cuda")
                    cw.pack(keep0)
                    cand[f"win_s{s}"] = (lambda cw=cw: cw(qs, K[0], V[0]))
                    ce = k8.FoldedSparse(U, T, s, scale, "cuda", bos=False)
                    ce.pack(keep_em)
                    cand[f"em_s{s}"] = (lambda ce=ce: ce(qs, K[0], V[0]))
                samples, _ = graph_rounds(cand, 5, 5, gate)
                mc = {k: med(v) for k, v in samples.items()}
                sd = min((1, 2, 4, 8, 16, 32), key=lambda s: mc[f"dense_s{s}"])
                sw = min((1, 2, 4, 8), key=lambda s: mc[f"win_s{s}"])
                se = min((1, 2, 4, 8), key=lambda s: mc[f"em_s{s}"])
                del cand, samples
                dense_op = dense[sd]
                win = [k8.FoldedSparse(U, T, sw, scale, "cuda") for _ in range(20)]
                em = [k8.FoldedSparse(U, T, se, scale, "cuda", bos=False) for _ in range(20)]

                def a_dense(l, q, k, v):
                    return dense_op(q, k, v)

                def a_win_held(l, q, k, v):
                    return win[l](q, k, v)

                def a_win_refresh(l, q, k, v):
                    lmx = k11.llada_fp8_allrow_discovery(q, k, f8[l].buf, f8[l].chan, scale, m0, length, out=lm8,
                                                         mode=arm.dmode)
                    win[l].pack(select(lmx, q, k, fws[l]))
                    return win[l](q, k, v)

                def a_em_held(l, q, k, v):
                    return em[l](q, k, v)

                def a_em_refresh(l, q, k, v):
                    x = k8.llada_gqa_exact_discovery(q, k, scale, out=lm, **cfg)
                    em[l].pack(k8.select_fused(x, must, 0., b2, fixed=b2, workspace=sws[l]))
                    return em[l](q, k, v)
                steps = {}
                ids0 = torch.randint(1000, 150000, (batch, BLOCK), device="cuda", generator=gen)
                for name, fn in (("dense", a_dense), ("method_refresh", a_win_refresh), ("method_held", a_win_held),
                                 ("em2b_refresh", a_em_refresh), ("em2b_held", a_em_held)):
                    st, sid = engine.make_step(batch, length, K, V, fn)
                    sid.copy_(ids0)
                    steps[name] = st
                ops = {f"step_{k}": v for k, v in steps.items()}
                ops["step_method_refresh"]()
                ops["step_em2b_refresh"]()
                for name, fn in (("dense", a_dense), ("method_refresh", a_win_refresh), ("method_held", a_win_held),
                                 ("em2b_refresh", a_em_refresh), ("em2b_held", a_em_held)):
                    ops[f"attn20_{name}"] = (lambda fn=fn: [fn(l, qs, K[l], V[l]) for l in range(20)][-1])
                commits = [_commit_op(f8[l], K[l], 64 * m0 - 64, 64 * m0 - 32) for l in range(20)]
                ops["commit20"] = lambda: [cm() for cm in commits][-1]
                try:
                    samples, untimed = graph_rounds(ops, args.rounds, args.repeats, gate)
                except torch.OutOfMemoryError:
                    record["configs"][spec] = dict(batch=batch, length=length,
                                                   status="graph capture does not fit in 80 GB")
                    print(spec, "graphs do not fit", flush=True)
                    del K, V, f8, fws, sws, win, em, steps, ops, dense, dense_op, lm, lm8, commits
                    torch.cuda.empty_cache()
                    continue
                m = {k: med(v) for k, v in samples.items()}
                for k, v in m.items():
                    rows.append(dict(config=spec, batch=batch, length=length, op=k, us=v))
                r = {k: np.asarray(v) for k, v in samples.items()}
                dense_r = r["step_dense"]
                method = (1 - f) * r["step_method_held"] + f * r["step_method_refresh"] + r["commit20"] / nc
                em2b = (1 - f) * r["step_em2b_held"] + f * r["step_em2b_refresh"]
                attn_method = (1 - f) * r["attn20_method_held"] + f * r["attn20_method_refresh"] + r["commit20"] / nc
                attn_em = (1 - f) * r["attn20_em2b_held"] + f * r["attn20_em2b_refresh"]
                res = dict(
                    status="complete", batch=batch, length=length, tiles=T, m0=m0, budget=B, quota=quota, cap=cap,
                    floor=floor, em2b_tiles=b2,
                    kept_optional_per_unit=dict(method=float(keep0[:, :m0].sum()) / U,
                                                em2b=float(keep_em[:, :m0].sum()) / U), splits=dict(dense=sd, method=sw, em2b=se), split_candidates_us=mc,
                    median_us=m,
                    step_ms=dict(dense=m["step_dense"] / 1e3, method_amortized=float(np.median(method)) / 1e3,
                                 em2b_amortized=float(np.median(em2b)) / 1e3),
                    attention_share_dense=m["attn20_dense"] / m["step_dense"],
                    attention_ms=dict(dense=m["attn20_dense"] / 1e3,
                                      method_amortized=float(np.median(attn_method)) / 1e3,
                                      em2b_amortized=float(np.median(attn_em)) / 1e3),
                    speedup_vs_dense=dict(method=float(np.median(dense_r) / np.median(method)),
                                          em2b=float(np.median(dense_r) / np.median(em2b))),
                    ratio_vs_dense=dict(method=ratio_ci(method, dense_r), em2b=ratio_ci(em2b, dense_r)),
                    method_vs_em2b_step=ratio_ci(method, em2b), untimed_counters=untimed,
                    peak_memory_gb=torch.cuda.max_memory_allocated() / 2 ** 30, seconds=time.time() - t0)
                record["configs"][spec] = res
                print(spec, "B", B, "splits", res["splits"], "step ms",
                      {k: round(v, 3) for k, v in res["step_ms"].items()},
                      "speedup", {k: round(v, 3) for k, v in res["speedup_vs_dense"].items()},
                      "attn share", round(res["attention_share_dense"], 3), flush=True)
                del K, V, f8, fws, sws, win, em, steps, ops, samples, dense, dense_op, lm, lm8, commits
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        record["gate_final"] = gate.snapshot()
    record.update(timed_captures=0, timed_compiles=0, seconds=time.time() - started, torch=torch.__version__,
                  device=torch.cuda.get_device_name(), status="complete",
                  source_sha256={p: c.sha(REPO / p) for p in (
                      "experiments/gate1_11_batched_e2e.py", "experiments/gate1_10_batched_e2e.py",
                      "experiments/gate1_11_kernels.py", "experiments/gate1_11_policy.py",
                      "experiments/gate1_10_kernels.py", "experiments/gate1_8_kernels.py")})
    with (out / "batched_e2e_verify.csv").open("x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", "batch", "length", "op", "us"])
        w.writeheader()
        w.writerows(rows)
    record["files"] = {"batched_e2e_verify.csv": c.sha(out / "batched_e2e_verify.csv")}
    c.write(out / "batched_e2e_verify.json", record)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
