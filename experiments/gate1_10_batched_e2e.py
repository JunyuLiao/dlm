"""Gate 1.10 Stage 3.5: standalone CUDA-graphed batched LLaDA2.2-mini decode step (PI Option A).

The real LLaDA2.2-mini weights (20 layers: layer 0 dense MLP, layers 1-19 MoE with 256 experts, top-8 within
48 block-routed experts per 32-token block, one shared expert; 16 Q / 4 KV heads, D = 128, QK-norm, partial
RoPE on 64 dims) run one denoising step for ``B`` equal-length requests (one 32-token block each) against a
static batched KV cache ``[layer, B * 4, L, 128]``. The whole step (embedding, 20 x [RMSNorm, QKV, QK-norm,
RoPE, cache write, attention, O proj, RMSNorm, MLP / MoE (vLLM fused-experts Triton kernels, graph-safe
routing in torch)], final norm, LM head logits) is captured in one CUDA graph per variant:

* ``dense``: SplitDenseFused (split-KV FA4 + fused combine) in every layer;
* ``em2b``: canonical Gate 1.8 Exact Mass at 2B, r = 4: held steps use the FoldLists maps of the last refresh
  with the pure-pruning consumer; refresh steps run exact BF16 GQA discovery + the Gate 1.8 fused fixed-count
  select + FoldLists pack + consumer in every layer;
* ``method``: the frozen Gate 1.10 rule, r = 4: held steps use the folded sparse consumer (exact BOS-0 fold) on
  the maps of the last refresh; refresh steps run one-stage native-FP8 Q_probe discovery + floored R1 +
  bos_subtract + FoldLists pack + consumer; the FP8 key copy of each committed block is added once per canvas.

Amortized step = (1 - f) x held + f x refresh (+ commit / (N/C) for the method), f and N/C the measured native
refresh fraction and calls per canvas. KV contents are synthetic (the step's own block K/V are real); refresh
maps come from the real selection chain on the real queries. A B = 1 parity check compares the engine (eager
prefill into the cache, then the graph-captured dense step on the last block) with the official HF forward.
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
MODEL = REPO / "results/multi_model_value_20261030/attempt001/private/models/llada22"
sys.dont_write_bytecode = True
H, NH, NKV, D, BLOCK, EXPERTS, TOPK, CAPACITY = 2048, 16, 4, 128, 32, 256, 8, 48


def rms(x, w, eps=1e-6):
    import torch
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


def rope(x, cos, sin):
    """HF ``apply_rotary_pos_emb`` on the first 64 dims; ``x [..., N, heads, 128]``, cos/sin ``[N, 1, 64]``."""
    import torch
    r, p = x[..., :64], x[..., 64:]
    rot = torch.cat((-r[..., 32:], r[..., :32]), -1)
    return torch.cat((r * cos + rot * sin, p), -1)


class Engine:
    def __init__(self, path, device="cuda"):
        import torch
        from safetensors import safe_open
        self.device = device
        index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        files = sorted(set(index.values()))
        bf = torch.bfloat16
        L = [dict() for _ in range(20)]
        self.L = L
        self.w1 = [None] + [torch.empty((EXPERTS, 1024, H), device=device, dtype=bf) for _ in range(19)]
        self.w2 = [None] + [torch.empty((EXPERTS, H, 512), device=device, dtype=bf) for _ in range(19)]
        for f in files:
            with safe_open(str(path / f), framework="pt", device="cpu") as st:
                for name in st.keys():
                    t = st.get_tensor(name)
                    if name == "model.word_embeddings.weight":
                        self.embed = t.to(device)
                    elif name == "model.norm.weight":
                        self.norm = t.to(device)
                    elif name == "lm_head.weight":
                        self.lm = t.to(device)
                    else:
                        parts = name.split(".")
                        l = int(parts[2])
                        rest = ".".join(parts[3:])
                        if rest.startswith("mlp.experts."):
                            e, proj = int(parts[5]), parts[6]
                            if proj == "gate_proj":
                                self.w1[l][e, :512].copy_(t)
                            elif proj == "up_proj":
                                self.w1[l][e, 512:].copy_(t)
                            else:
                                self.w2[l][e].copy_(t)
                        else:
                            L[l][rest] = t.to(device)
        for l in range(20):
            p = L[l]
            if l == 0:
                p["w13"] = torch.cat((p.pop("mlp.gate_proj.weight"), p.pop("mlp.up_proj.weight")), 0).contiguous()
                p["w2"] = p.pop("mlp.down_proj.weight")
            else:
                p["sw13"] = torch.cat((p.pop("mlp.shared_experts.gate_proj.weight"),
                                       p.pop("mlp.shared_experts.up_proj.weight")), 0).contiguous()
                p["sw2"] = p.pop("mlp.shared_experts.down_proj.weight")
                p["gate"] = p.pop("mlp.gate.weight").float()
                p["bias"] = p.pop("mlp.gate.expert_bias").float()
        inv = 1.0 / (3000000.0 ** (torch.arange(0, 64, 2, dtype=torch.int64).float() / 64))
        self.inv_freq = inv.to(device)
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
        self.fused_experts = fused_experts

    def cos_sin(self, start, n):
        import torch
        pos = torch.arange(start, start + n, device=self.device, dtype=torch.float32)
        freqs = pos[:, None] * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), -1)
        return emb.cos().to(torch.bfloat16)[:, None, :], emb.sin().to(torch.bfloat16)[:, None, :]

    def ffn(self, l, h):
        import torch
        import torch.nn.functional as F
        p = self.L[l]
        if l == 0:
            g, u = (h @ p["w13"].T).chunk(2, -1)
            return (F.silu(g) * u) @ p["w2"].T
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
        y = self.fused_experts(h, self.w1[l], self.w2[l], w.float(), tid.to(torch.int32))
        g, u = (h @ p["sw13"].T).chunk(2, -1)
        return y + (F.silu(g) * u) @ p["sw2"].T

    def qkv(self, l, x, cos, sin, batch, n):
        p = self.L[l]
        h = rms(x, p["input_layernorm.weight"])
        qkv = (h @ p["attention.query_key_value.weight"].T).view(batch, n, NH + 2 * NKV, D)
        q = rope(rms(qkv[:, :, :NH], p["attention.query_layernorm.weight"]), cos, sin)
        k = rope(rms(qkv[:, :, NH:NH + NKV], p["attention.key_layernorm.weight"]), cos, sin)
        return q, k, qkv[:, :, NH + NKV:]

    def prefill(self, ids, K, V):
        """B = 1 eager forward of ``ids [N]`` (fully bidirectional, as HF with no mask); K/V -> caches."""
        import torch
        import torch.nn.functional as F
        n = ids.numel()
        cos, sin = self.cos_sin(0, n)
        x = self.embed[ids]
        for l in range(20):
            q, k, v = self.qkv(l, x, cos, sin, 1, n)
            K[l][:, :n].copy_(k[0].transpose(0, 1))
            V[l][:, :n].copy_(v[0].transpose(0, 1))
            o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                               scale=D ** -.5, enable_gqa=True)
            x = x + o.transpose(1, 2).reshape(n, H) @ self.L[l]["attention.dense.weight"].T
            x = x + self.ffn(l, rms(x, self.L[l]["post_attention_layernorm.weight"]))
        return rms(x, self.norm) @ self.lm.T

    def make_step(self, batch, length, K, V, attn):
        """Graph-capturable decode step for ``batch`` requests whose current block is ``[length - 32, length)``.
        ``attn(l, q [B*16, 32, D], K_l, V_l) -> [32, B*16, D]``."""
        import torch
        ids = torch.zeros((batch, BLOCK), dtype=torch.long, device=self.device)
        cos, sin = self.cos_sin(length - BLOCK, BLOCK)
        n = batch * BLOCK

        def step():
            x = self.embed[ids.view(-1)]
            for l in range(20):
                q, k, v = self.qkv(l, x, cos, sin, batch, BLOCK)
                K[l].view(batch, NKV, length, D)[:, :, length - BLOCK:].copy_(k.transpose(1, 2))
                V[l].view(batch, NKV, length, D)[:, :, length - BLOCK:].copy_(v.transpose(1, 2))
                qh = q.permute(0, 2, 1, 3).reshape(batch * NH, BLOCK, D)
                o = attn(l, qh, K[l], V[l])
                o = o.reshape(BLOCK, batch, NH * D).transpose(0, 1).reshape(n, H)
                x = x + o @ self.L[l]["attention.dense.weight"].T
                x = x + self.ffn(l, rms(x, self.L[l]["post_attention_layernorm.weight"]))
            return rms(x, self.norm) @ self.lm.T
        return step, ids


def parity(path, out, seed=1729, n=1056):
    """Official HF forward vs the engine (eager prefill + graph-captured dense step) at B = 1."""
    import gc
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    import transformers.utils as hf_utils
    if not hasattr(hf_utils, "LossKwargs"):
        from typing import TypedDict
        hf_utils.LossKwargs = TypedDict("LossKwargs", {}, total=False)
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(1000, 150000, (n,), generator=gen)
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(path, config=config, trust_remote_code=True,
                                                 torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map="cuda").eval()
    with torch.inference_mode():
        ref = model(input_ids=ids[None].cuda()).logits[0, -BLOCK:].float().cpu()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return ids, ref


def compare(a, b):
    import torch
    a, b = a.float().flatten(), b.float().flatten()
    return dict(max_abs=float((a - b).abs().max()), mean_abs=float((a - b).abs().mean()),
                cosine=float(torch.nn.functional.cosine_similarity(a, b, 0)), ref_abs_max=float(b.abs().max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", default="f1:2:fl=q:bos=1:disc=fp8:qp=8:dm=lse")
    parser.add_argument("--configs", nargs="+", default=["1x32768", "4x32768", "8x32768", "1x65536", "4x65536",
                                                         "8x65536", "1x131072", "4x131072"])
    parser.add_argument("--skip", type=float, default=0.95)
    parser.add_argument("--f", type=float, default=None, help="refresh fraction (default: Stage 1 32K state)")
    parser.add_argument("--calls-per-canvas", type=float, default=None)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args()
    from experiments import gate1_10_common as c
    import experiments.gate1_10_kernels  # noqa: F401
    import experiments.gate1_10_policy  # noqa: F401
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
    from experiments import gate1_10_policy as p10
    from experiments.gate1_8_latency import graph_rounds, med
    from experiments.gate1_7_latency import ratio_ci
    from experiments.gate1_bvsa_selectors import prefix_budget
    from experiments.gate1_10_latency import _commit_op
    from scripts.llada_value_compile_gate import Gate
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    table = tuple(json.loads(Path(c.G18_DISC_CONFIG).read_text())["llada_discovery"])
    s1 = json.loads((c.STUDY / "stage1_fp8_fast_r1/attempt001/latency_llada/state_llada_ruler32k_95_b1.json")
                    .read_text())
    f = args.f if args.f is not None else s1["f"]["winner"]
    nc = args.calls_per_canvas if args.calls_per_canvas is not None else s1["f"]["calls_per_canvas"]
    arm = p10.parse_arm110(args.arm)
    started = time.time()
    record = dict(arm=args.arm, f=f, calls_per_canvas=nc, skip=args.skip, model=str(MODEL.relative_to(REPO)),
                  kv_contents="synthetic N(0,1) prefix K/V (current block K/V from the real step)", configs={})
    rows = []
    if not args.skip_parity:
        ids, ref = parity(MODEL, out)
        record["parity_hf_seconds"] = time.time() - started
    engine = Engine(MODEL)
    record["load_seconds"] = time.time() - started
    with torch.inference_mode():
        if not args.skip_parity:                                   # engine parity (B = 1, L = 1056)
            n = ids.numel()
            K = [torch.zeros((NKV, n, D), device="cuda", dtype=torch.bfloat16) for _ in range(20)]
            V = [torch.zeros_like(x) for x in K]
            eager = engine.prefill(ids.cuda(), K, V)[-BLOCK:].float().cpu()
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
            record["parity"] = dict(
                length=n, seed=1729, input="random token ids in [1000, 150000) (no text)",
                hf="AutoModelForCausalLM (trust_remote_code, sdpa, bf16), no mask (fully bidirectional)",
                engine_graph_step_vs_hf=compare(graph, ref), engine_eager_prefill_vs_hf=compare(eager, ref),
                argmax_agreement_graph=float((graph.argmax(-1) == ref.argmax(-1)).float().mean()),
                argmax_agreement_eager=float((eager.argmax(-1) == ref.argmax(-1)).float().mean()))
            print("parity", record["parity"], flush=True)
            del K, V, g, logits, dense, step
            torch.cuda.empty_cache()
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
                quota, cap, floor = p10.plan(arm, B, m0)
                b2 = min(m0, 2 * B)
                gen = torch.Generator(device="cuda").manual_seed(11)
                K = [torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(20)]
                V = [torch.randn((KV, length, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(20)]
                f8 = [k10.FP8Keys(KV, length + 64, D, "cuda").extend(K[l], 64 * m0) for l in range(20)]
                probe = arm.probe or 8
                idx = k10.probe_index(BLOCK, probe)
                step_q = idx[1] - idx[0]
                qwork = k10.QProbeWork(KV, 4, idx, 1, probe, T, D, "cuda")
                fws = [k10.FloorWorkspace(U, T, probe, cap, T, "cuda") for _ in range(20)]
                lm = torch.empty((U, T, 32), device="cuda")
                cfg = k8.discovery_launch(table, T * batch)
                sws = [k8.SelectWorkspace(lm, b2) for _ in range(20)]
                qs = torch.randn((U, BLOCK, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
                # ---- split choices on one layer (attention only)
                cand = {}
                dense = {s: k8.SplitDenseFused(U, KV, length, s, scale, "cuda") for s in (1, 2, 4, 8, 16, 32)}
                for s, op in dense.items():
                    cand[f"dense_s{s}"] = (lambda op=op: op(qs, K[0], V[0]))
                lm8 = k10.fp8_qprobe_discovery(qs, K[0], f8[0].buf, f8[0].chan, scale, m0, length, work=qwork,
                                               group=4, mode=arm.dmode)
                keep0 = k10.select_floored_r1(lm8, must, cap, U * quota, floor=floor, tiles=T, mandatory_tiles=must,
                                              batch=batch, bos=arm.bos, q=qs[:, idx[0]::step_q], k=K[0], scale=scale,
                                              workspace=fws[0]).clone()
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
                    lmx = k10.fp8_qprobe_discovery(q, k, f8[l].buf, f8[l].chan, scale, m0, length, work=qwork,
                                                   group=4, mode=arm.dmode)
                    keep = k10.select_floored_r1(lmx, must, cap, U * quota, floor=floor, tiles=T, mandatory_tiles=must,
                                                 batch=batch, bos=arm.bos, q=q[:, idx[0]::step_q], k=k, scale=scale,
                                                 workspace=fws[l])
                    win[l].pack(keep)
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
                ops["step_method_refresh"]()                       # populate refresh maps before the held captures
                ops["step_em2b_refresh"]()
                for name, fn in (("dense", a_dense), ("method_refresh", a_win_refresh), ("method_held", a_win_held),
                                 ("em2b_refresh", a_em_refresh), ("em2b_held", a_em_held)):
                    ops[f"attn20_{name}"] = (lambda fn=fn: [fn(l, qs, K[l], V[l]) for l in range(20)][-1])
                commits = [_commit_op(f8[l], K[l], 64 * m0 - 64, 64 * m0 - 32) for l in range(20)]
                ops["commit20"] = lambda: [cm() for cm in commits][-1]
                samples, untimed = graph_rounds(ops, args.rounds, args.repeats, gate)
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
                    batch=batch, length=length, tiles=T, m0=m0, budget=B, quota=quota, cap=cap, floor=floor,
                    em2b_tiles=b2, splits=dict(dense=sd, method=sw, em2b=se), split_candidates_us=mc,
                    median_us=m,
                    step_ms=dict(dense=m["step_dense"] / 1e3, method_amortized=float(np.median(method)) / 1e3,
                                 em2b_amortized=float(np.median(em2b)) / 1e3),
                    attention_share_dense=m["attn20_dense"] / m["step_dense"],
                    attention_ms=dict(dense=m["attn20_dense"] / 1e3, method_amortized=float(np.median(attn_method)) / 1e3,
                                      em2b_amortized=float(np.median(attn_em)) / 1e3),
                    speedup_vs_dense=dict(method=float(np.median(dense_r) / np.median(method)),
                                          em2b=float(np.median(dense_r) / np.median(em2b))),
                    ratio_vs_dense=dict(method=ratio_ci(method, dense_r), em2b=ratio_ci(em2b, dense_r)),
                    method_vs_em2b_step=ratio_ci(method, em2b), untimed_counters=untimed, seconds=time.time() - t0)
                record["configs"][spec] = res
                print(spec, "B", B, "splits", res["splits"], "step ms", {k: round(v, 3) for k, v in res["step_ms"].items()},
                      "speedup", {k: round(v, 3) for k, v in res["speedup_vs_dense"].items()},
                      "attn share", round(res["attention_share_dense"], 3), flush=True)
                del K, V, f8, fws, sws, win, em, steps, ops, samples, dense, dense_op, qwork, lm, commits
                torch.cuda.empty_cache()
        record["gate_final"] = gate.snapshot()
    record.update(timed_captures=0, timed_compiles=0, seconds=time.time() - started, torch=torch.__version__,
                  device=torch.cuda.get_device_name(), status="complete",
                  source_sha256={p: c.sha(REPO / p) for p in (
                      "experiments/gate1_10_batched_e2e.py", "experiments/gate1_10_kernels.py",
                      "experiments/gate1_10_policy.py", "experiments/gate1_8_kernels.py")})
    with (out / "batched_e2e_probe.csv").open("x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", "batch", "length", "op", "us"])
        w.writeheader()
        w.writerows(rows)
    record["files"] = {"batched_e2e_probe.csv": c.sha(out / "batched_e2e_probe.csv")}
    c.write(out / "batched_e2e_probe.json", record)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
