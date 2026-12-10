"""Gate 1.14 SDAR-8B-Chat-b32 block-diffusion runtime: HF loader, static prefix-KV engine and the native sampler.

Model: ``JetLM/SDAR-8B-Chat-b32`` (``SDARForCausalLM``; dense Qwen3-8B backbone: 36 layers, 32 query / 8 KV heads,
head_dim 128, q/k RMSNorm, full 128-dim RoPE theta 1e6, SwiGLU MLP 4096 -> 12288, block length 32).

The engine reuses the publisher's HF submodules for every computation except attention (embeddings, RMSNorms,
q/k/v/o projections, q/k norms, RoPE application, MLPs, final norm and LM head run the loaded modules), so the only
replaced component is the attention kernel and its K/V storage:

* **Prefill** (publisher ``store_kv=True`` over ``floor(P / 32) * 32`` prompt tokens) uses the publisher's block-causal
  mask (token ``i`` sees token ``j`` iff ``j // 32 <= i // 32``). It runs in 2048-token chunks: FA4 dense over the
  committed prefix plus an exact FP32 block-causal in-chunk part, merged by log-sum-exp.
* **Denoising calls** (the active 32-token canvas, which attends to the whole committed prefix and bidirectionally
  to itself: the publisher's all-True mask) go through a per-arm ``route``.
* **Commit** (the publisher's extra ``store_kv=True`` forward once a canvas has no mask left) uses dense FA4 for
  every arm, so arms differ only in denoising attention.

K/V live in a static per-layer cache ``[8, capacity, 128]``; the active canvas's K/V are written in place each call
(the committed prefix is immutable) and finalized by the commit forward.

Native sampler (``block_diffusion_generate`` of the publisher's ``generate.py``, locked in
``stage1_model_pin/attempt001/sampler_protocol.json``): block 32, 32 denoising steps, ``low_confidence_dynamic``
remasking with threshold 0.9 (every masked position whose confidence exceeds 0.9 is committed; if fewer than
``num_transfer_tokens[step] = 1`` do, the single most confident one is), greedy decoding (argmax token; confidence =
its full-vocabulary FP32 softmax probability), native EOS stop after the canvas that contains ``<|im_end|>`` or
``<|endoftext|>``. At least one token is committed per call, so a canvas takes at most 32 calls.
"""
from __future__ import annotations

import importlib.util
import inspect
import math
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F

MASK_ID = 151669
STOP_IDS = (151645, 151643)            # <|im_end|>, <|endoftext|> (generation_config.eos_token_id)
BLOCK = 32
STEPS = 32
THRESHOLD = 0.9
HQ, HKV, HEAD_DIM, LAYERS, HIDDEN = 32, 8, 128, 36, 4096
PREFILL_CHUNK = 2048
SCALE = HEAD_DIM ** -0.5


def install_compat():
    """Publisher-code compatibility in the pinned Python 3.12 env (the Gate 1.x / TraDo SDAR loader): keep the
    publisher's pure-Triton RMSNorm (load only the ``flash_attn`` namespace, whose package ``__init__`` imports an
    incompatible FA2 extension), route the unused FA2 entry points to FA4 / refuse varlen, and provide
    ``transformers.utils.LossKwargs`` for newer Transformers."""
    if getattr(install_compat, "done", False):
        return
    sys.modules["kernels"] = None
    import transformers.utils.import_utils as hf_imports
    hf_imports._kernels_available = False
    spec = importlib.util.find_spec("flash_attn")
    package = types.ModuleType("flash_attn")
    package.__path__ = list(spec.submodule_search_locations)
    package.__spec__ = spec

    def fa2_compat(q, k, v, dropout_p=0., softmax_scale=None, causal=False, **kwargs):
        from experiments.numerical_qk_reuse import v27_fa4
        if dropout_p:
            raise ValueError("inference requires dropout zero")
        return v27_fa4.load()(q, k, v, softmax_scale=softmax_scale, causal=causal)[0]

    def unused_varlen(*args, **kwargs):
        raise RuntimeError("unqualified variable-length FA2 path requested")
    package.flash_attn_func = fa2_compat
    package.flash_attn_varlen_func = unused_varlen
    sys.modules["flash_attn"] = package
    import transformers.utils as hf_utils
    if not hasattr(hf_utils, "LossKwargs"):
        from typing import TypedDict
        hf_utils.LossKwargs = TypedDict("LossKwargs", {}, total=False)
    from transformers import modeling_rope_utils as rope_utils
    if "default" not in rope_utils.ROPE_INIT_FUNCTIONS:
        rope_utils.ROPE_INIT_FUNCTIONS["default"] = default_rope_parameters
    install_compat.done = True


LOADER_FIXES = dict(
    pad_token_id="config.pad_token_id = None when absent (Transformers >= 5 dropped the PretrainedConfig default)",
    rope_default=("ROPE_INIT_FUNCTIONS['default'] = Transformers 4.x _compute_default_rope_parameters (removed in 5.x)"),
    rope_buffer=("Transformers 5.12 materializes the publisher's non-persistent RotaryEmbedding.inv_freq buffer as zeros "
                 "(RoPE silently disabled in the HF forward too); restored to the 4.x CPU-computed formula and moved "
                 "to the device, original_inv_freq likewise; asserted after loading"),
    loading_report="output_loading_info asserted empty (no missing / unexpected / mismatched keys); no meta tensors")


def restore_rope(model, config, device):
    """Recompute the rotary buffer exactly as Transformers 4.x did (``__init__`` on CPU, then moved)."""
    inv, scaling = default_rope_parameters(config, "cpu")
    rot = model.model.rotary_emb
    rot.inv_freq = inv.to(device)
    rot.original_inv_freq = rot.inv_freq
    rot.attention_scaling = scaling
    assert torch.equal(rot.inv_freq.cpu(), inv) and float(rot.inv_freq[0]) == 1.0


def default_rope_parameters(config, device=None, seq_len=None, **kwargs):
    """Transformers 4.x ``_compute_default_rope_parameters`` (removed from ``ROPE_INIT_FUNCTIONS`` in 5.x): plain RoPE
    ``inv_freq = 1 / theta ** (arange(0, dim, 2) / dim)`` over ``dim = head_dim * partial_rotary_factor``, attention
    factor 1.0. The SDAR publisher code looks it up as ``"default"`` when ``rope_scaling`` is null."""
    base = getattr(config, "rope_theta", None)
    if base is None:
        base = config.rope_parameters["rope_theta"]
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * getattr(config, "partial_rotary_factor", 1.0))
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    return inv_freq, 1.0


def load_model(path, device="cuda", attn="sdpa"):
    """(model, tokenizer) of the pinned local checkpoint (offline)."""
    install_compat()
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    if not hasattr(config, "pad_token_id"):          # Transformers >= 5 dropped the PretrainedConfig default
        config.pad_token_id = None                   # (None in 4.x; the publisher's config.json sets none)
    model, info = AutoModelForCausalLM.from_pretrained(path, config=config, trust_remote_code=True,
                                                       dtype=torch.bfloat16, attn_implementation=attn,
                                                       device_map=device, output_loading_info=True)
    model.eval()
    bad = {k: v for k, v in info.items() if v}
    assert not bad, f"checkpoint loading report not clean: {bad}"
    restore_rope(model, config, device)
    meta = [n for n, x in list(model.named_parameters()) + list(model.named_buffers()) if x.is_meta]
    assert not meta, f"meta tensors after loading: {meta[:5]}"
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return model, tokenizer


def encode(tokenizer, text, answer_prefix=""):
    """Official chat template (single user turn, generation prompt, default thinking setting) + optional RULER answer
    prefix appended after the assistant header (the inherited Gate 1.x rendering)."""
    ids = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                        tokenize=True)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    ids = list(ids)
    if answer_prefix:
        ids += tokenizer(answer_prefix, add_special_tokens=False).input_ids
    return ids


def transfer_counts(block=BLOCK, steps=STEPS):
    base, rem = divmod(block, steps)
    counts = [base] * steps
    for i in range(rem):
        counts[i] += 1
    return counts


class StaticKV:
    """Per-layer K/V ``[layers, 8, capacity, 128]`` BF16 (views ``[8, L, 128]`` per layer)."""

    def __init__(self, capacity, device="cuda", layers=LAYERS):
        self.capacity = capacity
        self.k = torch.empty((layers, HKV, capacity, HEAD_DIM), device=device, dtype=torch.bfloat16)
        self.v = torch.empty_like(self.k)

    def view(self, layer, length):
        return self.k[layer, :, :length], self.v[layer, :, :length]


class DenseFA4:
    """Dense non-causal FA4 over ``[0, L)`` (commit forwards of every arm; the HF decoding branch's kernel)."""

    def __init__(self):
        from experiments.numerical_qk_reuse import v27_fa4
        self.fwd = v27_fa4.load()

    def __call__(self, q, k, v):
        # q [H, R, D], k/v [KV, L, D] -> [R, H, D]
        return self.fwd(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                        softmax_scale=SCALE, causal=False)[0][0]


class Engine:
    """36-layer SDAR forward over the HF submodules with a static K/V cache and per-arm denoising routes."""

    def __init__(self, model, capacity, device="cuda"):
        self.model = model
        self.core = model.model
        self.layers = list(self.core.layers)
        self.source = inspect.getmodule(type(self.layers[0].self_attn))
        self.kv = StaticKV(capacity, device)
        self.capacity = capacity
        rot = self.core.rotary_emb
        pos = torch.arange(capacity, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, rot.inv_freq.to(device).float())                   # = HF inv_freq @ position_ids
        emb = torch.cat((freqs, freqs), -1)
        self.cos = (emb.cos() * rot.attention_scaling).to(torch.bfloat16)
        self.sin = (emb.sin() * rot.attention_scaling).to(torch.bfloat16)
        self.dense = DenseFA4()
        self.fwd = self.dense.fwd

    # ------------------------------------------------------------------ attention pieces
    def _qkv(self, attn, h, start):
        n = h.shape[1]
        q = attn.q_norm(attn.q_proj(h).view(1, n, HQ, HEAD_DIM)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(h).view(1, n, HKV, HEAD_DIM)).transpose(1, 2)
        v = attn.v_proj(h).view(1, n, HKV, HEAD_DIM).transpose(1, 2)
        cos, sin = self.cos[start:start + n][None], self.sin[start:start + n][None]
        q, k = self.source.apply_rotary_pos_emb(q, k, cos, sin)
        return q[0], k[0], v[0]                                    # [H, n, D], [KV, n, D], [KV, n, D]

    def _prefill_attention(self, q, k, v, start):
        """Block-causal attention for chunk rows ``[start, start + n)`` over keys ``[0, start + n)``."""
        n = q.shape[1]
        kc, vc = k[:, start:start + n].float(), v[:, start:start + n].float()
        qf = q.float()
        g = HQ // HKV
        s = torch.einsum("hrd,hld->hrl", qf, kc.repeat_interleave(g, 0)) * SCALE
        row = torch.arange(n, device=q.device) // BLOCK
        allowed = row[None, :] <= row[:, None]
        s = s.masked_fill(~allowed[None], -math.inf)
        lse_b = torch.logsumexp(s, -1)                                                 # [H, n]
        o_b = torch.einsum("hrl,hld->hrd", torch.softmax(s, -1), vc.repeat_interleave(g, 0))
        if start == 0:
            return o_b.to(q.dtype).transpose(0, 1)
        o_a, lse_a, *_ = self.fwd(q.transpose(0, 1)[None], k[:, :start].transpose(0, 1)[None],
                                  v[:, :start].transpose(0, 1)[None], softmax_scale=SCALE, causal=False,
                                  return_lse=True)
        o_a, lse_a = o_a[0].float().transpose(0, 1), lse_a[0].float()                # [H, n, D], [H, n]
        m = torch.maximum(lse_a, lse_b)
        wa, wb = (lse_a - m).exp(), (lse_b - m).exp()
        out = (wa[..., None] * o_a + wb[..., None] * o_b) / (wa + wb)[..., None]
        return out.to(q.dtype).transpose(0, 1)                                         # [n, H, D]

    # ------------------------------------------------------------------ forward
    def forward(self, ids, start, phase, route=None, logits=True):
        """``ids`` [n] at positions ``[start, start + n)``; ``phase`` in prefill | denoise | commit. Writes K/V of
        the positions into the cache. Returns FP32 logits ``[n, vocab]`` (denoise) or None."""
        n = ids.shape[0]
        end = start + n
        h = self.core.embed_tokens(ids[None])
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            r = layer.input_layernorm(h)
            q, k, v = self._qkv(attn, r, start)
            self.kv.k[i, :, start:end] = k
            self.kv.v[i, :, start:end] = v
            kall, vall = self.kv.view(i, end)
            if phase == "prefill":
                o = self._prefill_attention(q, kall, vall, start)
            elif phase == "denoise":
                o = route(i, q, kall, vall)
            else:
                o = self.dense(q, kall, vall)
            h = h + attn.o_proj(o.reshape(1, n, HQ * HEAD_DIM))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        if not logits:
            return None
        return self.model.lm_head(self.core.norm(h))[0].float()

    def prefill(self, ids, upto):
        for lo in range(0, upto, PREFILL_CHUNK):
            hi = min(upto, lo + PREFILL_CHUNK)
            self.forward(ids[lo:hi], lo, "prefill", logits=False)

    # ------------------------------------------------------------------ native sampler
    def generate(self, prompt, cap, route, *, prefilled=False, on_block=None):
        """Publisher ``block_diffusion_generate`` (greedy, low_confidence_dynamic 0.9, block 32, 32 steps).

        ``prompt`` LongTensor [P] on device; ``cap`` generation length. ``route`` provides ``new_canvas(start, end)``,
        ``begin_call(call)`` and ``__call__(layer, q, k, v)``. ``prefilled``: K/V of the ``floor(P / 32) * 32``
        prefix are already in the cache (shared across arms). Returns tokens (up to and incl. the first stop id,
        within ``cap``) and counts."""
        p = prompt.shape[0]
        blocks = (p + cap + BLOCK - 1) // BLOCK
        total = blocks * BLOCK
        if total > self.capacity:
            raise ValueError("request exceeds the K/V capacity")
        x = torch.full((total,), MASK_ID, dtype=torch.long, device=prompt.device)
        x[:p] = prompt
        first = p // BLOCK
        if not prefilled and first:
            self.prefill(x, first * BLOCK)
        counts = transfer_counts()
        calls, stopped = [], False
        stop = torch.tensor(STOP_IDS, device=prompt.device)
        for b in range(first, blocks):
            s, e = b * BLOCK, (b + 1) * BLOCK
            cur = x[s:e].clone()
            route.new_canvas(s, e)
            n_calls = 0
            for step in range(STEPS + 1):
                masked = cur == MASK_ID
                if not bool(masked.any()):
                    self.forward(cur, s, "commit", logits=False)
                    break
                n_calls += 1
                route.begin_call(n_calls)
                logits = self.forward(cur, s, "denoise", route)
                x0 = logits.argmax(-1)
                conf = torch.softmax(logits, -1).gather(-1, x0[:, None])[:, 0]
                conf = torch.where(masked, conf, torch.full_like(conf, -math.inf))
                high = conf > THRESHOLD
                if int(high.sum()) >= counts[min(step, STEPS - 1)]:
                    transfer = high
                else:
                    transfer = torch.zeros_like(high)
                    transfer[torch.topk(conf, counts[min(step, STEPS - 1)]).indices] = True
                cur[transfer] = x0[transfer]
            x[s:e] = cur
            calls.append(n_calls)
            if on_block is not None:
                on_block(b)
            if bool(torch.isin(x[p:], stop).any()):
                stopped = True
                break
        out = x[p:p + cap].tolist()
        hit = [i for i, t in enumerate(out) if t in STOP_IDS]
        finished = bool(hit)
        tokens = out[:hit[0] + 1] if hit else out
        return dict(tokens=tokens, finished=finished, stopped=stopped, prompt_tokens=p, block_calls=calls,
                    N=sum(calls), C=len(calls))


def timed(fn, *a, **kw):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn(*a, **kw)
    torch.cuda.synchronize()
    return out, time.perf_counter() - t
