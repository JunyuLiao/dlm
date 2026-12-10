"""Small host-only FA4 shape/return diagnostic used before Stage 0 parity."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch


@torch.inference_mode()
def main(out: Path):
    from experiments.gate0_diffusiongemma_runner import bind_runtime
    bind_runtime(out / "private/fa4_local_fix")
    from experiments.numerical_qk_reuse import v27_fa4
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd
    d, h, hk, qn, length = 512, 16, 2, 256, 4096
    q = torch.randn(1, h, qn, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, hk, length, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    scale = 1.0
    fast = v27_fa4.dense_plain(q, k, v, scale)
    direct = _flash_attn_fwd(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2),
                             softmax_scale=scale, causal=False, num_splits=0,
                             pack_gqa=False, _arch=90, return_lse=True)
    out_f, lse = direct[0], direct[1]
    qh = q.float(); kh = k[:, torch.arange(h, device="cuda") % hk].float()
    logits = torch.einsum("bhqd,bhqkd->bhqk", qh.unsqueeze(-2), kh.unsqueeze(1)) if False else torch.einsum("bhqd,bhkd->bhqk", qh, kh) * scale
    ref = torch.einsum("bhqk,bhkd->bhqd", logits.softmax(-1), v[:, torch.arange(h, device="cuda") % hk].float())
    ref_model = ref.transpose(1, 2)
    print({"fast_shape": tuple(fast.shape), "direct_shape": tuple(out_f.shape), "lse_shape": tuple(lse.shape),
           "fast_ref": float((fast.float()-ref_model).abs().max()), "direct_ref": float((out_f.float()-ref_model).abs().max()),
           "lse_head": lse.flatten()[:8].tolist(), "ref_lse_head": logits.logsumexp(-1).flatten()[:8].tolist()}, flush=True)


if __name__ == "__main__":
    main(Path(__import__("sys").argv[1]).resolve())
