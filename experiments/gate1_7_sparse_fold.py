"""Gate 1.7 kernel diagnostic: KV-folded block-sparse FA4 consumer for LLaDA.

The LLaDA sparse consumer runs one CTA per head (per-head maps forbid ``pack_gqa``) and
FA4's sparse ``num_splits`` is inert, so a head with many kept tiles serializes the call.
``FoldedSparse`` distributes each head's kept-tile list over ``s`` batch copies
(interleaved), reads q/k/v through stride-0 batch views (no copy), and merges the ``s``
partial results exactly by LSE. Diagnostic only (latency what-if); live runs use the
unsplit consumer.

``python -m experiments.gate1_7_sparse_fold OUT.json MASKDIR...`` times unsplit vs folded
consumers (CUDA graphs) on recorded maps and a 128K stress-like map, and checks exactness.
"""
import glob
import json
import math
import statistics
import sys

import torch


def folded_lists(keep, s):
    """keep [H, T] bool -> BlockSparseTensorsTorch with batch s; head h's kept tiles dealt round-robin."""
    from experiments.numerical_qk_reuse import v27_fa4
    v27_fa4.load()
    from vllm.vllm_flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
    h, t = keep.shape
    order = torch.argsort((~keep).to(torch.int8), dim=-1, stable=True).to(torch.int32)     # kept first
    count = keep.sum(-1).to(torch.int32)                                                     # [H]
    width = -(-t // s)
    pad = width * s - t
    order = torch.nn.functional.pad(order, (0, pad))
    idx = order.view(h, width, s).permute(2, 0, 1).contiguous()                               # [s, H, width]
    j = torch.arange(s, device=keep.device, dtype=torch.int32)[:, None]
    cnt = ((count[None, :] - j + s - 1) // s).clamp(min=0).to(torch.int32)                   # [s, H]
    zeros = torch.zeros((s, h, 1), device=keep.device, dtype=torch.int32)
    return BlockSparseTensorsTorch(mask_block_cnt=zeros, mask_block_idx=torch.zeros((s, h, 1, 1), device=keep.device,
                                                                                     dtype=torch.int32),
                                   full_block_cnt=cnt[:, :, None].contiguous(), full_block_idx=idx[:, :, None].contiguous(),
                                   block_size=(128, 64))


class FoldedSparse:
    def __init__(self, keep, s, scale):
        from experiments.numerical_qk_reuse import v27_fa4
        self.fwd = v27_fa4.load()
        self.s, self.scale = s, scale
        self.lists = folded_lists(keep, s)

    def __call__(self, q, k, v):
        """q [H,R,D], k/v [hk,L,D] -> (value [H,R,D] bf16, lse [H,R] fp32), exact merge of s partitions."""
        s = self.s
        qb = q.transpose(0, 1)[None].expand(s, -1, -1, -1)
        kb = k.transpose(0, 1)[None].expand(s, -1, -1, -1)
        vb = v.transpose(0, 1)[None].expand(s, -1, -1, -1)
        out, lse, *_ = self.fwd(qb, kb, vb, softmax_scale=self.scale, causal=False, block_sparse_tensors=self.lists,
                                tile_mn=(128, 64), return_lse=True)
        m = lse.amax(0, keepdim=True)                                   # [1, H, R]
        w = torch.exp(lse - m)
        total = w.sum(0)                                                # [H, R]
        value = torch.einsum("shr,srhd->hrd", w / total, out.float())
        return value.to(q.dtype), (m[0] + torch.log(total))


def graph_time(fn, replays=50, rounds=7):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(rounds):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(replays):
            g.replay()
        b.record(); b.synchronize()
        times.append(a.elapsed_time(b) * 1000 / replays)
    return statistics.median(times), g


def main(out_path, mask_dirs):
    from experiments.numerical_qk_reuse import v27_fa4
    torch.manual_seed(0)
    cases = []
    for d in mask_dirs:
        files = sorted(glob.glob(f"{d}/private/masks_*.pt"))
        masks = torch.load(files[-1])
        m = max(masks[:20], key=lambda x: int(x["keep"].sum()))
        cases.append((d.rstrip("/").split("/")[-2] + "/" + d.rstrip("/").split("/")[-1], m["length"], m["keep"]))
    # 128K stress-like map: per-head optional counts of the Stage 1 stress state (min 21, mean ~102, max 204)
    t = 2048
    counts = [36, 204, 37, 204, 50, 204, 19, 112, 204, 28, 104, 39, 204, 30, 122, 35]
    keep = torch.zeros(16, t, dtype=torch.bool)
    gen = torch.Generator().manual_seed(3)
    for h, c in enumerate(counts):
        keep[h, torch.randperm(t - 1, generator=gen)[:c]] = True
    keep[:, -1] = True
    cases.append(("stress_like_128k", 131072, keep))
    rows = []
    for name, length, keep in cases:
        keep = keep.cuda()
        heads, tiles = keep.shape
        gen = torch.Generator(device="cuda").manual_seed(length)
        q = torch.randn(16, 32, 128, device="cuda", generator=gen).bfloat16()
        k = torch.randn(4, length, 128, device="cuda", generator=gen).bfloat16()
        v = torch.randn(4, length, 128, device="cuda", generator=gen).bfloat16()
        scale = 128 ** -.5
        lists = v27_fa4.block_sparse_tensors(keep[None, :, None])
        fwd = v27_fa4.load()
        def unsplit():
            o, z, *_ = fwd(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None], softmax_scale=scale,
                           causal=False, block_sparse_tensors=lists, tile_mn=(128, 64), return_lse=True)
            return o[0].transpose(0, 1), z[0]
        ref_v, ref_z = unsplit()
        base_us, g0 = graph_time(unsplit)
        row = dict(case=name, length=length, kept_per_head_max=int(keep.sum(1).max()), kept_per_head_mean=float(keep.sum(1).float().mean()),
                   unsplit_us=base_us, folds={})
        for s in (2, 4, 8, 16):
            try:
                op = FoldedSparse(keep, s, scale)
                val, z = op(q, k, v)
                torch.cuda.synchronize()
                us, g = graph_time(lambda op=op: op(q, k, v))
                row["folds"][s] = dict(us=us, value_max_abs=float((val.float() - ref_v.float()).abs().max()),
                                       lse_max_abs=float((z - ref_z).abs().max()))
                del g
            except Exception as exc:                                    # noqa: BLE001
                row["folds"][s] = dict(error=f"{type(exc).__name__}: {str(exc)[:300]}")
        del g0
        rows.append(row)
        print(row, flush=True)
    with open(out_path, "w") as f:
        json.dump(dict(rows=rows, device=torch.cuda.get_device_name(), torch=torch.__version__,
                       note="diagnostic consumer what-if; random q/k/v, real recorded keep maps"), f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
