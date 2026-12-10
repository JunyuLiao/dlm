"""Gate 1.7: split-KV dense FA4 for the LLaDA flat layout.

FA4's SM90 ``num_splits`` is inert for the batched dense LLaDA call (bitwise-identical
outputs and flat time over splits 1..32; ``llada_dense_split_probe.json``). Two exact
split-KV dense variants for a fair baseline:

* ``varlen``: the same FA4 kernel through its varlen entry (``cu_seqlens``), where
  ``num_splits`` partitions the KV range (as DiffusionGemma's paged dense path does);
* ``fold``: KV split into ``s`` contiguous chunks addressed as ``s`` varlen sequences of
  the unmodified cache (zero-copy), the 32 query rows replicated per chunk, then an
  exact LSE merge.

``python -m experiments.gate1_7_split_dense OUT.json`` runs a correctness + eager timing probe.
"""
import json
import statistics
import sys

import torch


class SplitDense:
    """Exact dense attention for q [1,H,R,D], k/v [1,hk,L,D] (LLaDA layout) with split-KV."""

    def __init__(self, q, k, v, scale, splits, mode):
        from experiments.numerical_qk_reuse import v27_fa4
        self.fwd = v27_fa4.load()
        self.scale, self.splits, self.mode = scale, splits, mode
        _, self.h, self.r, self.d = q.shape
        self.hk, self.length = k.shape[1], k.shape[2]
        dev = q.device
        # [L, hk, D] strided views of the cache (no copy)
        self.k = k[0].transpose(0, 1)
        self.v = v[0].transpose(0, 1)
        if mode == "varlen":
            self.cuq = torch.tensor([0, self.r], device=dev, dtype=torch.int32)
            self.cuk = torch.tensor([0, self.length], device=dev, dtype=torch.int32)
        else:
            chunk = -(-self.length // splits)
            chunk = -(-chunk // 128) * 128
            bounds = [min(i * chunk, self.length) for i in range(splits + 1)]
            self.pieces = sum(1 for i in range(splits) if bounds[i + 1] > bounds[i])
            self.cuk = torch.tensor(bounds[:self.pieces + 1], device=dev, dtype=torch.int32)
            self.cuq = torch.arange(self.pieces + 1, device=dev, dtype=torch.int32) * self.r
            self.max_k = max(bounds[i + 1] - bounds[i] for i in range(self.pieces))
            self.qrep = torch.empty(self.pieces, self.r, self.h, self.d, device=dev, dtype=q.dtype)

    def __call__(self, q):
        qs = q[0].transpose(0, 1)                                  # [R, H, D]
        if self.mode == "varlen":
            return self.fwd(qs, self.k, self.v, cu_seqlens_q=self.cuq, cu_seqlens_k=self.cuk, max_seqlen_q=self.r,
                            max_seqlen_k=self.length, softmax_scale=self.scale, causal=False,
                            num_splits=self.splits)[0]
        self.qrep.copy_(qs.expand(self.pieces, -1, -1, -1))
        out, lse, *_ = self.fwd(self.qrep.view(-1, self.h, self.d), self.k, self.v, cu_seqlens_q=self.cuq,
                                cu_seqlens_k=self.cuk, max_seqlen_q=self.r, max_seqlen_k=self.max_k,
                                softmax_scale=self.scale, causal=False, return_lse=True, num_splits=1)
        lse = lse.view(self.h, self.pieces, self.r)                # [H, S, R]
        m = lse.amax(1, keepdim=True)
        w = torch.exp(lse - m)                                     # [H, S, R]
        w = w / w.sum(1, keepdim=True)
        out = out.view(self.pieces, self.r, self.h, self.d).float()
        return torch.einsum("hsr,srhd->rhd", w, out).to(q.dtype)


def main(path):
    from experiments.numerical_qk_reuse import v27_fa4
    rows = []
    for length in (4160, 33856, 131072):
        gen = torch.Generator(device="cuda").manual_seed(length)
        q = torch.randn(1, 16, 32, 128, device="cuda", generator=gen).bfloat16()
        k = torch.randn(1, 4, length, 128, device="cuda", generator=gen).bfloat16()
        v = torch.randn(1, 4, length, 128, device="cuda", generator=gen).bfloat16()
        scale = 128 ** -.5
        ref = v27_fa4.dense_plain(q, k, v, scale).float()          # [1, R, H, D]
        exact = torch.softmax(scale * torch.einsum("hrd,htd->hrt", q[0].float(),
                                                   k[0].float().repeat_interleave(4, 0)), -1)
        exact = torch.einsum("hrt,htd->rhd", exact, v[0].float().repeat_interleave(4, 0))
        cases = [("plain", 1, lambda: v27_fa4.dense_plain(q, k, v, scale))]
        for mode in ("varlen", "fold"):
            for s in (1, 2, 4, 8, 16, 32):
                op = SplitDense(q, k, v, scale, s, mode)
                cases.append((mode, s, lambda op=op: op(q)))
        for mode, s, run in cases:
            try:
                out = run().float().reshape(32, 16, 128)
                torch.cuda.synchronize()
                times = []
                for _ in range(40):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(); run(); b.record(); b.synchronize()
                    times.append(a.elapsed_time(b) * 1000)
                rows.append(dict(length=length, mode=mode, splits=s, median_us=statistics.median(times),
                                 max_abs_vs_fp32=float((out - exact).abs().max()),
                                 max_abs_vs_plain=float((out - ref.reshape(32, 16, 128)).abs().max())))
            except Exception as exc:                                # noqa: BLE001
                rows.append(dict(length=length, mode=mode, splits=s, error=f"{type(exc).__name__}: {str(exc)[:300]}"))
            print(rows[-1], flush=True)
    with open(path, "w") as f:
        json.dump(dict(rows=rows, device=torch.cuda.get_device_name(), torch=torch.__version__), f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1])
