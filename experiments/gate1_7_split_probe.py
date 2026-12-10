"""Gate 1.7 Stage 1 diagnostic: does FA4 SM90 split-KV engage for the LLaDA dense layout?

Times dense FA4 (eager, CUDA events, median of 50) on random bf16 tensors in the LLaDA
layout q [1,16,32,128], KV heads 4, for num_splits in {1,2,4,8,16} with pack_gqa on/off,
records the FA4 forward config and output deviation vs num_splits=1. Writes one JSON.
"""
import json
import statistics
import sys

import torch


def main(out_path):
    from experiments.numerical_qk_reuse import v27_fa4
    fwd = v27_fa4.load()
    from vllm.vllm_flash_attn.cute import interface as itf
    rows = []
    for length in (4096, 33856, 131072):
        gen = torch.Generator(device="cuda").manual_seed(length)
        q = torch.randn(1, 32, 16, 128, device="cuda", generator=gen).bfloat16()
        k = torch.randn(1, length, 4, 128, device="cuda", generator=gen).bfloat16()
        v = torch.randn(1, length, 4, 128, device="cuda", generator=gen).bfloat16()
        ref = None
        for pack in (None, False):
            for splits in (1, 2, 4, 8, 16, 32):
                run = lambda: fwd(q, k, v, softmax_scale=128 ** -.5, causal=False, pack_gqa=pack, num_splits=splits)[0]
                out = run()
                torch.cuda.synchronize()
                if ref is None:
                    ref = out.float().clone()
                times = []
                for _ in range(50):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(); run(); b.record(); b.synchronize()
                    times.append(a.elapsed_time(b) * 1000)
                cfg = itf._get_fwd_config(arch=90, head_dim=128, head_dim_v=128, max_seqlen_q=32, max_seqlen_k=length,
                                          num_head_kv=4, qhead_per_kvhead=4, pack_gqa=pack is not False,
                                          batch_size=1, causal=False, local=False, window_size_left=None,
                                          window_size_right=None, num_splits=splits, device=q.device)
                rows.append(dict(length=length, pack_gqa=pack, num_splits=splits, median_us=statistics.median(times),
                                 min_us=min(times), cfg_splits=cfg.num_splits, tile_m=cfg.m_block_size,
                                 tile_n=cfg.n_block_size, max_abs_dev_vs_s1=float((out.float() - ref).abs().max())))
                print(rows[-1], flush=True)
    with open(out_path, "w") as f:
        json.dump(dict(rows=rows, torch=torch.__version__, device=torch.cuda.get_device_name()), f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1])
