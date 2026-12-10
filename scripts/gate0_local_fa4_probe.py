"""Measure the patched FA4 bidirectional LOCAL window on full DiffusionGemma geometry."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser(); p.add_argument("--output", type=Path, required=True); args = p.parse_args()
    from experiments.gate0_diffusiongemma_runner import bind_runtime
    build = Path("results/gate0_baseline_defect_20261123/cache/fa4_local_fix")
    binding = bind_runtime(build)
    from experiments.numerical_qk_reuse import v27_fa4
    device = torch.device("cuda")
    rows = []
    for length in (44739, 89624):
        q = torch.randn((1, 16, 256, 512), device=device, dtype=torch.bfloat16)
        k = torch.randn((1, 2, length, 512), device=device, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        tiles = (length + 63) // 64
        keep = torch.zeros((1, 16, 2, tiles), device=device, dtype=torch.bool)
        query_start = length - 256
        for block in range(2):
            low = max(0, query_start + block * 128 - 1023) // 64
            high = min(length, query_start + (block + 1) * 128 + 1023)
            keep[:, :, block, low:(high + 63) // 64] = True
        lists = v27_fa4.block_sparse_tensors(keep, q_block=128)
        def op():
            return v27_fa4.sparse_lists(q, k, v, lists, 1.0)
        op(); torch.cuda.synchronize()
        for _ in range(2): op()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): op()
        times=[]; start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
        for _ in range(8):
            start.record(); graph.replay(); end.record(); end.synchronize(); times.append(start.elapsed_time(end))
        rows.append(dict(length=length, q_rows=256, heads=16, kv_heads=2, window=1023,
                         local_layer_ms=statistics.median(times), local_step_25_layer_ms=statistics.median(times)*25,
                         status="measured"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader();writer.writerows(rows)
    (args.output.with_suffix(".json")).write_text(json.dumps({"status":"complete","binding":binding,"rows":rows},indent=2)+"\n")


if __name__ == "__main__": main()
