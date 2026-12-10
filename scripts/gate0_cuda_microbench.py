"""CUDA-graph microbench for Gate 0A value scoring and CTA skew."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import torch


def timed_graph(fn, warmup=2, repeats=8):
    fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    values = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(float(start.elapsed_time(end) * 1000.0))
    return statistics.median(values), max(values)


def bench_case(device, dim, length, skip, skew, rank=None, shortlist=None):
    dtype = torch.bfloat16
    q_heads, kv_heads, q_rows, tile = (32, 4, 32, 64) if dim == 128 else (256, 2, 32, 64)
    # One KV head group is sufficient to expose the operator costs. The
    # geometry columns retain the full model shape for interpretation.
    q = torch.randn((1, q_rows, dim), device=device, dtype=dtype)
    k = torch.randn((1, length, dim), device=device, dtype=dtype)
    v = torch.randn((1, length, dim), device=device, dtype=dtype)
    keep = max(tile, int(length * (1.0 - skip)) // tile * tile)
    indices = torch.arange(keep, device=device)
    if skew:
        counts = [max(tile, int(keep * f)) for f in (0.25, 0.5, 0.75, 1.0)]
        def sparse():
            result = q.new_zeros((1, q_rows, dim))
            for count in counts:
                kk, vv = k[:, :count], v[:, :count]
                result += torch.softmax(q @ kk.transpose(-1, -2) / dim ** .5, dim=-1) @ vv / len(counts)
            return result
        op = "sparse_unbalanced"
    else:
        def sparse():
            kk, vv = k.index_select(1, indices), v.index_select(1, indices)
            return torch.softmax(q @ kk.transpose(-1, -2) / dim ** .5, dim=-1) @ vv
        op = "sparse_balanced"
    def dense():
        return torch.softmax(q @ k.transpose(-1, -2) / dim ** .5, dim=-1) @ v
    if shortlist is not None:
        tiles = length // tile
        centroids = v[:, : tiles * tile].reshape(1, tiles, tile, dim).mean(2)
        scores = torch.ones((1, tiles), device=device)
        candidate = torch.topk(scores, min(shortlist * max(1, keep // tile), tiles), dim=-1).indices
        proj = torch.randn((dim, max(32, rank or dim)), device=device, dtype=torch.float32)
        def shortlist_op():
            selected = centroids.gather(1, candidate[..., None].expand(-1, -1, dim)).float()
            return (selected @ proj).square().sum(-1).mean()
        fn, op = shortlist_op, f"shortlist_{shortlist}B_r{rank or dim}"
    elif rank is not None:
        tiles = length // tile
        centroids = v[:, : tiles * tile].reshape(1, tiles, tile, dim).mean(2)
        ref = dense().mean(1, keepdim=True)
        proj = torch.randn((dim, rank), device=device, dtype=torch.float32) / rank ** .5
        def projected():
            return ((centroids.float() @ proj - ref.float() @ proj).square().sum(-1)).mean()
        fn, op = projected, f"centroid_r{rank}"
    else:
        fn = dense if skip == 0 else sparse
        op = "dense_full_d" if skip == 0 else op
    us, peak = timed_graph(fn)
    return dict(dim=dim, length=length, skip=skip, geometry_q_heads=q_heads,
                geometry_kv_heads=kv_heads, operator=op, rank="" if rank is None else rank,
                shortlist="" if shortlist is None else shortlist, latency_us=round(us, 3),
                max_latency_us=round(peak, 3), workspace_mb=round(torch.cuda.max_memory_allocated(device) / 2**20, 3),
                status="measured")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    args = p.parse_args()
    torch.cuda.init()
    device = torch.device("cuda")
    rows = []
    start = time.time()
    for dim in (128, 512):
        for length in (4096, 32768, 65536, 131072):
            for skip in (0.0, 0.5, 0.9, 0.95, 0.97):
                for skew in (False, True) if skip else (False,):
                    rows.append(bench_case(device, dim, length, skip, skew))
            for rank in (16, 32, 64):
                if rank <= dim:
                    rows.append(bench_case(device, dim, length, 0.9, False, rank=rank))
            for shortlist in (2, 4):
                rows.append(bench_case(device, dim, length, 0.9, False, rank=64, shortlist=shortlist))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    args.receipt.write_text(json.dumps({"status": "complete", "rows": len(rows), "elapsed_s": time.time() - start,
                                        "cuda_graph_capture_policy": "one capture per operator shape, replay-only timing",
                                        "raw_states_published": False}, indent=2) + "\n")


if __name__ == "__main__":
    main()
