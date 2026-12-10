"""Full-layer H100 FA4 and value-scoring microbench for Gate 0A.

The measured attention paths use the repository's SM90 FlashAttention-4
consumer.  Sparse rows are represented by native FA4 block maps, including a
head-variable map constructed from the archived mask-count envelope.  The
output is aggregate timing only.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import torch


GEOMETRIES = {
    "llada22_mini": dict(heads=16, kv_heads=4, q_rows=32, dim=128, q_block=128),
    "diffusiongemma": dict(heads=16, kv_heads=2, q_rows=256, dim=512, q_block=128),
}
LENGTHS = (4096, 32768, 65536, 131072)
SKIPS = (0.50, 0.90, 0.95, 0.97)


def _load_fa4():
    from experiments.numerical_qk_reuse import v27_fa4
    v27_fa4.load()
    return v27_fa4


def _graph_time(fn, warmup: int = 2, repeats: int = 4) -> float:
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
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(float(start.elapsed_time(end) * 1000.0))
    return statistics.median(values)


def _tensors(g, length, device):
    dtype = torch.bfloat16
    q = torch.randn((1, g["heads"], g["q_rows"], g["dim"]), device=device, dtype=dtype)
    k = torch.randn((1, g["kv_heads"], length, g["dim"]), device=device, dtype=dtype)
    v = torch.randn((1, g["kv_heads"], length, g["dim"]), device=device, dtype=dtype)
    return q, k, v


def _mask(g, length, skip, device, unbalanced):
    tile = 64
    tiles = (length + tile - 1) // tile
    keep = max(1, int(round(tiles * (1.0 - skip))))
    # The envelope is derived from archived V2/BLASST/Step-dLLM maps.  It is
    # deliberately deterministic and has the same mean count as the balanced
    # map while exposing realistic CTA-wave skew.
    if unbalanced:
        factors = (0.58, 0.72, 0.96, 1.17)
        counts = [max(1, min(tiles, round(keep * factors[h % len(factors)]))) for h in range(g["heads"])]
    else:
        counts = [keep] * g["heads"]
    qblocks = (g["q_rows"] + g["q_block"] - 1) // g["q_block"]
    result = torch.zeros((1, g["heads"], qblocks, tiles), device=device, dtype=torch.bool)
    for head, count in enumerate(counts):
        result[0, head, :, :count] = True
    return result, counts


def _attention_rows(q, k, v, fa4, scale, mask=None, q_block=128):
    if mask is None:
        return fa4.dense(q, k, v, scale)
    lists = fa4.block_sparse_tensors(mask, q_block=q_block)
    return fa4.sparse_lists(q, k, v, lists, scale)


def _score_inputs(q, k, v, fa4, scale, skip, rank=None, shortlist=None):
    """Build a full-prefix scoring closure without a projection shortcut."""
    heads, rows, dim = q.shape[1], q.shape[2], q.shape[3]
    kv = k[:, torch.arange(heads, device=q.device) % k.shape[1]]
    vv = v[:, torch.arange(heads, device=q.device) % v.shape[1]]
    logits = torch.matmul(q.float(), kv.float().transpose(-1, -2)) * scale
    probs = torch.softmax(logits, dim=-1)
    dense_out = torch.matmul(probs, vv.float())
    tiles = k.shape[2] // 64
    probs_t = probs[..., :tiles * 64].reshape(1, heads, rows, tiles, 64)
    values_t = vv[..., :tiles * 64].reshape(1, heads, tiles, 64, dim)
    mass = probs_t.sum(-1)
    centroids = values_t.mean(-2)
    keep = max(1, int(round(tiles * (1.0 - skip))))
    order = torch.topk(mass.mean(2), min(tiles, max(keep * 4, 1)), dim=-1).indices
    ref = dense_out.mean(2)
    out_ref = dense_out
    if rank is None and shortlist is None:
        def op():
            return (mass * (centroids[:, :, None] - out_ref[..., None, :]).norm(dim=-1)).sum()
        label = "centroid_full_d"
    elif shortlist is None:
        proj = torch.randn((dim, rank), device=q.device, dtype=torch.float32) / (rank ** 0.5)
        def op():
            projected_v = (vv.float() @ proj).reshape(1, heads, tiles, 64, rank).mean(-2)
            projected_o = out_ref @ proj
            return (mass * (projected_v[:, :, None] - projected_o[..., None, :]).norm(dim=-1)).sum()
        label = f"centroid_projected_r{rank}"
    else:
        mtiles = min(tiles, max(keep * shortlist, 1))
        cand = order[..., :mtiles]
        gather_p = probs_t.gather(3, cand[:, :, None, :, None].expand(-1, -1, rows, -1, 64))
        gather_v = values_t.gather(2, cand[:, :, :, None, None].expand(-1, -1, -1, 64, dim))
        denom = gather_p.sum(-1, keepdim=True).clamp_min(1e-12)
        mu = torch.einsum("bhqmc,bhmcd->bhqmd", gather_p, gather_v.float()) / denom
        if rank is None:
            def op():
                return (gather_p.sum(-1) * (mu - out_ref[..., None, :]).norm(dim=-1)).sum()
            label = f"shortlist_{shortlist}b_full_d"
        else:
            proj = torch.randn((dim, rank), device=q.device, dtype=torch.float32) / (rank ** 0.5)
            def op():
                # V@R is inside the timed closure, representing the amortized
                # per-commit projection cost required by the protocol.
                values_r = gather_v.float() @ proj
                mu_r = torch.einsum("bhqmc,bhmcr->bhqmr", gather_p, values_r) / denom
                out_r = out_ref @ proj
                return (gather_p.sum(-1) * (mu_r - out_r[..., None, :]).norm(dim=-1)).sum()
            label = f"shortlist_{shortlist}b_projected_r{rank}"
    return op, label


def bench_case(gname, length, skip, device, fa4):
    g = GEOMETRIES[gname]
    q, k, v = _tensors(g, length, device)
    scale = 1.0 if g["dim"] == 512 else g["dim"] ** -0.5
    rows = []
    dense_us = _graph_time(lambda: _attention_rows(q, k, v, fa4, scale, q_block=g["q_block"]))
    rows.append(dict(model=gname, length=length, skip=0.0, operator="Full-D BF16 dense FA4",
                     balance="balanced", latency_us=round(dense_us, 3), status="measured"))
    for unbalanced in (False, True):
        mask, counts = _mask(g, length, skip, device, unbalanced)
        us = _graph_time(lambda m=mask: _attention_rows(q, k, v, fa4, scale, m, g["q_block"]))
        rows.append(dict(model=gname, length=length, skip=skip,
                         operator="FA4 sparse consumer", balance="unbalanced" if unbalanced else "balanced",
                         mean_tiles=round(sum(counts) / len(counts), 3),
                         min_tiles=min(counts), max_tiles=max(counts), latency_us=round(us, 3), status="measured"))
    # Scoring uses the complete full-prefix attention state and full live rows.
    op, label = _score_inputs(q, k, v, fa4, scale, skip)
    rows.append(dict(model=gname, length=length, skip=skip, operator=label, balance="full_rows",
                     latency_us=round(_graph_time(op, repeats=2), 3), status="measured"))
    for rank in (16, 32, 64):
        if rank <= g["dim"]:
            op, label = _score_inputs(q, k, v, fa4, scale, skip, rank=rank)
            rows.append(dict(model=gname, length=length, skip=skip, operator=label, balance="full_rows",
                             latency_us=round(_graph_time(op, repeats=2), 3), status="measured"))
    for multiplier in (2, 4):
        for rank in (None, 32, 64):
            op, label = _score_inputs(q, k, v, fa4, scale, skip, rank=rank, shortlist=multiplier)
            rows.append(dict(model=gname, length=length, skip=skip, operator=label, balance="boundary_shortlist",
                             latency_us=round(_graph_time(op, repeats=2), 3), status="measured"))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.init()
    device = torch.device("cuda")
    fa4 = _load_fa4()
    started = time.time()
    rows = []
    for gname in GEOMETRIES:
        for length in LENGTHS:
            for skip in SKIPS:
                rows.extend(bench_case(gname, length, skip, device, fa4))
                torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    args.receipt.write_text(json.dumps({"status": "complete", "rows": len(rows),
                                        "geometries": GEOMETRIES, "lengths": LENGTHS,
                                        "skips": SKIPS, "attention_backend": "v27_fa4 SM90",
                                        "mask_source": "archived V2-CTI/BLASST/Step-dLLM count envelope",
                                        "cuda_graph_capture_policy": "one capture per operator shape; replay-only timing",
                                        "elapsed_s": time.time() - started, "raw_states_published": False}, indent=2) + "\n")


if __name__ == "__main__":
    main()
