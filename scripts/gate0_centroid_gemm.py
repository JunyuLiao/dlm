"""Replay-only H100 timing of centroid scoring with warm committed caches."""

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import torch

from scripts.gate0_full_layer_microbench import GEOMETRIES, LENGTHS


def centroid_score(output, centroids, centroid_norm, mass):
    kwargs = {"out_dtype": torch.float32} if output.is_cuda else {}
    dot = torch.bmm(output, centroids.transpose(1, 2), **kwargs).float()
    output_norm = output.float().square().sum(-1, keepdim=True)
    distance = (centroid_norm[:, None] + output_norm - 2 * dot).clamp_min(0).sqrt()
    return (mass * distance).amax(dim=1)


def replay_us(operation, repeats=12, batch=25):
    for _ in range(3):
        operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = operation()
    graph.replay()
    torch.cuda.synchronize()
    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        start.record()
        for _ in range(batch):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / batch)
    if not result.isfinite().all():
        raise ValueError("nonfinite scoring result")
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1729)
    torch.backends.cuda.matmul.allow_tf32 = False
    options = {"device": "cuda", "dtype": torch.bfloat16}
    rows = []
    for model, geometry in GEOMETRIES.items():
        heads, kv_heads = geometry["heads"], geometry["kv_heads"]
        q_rows, dim = geometry["q_rows"], geometry["dim"]
        for length in LENGTHS:
            output = torch.randn(heads, q_rows, dim, **options)
            centroids = torch.randn(kv_heads, length // 64, dim, **options) / 8
            mass = torch.rand(heads, q_rows, length // 64, device="cuda")
            mass /= mass.sum(-1, keepdim=True)
            for rank in (dim, 16, 32, 64):
                projection = None if rank == dim else (
                    torch.randn(dim, rank, **options) / rank**0.5)
                cache = centroids if projection is None else centroids @ projection
                cache = cache.repeat_interleave(heads // kv_heads, 0)
                norm = cache.float().square().sum(-1)

                def score():
                    query = output if projection is None else output @ projection
                    return centroid_score(query, cache, norm, mass)

                rows.append(dict(model=model, heads=heads, kv_heads=kv_heads, q_rows=q_rows,
                                 head_dim=dim, keys=length, rank=rank, projected=projection is not None,
                                 latency_us=replay_us(score), cached_centroid_bytes=cache.nbytes))
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with args.output.with_suffix(".json").open("x") as stream:
        json.dump(dict(status="complete", rows=len(rows), device=torch.cuda.get_device_name(),
                       torch=torch.__version__, graph_capture_excluded=True,
                       source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       csv_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                       dtypes="BF16 operands and projection, FP32 centroid norms and dot output",
                       cache_scope="committed centroids and their norms prepared before replay",
                       timed="O @ R if projected, dot products, distance and worst-row mass score"), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
