"""Measure dense-reference and shortlist-reference refresh cycles on Hopper."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch

from experiments.gate1_bvsa_selectors import Selector, prefix_budget
from experiments.gate1_dg_vdir import paged_vdir_map
from experiments.gate1_llada_budget_runtime import CanvasPolicy, PolicySelection
from experiments.gate1_study1a import sha, write
from experiments.llada22_ruler4k_20261120 import kernels as llada
from scripts.gate0_full_layer_microbench import GEOMETRIES, LENGTHS, _load_fa4, _tensors
from scripts.llada_value_compile_gate import Gate


SELECTORS = {
    "dense_ref": Selector("bvsa_shortlist_2b", .3),
    "selfref": Selector("bvsa_shortlist_2b_selfref", .3),
    "mass_2b": Selector("exact_mass_2b"),
}


def measure(operation):
    with Gate() as gate:
        for _ in range(3):
            operation()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = operation()
        graph.replay()
        torch.cuda.synchronize()
        baseline = gate.snapshot()
        assert baseline["capture"] == 1
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        samples = []
        for _ in range(12):
            start.record()
            for _ in range(25):
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 40)
        replay_delta = {key: count - baseline[key] for key, count in gate.snapshot().items()}
    if any(replay_delta.values()) or not bool(result.isfinite().all()):
        raise ValueError("Unqualified operator replay")
    return round(statistics.median(samples), 3)


def llada_operations(q, k, v, budget, mandatory, fa4):
    policy = CanvasPolicy("alloc_head_p_tight")
    runtime = SimpleNamespace(reset=lambda: None, block=lambda s, e: None, block_start=k.shape[2] - 32)
    workspace = llada.Workspace()
    scale = q.shape[-1] ** -.5
    selections = {key: PolicySelection(runtime, selector, .95, llada, workspace, fa4, policy)
                  for key, selector in SELECTORS.items() if key != "mass_2b"}

    def select(key, audit):
        if key == "mass_2b":
            logs = llada.summaries(q, k, None, scale, workspace).log_mass
            return SELECTORS[key].select(logs, mandatory, budget, audit=audit)
        mask, _, dense, _ = selections[key].calculate(
            q, k, v, 0, scale, budget, event=lambda name, fn, *a, **kw: fn(*a, **kw), audit=audit,
        )
        assert dense == (key == "dense_ref")
        return mask

    def consume(mask):
        lists = fa4.block_sparse_tensors(mask[None, :, None])
        return lambda: fa4.sparse_lists(q, k, v, lists, scale)

    return select, consume, None


def paged_operations(q, k, v, budget, mandatory):
    from experiments.diffusiongemma_graphwalks_20261121.native_splits import native_global_splits
    from experiments.diffusiongemma_longbench_20261117 import kernels
    from experiments.diffusiongemma_longbench_20261117.runtime import Runtime

    heads, rows, dim = q.shape[1:]
    length, kv_heads = k.shape[2], k.shape[1]
    q = q[0].transpose(0, 1).contiguous()
    page = 32
    cache = torch.cat((k[0].transpose(0, 1), v[0].transpose(0, 1)), -1)
    cache = cache.reshape(-1, page, kv_heads, 2 * dim).transpose(1, 2)
    table = torch.arange(length // page, device=q.device, dtype=torch.int32)
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, rows], device=q.device, dtype=torch.int32),
        seq_lens=torch.tensor([length], device=q.device, dtype=torch.int32),
        block_table=table[None], max_query_len=rows, max_seq_len=length, max_num_splits=0,
        causal=torch.zeros(1, device=q.device, dtype=torch.int32),
    )
    splits = native_global_splits(SimpleNamespace(head_size=dim, num_heads=heads, num_kv_heads=kv_heads),
                                  q, metadata)
    runtime = SimpleNamespace(length=length, audit=False, workspaces={})
    runtime.workspace = Runtime.workspace.__get__(runtime)
    scale = 1.

    def select(key, audit):
        if key == "mass_2b":
            workspace = runtime.workspace(q, with_value=False, allocate_kv=False)
            logs = kernels.statistics(q, cache, None, scale, rows=32, buffers=workspace["stats"],
                                      page_table=table, length=length).lm
            return SELECTORS[key].select(logs, mandatory, budget, audit=audit)
        return paged_vdir_map(runtime, SELECTORS[key], q, cache, metadata, 5, scale,
                              budget, mandatory, splits, probability_quotas=True)

    def consume(mask):
        layout = kernels.fa4_layout(cache, table, length, kernels.make_lists(mask), rows, heads)
        flags = torch.zeros(layout[2].numel() - 1, device=q.device, dtype=torch.int32)
        return lambda: kernels.consume_paged_fa4(q, cache, layout, length, scale,
                                                 num_splits=splits, bidirectional_flags=flags)

    return select, consume, splits


def bench_case(name, length, fa4):
    geometry = GEOMETRIES[name]
    q, k, v = _tensors(geometry, length, "cuda")
    tiles, heads = length // 64, geometry["heads"]
    blocks = math.ceil(geometry["q_rows"] / 128)
    optional = tiles - (1 if name == "llada22_mini" else math.ceil(geometry["q_rows"] / 64))
    mandatory = range(optional, tiles)
    budget = prefix_budget(tiles, len(mandatory), .95)
    if name == "llada22_mini":
        select, consume, splits = llada_operations(q, k, v, budget, mandatory, fa4)
    else:
        select, consume, splits = paged_operations(q, k, v, budget, mandatory)
    result = dict(model=name, head_dim=geometry["dim"], length=length, refbench_optional_B=budget,
                  mandatory_tiles=len(mandatory), native_splits=splits, replay_captures=0, replay_compiles=0)
    for key in SELECTORS:
        mult = 2 if key == "mass_2b" else 1
        mask = select(key, True)
        assert bool(mask[:, optional:].all())
        assert ((mask.reshape(heads, blocks, tiles).sum((0, 2))) ==
                heads * (mult * budget + len(mandatory))).all()
        refresh = measure(lambda: consume(select(key, False))())
        held = measure(consume(mask))
        result.update({f"{key}_refresh_us": refresh, f"{key}_held_us": held,
                       f"{key}_r4_us": round(refresh + 3 * held, 3)})
    result["selfref_r4_amortizes_vs_mass_2b"] = result["selfref_r4_us"] <= result["mass_2b_r4_us"]
    return result


@torch.inference_mode()
def run(output):
    from experiments.gate0_diffusiongemma_runner import bind_runtime

    torch.manual_seed(1729)
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.get_device_capability() != (9, 0) or "H100" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected the reserved H100")
    output.mkdir(parents=True, exist_ok=False)
    binding = bind_runtime(output / "private/fa4_local_fix")
    fa4 = _load_fa4()
    rows = []
    for name in GEOMETRIES:
        for length in LENGTHS:
            rows.append(bench_case(name, length, fa4))
            print(f"{name} {length}: {len(rows)} geometries", flush=True)
    csv_path = output / "bvsa_microbench.csv"
    with csv_path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(output / "microbench_receipt.json", dict(
        status="complete", csv_sha256=sha(csv_path), source_sha256=sha(Path(__file__)),
        device=torch.cuda.get_device_name(), rows=len(rows), allocation="alloc_head_p_tight",
        fix_51994=int(binding["FIX_51994"]), fa4_local_fix=int(binding["FA4_LOCAL_FIX"]),
        replay_captures=0, replay_compiles=0,
        timing="CUDA-event median; refresh includes routing and consumption; held reuses precomputed lists",
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output.resolve())
