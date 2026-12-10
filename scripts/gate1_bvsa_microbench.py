"""Graph replay timings for the Gate 1 selectors and matched native SM90 consumers."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.gate1_bvsa_kernels import shortlist_omission
from experiments.gate1_bvsa_selectors import Selector, centroid_norms, pack_norms
from scripts.gate0_centroid_gemm import replay_us
from scripts.gate0_full_layer_microbench import GEOMETRIES, LENGTHS, _load_fa4, _tensors
from scripts.llada_value_compile_gate import Gate


def calibrated_counts(log_mass, budget):
    """Exact pooled quota with a normalized post-softmax rank marginal."""
    mass = (log_mass - log_mass.logsumexp(1, keepdim=True)).exp().mean(-1)
    ranked = mass.sort(descending=True, dim=-1, stable=True).values
    heads, tiles = ranked.shape
    floor, cap = max(1, budget // 2), min(tiles, 2 * budget)
    residual = ranked[:, floor:cap]
    slots = heads * (budget - floor)
    order = residual.flatten().argsort(descending=True, stable=True)[:slots]
    return torch.bincount(order // residual.shape[1], minlength=heads) + floor


def bench_case(name, length, fa4):
    from experiments.diffusiongemma_graphwalks_20261121.native_splits import native_global_splits
    from experiments.diffusiongemma_longbench_20261117 import kernels as dg
    from experiments.llada22_ruler4k_20261120 import kernels as llada
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

    geometry = GEOMETRIES[name]
    h, hk, nq, dim = (geometry[k] for k in ("heads", "kv_heads", "q_rows", "dim"))
    paged = dim == 512
    q, k, v = _tensors(geometry, length, "cuda")
    kv = k[0].transpose(0, 1)
    vv = v[0].transpose(0, 1)
    q_native = q[0].transpose(0, 1).contiguous()
    qblocks, tiles = math.ceil(nq / 128), length // 64
    scale = 1.0 if paged else dim ** -0.5
    budget = round(.05 * tiles)
    mandatory = range(tiles - 1, tiles)
    k_source, v_source = kv, vv
    paging = {}
    splits = None
    if paged:
        ps = 32
        # Match the native interleaved layout. Page positions stay logical.
        page_kv = torch.cat((kv, vv), -1).reshape(-1, ps, hk, 2 * dim)
        cache = page_kv.transpose(1, 2)
        table = torch.arange(length // ps, device=q.device, dtype=torch.int32)
        k_source, v_source = cache[..., :dim], cache[..., dim:]
        paging = dict(page_table=table, length=length)
        cuq = torch.tensor([0, nq], dtype=torch.int32, device=q.device)
        seq_lens = torch.tensor([length], dtype=torch.int32, device=q.device)
        flags = torch.zeros(1, dtype=torch.int32, device=q.device)
        splits = native_global_splits(
            SimpleNamespace(head_size=dim, num_heads=h, num_kv_heads=hk), q,
            SimpleNamespace(max_query_len=nq, max_seq_len=length, query_start_loc=cuq, max_num_splits=0),
        )

        def dense():
            return _flash_attn_fwd(
                q_native, page_kv[..., :dim], page_kv[..., dim:],
                cu_seqlens_q=cuq, seqused_k=seq_lens, max_seqlen_q=nq, max_seqlen_k=length,
                page_table=table[None], softmax_scale=scale, causal=True, dynamic_causal=flags,
                pack_gqa=True, num_splits=splits,
            )[0]

        def discover():
            return dg.statistics(q_native, cache, None, scale, rows=32, **paging).lm

        def consumer(mask):
            layout = dg.fa4_layout(cache, table, length, dg.make_lists(mask), nq, h)
            flags = torch.zeros(layout[2].numel() - 1, dtype=torch.int32, device=q.device)
            return lambda: dg.consume_paged_fa4(
                q_native, cache, layout, length, scale, num_splits=splits, bidirectional_flags=flags,
            )
    else:
        workspace = llada.Workspace()

        def dense():
            return fa4.dense_plain(q, k, v, scale)[0]

        def discover():
            return llada.summaries(q, k, None, scale, workspace).log_mass

        def consumer(mask):
            lists = fa4.block_sparse_tensors(mask.reshape(1, h, qblocks, tiles))
            return lambda: fa4.sparse_lists(q, k, v, lists, scale)

    logs, reference = discover(), dense()
    norms = pack_norms(centroid_norms(vv), h, nq, tiles)
    uniform = torch.full((h,), budget, device=q.device, dtype=torch.long)
    # Deterministic, asymmetric post-softmax tails averaged across query blocks.
    head_logs = logs.reshape(h, qblocks, tiles, -1).transpose(1, 2).flatten(2)
    bounded = calibrated_counts(head_logs, budget)
    unbounded = torch.tensor([4 * budget - 3, 1, 1, 1] * (h // 4), device=q.device)
    assert bounded.sum().item() == unbounded.sum().item() == h * budget
    assert bounded.min().item() >= max(1, budget // 2) and bounded.max().item() <= 2 * budget
    assert unbounded.min().item() >= 1 and unbounded.max().item() <= 4 * budget
    # Use the same per-unit key order for all held controls. Sorted lists and
    # layouts are bound before capture, as during native held steps.
    order = logs.amax(-1).argsort(descending=True).argsort()
    rows = []

    def measure(label, operation, counts=None):
        with Gate() as gate:
            latency = replay_us(operation)
        if gate.capture != 1:
            raise RuntimeError("Expected one graph capture outside replay timing")
        retained = counts.tolist() if counts is not None else []
        rows.append(dict(
            model=name, head_dim=dim, length=length, target_skip=.95, optional_B=budget,
            operator=label, latency_us=round(latency, 3), native_splits=splits,
            retained_tiles_per_head=json.dumps(retained) if retained else "",
            mean_tiles=sum(retained) / len(retained) if retained else None,
            min_tiles=min(retained) if retained else None, max_tiles=max(retained) if retained else None,
            realized_skip=1 - sum(retained) / (len(retained) * tiles) if retained else None,
            captures_before_replay=gate.capture,
        ))

    measure("dense_fa4", dense, torch.full_like(uniform, tiles))
    for label, counts in (("sparse_uniform_b", uniform), ("sparse_uniform_2b", 2 * uniform),
                          ("sparse_bounded_head", bounded), ("sparse_unbounded_head", unbounded)):
        mask = order < counts.repeat_interleave(qblocks)[:, None]
        assert torch.equal(mask.sum(-1), counts.repeat_interleave(qblocks))
        measure(label, consumer(mask), counts)
    measure("tile_log_mass_discovery", discover)
    measure("val_norm_mass", lambda: Selector("val_norm_mass").select(logs, mandatory, budget, norms=norms))

    def omission(indices, log_total):
        return shortlist_omission(q_native, k_source, v_source, reference, indices, logs, log_total,
                                  scale, **paging)

    measure("bvsa_shortlist_2b", lambda: Selector("bvsa_shortlist_2b").select(
        logs, mandatory, budget, omission=omission,
    ))
    return rows


def main(output):
    from experiments.gate0_diffusiongemma_runner import bind_runtime

    if torch.cuda.get_device_capability() != (9, 0) or "H100" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected the reserved H100")
    binding = bind_runtime(output / "private/fa4_local_fix")
    fa4 = _load_fa4()
    path = output / "bvsa_microbench.csv"
    if path.exists():
        raise FileExistsError(path)
    torch.manual_seed(1729)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for name in GEOMETRIES:
        for length in LENGTHS:
            rows.extend(bench_case(name, length, fa4))
            print(f"{name} {length}: {len(rows)} timings", flush=True)
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "microbench_receipt.json").open("x") as stream:
        json.dump(dict(
            status="complete", rows=len(rows), torch=torch.__version__, device=torch.cuda.get_device_name(),
            csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            fix_51994=int(binding["FIX_51994"]), fa4_local_fix=int(binding["FA4_LOCAL_FIX"]),
            fa4_sha256=hashlib.sha256(Path(binding["flash_fwd_sm90_file"]).read_bytes()).hexdigest(),
            selector_timing="cached log mass, value centroid norms and dense reference are prepared before capture",
            work_accounting="dense FA4 reference and tile log-mass discovery are timed in separate rows",
            head_geometry="bounded quotas from synthetic post-softmax mass; unbounded quotas are synthetic",
            timing="CUDA-event median of graph replay batches; one separate untimed capture per row",
        ), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output.resolve())
