"""CPU reference and live CUDA tests for the Gate 1.5B operator."""
import os

import pytest
import torch

from experiments.gate1_5_tail_comp import Partition, bos_partition, merge, tail_summary, tile_summary
from experiments.gate1_5b_jdtc_kernels import (
    EnvelopeWorkspace, KVCache, TailWorkspace, TileMetadata, bf16_envelope_discovery,
    bf16_tail_summary, fused_drift_bos_merge, update_tile_metadata,
)
from experiments.gate1_bvsa_selectors import Selector

CUDA = pytest.mark.skipif(os.environ.get("JDTC_LIVE_CUDA") != "1",
                          reason="Live parity runs under the private H100 lease")


def reference_metadata(k, v):
    length = k.shape[1]
    valid = torch.arange(64 * ((length + 63) // 64), device=k.device).view(-1, 64) < length
    valid[0, 0] = False
    k_tiles, v_tiles = (torch.nn.functional.pad(x, (0, 0, 0, (-length) % 64)).unflatten(1, (-1, 64))
                        for x in (k, v))
    key, value, _ = tile_summary(k_tiles, v_tiles, valid)
    low = k_tiles.masked_fill(~valid[..., None], torch.inf).amin(-2)
    high = k_tiles.masked_fill(~valid[..., None], -torch.inf).amax(-2)
    return key, value, valid.sum(-1), low, high


def case(dim, device):
    generator = torch.Generator(device=device).manual_seed(4761 + dim)
    rand = lambda *shape: torch.randn(shape, device=device, generator=generator)
    scale = dim ** -.5 if dim == 128 else 1.
    q = (rand(4, 133, dim) * (.23 if dim == 512 else 1.)).to(torch.bfloat16)
    held = (q.float() + .11 * rand(*q.shape)).to(torch.bfloat16)
    k = (rand(2, 203, dim) * (.24 if dim == 512 else .75)).to(torch.bfloat16)
    v = (rand(2, 203, dim) * .45).to(torch.bfloat16)
    u = (rand(*q.shape) * .45).to(torch.bfloat16)
    lse = 3 + rand(*q.shape[:2]) * .24
    return q, held, k, v, u, lse, scale


def partitions(q, held, k, v, keep, scale, drift):
    key, value, count, *_ = reference_metadata(k, v)
    grouped_keys = key.repeat_interleave(q.shape[0] // k.shape[0], 0)
    grouped_values = value.repeat_interleave(q.shape[0] // v.shape[0], 0)
    logits = (q.float() @ grouped_keys.mT) * scale + count.log()
    keep_rows = keep.view(q.shape[0], -1, keep.shape[-1]).repeat_interleave(128, 1)[:, :q.shape[1]]
    summary = tail_summary(logits, grouped_keys, grouped_values, ~keep_rows)
    tail = summary.at(held.float(), q.float(), scale) if drift else Partition(summary.log_z, summary.value)
    bos = bos_partition(held, k[:, :1].repeat_interleave(q.shape[0] // k.shape[0], 0),
                        v[:, :1].repeat_interleave(q.shape[0] // v.shape[0], 0), scale,
                        ~keep_rows[..., 0])
    return summary, merge(tail, bos)[0]


def support(device, bos_omitted, empty):
    keep = torch.tensor([not bos_omitted, False, True, empty], device=device).repeat(8, 1)
    if empty:
        keep[:, 1] = True
    return keep


def check_error(actual, expected, *, max_error=.005, median_error=.0005):
    assert actual.isfinite().all()
    error = (actual.float() - expected.float()).abs()
    metrics = error.max().item(), error.median().item()
    print(f"parity max={metrics[0]:.8f} median={metrics[1]:.8f}")
    assert metrics[0] < max_error and metrics[1] < median_error, metrics


@pytest.mark.parametrize("dim", [128, 512])
def test_cpu_reference_bos_and_empty(dim):
    q, held, k, v, u, lse, scale = case(dim, "cpu")
    assert reference_metadata(k, v)[2].tolist() == [63, 64, 64, 11]
    full = support("cpu", False, True)
    _, tail = partitions(q, held, k, v, full, scale, True)
    assert torch.equal(merge(Partition(lse, u), tail)[0].value, u.float())
    bos_only = torch.zeros(8, 1, device=q.device, dtype=torch.bool)
    _, tail = partitions(q, held, k[:, :1], v[:, :1], bos_only, scale, True)
    torch.testing.assert_close(tail.value, v[:, :1].repeat_interleave(2, 0).float().expand_as(q))
    keep = support("cpu", False, False)
    _, drift = partitions(q, held, k, v, keep, scale, True)
    _, static = partitions(q, held, k, v, keep, scale, False)
    assert (drift.log_z - static.log_z).abs().max() > .01


def test_cpu_exact_selectors_use_raw_budget():
    logits = torch.arange(16).float().reshape(1, 16, 1).expand(2, 16, 3)
    for name, expected in (("exact_mass_b", 5), ("exact_mass_2b", 8)):
        keep = Selector(name).select(logits, range(14, 16), 3, audit=True)
        assert keep[:, 14:].all()
        assert keep.sum(-1).tolist() == [expected, expected]


def make_cache(k, v, paged):
    if not paged:
        return KVCache(k, v)
    def pages(x):
        return torch.nn.functional.pad(x, (0, 0, 0, 21)).transpose(0, 1).reshape(7, 32, 2, -1).flip(0)
    return KVCache(pages(k), pages(v), torch.arange(6, -1, -1, device=k.device, dtype=torch.int32))


@CUDA
@pytest.mark.parametrize("dim", [128, 512])
@pytest.mark.parametrize("bos_omitted,empty", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("drift", [True, False])
def test_cuda_tail_and_fused_merge(dim, bos_omitted, empty, drift):
    q, held, k, v, u, lse, scale = case(dim, "cuda")
    if bos_omitted and empty:
        k, v = k[:, :1], v[:, :1]
        cache = KVCache(k, v)
        tiles = TileMetadata.allocate(cache, 1)
        update_tile_metadata(cache, tiles, length=1)
        keep = torch.zeros(8, 1, device=q.device, dtype=torch.bool)
    else:
        cache = make_cache(k, v, paged=dim == 512)
        tiles = TileMetadata.allocate(cache, 4)
        update_tile_metadata(cache, tiles, length=k.shape[1], stop=2)
        update_tile_metadata(cache, tiles, length=k.shape[1], first=2)
        keep = support("cuda", bos_omitted, empty)
    work = TailWorkspace.allocate(q, 2, tiles.count.numel())
    bf16_tail_summary(q, tiles, keep, scale, work, drift=drift)
    result = fused_drift_bos_merge(held, cache, keep, u, lse, scale, work, drift=drift)
    ref, tail = partitions(q, held, k, v, keep, scale, drift)
    if empty:
        assert torch.isneginf(work.log_z).all()
        assert torch.count_nonzero(work.mean_v) == 0
        if not bos_omitted:
            assert torch.equal(result, u)
    else:
        check_error(work.log_z, ref.log_z)
        check_error(work.mean_v, ref.value)
        if drift:
            check_error(work.mean_k, ref.key)
    check_error(result, merge(Partition(lse, u), tail)[0].value)


@CUDA
@pytest.mark.parametrize("dim", [128, 512])
def test_cuda_metadata_and_envelope(dim):
    q, _, k, v, _, _, scale = case(dim, "cuda")
    cache = make_cache(k, v, paged=dim == 512)
    tiles = TileMetadata.allocate(cache, 4, envelope=True)
    update_tile_metadata(cache, tiles, length=k.shape[1])
    key, value, count, low, high = reference_metadata(k, v)
    check_error(tiles.key, key)
    check_error(tiles.value, value)
    assert torch.equal(tiles.count, count)
    assert torch.equal(tiles.low, low)
    assert torch.equal(tiles.high, high)
    workspace = EnvelopeWorkspace.allocate(q, 2, 4, budget=2)
    result = bf16_envelope_discovery(q, cache, tiles, range(2, 3), 2, scale, workspace)
    query = q.float()
    logits = (query.clamp_min(0) @ high.float().repeat_interleave(2, 0).mT +
              query.clamp_max(0) @ low.float().repeat_interleave(2, 0).mT) * scale
    exact_bos = (query @ k[:, :1].float().repeat_interleave(2, 0).mT) * scale
    logits[..., :1] = torch.maximum(logits[..., :1], exact_bos)
    logits[..., 2] = -torch.inf
    expected = torch.stack((logits[:, :128].amax(1), logits[:, 128:].amax(1)), dim=1).flatten(0, 1)
    finite = expected.isfinite()
    torch.testing.assert_close(workspace.scores[finite], expected[finite])
    assert torch.isneginf(workspace.scores[:, 2]).all()
    assert result[:, 2].all()
    assert (result.sum(-1) == 3).all()
    assert torch.equal(result, torch.zeros_like(result).scatter_(1, expected.topk(2).indices, True)
                       | (torch.arange(4, device=q.device) == 2))


@CUDA
def test_cuda_tail_summary_capture_allocates_no_workspace():
    q, _, k, v, _, _, scale = case(512, "cuda")
    cache = make_cache(k, v, paged=True)
    tiles = TileMetadata.allocate(cache, 4)
    update_tile_metadata(cache, tiles, length=k.shape[1])
    keep = support("cuda", True, False)
    workspace = TailWorkspace.allocate(q, 2, 4)
    for _ in range(3):
        bf16_tail_summary(q, tiles, keep, scale, workspace)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        # Capture uses a different cuBLAS workspace pool. Warm its handle
        # once, then check that repeating the operator makes no allocations.
        bf16_tail_summary(q, tiles, keep, scale, workspace)
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        bf16_tail_summary(q, tiles, keep, scale, workspace)
        after = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert before == after
