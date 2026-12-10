"""Selector oracle, evaluation of the CUDA workspace, and paged QK parity."""
import os

import pytest
import torch

from experiments.gate1_6_wave_selector import WaveWorkspace, wave_clipped_select

LIVE_CUDA = os.environ.get("GATE16_LIVE_CUDA") == "1"
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not LIVE_CUDA, reason="CUDA qualification uses the private H100 lease"))]


def full_sort(log_mass, mandatory, eps, cap):
    total = log_mass.double().logsumexp(1, keepdim=True)
    live = total.isfinite()
    p = (log_mass.double() - total.masked_fill(~live, 0)).exp()
    result = torch.zeros(log_mass.shape[:2], dtype=torch.bool, device=log_mass.device)
    result[:, mandatory.start:mandatory.stop] = True
    for unit, (probs, keep) in enumerate(zip(p, result)):
        order = probs.amax(-1).masked_fill(keep, -1).argsort(descending=True, stable=True)
        retained = probs[keep].sum(0)
        for tile in order[:min(cap, len(keep) - len(mandatory))]:
            if (retained[live[unit, 0]] >= 1 - eps).all():
                break
            keep[tile] = True
            retained += probs[tile]
    return result


@pytest.mark.parametrize("device", DEVICES)
def test_zero_cap_and_mandatory_suffices(device):
    logs = torch.tensor([[[0., 0.], [1., 1.], [12., 14.]],
                         [[1., 1.], [5., 5.], [0., 0.]]], device=device)
    mandatory = range(2, 3)
    zero = wave_clipped_select(logs, mandatory, .01, 0)
    expected = torch.tensor([[False, False, True], [False, False, True]], device=device)
    assert torch.equal(zero, expected)
    expected[1, 1] = True
    assert torch.equal(wave_clipped_select(logs, mandatory, .01, 1), expected)
    assert torch.equal(wave_clipped_select(logs, mandatory, 1., 2), zero)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cap", [1, 17, 43, 200])
def test_topk_matches_stable_full_sort_on_padded_rows(device, cap):
    generator = torch.Generator().manual_seed(182)
    logs = torch.randn((4, 137, 39), generator=generator).to(device)
    logs[:, 2:5] = logs[:, 1:2]
    logs[1:, :, 17:] = -torch.inf
    logs[3] = -torch.inf
    mandatory = range(133, 137)
    for eps in (.24, .61, .92):
        result = wave_clipped_select(logs, mandatory, eps, cap)
        assert torch.equal(result, full_sort(logs, mandatory, eps, cap))
        assert ((result.sum(-1) - len(mandatory)) <= cap).all()
        assert result[:, mandatory.start:].all()
        assert torch.equal(result[1:3], wave_clipped_select(
            logs[1:3, :, :17].contiguous(), mandatory, eps, cap))


@pytest.mark.parametrize("device", DEVICES)
def test_cutoff_ties_use_logical_tile_order(device):
    logs = torch.zeros((1, 71, 3), device=device)
    result = wave_clipped_select(logs, range(70, 71), .01, 3)
    assert result.nonzero()[:, 1].tolist() == [0, 1, 2, 70]


@pytest.mark.skipif(not LIVE_CUDA, reason="CUDA qualification uses the private H100 lease")
@pytest.mark.parametrize("cap", [3, 128, 204, 408, 2044])
def test_cuda_selector_capture_allocations(cap):
    logs = torch.randn((32, 2048, 128), device="cuda")
    mandatory = range(2044, 2048)
    work = WaveWorkspace.allocate(logs, cap)
    select = lambda: wave_clipped_select(logs, mandatory, .8, cap, workspace=work)
    expected = select().clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        captured = select()
        after = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, expected)
    assert after == before


def paged_discovery_case(length, n):
    """Deterministic native interleaved KV storage with permuted pages."""
    generator = torch.Generator(device="cuda").manual_seed(8432)
    q = torch.randn((n, 16, 512), generator=generator, device="cuda").to(torch.bfloat16)
    q = (q * .5).contiguous()
    pages = (length + 31) // 32
    keys = torch.randn((pages, 32, 2, 512), generator=generator, device="cuda").to(torch.bfloat16) * .18
    cache = torch.empty((pages, 32, 2, 1024), device="cuda", dtype=torch.bfloat16)
    cache[..., :512].copy_(keys)
    table = torch.randperm(pages, device="cuda", dtype=torch.int32, generator=generator)
    return q, cache.transpose(1, 2), table


def fp32_log_mass(q, cache, table, length):
    n, heads, dim = q.shape
    query_blocks, tiles = (n + 127) // 128, (length + 63) // 64
    output = torch.full((heads * query_blocks, tiles, 128), -torch.inf, device=q.device)
    grouped = q.transpose(0, 1).reshape(2, -1, dim).float()
    for first in range(0, tiles, 32):
        stop = min(first + 32, tiles)
        positions = torch.arange(first * 64, stop * 64, device=q.device)
        page_ids = table[positions.clamp_max(length - 1) // 32]
        keys = cache[page_ids, :, positions % 32, :512].permute(1, 2, 0).float()
        dots = torch.bmm(grouped, keys).reshape(heads, n, stop - first, 64)
        dots.masked_fill_(positions.reshape(-1, 64) >= length, -torch.inf)
        block = dots.logsumexp(-1)
        block = torch.nn.functional.pad(block, (0, 0, 0, query_blocks * 128 - n), value=-torch.inf)
        output[:, first:stop].copy_(block.reshape(-1, 128, stop - first).transpose(1, 2))
    return output


@pytest.mark.skipif(not LIVE_CUDA, reason="CUDA qualification uses the private H100 lease")
@pytest.mark.parametrize("length,n", [(4096, 131), (46080, 256), (131072, 256),
                                      (4093, 129), (46077, 245), (131069, 257)])
def test_cuda_paged_discovery_parity(length, n):
    from experiments.diffusiongemma_longbench_20261117.kernels import statistics
    from experiments.gate1_6_dg_gqa_discovery import dg_gqa_exact_discovery

    torch.backends.cuda.matmul.allow_tf32 = False
    q, cache, table = paged_discovery_case(length, n)
    expected = fp32_log_mass(q, cache, table, length)
    legacy = statistics(q, cache, None, 1., rows=32, page_table=table, length=length).lm
    actual = dg_gqa_exact_discovery(q, cache, table, length)
    live = expected.isfinite()
    assert torch.equal(~live, actual.isneginf())
    assert torch.equal(~live, legacy.isneginf())
    for name, reference in (("fp32", expected), ("legacy", legacy)):
        error = (actual[live] - reference[live]).abs().max().item()
        print(f"length={length} q={n} reference={name} max_abs_err={error:.9g}")
        assert error < 1e-3
