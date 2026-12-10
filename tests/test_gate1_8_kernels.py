"""Gate 1.8 kernel parity, pool, batching, fused-combine and zero-recompile tests."""
import math

import pytest
import torch

from experiments import gate1_8_kernels as k8

CUDA = torch.cuda.is_available()
cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")


# ---------------------------------------------------------------- CPU references

def test_split_merge_reference_reconstructs_sparse_attention_with_bos():
    gen = torch.Generator().manual_seed(0)
    units, kv, rows, dim, length = 8, 2, 5, 16, 300
    q = torch.randn(units, rows, dim, generator=gen)
    k = torch.randn(kv, length, dim, generator=gen)
    v = torch.randn(kv, length, dim, generator=gen)
    tiles = k8.tile_count(length)
    keep = torch.rand(units, tiles, generator=gen) < .5
    keep[:, -1] = True
    keep[0, 0] = False
    keep[1, 0] = True
    scale = dim ** -.5
    ref = k8.dense_reference(q, k, v, scale, keep)
    group = units // kv
    # build per-split partitions by hand
    splits = 3
    parts, lses = [], []
    kk, vv = k.repeat_interleave(group, 0), v.repeat_interleave(group, 0)
    for s in range(splits):
        mask = torch.zeros(units, length, dtype=torch.bool)
        for u in range(units):
            kept = torch.nonzero(keep[u]).flatten().tolist()[s::splits]
            for t in kept:
                mask[u, t * 64:min(length, (t + 1) * 64)] = True
        logits = torch.einsum("urd,uld->url", q, kk) * scale
        logits = logits.masked_fill(~mask[:, None], -math.inf)
        lse = logits.logsumexp(-1)
        p = torch.where(torch.isfinite(lse)[..., None], (logits - lse.nan_to_num(neginf=0)[..., None]).exp(),
                        torch.zeros_like(logits))
        parts.append(torch.einsum("url,uld->urd", p, vv))
        lses.append(lse)
    got = k8.split_merge_reference(torch.stack(parts), torch.stack(lses), q, k[:, 0].repeat_interleave(group, 0),
                                   v[:, 0].repeat_interleave(group, 0), ~keep[:, 0], scale)
    assert (got - ref).abs().max() < 1e-5


def test_fold_pack_reference_round_robin_counts():
    keep = torch.zeros(3, 10, dtype=torch.bool)
    keep[0, [0, 2, 3, 7, 9]] = True
    keep[1, 9] = True
    cnt, lists = k8.fold_pack_reference(keep, 2)
    assert cnt.tolist() == [[3, 1, 0], [2, 0, 0]]
    assert lists[(0, 0)] == [0, 3, 9] and lists[(1, 0)] == [2, 7]


def test_llada_reference_matches_naive_tile_logsumexp():
    gen = torch.Generator().manual_seed(1)
    q = torch.randn(8, 32, 128, generator=gen)
    k = torch.randn(2, 200, 128, generator=gen)
    lm = k8.llada_discovery_reference(q, k, .1)
    assert lm.shape == (8, 4, 32)
    s = torch.einsum("hrd,hld->hrl", q, k.repeat_interleave(4, 0)) * .1
    assert torch.allclose(lm[:, 3], s[..., 192:200].logsumexp(-1), atol=1e-5)
    pool = torch.tensor([[3, 0], [1, 1]], dtype=torch.int32)
    lp = k8.llada_discovery_reference(q, k, .1, pool_idx=pool)
    assert torch.equal(lp[0, 0], lm[0, 3]) and torch.equal(lp[5, 1], lm[5, 1])


def test_dynamic_geometry_is_not_constexpr():
    for fn, names in ((k8._llada_gqa_discovery, ("L", "T", "M", "TPP", "QH", "QR", "KH", "KT", "SCALE")),
                      (k8._split_merge, ("S", "H", "R", "TILES", "SCALE")),
                      (k8._fold_pack, ("T", "S", "H", "W")),
                      (k8._dg_pool_discover, ("N", "L", "M"))):
        params = {p.name: p for p in fn.params}
        for name in names:
            assert not params[name].is_constexpr, (fn, name)
            assert params[name].do_not_specialize, (fn, name)


# ---------------------------------------------------------------- CUDA helpers

def _llada(length, seed, batch=1, contiguous=False):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    base = torch.randn(batch, 32, 16, 128, device="cuda", generator=gen).bfloat16()
    q = base.transpose(1, 2) if not contiguous else base.transpose(1, 2).contiguous()   # [B, 16, 32, 128]
    k = torch.randn(batch, 4, length, 128, device="cuda", generator=gen).bfloat16()
    v = torch.randn(batch, 4, length, 128, device="cuda", generator=gen).bfloat16()
    return q, k, v


class Compiles:
    def __enter__(self):
        import triton.runtime.jit as jit
        self.jit = jit
        self.old = jit.JITFunction._do_compile
        self.count = 0

        def counted(instance, *a, **kw):
            self.count += 1
            return self.old(instance, *a, **kw)
        jit.JITFunction._do_compile = counted
        return self

    def __exit__(self, *a):
        self.jit.JITFunction._do_compile = self.old


# ---------------------------------------------------------------- discovery

@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length", [3968, 4000, 33856, 33857, 131072])
def test_cuda_gqa_discovery_matches_fp32_and_legacy(length):
    from experiments.llada22_ruler4k_20261120 import kernels as legacy
    q, k, _ = _llada(length, length)
    scale = 128 ** -.5
    got = k8.llada_gqa_exact_discovery(q, k, scale)
    ref = k8.llada_discovery_reference(q[0], k[0], scale)
    assert got.shape == (16, k8.tile_count(length), 32)
    assert (got - ref).abs().max() < 1e-4
    old = legacy.summaries(q, k, None, scale, legacy.Workspace()).log_mass
    assert (got - old).abs().max() < 1e-5


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("tpp", [1, 3, 8])
def test_cuda_gqa_pool_and_group_subset_match_full(tpp):
    length = 20000
    q, k, _ = _llada(length, 5)
    scale = 128 ** -.5
    full = k8.llada_gqa_exact_discovery(q, k, scale, tpp=tpp)
    gen = torch.Generator(device="cuda").manual_seed(2)
    tiles = k8.tile_count(length)
    pool = torch.stack([torch.randperm(tiles, device="cuda", generator=gen)[:37] for _ in range(4)]).int()
    pool[:, -1] = tiles - 1
    got = k8.llada_gqa_exact_discovery(q, k, scale, pool_idx=pool.contiguous(), tpp=tpp)
    expect = full.gather(1, pool.long().repeat_interleave(4, 0)[..., None].expand(-1, -1, 32))
    assert torch.equal(got, expect)
    sub = torch.full_like(full, float("nan"))
    k8.llada_gqa_exact_discovery(q, k, scale, out=sub, groups=torch.tensor([3, 1], device="cuda",
                                                                           dtype=torch.int32), tpp=tpp)
    for g in (1, 3):
        assert torch.equal(sub[4 * g:4 * g + 4], full[4 * g:4 * g + 4])
    assert sub[0:4].isnan().all() and sub[8:12].isnan().all()


@cuda
@pytest.mark.cuda
def test_cuda_gqa_batched_heads_equal_per_request():
    q, k, _ = _llada(9000, 7, batch=4, contiguous=True)
    scale = 128 ** -.5
    got = k8.llada_gqa_exact_discovery(q.flatten(0, 1), k.flatten(0, 1), scale)
    for b in range(4):
        one = k8.llada_gqa_exact_discovery(q[b], k[b], scale)
        assert torch.equal(got[16 * b:16 * b + 16], one)


@cuda
@pytest.mark.cuda
def test_cuda_dg_pool_discovery_matches_grouped_full():
    from experiments.gate1_6_dg_gqa_discovery import dg_gqa_exact_discovery
    gen = torch.Generator(device="cuda").manual_seed(3)
    length, n = 5000, 256
    pages = -(-length // 32)
    cache = torch.randn(pages, 2, 32, 1024, device="cuda", generator=gen).bfloat16()
    table = torch.randperm(pages, device="cuda", generator=gen).int()
    q = (torch.randn(n, 16, 512, device="cuda", generator=gen) * 512 ** -.5).bfloat16()
    full = dg_gqa_exact_discovery(q, cache, table, length, 1.)
    tiles = k8.tile_count(length)
    pool = torch.stack([torch.randperm(tiles, device="cuda", generator=gen)[:20] for _ in range(2)]).int()
    got = k8.dg_pool_exact_discovery(q, cache, table, length, pool.contiguous(), 1.)
    idx = pool.long().repeat_interleave(16, 0)          # 8 heads x 2 Q128 blocks per KV head
    expect = full.gather(1, idx[..., None].expand(-1, -1, 128))
    assert torch.equal(got, expect)


# ---------------------------------------------------------------- packing and consumers

@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("splits,batch", [(1, 1), (2, 1), (4, 1), (8, 2)])
def test_cuda_fold_pack_matches_reference(splits, batch):
    gen = torch.Generator(device="cuda").manual_seed(splits)
    tiles = 1500
    keep = torch.rand(batch * 16, tiles, device="cuda", generator=gen) < .05
    keep[:, -1] = True
    keep[3, :] = False
    keep[3, -1] = True
    lists = k8.FoldLists(batch, 16, tiles, splits, "cuda")
    lists.pack(keep)
    cnt, ref = k8.fold_pack_reference(keep.cpu(), splits, batch)
    assert torch.equal(lists.cnt[..., 0].cpu(), cnt)
    for (copy, head), part in ref.items():
        assert lists.idx[copy, head, 0, :len(part)].tolist() == part


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length", [3968, 33856])
@pytest.mark.parametrize("splits", [1, 2, 4, 8])
def test_cuda_folded_sparse_fused_bos_matches_fp32_and_legacy(length, splits):
    from experiments.gate1_5b_jdtc_kernels import KVCache
    from experiments import gate1_7_dllm_kernels as g7
    from experiments.numerical_qk_reuse import v27_fa4
    q4, k4, v4 = _llada(length, length + splits)
    q, k, v = q4[0], k4[0], v4[0]
    tiles = k8.tile_count(length)
    gen = torch.Generator(device="cuda").manual_seed(11)
    keep = torch.rand(16, tiles, device="cuda", generator=gen) < min(.5, 40 / tiles)
    keep[:, -1] = True
    keep[::2, 0] = False
    keep[1::4, 0] = True
    scale = 128 ** -.5
    op = k8.FoldedSparse(16, tiles, splits, scale, "cuda")
    op.pack(keep)
    got = op(q, k, v).float().transpose(0, 1)                                  # [16, 32, 128]
    ref = k8.dense_reference(q, k, v, scale, keep)
    err = float((got - ref).abs().max())
    print(f"folded_sparse L={length} s={splits} max_abs_vs_fp32={err:.3e}")
    assert err < 1e-3                                                          # handoff criterion
    # legacy unsplit FA4 + Gate 1.7 BOS merge
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd
    lists = v27_fa4.block_sparse_tensors(keep[None, :, None])
    out, lse, *_ = _flash_attn_fwd(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                                   softmax_scale=scale, causal=False, block_sparse_tensors=lists, tile_mn=(128, 64),
                                   return_lse=True)
    work = g7.TailWorkspaceV2.allocate(q, 4, tiles)
    g7.no_tail(work)
    legacy = g7.bos_merge_v2(q, KVCache(k, v), keep, out[0].transpose(0, 1), lse[0], scale, work, tail=False)
    legacy_err = float((legacy.float() - ref).abs().max())
    print(f"legacy unsplit max_abs_vs_fp32={legacy_err:.3e} fold_vs_legacy={float((got - legacy.float()).abs().max()):.3e}")
    if splits == 1:                     # same partition: only the merge arithmetic differs (1 bf16 ulp)
        ulp = legacy.float().abs().clamp_min(2 ** -10) * 2 ** -7
        assert ((got - legacy.float()).abs() <= ulp + 1e-6).all()
    else:                               # bf16 partials are rounded before the merge (double rounding)
        assert err <= max(2 * legacy_err, 1e-3)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("splits", [1, 2, 4, 8, 16])
def test_cuda_split_dense_fused_matches_fp32(splits):
    length = 33856
    q4, k4, v4 = _llada(length, 3 + splits)
    q, k, v = q4[0], k4[0], v4[0]
    op = k8.SplitDenseFused(16, 4, length, splits, 128 ** -.5, "cuda")
    got = op(q, k, v).float().transpose(0, 1)
    ref = k8.dense_reference(q, k, v, 128 ** -.5)
    assert (got - ref).abs().max() < 1e-3


@cuda
@pytest.mark.cuda
def test_cuda_batched_consumers_equal_per_request():
    length, batch, splits = 9000, 4, 4
    q4, k4, v4 = _llada(length, 21, batch=batch, contiguous=True)
    tiles = k8.tile_count(length)
    gen = torch.Generator(device="cuda").manual_seed(4)
    keep = torch.rand(batch * 16, tiles, device="cuda", generator=gen) < .1
    keep[:, -1] = True
    scale = 128 ** -.5
    qf, kf, vf = q4.flatten(0, 1), k4.flatten(0, 1), v4.flatten(0, 1)
    sparse = k8.FoldedSparse(batch * 16, tiles, splits, scale, "cuda")
    sparse.pack(keep)
    got = sparse(qf, kf, vf).float().transpose(0, 1)
    dense = k8.SplitDenseFused(batch * 16, batch * 4, length, splits, scale, "cuda")
    gd = dense(qf, kf, vf).float().transpose(0, 1)
    for b in range(batch):
        sl = slice(16 * b, 16 * b + 16)
        assert (got[sl] - k8.dense_reference(q4[b], k4[b], v4[b], scale, keep[sl])).abs().max() < 2e-3
        assert (gd[sl] - k8.dense_reference(q4[b], k4[b], v4[b], scale)).abs().max() < 1e-3


@cuda
@pytest.mark.cuda
def test_cuda_zero_recompile_across_unseen_lengths_and_graph_capture():
    scale = 128 ** -.5

    def one(length, seed, splits):
        q4, k4, v4 = _llada(length, seed)
        q, k, v = q4[0], k4[0], v4[0]
        tiles = k8.tile_count(length)
        lm = k8.llada_gqa_exact_discovery(q, k, scale, tpp=4)
        pool = torch.arange(min(tiles, 24), device="cuda", dtype=torch.int32).repeat(4, 1).contiguous()
        k8.llada_gqa_exact_discovery(q, k, scale, pool_idx=pool, tpp=4)
        k8.llada_gqa_exact_discovery(q, k, scale, out=lm, groups=torch.tensor([2], device="cuda",
                                                                              dtype=torch.int32), tpp=4)
        keep = torch.zeros(16, tiles, device="cuda", dtype=torch.bool)
        keep[:, -1] = True
        keep[:, :3] = True
        keep[::3, 0] = False
        sparse = k8.FoldedSparse(16, tiles, splits, scale, "cuda")
        sparse.pack(keep)
        dense = k8.SplitDenseFused(16, 4, length, splits, scale, "cuda")
        out = sparse(q, k, v)
        dense(q, k, v)
        torch.cuda.synchronize()
        return q, k, v, sparse, dense, out

    one(5000, 1, 4)                                       # warm every kernel variant once
    with Compiles() as c:
        for length, splits in ((3968, 4), (12345, 2), (33857, 8), (65000, 4), (131072, 8)):
            q, k, v, sparse, dense, _ = one(length, length, splits)
    assert c.count == 0, f"{c.count} new Triton compilations on unseen lengths"
    graph = torch.cuda.CUDAGraph()
    with Compiles() as c:
        with torch.cuda.graph(graph):
            y = sparse(q, k, v)
            dense(q, k, v)
        graph.replay()
        torch.cuda.synchronize()
    assert c.count == 0
    assert y.isfinite().all()


# ---------------------------------------------------------------- multi-tile discovery and fused selection

@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("tpi,tpp", [(2, 2), (2, 8), (4, 4), (4, 16)])
@pytest.mark.parametrize("length", [3968, 33857])
def test_cuda_multi_tile_discovery_matches_single(tpi, tpp, length):
    q, k, _ = _llada(length, 7)
    scale = 128 ** -.5
    one = k8.llada_gqa_exact_discovery(q, k, scale, tpp=4)
    got = k8.llada_gqa_exact_discovery(q, k, scale, tpp=tpp, tpi=tpi)
    ref = k8.llada_discovery_reference(q[0], k[0], scale)
    assert (got - ref).abs().max() < 1e-4
    assert (got - one).abs().max() < 2e-5
    tiles = k8.tile_count(length)
    gen = torch.Generator(device="cuda").manual_seed(3)
    pool = torch.stack([torch.randperm(tiles, device="cuda", generator=gen)[:29] for _ in range(4)]).int()
    pooled = k8.llada_gqa_exact_discovery(q, k, scale, pool_idx=pool.contiguous(), tpp=tpp, tpi=tpi)
    expect = got.gather(1, pool.long().repeat_interleave(4, 0)[..., None].expand(-1, -1, 32))
    assert torch.equal(pooled, expect)


def _log_mass(units, tiles, rows, seed, device="cuda"):
    """Heavy-tailed log masses with a BOS-like sink, dead padded rows and a -inf padded tail."""
    gen = torch.Generator(device=device).manual_seed(seed)
    lm = torch.randn(units, tiles, rows, device=device, generator=gen) * 2.5
    hot = torch.randint(0, tiles, (units, 6), device=device, generator=gen)
    lm.scatter_add_(1, hot[..., None].expand(-1, -1, rows), torch.full((units, 6, rows), 6., device=device))
    lm[:, 0] += 4.
    lm[:, -1, rows - 3:] = -float("inf")
    if seed % 4 == 0:
        lm[seed % units, :, rows - 2:] = -float("inf")                # dead rows
    return lm.contiguous()


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("tiles", [62, 63, 529, 530, 1100, 2048, 2049])
def test_cuda_select_fused_wave_bit_identical_to_legacy(tiles):
    from experiments import gate1_7_dllm_kernels as g7
    units, rows = 16, 32
    mismatches = 0
    for seed in range(8):
        lm = _log_mass(units, tiles, rows, seed)
        must = range(tiles - 1, tiles)
        for eps, mult in ((0.875, 2), (0.5, 2), (0.25, 1.5), (0.125, 2), (0.0, 2)):
            B = max(1, round(tiles * 0.05))
            cap = min(tiles - 1, max(3, math.ceil(mult * B)))
            legacy = g7.wave_select_v2(lm, must, eps, cap, workspace=g7.WaveWorkspaceV2.allocate(lm, cap))
            got = k8.select_fused(lm, must, eps, cap, workspace=k8.SelectWorkspace(lm, cap))
            mismatches += int(not torch.equal(got, legacy))
    assert mismatches == 0


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("tiles", [62, 529, 2048])
def test_cuda_select_fused_exact_mass_matches_reference(tiles):
    units, rows = 16, 32
    for seed in range(4):
        lm = _log_mass(units, tiles, rows, 100 + seed)
        must = range(tiles - 1, tiles)
        for fixed in (1, 7, 26, 204):
            cap = min(tiles - 1, 300)
            got = k8.select_fused(lm, must, 0.0, cap, fixed=fixed, workspace=k8.SelectWorkspace(lm, cap))
            ref = k8.select_reference(lm, must, 0.0, min(cap, fixed), fixed=fixed)
            assert torch.equal(got, ref)
            assert (got.sum(1) == 1 + min(fixed, tiles - 1)).all()


@cuda
@pytest.mark.cuda
def test_cuda_select_fused_keeps_tile_order_scores_for_pool():
    """``workspace.scores`` stays in tile order (pool construction reads it)."""
    from experiments import gate1_7_dllm_kernels as g7
    lm = _log_mass(16, 529, 32, 7)
    must = range(528, 529)
    ww = g7.WaveWorkspaceV2.allocate(lm, 52)
    g7.wave_select_v2(lm, must, 0.125, 52, workspace=ww)
    sw = k8.SelectWorkspace(lm, 52)
    k8.select_fused(lm, must, 0.125, 52, workspace=sw)
    assert torch.equal(sw.scores, ww.scores)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length", [3968, 33857, 131072])
def test_cuda_exp2_discovery_matches_fp32_and_precise(length):
    q, k, _ = _llada(length, 9)
    scale = 128 ** -.5
    precise = k8.llada_gqa_exact_discovery(q, k, scale, tpp=8)
    got = k8.llada_gqa_exact_discovery(q, k, scale, tpp=8, fast=True)
    ref = k8.llada_discovery_reference(q[0], k[0], scale)
    err, dev = float((got - ref).abs().max()), float((got - precise).abs().max())
    print(f"exp2 discovery L={length} vs_fp32={err:.2e} vs_precise={dev:.2e}")
    assert err < 1e-4 and dev < 1e-5
    tiles = k8.tile_count(length)
    gen = torch.Generator(device="cuda").manual_seed(4)
    pool = torch.stack([torch.randperm(tiles, device="cuda", generator=gen)[:31] for _ in range(4)]).int()
    pooled = k8.llada_gqa_exact_discovery(q, k, scale, pool_idx=pool.contiguous(), tpp=4, fast=True)
    assert torch.equal(pooled, got.gather(1, pool.long().repeat_interleave(4, 0)[..., None].expand(-1, -1, 32)))
    sub = torch.full_like(got, float("nan"))
    k8.llada_gqa_exact_discovery(q, k, scale, out=sub, groups=torch.tensor([2], device="cuda", dtype=torch.int32),
                                 tpp=8, fast=True)
    assert torch.equal(sub[8:12], got[8:12])


@cuda
@pytest.mark.cuda
def test_cuda_exp2_discovery_and_fused_select_zero_recompile_unseen_lengths():
    scale = 128 ** -.5
    q, k, _ = _llada(40000, 10)
    for length in (3001, 33000):                       # warm both select paths (inline / sorted rank)
        lm = k8.llada_gqa_exact_discovery(q, k[:, :, :length], scale, tpp=8, fast=True)
        t = k8.tile_count(length)
        k8.select_fused(lm, range(t - 1, t), 0.25, 3, workspace=k8.SelectWorkspace(lm, 3))
    torch.cuda.synchronize()
    with Compiles() as counter:
        for length in (3100, 3500, 33100, 33500, 33777):
            lm = k8.llada_gqa_exact_discovery(q, k[:, :, :length], scale, tpp=8, fast=True)
            t = k8.tile_count(length)
            k8.select_fused(lm, range(t - 1, t), 0.25, 3, workspace=k8.SelectWorkspace(lm, 3))
        torch.cuda.synchronize()
    assert counter.count == 0


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("warps", [4, 8])
def test_cuda_select_fused_identity_by_warps(warps):
    """Receipt: Wave keep-map identity vs ``wave_select_v2`` at the frozen (8) and tested (4) warp counts."""
    from experiments import gate1_7_dllm_kernels as g7
    units, rows, mismatched_units, total_units = 16, 32, 0, 0
    for tiles in (529, 530, 1100, 2048):
        for seed in range(8):
            lm = _log_mass(units, tiles, rows, 200 + seed)
            must = range(tiles - 1, tiles)
            for eps, mult in ((0.875, 2), (0.5, 2), (0.125, 2), (0.25, 2)):
                B = max(1, round(tiles * 0.05))
                cap = min(tiles - 1, max(3, math.ceil(mult * B)))
                legacy = g7.wave_select_v2(lm, must, eps, cap, workspace=g7.WaveWorkspaceV2.allocate(lm, cap))
                got = k8.select_fused(lm, must, eps, cap, workspace=k8.SelectWorkspace(lm, cap), warps=warps)
                mismatched_units += int((got != legacy).any(1).sum())
                total_units += units
    print(f"select_fused warps={warps}: mismatched units {mismatched_units}/{total_units}")
    assert mismatched_units == 0
