"""Gate 1.9 kernel tests: residual-mass budget rule (R1) references and the Wave equivalence, coarse-to-fine
pool kernels, Direction B dense-with-summary, CUDA parity, zero recompiles on unseen lengths, graph capture.

Run on CPU with the pinned interpreter for the kernel bodies:
``TRITON_INTERPRET=1 python -m pytest -q tests/test_gate1_9_kernels.py -m "not cuda"``.
"""
import math
import os

import pytest
import torch

from experiments import gate1_9_kernels as k9

CUDA = torch.cuda.is_available()
cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")
INTERP = os.environ.get("TRITON_INTERPRET") == "1"
interp = pytest.mark.skipif(not INTERP, reason="TRITON_INTERPRET=1 required for CPU kernel execution")


def _lm(units, width, rows, seed, sharp=3.0, dead_rows=0):
    gen = torch.Generator().manual_seed(seed)
    lm = torch.randn(units, width, rows, generator=gen) * sharp
    if dead_rows:
        lm[:, :, -dead_rows:] = -math.inf
    return lm.contiguous()


def brute_r1(lm, mand_cols, cap, total, units_per_batch):
    """Definition-level R1: residuals per unit and global top-``total`` by (value, lower rank, lower unit)."""
    units, width, rows = lm.shape
    keep = torch.zeros(units, width, dtype=torch.bool)
    keep[:, mand_cols.start:mand_cols.stop] = True
    for b in range(units // units_per_batch):
        cands = []
        for u in range(b * units_per_batch, (b + 1) * units_per_batch):
            x = lm[u].double()
            tot = x.logsumexp(0)
            live = torch.isfinite(tot)
            p = torch.where(live, (x - tot.masked_fill(~live, 0)).exp(), torch.zeros_like(x))
            mand = p[mand_cols.start:mand_cols.stop].sum(0)
            key = p.float().amax(-1)
            opt = [c for c in range(width) if not (mand_cols.start <= c < mand_cols.stop)]
            opt.sort(key=lambda c: (-float(key[c]), c))
            cum = torch.zeros(rows, dtype=torch.float64)
            for r, c in enumerate(opt[:cap]):
                res = (1 - mand - cum)[live].max().item() if live.any() else 0.
                cands.append((max(res, 0.), -r, -(u - b * units_per_batch), u, c))
                cum = cum + p[c]
        cands.sort(key=lambda t: (torch.tensor(t[0], dtype=torch.float32).item(), t[1], t[2]), reverse=True)
        for t in cands[:total]:
            keep[t[3], t[4]] = True
    return keep


# ---------------------------------------------------------------- CPU references

@pytest.mark.parametrize("seed", range(6))
def test_residual_reference_matches_definition(seed):
    units, width, rows = 8, 23, 6
    lm = _lm(units, width, rows, seed)
    mand = range(width - 1, width)
    for cap, total in ((3, 5), (6, 17), (22, 200), (4, 0)):
        got = k9.residual_reference(lm, mand, cap, total, tiles=width, mandatory_tiles=mand)
        ref = brute_r1(lm, mand, cap, total, units)
        assert torch.equal(got, ref), (cap, total)
        n_opt = int(got[:, :width - 1].sum())
        assert n_opt == min(total, units * cap)


@pytest.mark.parametrize("seed", range(4))
def test_r1_equals_wave_with_an_exact_per_layer_threshold(seed):
    """Top-K residuals == Wave with epsilon* = the K-th residual (prefix closed per unit)."""
    from experiments import gate1_7_dllm_kernels as g7
    units, width, rows = 16, 40, 8
    lm = _lm(units, width, rows, seed, sharp=2.0)
    mand = range(width - 1, width)
    cap = 6
    ids, res = k9.residual_scores_reference(lm, mand, cap)
    for total in (5, 16, 33, 60):
        keep = k9.residual_reference(lm, mand, cap, total, tiles=width, mandatory_tiles=mand)
        flat = res.flatten().sort(descending=True).values
        lo, hi = float(flat[total]), float(flat[total - 1])
        if hi - lo < 1e-4:                               # avoid FP32-vs-FP64 rounding at the boundary
            continue
        eps = (lo + hi) / 2
        wave = g7.cpu_wave_select(lm, mand, eps, cap)
        assert torch.equal(keep, wave), total


def test_residual_reference_batches_are_independent():
    units, width, rows = 12, 17, 4
    lm = _lm(units, width, rows, 3)
    mand = range(width - 1, width)
    both = k9.residual_reference(lm, mand, 4, 9, tiles=width, mandatory_tiles=mand, batch=2)
    a = k9.residual_reference(lm[:6].contiguous(), mand, 4, 9, tiles=width, mandatory_tiles=mand)
    b = k9.residual_reference(lm[6:].contiguous(), mand, 4, 9, tiles=width, mandatory_tiles=mand)
    assert torch.equal(both, torch.cat((a, b)))


def test_residual_reference_fixed_is_exact_mass_top_keys():
    from experiments import gate1_8_kernels as k8
    units, width, rows = 8, 30, 5
    lm = _lm(units, width, rows, 9)
    mand = range(width - 1, width)
    got = k9.residual_reference(lm, mand, 5, 0, tiles=width, mandatory_tiles=mand, fixed=3)
    ref = k8.select_reference(lm, mand, 0., 5, fixed=3)
    assert torch.equal(got, ref)


def test_bos_subtract_moves_token0_mass_into_mandatory():
    gen = torch.Generator().manual_seed(4)
    units, kv, rows, dim, length = 8, 2, 4, 16, 64 * 9 + 10
    q = torch.randn(units, rows, dim, generator=gen)
    k = torch.randn(kv, length, dim, generator=gen)
    k[:, 0] *= 0.0
    k[:, 0] += q.mean((0, 1)) * 4                     # strong BOS sink
    scale = dim ** -.5
    from experiments import gate1_8_kernels as k8
    lm = k8.llada_discovery_reference(q, k, scale)
    tiles = lm.shape[1]
    mand = range(tiles - 1, tiles)
    ids0, res0 = k9.residual_scores_reference(lm, mand, 4)
    l0 = scale * (q * k[:, 0].repeat_interleave(units // kv, 0)[:, None]).sum(-1)
    ids1, res1 = k9.residual_scores_reference(lm, mand, 4, bos_logit=l0)
    # residuals with BOS in the mandatory mass are never larger
    assert (res1[:, 0] <= res0[:, 0] + 1e-6).all()
    # tile 0's key drops (BOS removed), so tile 0 ranks no higher than before
    pos0 = [(ids0[u] == 0).nonzero().flatten().tolist() for u in range(units)]
    pos1 = [(ids1[u] == 0).nonzero().flatten().tolist() for u in range(units)]
    for a, b in zip(pos0, pos1):
        if a and b:
            assert b[0] >= a[0]
    keep = k9.residual_reference(lm, mand, 4, 10, tiles=tiles, mandatory_tiles=mand, bos=True, q=q, k=k,
                                 scale=scale, units_per_kv=units // kv)
    assert int(keep[:, :-1].sum()) == 10


def test_summary_and_topm_references():
    gen = torch.Generator().manual_seed(1)
    k = torch.randn(2, 64 * 5 + 7, 8, generator=gen)
    for mode in ("mean", "maxnorm", "stride"):
        s = k9.summary_reference(k, 8, mode)
        assert s.shape == (2, 6 * 8, 8)
    s = k9.summary_reference(k, 8, "stride")
    assert torch.equal(s[:, 1], k[:, 8])
    score = torch.tensor([[0.5, 2., 2., -1., 7.], [-3., -2., -1., -4., 0.]])
    pool = k9.topm_reference(score, 4, 2)
    assert pool.tolist() == [[1, 2, 4], [2, 1, 4]]


# ---------------------------------------------------------------- interpreter (kernel bodies on CPU)

@interp
@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("bos", [False, True])
def test_interp_residual_select_matches_reference(pooled, bos):
    gen = torch.Generator().manual_seed(7)
    batch, heads, kv, rows, dim = 2, 8, 2, 32, 16
    units = batch * heads
    length = 64 * 12 + 5
    tiles = k9.tile_count(length)
    q = torch.randn(units, rows, dim, generator=gen)
    k = torch.randn(batch * kv, length, dim, generator=gen)
    from experiments import gate1_8_kernels as k8
    lm_full = k8.llada_discovery_reference(q, k, dim ** -.5)
    if pooled:
        m = 6
        pool = torch.stack([torch.randperm(tiles - 1, generator=gen)[:m] for _ in range(batch * kv)])
        pool = torch.cat((pool, torch.full((batch * kv, 1), tiles - 1)), 1).int().contiguous()
        lm = lm_full.gather(1, pool.long().repeat_interleave(heads // kv, 0)[..., None].expand(-1, -1, rows))
        lm = lm.contiguous()
        cols = range(m, m + 1)
    else:
        pool, lm, cols = None, lm_full.contiguous(), range(tiles - 1, tiles)
    kw = dict(tiles=tiles, mandatory_tiles=range(tiles - 1, tiles), batch=batch, pool_idx=pool,
              units_per_group=heads // kv, bos=bos, q=q, k=k, scale=dim ** -.5, units_per_kv=heads // kv)
    for cap, total, fixed in ((4, 11, None), (5, 0, None), (3, 100, None), (4, 0, 2)):
        got = k9.residual_select(lm, cols, cap, total, fixed=fixed, **kw)
        ref = k9.residual_reference(lm, cols, min(cap, lm.shape[1] - 1), total, fixed=fixed, **kw)
        assert torch.equal(got, ref), (cap, total, fixed)


@interp
@pytest.mark.parametrize("mode", ["mean", "maxnorm", "stride"])
def test_interp_build_summaries(mode):
    gen = torch.Generator().manual_seed(2)
    k = torch.randn(2, 64 * 4 + 9, 16, generator=gen).to(torch.bfloat16)
    out = torch.zeros(2, 5 * 8, 16, dtype=torch.bfloat16)
    k9.build_summaries(k, out, first_tile=1, tiles=4, S=8, mode=mode)
    ref = k9.summary_reference(k, 8, mode).to(torch.bfloat16)
    if mode == "mean":                                    # FP32 summation order: 1 BF16 ulp
        assert (out[:, 8:].float() - ref[:, 8:].float()).abs().max() < 1e-2
    else:
        assert torch.equal(out[:, 8:], ref[:, 8:])
    assert (out[:, :8] == 0).all()


@interp
def test_interp_coarse_scores_and_topm():
    gen = torch.Generator().manual_seed(5)
    length = 64 * 20 + 13
    m0 = length // 64
    # FP32 inputs: the Triton 3.7.1 CPU interpreter mis-evaluates BF16 tl.dot (BF16/FP8 parity runs on CUDA)
    q = torch.randn(16, 32, 128, generator=gen)
    k = torch.randn(4, length, 128, generator=gen)
    scale = 128 ** -.5
    # full-key copy with unit channel scales (the FP8 copy is checked on CUDA: the CPU interpreter
    # does not model float8 loads)
    cs = torch.ones(4, 128)
    out = torch.full((4, m0 + 3), -1.)
    k9.coarse_scores(q, k, k, scale, m0, out=out, S=64, mode="amax", probe=8, chan_scale=cs, tpp=8)
    ref = k9.coarse_reference(q, k, k, scale, m0, S=64, mode="amax", probe=8, chan_scale=cs)
    assert (out[:, :m0] - ref).abs().max() < 2e-2
    summ = k9.summary_reference(k, 8, "stride")
    out2 = torch.zeros(4, m0)
    k9.coarse_scores(q, k, summ, scale, m0, out=out2, S=8, mode="lse", probe=8, tpp=8, tpi=2)
    ref2 = k9.coarse_reference(q, k, summ, scale, m0, S=8, mode="lse", probe=8)
    assert (out2 - ref2).abs().max() < 2e-2
    pool = torch.zeros(4, 7, dtype=torch.int32)
    k9.topm_pool(ref, m0, 6, out=pool)
    assert torch.equal(pool, k9.topm_reference(ref, m0, 6))
    tiles = k9.tile_count(length)
    rows = torch.zeros(4, 32, tiles + 2)
    k9.coarse_scores(q, k, k, scale, m0, out=rows, S=64, mode="amax", probe=8, chan_scale=cs, tpp=8, rowout=True)
    rref = k9.coarse_rows_reference(q, k, scale, m0, S=64, mode="amax", probe=8, chan_scale=cs, k=k)
    assert rref.shape[-1] == tiles
    assert (rows[..., :tiles] - rref).abs().max() < 2e-2
    tm = torch.zeros(4, tiles + 2, 32).transpose(1, 2)        # tile-major buffer
    k9.coarse_scores(q, k, k, scale, m0, out=tm, S=64, mode="amax", probe=8, chan_scale=cs, tpp=8, rowout=True)
    assert (tm[..., :tiles] - rref).abs().max() < 2e-2
    pool3 = torch.zeros(4, 9, dtype=torch.int32)
    k9.topm_rownorm(tm, m0, 8, tiles=tiles, out=pool3)
    pool2 = torch.zeros(4, 9, dtype=torch.int32)
    k9.topm_rownorm(rref, m0, 8, tiles=tiles, out=pool2)
    assert torch.equal(pool2, pool3)
    assert torch.equal(pool2, k9.topm_reference(k9.rownorm_reference(rref, m0, tiles), m0, 8, tile_order=True))


# ---------------------------------------------------------------- CUDA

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


def _llada(length, seed, batch=1):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(16 * batch, 32, 128, device="cuda", generator=gen).bfloat16()
    k = torch.randn(4 * batch, length, 128, device="cuda", generator=gen).bfloat16()
    v = torch.randn(4 * batch, length, 128, device="cuda", generator=gen).bfloat16()
    return q, k, v


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length", [3968, 33857, 131072])
@pytest.mark.parametrize("bos", [False, True])
def test_cuda_residual_select_full_matches_reference(length, bos):
    from experiments import gate1_8_kernels as k8
    q, k, _ = _llada(length, length)
    scale = 128 ** -.5
    lm = k8.llada_gqa_exact_discovery(q, k, scale, tpp=8, fast=True)
    tiles = lm.shape[1]
    mand = range(tiles - 1, tiles)
    budget = max(1, math.ceil(tiles * 0.05) - 1)
    cap = min(tiles - 1, max(3, 2 * budget))
    kw = dict(tiles=tiles, mandatory_tiles=mand, bos=bos, q=q, k=k, scale=scale)
    got = k9.residual_select(lm, mand, cap, 16 * budget, **kw)
    ref = k9.residual_reference(lm.cpu(), mand, cap, 16 * budget, tiles=tiles, mandatory_tiles=mand, bos=bos,
                                q=q.cpu(), k=k.cpu(), scale=scale)
    diff = (got.cpu() != ref).sum().item()
    assert diff <= 2, diff                                # FP32 exp vs FP64 reference at exact ties only
    assert int(got[:, :-1].sum()) == 16 * budget
    em = k9.residual_select(lm, mand, cap, 0, fixed=budget, **kw)
    assert torch.equal(em.sum(1).cpu(), torch.full((16,), budget + 1))


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length", [33857, 131072])
@pytest.mark.parametrize("batch", [1, 4])
def test_cuda_coarse_pool_pipeline_matches_reference(length, batch):
    from experiments import gate1_8_kernels as k8
    q, k, _ = _llada(length, 3 + length, batch)
    scale = 128 ** -.5
    tiles = k9.tile_count(length)
    m0 = tiles - 1
    k8_, cs = k9.fp8_keys(k[:, :, :64 * m0] if k.dim() == 4 else k[:, :64 * m0])
    score = torch.empty(4 * batch, m0, device="cuda")
    k9.coarse_scores(q, k, k8_, scale, m0, out=score, S=64, mode="amax", probe=8, chan_scale=cs)
    ref = k9.coarse_reference(q.float().cpu().bfloat16(), k.cpu(), k8_.cpu(), scale, m0, probe=8,
                              chan_scale=cs.cpu())
    assert (score.cpu() - ref).abs().max() < 2e-2
    size = 4 * max(1, math.ceil(tiles * 0.05) - 1)
    pool = torch.empty(4 * batch, size + 1, device="cuda", dtype=torch.int32)
    k9.topm_pool(score, m0, size, out=pool)
    assert torch.equal(pool.cpu(), k9.topm_reference(score.cpu(), m0, size))
    rows = torch.empty(4 * batch, 32, tiles, device="cuda")
    k9.coarse_scores(q, k, k8_, scale, m0, out=rows, S=64, mode="amax", probe=8, chan_scale=cs, rowout=True)
    kf = k.flatten(0, 1) if k.dim() == 4 else k
    rref = k9.coarse_rows_reference(q.cpu(), k8_.cpu(), scale, m0, probe=8, chan_scale=cs.cpu(), k=kf.cpu())
    assert (rows.cpu() - rref).abs().max() < 2e-2
    k9.topm_rownorm(rows, m0, size, tiles=tiles, out=pool)
    assert torch.equal(pool.cpu(), k9.topm_reference(k9.rownorm_reference(rows.cpu(), m0, tiles), m0, size,
                                                     tile_order=True))
    lm = k8.llada_gqa_exact_discovery(q, k, scale, pool_idx=pool, tpp=4, fast=True)
    full = k8.llada_gqa_exact_discovery(q, k, scale, tpp=8, fast=True)
    gathered = full.gather(1, pool.long().repeat_interleave(4, 0)[..., None].expand(-1, -1, 32))
    assert torch.equal(lm, gathered)
    keep = k9.residual_select(lm, range(size, size + 1), 2 * size // 4, 16 * (size // 4), tiles=tiles,
                              mandatory_tiles=range(m0, tiles), batch=batch, pool_idx=pool)
    assert torch.equal(keep[:, :m0].sum().cpu(), torch.tensor(batch * 16 * (size // 4)))


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length", [3968, 33857])
def test_cuda_dense_summary_matches_fp32_and_discovery(length):
    from experiments import gate1_8_kernels as k8
    q, k, v = _llada(length, 11)
    scale = 128 ** -.5
    for splits in (1, 8, 32):
        op = k9.DenseSummary(16, length, splits, scale, "cuda")
        y = op(q, k, v)                                   # [R, U, D]
        ref = k8.dense_reference(q, k, v, scale).transpose(0, 1)
        assert (y.float() - ref).abs().max() < 2e-2
        lm = k8.llada_discovery_reference(q, k, scale)
        assert (op.lm - lm).abs().max() < 1e-3


@cuda
@pytest.mark.cuda
def test_cuda_gate19_zero_recompile_unseen_lengths_and_graph_capture():
    from experiments import gate1_8_kernels as k8
    scale = 128 ** -.5
    qa, ka, va = _llada(36000, 21)

    def run(length):
        q, k, v = qa, ka[:, :length], va[:, :length]
        tiles = k9.tile_count(length)
        m0 = tiles - 1
        k8_, cs = k9.fp8_keys(k[:, :64 * m0])
        summ = torch.empty(4, m0 * 8, 128, device="cuda", dtype=torch.bfloat16)
        k9.build_summaries(k, summ, first_tile=0, tiles=m0, S=8, mode="stride")
        score = torch.empty(4, m0, device="cuda")
        k9.coarse_scores(q, k, k8_, scale, m0, out=score, S=64, mode="amax", probe=8, chan_scale=cs)
        k9.coarse_scores(q, k, summ, scale, m0, out=score, S=8, mode="lse", probe=8, tpi=2)
        size = min(m0, 32)
        pool = torch.empty(4, size + 1, device="cuda", dtype=torch.int32)
        k9.topm_pool(score, m0, size, out=pool)
        rows = torch.empty(4, 32, tiles, device="cuda")
        k9.coarse_scores(q, k, k8_, scale, m0, out=rows, S=64, mode="amax", probe=8, chan_scale=cs, rowout=True)
        k9.topm_rownorm(rows, m0, size, tiles=tiles, out=pool)
        lm = k8.llada_gqa_exact_discovery(q, k, scale, pool_idx=pool, tpp=4, fast=True)
        k9.residual_select(lm, range(size, size + 1), 6, 40, tiles=tiles, mandatory_tiles=range(m0, tiles),
                           pool_idx=pool, bos=True, q=q, k=k, scale=scale)
        full = k8.llada_gqa_exact_discovery(q, k, scale, tpp=8, fast=True)
        k9.residual_select(full, range(m0, tiles), 6, 40, tiles=tiles, mandatory_tiles=range(m0, tiles))
        k9.DenseSummary(16, length, 8, scale, "cuda")(q, k, v)
        torch.cuda.synchronize()

    for length in (3001, 33000):                          # warm the pow2 buckets
        run(length)
    with Compiles() as c:
        for length in (3100, 3500, 33100, 33500, 33777):
            run(length)
    assert c.count == 0, f"{c.count} recompiles on unseen lengths"
    # graph capture of the full coarse-to-fine refresh
    length = 33500
    q, k = qa, ka[:, :length]
    tiles = k9.tile_count(length)
    m0 = tiles - 1
    k8_, cs = k9.fp8_keys(k[:, :64 * m0])
    rows = torch.empty(4, 32, tiles, device="cuda")
    scratch = torch.empty(4 * 1024, device="cuda", dtype=torch.int64)
    size = 32
    pool = torch.empty(4, size + 1, device="cuda", dtype=torch.int32)
    lmp = torch.empty(16, size + 1, 32, device="cuda")
    work = k9.ResidualWorkspace(16, size + 1, 32, 6, tiles, "cuda")
    lists = k8.FoldLists(1, 16, tiles, 4, "cuda")

    def refresh():
        k9.coarse_scores(q, k, k8_, scale, m0, out=rows, S=64, mode="amax", probe=8, chan_scale=cs, rowout=True)
        k9.topm_rownorm(rows, m0, size, tiles=tiles, out=pool, scratch=scratch)
        k8.llada_gqa_exact_discovery(q, k, scale, pool_idx=pool, out=lmp, tpp=4, fast=True)
        keep = k9.residual_select(lmp, range(size, size + 1), 6, 40, tiles=tiles, mandatory_tiles=range(m0, tiles),
                                  pool_idx=pool, workspace=work)
        return lists.pack(keep)
    refresh()
    torch.cuda.synchronize()
    eager = work.keep.clone()
    graph = torch.cuda.CUDAGraph()
    with Compiles() as c:
        with torch.cuda.graph(graph):
            refresh()
        graph.replay()
        torch.cuda.synchronize()
    assert c.count == 0
    assert torch.equal(work.keep, eager)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(3968, 1), (33857, 1), (33857, 4), (131072, 1), (131072, 8)])
@pytest.mark.parametrize("bos", [False, True])
def test_cuda_fast_residual_select_matches_reference_and_slow_path(length, batch, bos):
    """Parallel normalise / rank + sort tail (``fast=True``) == reference and == the one-program path."""
    from experiments import gate1_8_kernels as k8
    q, k, _ = _llada(length, length + batch, batch)
    scale = 128 ** -.5
    lm = torch.cat([k8.llada_gqa_exact_discovery(q[16 * b:16 * b + 16], k[4 * b:4 * b + 4], scale, tpp=8,
                                                 fast=True) for b in range(batch)]).contiguous()
    tiles = lm.shape[1]
    mand = range(tiles - 1, tiles)
    budget = max(1, math.ceil(tiles * 0.05) - 1)
    cap = min(tiles - 1, max(3, 2 * budget))
    kw = dict(tiles=tiles, mandatory_tiles=mand, bos=bos, q=q, k=k, scale=scale, batch=batch)
    fast = k9.residual_select(lm, mand, cap, 16 * budget, fast=True, **kw).clone()
    slow = k9.residual_select(lm, mand, cap, 16 * budget, **kw).clone()
    assert (fast != slow).sum().item() <= 2 * batch
    assert torch.equal(fast[:, :-1].reshape(batch, -1).sum(1).cpu(), torch.full((batch,), 16 * budget))
    if batch == 1:
        ref = k9.residual_reference(lm.cpu(), mand, cap, 16 * budget, tiles=tiles, mandatory_tiles=mand, bos=bos,
                                    q=q.cpu(), k=k.cpu(), scale=scale)
        assert (fast.cpu() != ref).sum().item() <= 2
    for sort in (True, False):
        other = k9.residual_select(lm, mand, cap, 16 * budget, fast=True, commit_sort=sort, **kw)
        assert torch.equal(other, fast) or _pow2_units_cap(16, cap) > 4096
    em = k9.residual_select(lm, mand, cap, 0, fixed=budget, fast=True, **kw)
    assert torch.equal(em.sum(1).cpu(), torch.full((16 * batch,), budget + 1))
    em_slow = k9.residual_select(lm, mand, cap, 0, fixed=budget, **kw)
    assert (em != em_slow).sum().item() <= 2 * batch


def _pow2_units_cap(units, cap):
    return k9._pow2(units) * k9._pow2(cap)


@cuda
@pytest.mark.cuda
def test_cuda_fast_residual_select_dg_phantom_bos():
    """DiffusionGemma layout: 128 rows, 4 mandatory tiles + the bos_phantom column; fast == reference."""
    gen = torch.Generator(device="cuda").manual_seed(3)
    tiles, units = 700, 32
    lm = (torch.randn(units, tiles, 128, device="cuda", generator=gen) * 3).contiguous()
    bos = torch.randn(units, 128, device="cuda", generator=gen) + 2
    ext = k9.bos_phantom(lm, bos)
    must = range(tiles - 4, tiles)
    cols = range(tiles - 4, tiles + 1)
    kw = dict(tiles=tiles, mandatory_tiles=must, units_per_group=units // 2)
    fast = k9.residual_select(ext, cols, 128, units * 64, fast=True, **kw).clone()
    ref = k9.residual_reference(ext.cpu(), cols, 128, units * 64, **kw)
    assert (fast.cpu() != ref).sum().item() <= 2
    assert int(fast[:, :must.start].sum()) == units * 64


@cuda
@pytest.mark.cuda
def test_cuda_fast_residual_zero_recompile_and_capture():
    from experiments import gate1_8_kernels as k8
    scale = 128 ** -.5

    def run(length, bos, ws=None):
        q, k, _ = _llada(length, 7)
        lm = k8.llada_gqa_exact_discovery(q, k, scale, tpp=8, fast=True)
        tiles = lm.shape[1]
        mand = range(tiles - 1, tiles)
        budget = max(1, math.ceil(tiles * 0.03))
        cap = min(tiles - 1, max(3, 2 * budget))
        return lm, mand, cap, budget, q, k, tiles
    for length in (3001, 33000):                               # warm: both BT buckets used below
        for bos in (False, True):
            lm, mand, cap, budget, q, k, tiles = run(length, bos)
            k9.residual_select(lm, mand, cap, 16 * budget, tiles=tiles, mandatory_tiles=mand, bos=bos, q=q, k=k,
                               scale=scale, fast=True)
    torch.cuda.synchronize()
    with Compiles() as c:
        for length in (3100, 3500, 33100, 33500, 33777):
            for bos in (False, True):
                lm, mand, cap, budget, q, k, tiles = run(length, bos)
                k9.residual_select(lm, mand, cap, 16 * budget, tiles=tiles, mandatory_tiles=mand, bos=bos, q=q,
                                   k=k, scale=scale, fast=True)
        torch.cuda.synchronize()
    assert c.count == 0, c.count
    lm, mand, cap, budget, q, k, tiles = run(33100, True)
    ws = k9.ResidualWorkspace(16, tiles, 32, cap, tiles, "cuda")
    eager = k9.residual_select(lm, mand, cap, 16 * budget, tiles=tiles, mandatory_tiles=mand, bos=True, q=q, k=k,
                               scale=scale, fast=True, workspace=ws).clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = k9.residual_select(lm, mand, cap, 16 * budget, tiles=tiles, mandatory_tiles=mand, bos=True, q=q,
                                 k=k, scale=scale, fast=True, workspace=ws)
    ws.keep.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)
