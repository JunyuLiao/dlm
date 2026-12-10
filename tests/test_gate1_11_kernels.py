"""Gate 1.11 kernel tests: single-launch all-row native-FP8 discovery (LLaDA D=128 all 32 rows; DiffusionGemma
D=512 all 128 rows per unit over contiguous FP8 keys; amax / lse), the lean floored-marginal selector, CUDA parity
against FP32 references, bitwise launch-config invariance, zero Triton recompiles on 5 unseen lengths, and the
refresh + held chain captured in one CUDA graph.

CPU: ``python -m pytest -q tests/test_gate1_11_kernels.py -m "not cuda"``.
"""
import math

import pytest
import torch

from experiments import gate1_9_kernels as k9
from experiments import gate1_10_kernels as k10
from experiments import gate1_11_kernels as k11

CUDA = torch.cuda.is_available()
cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")
SCALE = 128 ** -.5


# ----------------------------------------------------------------------------- references (CPU)

def test_llada_reference_matches_gate110_qp32_reference():
    """All-row reference == the Gate 1.10 Q_probe reference with all 32 rows as probes (same quantization)."""
    torch.manual_seed(1)
    q = torch.randn(16, 32, 128).bfloat16()
    k = torch.randn(4, 900, 128).bfloat16()
    tiles = k10.tile_count(900)
    m0 = tiles - 1
    f8 = k10.FP8Keys(4, 1024, 128, "cpu").extend(k, 64 * m0)
    for mode in ("amax", "lse"):
        a = k11.llada_allrow_reference(q, k, f8.buf, f8.chan, SCALE, m0, 900, mode=mode)
        work = k10.QProbeWork(4, 4, list(range(32)), 1, 32, tiles, 128, "cpu")
        b = k10.qprobe_reference(q, k, f8.buf, f8.chan, SCALE, m0, 900, work=work, group=4, mode=mode)
        assert a.shape == b.shape == (16, tiles, 32)
        assert torch.allclose(a, b, atol=1e-5)


def test_llada_reference_lossless_keys_matches_exact_discovery():
    torch.manual_seed(0)
    q = torch.randn(16, 32, 128).bfloat16()
    k = (torch.randint(-4, 5, (4, 700, 128)).float() * 0.25).bfloat16()
    tiles = k10.tile_count(700)
    m0 = tiles - 1
    f8 = k10.FP8Keys(4, 1024, 128, "cpu")
    f8.chan.fill_(1.0 / 64)
    f8.buf[:, :64 * m0] = (k[:, :64 * m0].float() * 64).to(torch.float8_e4m3fn)
    from experiments import gate1_8_kernels as k8
    exact = k8.llada_discovery_reference(q, k, SCALE)
    ref = k11.llada_allrow_reference(q, k, f8.buf, f8.chan, SCALE, m0, 700, mode="lse")
    assert torch.allclose(ref[:, m0:], exact[:, m0:], atol=1e-4)
    assert (ref[:, :m0] - exact[:, :m0]).abs().max() < 0.25


def test_dg_reference_rows_past_n_are_masked_and_match_gate110_layout():
    torch.manual_seed(2)
    ps, n, length = 16, 200, 3000
    pages = (length + ps - 1) // ps
    cache = (torch.randn(pages, 2, ps, 1024) * 0.2).bfloat16()
    table = torch.arange(pages, dtype=torch.int32)
    q = (torch.randn(16, n, 512) * 0.2).bfloat16()
    tiles = k10.tile_count(length)
    m0 = (length - 256) // 64
    f8 = k10.FP8Keys(2, length + 64, 512, "cpu").extend(cache, 64 * m0, table)
    ref = k11.dg_allrow_reference(q, cache, table, f8.buf, f8.chan, m0, length, mode="amax")
    assert ref.shape == (32, tiles, 128)
    assert torch.isinf(ref.view(16, 2, tiles, 128)[:, 1, :, n - 128:]).all()
    work = k10.QProbeWork(2, 8, k10.unit_probe_rows(n, 128, 128), 2, 128, tiles, 512, "cpu")
    old = k10.qprobe_reference(q, cache, f8.buf, f8.chan, 1., m0, length, work=work, group=8, mode="amax",
                               table=table)
    full = ref.view(16, 2, tiles, 128)[:, 0]
    assert torch.allclose(full, old.view(16, 2, tiles, 128)[:, 0], atol=1e-5)


def test_bos_phantom_inplace_matches_gate19():
    gen = torch.Generator().manual_seed(4)
    lm = torch.randn(32, 50, 128, generator=gen) * 3
    lm[3, 0, :5] = -math.inf
    bos = torch.randn(32, 128, generator=gen) * 3
    ref = k9.bos_phantom(lm, bos)
    ext = torch.empty(32, 51, 128)
    ext[:, :50] = lm
    k11.bos_phantom_inplace(ext, 50, bos)
    assert torch.equal(ext, ref)


def test_marginal_cpu_path_is_gate110_reference():
    gen = torch.Generator().manual_seed(5)
    lm = torch.randn(16, 40, 32, generator=gen) * 3
    mand = range(39, 40)
    a = k11.select_floored_fast(lm, mand, 10, 48, floor=3, tiles=40, mandatory_tiles=mand, rank="marginal")
    b = k10.floor_reference(lm, mand, 10, 48, floor=3, tiles=40, mandatory_tiles=mand, rank="marginal")
    assert torch.equal(a, b)


# ----------------------------------------------------------------------------- CUDA helpers

class Compiles:
    def __enter__(self):
        import triton.runtime.jit as jit
        self.jit = jit
        self.old = jit.JITFunction._do_compile
        self.count = 0
        self.names = []

        def counted(instance, *a, **kw):
            self.count += 1
            self.names.append(getattr(instance, "__name__", str(instance)))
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


def _llada_disc(q, k, length, mode, batch=1, cfg=None):
    tiles = k10.tile_count(length)
    m0 = tiles - 1
    f8 = k10.FP8Keys(4 * batch, length + 64, 128, "cuda").extend(k, 64 * m0)
    out = k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, mode=mode, cfg=cfg)
    return out, f8, m0, tiles


def _dg(n, length, seed, ps=16):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    pages = (length + ps - 1) // ps + 3
    cache = torch.randn(pages, 2, ps, 1024, device="cuda", generator=gen).bfloat16() * 0.2
    table = torch.randperm(pages, device="cuda", generator=gen)[:pages - 3].int()
    query = torch.randn(n, 16, 512, device="cuda", generator=gen).bfloat16() * 0.2
    return cache, table, query.transpose(0, 1)


# ----------------------------------------------------------------------------- CUDA: LLaDA discovery

@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(3968, 1), (4100, 1), (33857, 1), (33857, 4), (33857, 8), (131072, 1),
                                          (131072, 4)])
@pytest.mark.parametrize("mode", ["amax", "lse"])
def test_cuda_llada_allrow_matches_reference(length, batch, mode):
    q, k, _ = _llada(length, length + batch, batch)
    out, f8, m0, tiles = _llada_disc(q, k, length, mode, batch)
    ref = k11.llada_allrow_reference(q, k, f8.buf, f8.chan, SCALE, m0, length, mode=mode)
    assert out.shape == (16 * batch, tiles, 32)
    err = (out - ref).abs()
    assert torch.isfinite(out).all()
    assert err[:, m0:].max() < 2e-3
    assert err[:, :m0].max() < (5e-2 if mode == "lse" else 0.15) and err[:, :m0].mean() < 2e-3
    if mode == "lse" and batch == 1:
        from experiments import gate1_8_kernels as k8
        exact = k8.llada_gqa_exact_discovery(q, k, SCALE)
        assert (out - exact).abs().mean() < 0.05


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["amax", "lse"])
@pytest.mark.parametrize("cfg", [dict(tpp=4, tpi=1, warps=4, stages=2), dict(tpp=8, tpi=2, warps=4, stages=3),
                                 dict(tpp=16, tpi=2, warps=8, stages=3), dict(tpp=32, tpi=4, warps=8, stages=4),
                                 dict(tpp=64, tpi=1, warps=4, stages=4)])
def test_cuda_llada_allrow_launch_config_is_bitwise_invariant(mode, cfg):
    q, k, _ = _llada(33857, 9)
    base, f8, m0, _ = _llada_disc(q, k, 33857, mode)
    other = k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, 33857, mode=mode, cfg=cfg)
    assert torch.equal(base, other)


@cuda
@pytest.mark.cuda
def test_cuda_llada_allrow_strided_runtime_q_layout():
    """The LLaDA runtime query layout ``[1, H, 32, 128]`` transposed views (non-contiguous head / row strides)."""
    q, k, _ = _llada(9001, 3)
    qt = q.transpose(0, 1).contiguous().transpose(0, 1)                 # [H, 32, D] with row-major [32, H, D]
    a, f8, m0, _ = _llada_disc(q, k, 9001, "amax")
    b = k11.llada_fp8_allrow_discovery(qt, k, f8.buf, f8.chan, SCALE, m0, 9001, mode="amax")
    assert torch.equal(a, b)


# ----------------------------------------------------------------------------- CUDA: DG discovery

@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("n,length", [(256, 46000), (256, 131072), (200, 9001), (256, 4999)])
@pytest.mark.parametrize("mode", ["amax", "lse"])
@pytest.mark.parametrize("rows", [16, 128])
def test_cuda_dg_allrow_matches_reference(n, length, mode, rows):
    cache, table, q = _dg(n, length, n + length)
    tiles = k10.tile_count(length)
    m0 = (length - n) // 64
    f8 = k10.FP8Keys(2, length + 64, 512, "cuda").extend(cache, 64 * m0, table)
    out = k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, length, mode=mode,
                                      cfg=dict(rows=rows))
    ref = k11.dg_allrow_reference(q, cache, table, f8.buf, f8.chan, m0, length, mode=mode)
    qb = (n + 127) // 128
    assert out.shape == (16 * qb, tiles, 128)
    live = torch.isfinite(ref)
    assert torch.equal(live, torch.isfinite(out))
    err = (out[live] - ref[live]).abs()
    assert err.mean() < 5e-3 and err.max() < 0.1
    mand = (out[:, m0:] - ref[:, m0:])[live[:, m0:]].abs()
    assert mand.max() < 5e-3


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["amax", "lse"])
@pytest.mark.parametrize("cfg", [dict(tpp=8, tpi=1, warps=4, stages=2, rows=16), dict(tpp=32, tpi=2, warps=8,
                                 stages=2, rows=16), dict(tpp=64, tpi=1, warps=8, stages=4, rows=128),
                                 dict(tpp=16, tpi=1, warps=4, stages=3, rows=32)])
def test_cuda_dg_allrow_launch_config_is_bitwise_invariant(mode, cfg):
    cache, table, q = _dg(256, 46000, 77)
    m0 = (46000 - 256) // 64
    f8 = k10.FP8Keys(2, 46064, 512, "cuda").extend(cache, 64 * m0, table)
    a = k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, 46000, mode=mode)
    b = k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, 46000, mode=mode, cfg=cfg)
    assert torch.equal(a, b)


# Revision v1 (Stage 1 tests try003 / Stage 2 job 100) is frozen in ``gate1_11_kernels_v1`` (stride-unspecialized,
# un-pipelined key stream; DG: four chained 128-channel dots). v2 lets strides take Triton's divisible-by-16
# specialization (cp.async-pipelined key stream), keeps the mandatory loops single-buffered and uses one K = 512 DG
# dot per key tile. Both are launched through the v2 wrappers (v1 with its default DG configs).
@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["amax", "lse"])
def test_cuda_v2_pipelined_revision_is_bitwise_equal_to_v1(mode, monkeypatch):
    from experiments import gate1_11_kernels_v1 as kv1
    v1_llada, v1_dg = kv1._llada_allrow_v1, kv1._dg_allrow_v1
    V1_DG_CFG, V1_DG_CFG_LONG = kv1.V1_DG_CFG, kv1.V1_DG_CFG_LONG
    for length, batch in ((3968, 1), (33857, 4), (131072, 1), (131072, 8)):
        q, k, _ = _llada(length, 5, batch)
        new, f8, m0, _ = _llada_disc(q, k, length, mode, batch)
        with monkeypatch.context() as m:
            m.setattr(k11, "_llada_allrow", v1_llada)
            old = k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, mode=mode)
        assert torch.equal(new, old), (length, batch)
    for n, length in ((256, 46000), (256, 131072), (200, 9001)):
        cache, table, q = _dg(n, length, 21)
        m0 = (length - n) // 64
        f8 = k10.FP8Keys(2, length + 64, 512, "cuda").extend(cache, 64 * m0, table)
        new = k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, length, mode=mode)
        cfg = V1_DG_CFG if k10.tile_count(length) <= 1024 else V1_DG_CFG_LONG
        with monkeypatch.context() as m:
            m.setattr(k11, "_dg_allrow", v1_dg)
            old = k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, length, mode=mode, cfg=cfg)
        assert torch.equal(new, old), (n, length)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["amax", "lse"])
def test_cuda_dg_allrow_in_place_phantom_buffer_matches_gate19_bos_phantom(mode):
    cache, table, q = _dg(256, 20000, 5)
    tiles = k10.tile_count(20000)
    m0 = (20000 - 256) // 64
    f8 = k10.FP8Keys(2, 20064, 512, "cuda").extend(cache, 64 * m0, table)
    lm = k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, 20000, mode=mode)
    bos = torch.randn(32, 128, device="cuda")
    ref = k9.bos_phantom(lm, bos)
    ext = torch.empty(32, tiles + 1, 128, device="cuda")
    k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, 20000, mode=mode, out=ext)
    k11.bos_phantom_inplace(ext, tiles, bos)
    assert torch.equal(ext, ref)


# ----------------------------------------------------------------------------- CUDA: lean selector

@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(3968, 1), (33857, 1), (33857, 4), (33857, 8), (131072, 1), (131072, 4)])
@pytest.mark.parametrize("bos", [False, True])
@pytest.mark.parametrize("floor", [0, "q"])
def test_cuda_floored_marginal_fast_matches_gate110_and_reference(length, batch, bos, floor):
    q, k, _ = _llada(length, length + 7, batch)
    lm, _, m0, tiles = _llada_disc(q, k, length, "amax", batch)
    mand = range(m0, tiles)
    budget = max(1, math.ceil(tiles * 0.05) - 1)
    cap = min(m0, max(3, 2 * budget))
    fl = k10.floor_count(budget, floor) if floor else 0
    kw = dict(tiles=tiles, mandatory_tiles=mand, bos=bos, q=q, k=k, scale=SCALE, batch=batch, floor=fl,
              rank="marginal")
    fast = k11.select_floored_fast(lm, mand, cap, 16 * budget, **kw).clone()
    old = k10.select_floored_r1(lm, mand, cap, 16 * budget, **kw).clone()
    assert torch.equal(fast, old)
    assert torch.equal(fast[:, :m0].reshape(batch, -1).sum(1).cpu(), torch.full((batch,), 16 * budget))
    assert int(fast[:, :m0].sum(1).min()) >= fl
    ref = k10.floor_reference(lm.cpu(), mand, cap, 16 * budget, tiles=tiles, mandatory_tiles=mand, bos=bos,
                              q=q.cpu(), k=k.cpu(), scale=SCALE, batch=batch, floor=fl, rank="marginal")
    assert (fast.cpu() != ref).sum().item() <= 2 * batch
    res = k11.select_floored_fast(lm, mand, cap, 16 * budget, **dict(kw, rank="residual"))
    rref = k10.floor_reference(lm.cpu(), mand, cap, 16 * budget, tiles=tiles, mandatory_tiles=mand, bos=bos,
                               q=q.cpu(), k=k.cpu(), scale=SCALE, batch=batch, floor=fl)
    assert (res.cpu() != rref).sum().item() <= 2 * batch


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("budget", [64, 256])
@pytest.mark.parametrize("rank", ["residual", "marginal"])
def test_cuda_floored_dg_phantom_all_rows(budget, rank):
    cache, table, q = _dg(256, 46000, budget)
    tiles = k10.tile_count(46000)
    m0 = (46000 - 256) // 64
    f8 = k10.FP8Keys(2, 46064, 512, "cuda").extend(cache, 64 * m0, table)
    ext = torch.empty(32, tiles + 1, 128, device="cuda")
    k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, 46000, mode="amax", out=ext)
    k11.bos_phantom_inplace(ext, tiles, torch.randn(32, 128, device="cuda"))
    mand, cols = range(m0, tiles), range(m0, tiles + 1)
    cap, floor = 2 * budget, budget // 4
    gpu = k11.select_floored_fast(ext, cols, cap, 32 * budget, floor=floor, tiles=tiles, mandatory_tiles=mand,
                                  rank=rank)
    ref = k10.floor_reference(ext.cpu(), cols, cap, 32 * budget, floor=floor, tiles=tiles, mandatory_tiles=mand,
                              rank=rank)
    assert (gpu.cpu() != ref).sum().item() <= 2
    opt = gpu[:, :m0].sum(1)
    assert int(opt.sum()) == 32 * budget and int(opt.min()) >= floor


# ----------------------------------------------------------------------------- CUDA: recompiles and graph capture

@cuda
@pytest.mark.cuda
def test_cuda_gate111_zero_recompile_unseen_lengths_and_graph_capture():
    from experiments import gate1_8_kernels as k8
    qa, ka, va = _llada(70000, 21)
    cache, table, qd = _dg(256, 80000, 22)

    def run(length):
        q, k = qa, ka[:, :length]
        tiles = k10.tile_count(length)
        m0 = tiles - 1
        budget = max(2, tiles // 20)
        cap = min(m0, 2 * budget)
        f8 = k10.FP8Keys(4, length + 64, 128, "cuda").extend(k, 64 * m0)
        for mode in ("amax", "lse"):
            lm = k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, mode=mode)
            for rank in ("residual", "marginal"):
                k11.select_floored_fast(lm, range(m0, tiles), cap, 16 * budget, floor=budget // 4, rank=rank,
                                        tiles=tiles, mandatory_tiles=range(m0, tiles), bos=True, q=q, k=k,
                                        scale=SCALE)
        dl = length + 9000                                 # DG widths stay inside one pow2 selector bucket
        dt = k10.tile_count(dl)
        dm0 = (dl - 256) // 64
        db = 8 if dt < 300 else 64
        g8 = k10.FP8Keys(2, dl + 64, 512, "cuda").extend(cache, 64 * dm0, table)
        ext = torch.empty(32, dt + 1, 128, device="cuda")
        for mode in ("amax", "lse"):
            k11.dg_fp8_allrow_discovery(qd, cache, table, g8.buf, g8.chan, dm0, dl, mode=mode, out=ext)
            k11.bos_phantom_inplace(ext, dt, ext[:, 1])
            for rank in ("residual", "marginal"):
                k11.select_floored_fast(ext, range(dm0, dt + 1), 2 * db, 32 * db, floor=db // 4, rank=rank,
                                        tiles=dt, mandatory_tiles=range(dm0, dt))
        torch.cuda.synchronize()

    for length in (3001, 33000, 66000):                    # warm the pow2 buckets
        run(length)
    with Compiles() as c:
        for length in (3100, 3500, 33100, 33777, 67000):          # unseen lengths, same pow2 buckets
            run(length)
    assert c.count == 0, f"{c.count} recompiles on unseen lengths: {c.names}"

    # one CUDA graph: all-row FP8 discovery + floored marginal + bos + fold lists + FoldedSparse held call
    length = 33500
    q, k, v = qa, ka[:, :length], va[:, :length]
    tiles = k10.tile_count(length)
    m0 = tiles - 1
    f8 = k10.FP8Keys(4, length + 64, 128, "cuda").extend(k, 64 * m0)
    lm = torch.empty(16, tiles, 32, device="cuda")
    budget = 26
    fw = k10.FloorWorkspace(16, tiles, 32, 2 * budget, tiles, "cuda")
    sparse = k8.FoldedSparse(16, tiles, 4, SCALE, "cuda")

    def refresh():
        k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, mode="amax", out=lm)
        keep = k11.select_floored_fast(lm, range(m0, tiles), 2 * budget, 16 * budget, floor=budget // 4,
                                       tiles=tiles, mandatory_tiles=range(m0, tiles), bos=True, q=q, k=k,
                                       scale=SCALE, workspace=fw, rank="marginal")
        sparse.pack(keep)
        return sparse(q, k, v)
    y0 = refresh().clone()
    torch.cuda.synchronize()
    eager = fw.keep.clone()
    graph = torch.cuda.CUDAGraph()
    with Compiles() as c:
        with torch.cuda.graph(graph):
            refresh()
        graph.replay()
        torch.cuda.synchronize()
    assert c.count == 0
    assert torch.equal(fw.keep, eager)
    assert torch.equal(sparse.y, y0)
    ref = k8.dense_reference(q, k, v, SCALE, eager)
    assert (sparse.y.transpose(0, 1).float() - ref).abs().max() < 2e-2


@cuda
@pytest.mark.cuda
def test_cuda_dg_refresh_chain_one_graph():
    cache, table, q = _dg(256, 46000, 31)
    tiles = k10.tile_count(46000)
    m0 = (46000 - 256) // 64
    f8 = k10.FP8Keys(2, 46064, 512, "cuda").extend(cache, 64 * m0, table)
    ext = torch.empty(32, tiles + 1, 128, device="cuda")
    bos = torch.randn(32, 128, device="cuda")
    fw = k10.FloorWorkspace(32, tiles + 1, 128, 128, tiles, "cuda")

    def refresh():
        k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, 46000, mode="amax", out=ext)
        k11.bos_phantom_inplace(ext, tiles, bos)
        return k11.select_floored_fast(ext, range(m0, tiles + 1), 128, 32 * 64, floor=16, tiles=tiles,
                                       mandatory_tiles=range(m0, tiles), rank="marginal", workspace=fw)
    refresh()
    torch.cuda.synchronize()
    eager = fw.keep.clone()
    graph = torch.cuda.CUDAGraph()
    with Compiles() as c:
        with torch.cuda.graph(graph):
            refresh()
        fw.keep.zero_()
        graph.replay()
        torch.cuda.synchronize()
    assert c.count == 0
    assert torch.equal(fw.keep, eager)
