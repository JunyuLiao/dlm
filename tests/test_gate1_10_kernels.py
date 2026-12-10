"""Gate 1.10 kernel tests: native-FP8 Q_probe discovery (LLaDA and paged DiffusionGemma, lse / amax), the
floored R1 commit (floor, marginal ablation, same-kernel Exact Mass), CUDA parity against FP32 references,
zero Triton recompiles on 5 unseen lengths, and the refresh + held chain captured in one CUDA graph.

CPU: ``python -m pytest -q tests/test_gate1_10_kernels.py -m "not cuda"``.
"""
import math

import pytest
import torch

from experiments import gate1_9_kernels as k9
from experiments import gate1_10_kernels as k10

CUDA = torch.cuda.is_available()
cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")


def _lm(units, width, rows, seed, sharp=3.0):
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(units, width, rows, generator=gen) * sharp).contiguous()


# ----------------------------------------------------------------------------- references (CPU)

@pytest.mark.parametrize("seed", range(4))
def test_floor_zero_equals_gate19_r1_reference(seed):
    lm = _lm(16, 40, 8, seed)
    mand = range(39, 40)
    for total in (16, 48, 160):
        a = k10.floor_reference(lm, mand, 10, total, floor=0, tiles=40, mandatory_tiles=mand)
        b = k9.residual_reference(lm, mand, 10, total, tiles=40, mandatory_tiles=mand)
        assert torch.equal(a, b)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("floor", [1, 3, 5])
def test_floor_guarantees_per_unit_minimum_and_exact_budget(seed, floor):
    lm = _lm(16, 60, 8, seed, sharp=6.0)
    lm[:3] = lm[:3] * 0.01                                      # diffuse units (would starve under plain R1)
    mand = range(59, 60)
    budget, cap = 5, 10
    keep = k10.floor_reference(lm, mand, cap, 16 * budget, floor=floor, tiles=60, mandatory_tiles=mand)
    opt = keep[:, :59].sum(1)
    assert int(opt.sum()) == 16 * budget
    assert int(opt.min()) >= floor and int(opt.max()) <= cap
    plain = k10.floor_reference(lm, mand, cap, 16 * budget, floor=0, tiles=60, mandatory_tiles=mand)
    assert int(plain[:, :59].sum()) == 16 * budget
    # kept sets are prefix closed in the per-unit rank order
    ids, _ = k9.residual_scores_reference(lm, mand, cap)
    ranked = keep.gather(1, ids)
    assert torch.all(ranked[:, 1:] <= ranked[:, :-1])


def test_floor_equal_budget_is_exact_mass_and_fixed_path():
    lm = _lm(16, 30, 8, 7)
    mand = range(29, 30)
    a = k10.floor_reference(lm, mand, 8, 16 * 4, floor=4, tiles=30, mandatory_tiles=mand)
    b = k10.floor_reference(lm, mand, 8, 0, fixed=4, tiles=30, mandatory_tiles=mand)
    assert torch.equal(a, b)
    assert torch.equal(b[:, :29].sum(1), torch.full((16,), 4))


def test_marginal_rank_is_global_top_by_tile_key():
    lm = _lm(16, 30, 8, 3)
    mand = range(29, 30)
    keep = k10.floor_reference(lm, mand, 8, 40, floor=0, tiles=30, mandatory_tiles=mand, rank="marginal")
    total = lm.double().logsumexp(1, keepdim=True)
    key = (lm.double() - total).exp().amax(-1)[:, :29]
    ids, _ = k9.residual_scores_reference(lm, mand, 8)
    cand = torch.zeros_like(key, dtype=torch.bool).scatter(1, ids, True)
    thr = key[cand].topk(40).values[-1]
    assert int(keep[:, :29].sum()) == 40
    assert torch.all(key[keep[:, :29]] >= thr - 1e-6)


def test_probe_rows():
    assert k10.probe_index(32, 8) == [2, 6, 10, 14, 18, 22, 26, 30]
    assert k10.probe_index(32, 4) == [4, 12, 20, 28]
    rows = k10.unit_probe_rows(200, 32, 128)
    assert len(rows) == 64 and rows[:2] == [2, 6] and all(128 <= r < 200 for r in rows[32:])
    assert k10.floor_count(256, "q") == 64 and k10.floor_count(3, "q") == 0 and k10.floor_count(3, "m") == 1


def test_qprobe_reference_matches_bf16_exact_with_lossless_keys():
    """With keys exactly representable in e4m3 and one probe row per head, lse equals exact discovery up to
    the e4m3 rounding of the scaled probe rows."""
    torch.manual_seed(0)
    q = torch.randn(16, 32, 128).bfloat16()
    k = (torch.randint(-4, 5, (4, 700, 128)).float() * 0.25).bfloat16()
    tiles = k10.tile_count(700)
    m0 = tiles - 1
    f8 = k10.FP8Keys(4, 1024, 128, "cpu")
    f8.chan.fill_(1.0 / 64)
    f8.buf[:, :64 * m0] = (k[:, :64 * m0].float() * 64).to(torch.float8_e4m3fn)
    work = k10.QProbeWork(4, 4, k10.probe_index(32, 8), 1, 8, tiles, 128, "cpu")
    ref = k10.qprobe_reference(q, k, f8.buf, f8.chan, 128 ** -.5, m0, 700, work=work, group=4, mode="lse")
    from experiments import gate1_8_kernels as k8
    exact = k8.llada_discovery_reference(q, k, 128 ** -.5)[:, :, 2::4]
    assert ref.shape == exact.shape
    assert torch.allclose(ref[:, m0:], exact[:, m0:], atol=1e-4)
    assert (ref[:, :m0] - exact[:, :m0]).abs().max() < 0.25


# ----------------------------------------------------------------------------- CUDA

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


def _llada_disc(q, k, length, probe, mode, batch=1):
    tiles = k10.tile_count(length)
    m0 = tiles - 1
    f8 = k10.FP8Keys(4 * batch, length + 64, 128, "cuda").extend(k, 64 * m0)
    work = k10.QProbeWork(4 * batch, 4, k10.probe_index(32, probe), 1, probe, tiles, 128, "cuda")
    out = k10.fp8_qprobe_discovery(q, k, f8.buf, f8.chan, 128 ** -.5, m0, length, work=work, group=4, mode=mode)
    return out, f8, work, m0, tiles


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(3968, 1), (33857, 1), (33857, 4), (131072, 1)])
@pytest.mark.parametrize("probe", [4, 8])
@pytest.mark.parametrize("mode", ["lse", "amax"])
def test_cuda_llada_fp8_qprobe_matches_reference(length, batch, probe, mode):
    q, k, _ = _llada(length, length + probe, batch)
    out, f8, work, m0, tiles = _llada_disc(q, k, length, probe, mode, batch)
    ref = k10.qprobe_reference(q, k, f8.buf, f8.chan, 128 ** -.5, m0, length, work=work, group=4, mode=mode)
    assert out.shape == (16 * batch, tiles, probe)
    err = (out - ref).abs()
    assert err[:, m0:].max() < 2e-3
    # isolated tile maxima can move under FP8 MMA accumulation (amax); the mean stays at FP32 rounding
    assert err[:, :m0].max() < (5e-2 if mode == "lse" else 0.15) and err[:, :m0].mean() < 2e-3
    # FP8 keys reproduce the exact BF16 log mass closely (lse)
    if mode == "lse" and batch == 1:
        from experiments import gate1_8_kernels as k8
        idx = k10.probe_index(32, probe)
        exact = k8.llada_gqa_exact_discovery(q, k, 128 ** -.5)[:, :, idx]
        assert (out - exact).abs().mean() < 0.05


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("n,length", [(256, 46000), (200, 9001)])
@pytest.mark.parametrize("probe", [32, 64])
@pytest.mark.parametrize("mode", ["lse", "amax"])
def test_cuda_dg_paged_fp8_qprobe_matches_reference(n, length, probe, mode):
    gen = torch.Generator(device="cuda").manual_seed(n + probe)
    ps = 16
    pages = (length + ps - 1) // ps + 3
    cache = torch.randn(pages, 2, ps, 1024, device="cuda", generator=gen).bfloat16() * 0.2
    table = torch.randperm(pages, device="cuda", generator=gen)[:pages - 3].int()
    query = torch.randn(n, 16, 512, device="cuda", generator=gen).bfloat16() * 0.2
    q = query.transpose(0, 1)
    tiles = k10.tile_count(length)
    m0 = (length - n) // 64
    f8 = k10.FP8Keys(2, length + 64, 512, "cuda").extend(cache, 64 * m0, table)
    ref8 = f8.reference_keys(cache, 64 * m0, table)
    assert torch.equal(f8.buf[:, :64 * m0].view(torch.uint8), ref8.view(torch.uint8))
    rows = k10.unit_probe_rows(n, probe, 128)
    qb = (n + 127) // 128
    work = k10.QProbeWork(2, 8, rows, qb, probe, tiles, 512, "cuda")
    out = k10.fp8_qprobe_discovery(q, cache, f8.buf, f8.chan, 1., m0, length, work=work, group=8, mode=mode,
                                   table=table, qh=q.stride(0), qr=q.stride(1))
    ref = k10.qprobe_reference(q, cache, f8.buf, f8.chan, 1., m0, length, work=work, group=8, mode=mode, table=table,
                               qh=q.stride(0), qr=q.stride(1))
    assert out.shape == (16 * qb, tiles, probe)
    err = (out - ref).abs()
    assert err[:, m0:].max() < 5e-3
    assert err[:, :m0].mean() < 5e-3 and err[:, :m0].max() < 0.1


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(3968, 1), (33857, 1), (33857, 8), (131072, 1), (131072, 4)])
@pytest.mark.parametrize("bos", [False, True])
@pytest.mark.parametrize("floor", [0, "q"])
def test_cuda_floored_r1_matches_reference(length, batch, bos, floor):
    q, k, _ = _llada(length, length + 3, batch)
    lm, _, _, m0, tiles = _llada_disc(q, k, length, 8, "lse", batch)
    lm = lm.contiguous()
    qp = q[:, 2::4]
    mand = range(m0, tiles)
    budget = max(1, math.ceil(tiles * 0.05) - 1)
    cap = min(m0, max(3, 2 * budget))
    fl = k10.floor_count(budget, floor) if floor else 0
    kw = dict(tiles=tiles, mandatory_tiles=mand, bos=bos, q=qp, k=k, scale=128 ** -.5, batch=batch, floor=fl)
    fast = k10.select_floored_r1(lm, mand, cap, 16 * budget, **kw).clone()
    assert torch.equal(fast[:, :m0].reshape(batch, -1).sum(1).cpu(), torch.full((batch,), 16 * budget))
    assert int(fast[:, :m0].sum(1).min()) >= fl
    ref = k10.floor_reference(lm.cpu(), mand, cap, 16 * budget, tiles=tiles, mandatory_tiles=mand, bos=bos,
                              q=qp.cpu(), k=k.cpu(), scale=128 ** -.5, batch=batch, floor=fl)
    assert (fast.cpu() != ref).sum().item() <= 2 * batch
    for sort in (True, False):
        other = k10.select_floored_r1(lm, mand, cap, 16 * budget, commit_sort=sort, **kw)
        assert torch.equal(other, fast) or k10._pow2(16) * k10._pow2(cap) > 4096
    marg = k10.select_floored_r1(lm, mand, cap, 16 * budget, rank="marginal", **kw).clone()
    mref = k10.floor_reference(lm.cpu(), mand, cap, 16 * budget, tiles=tiles, mandatory_tiles=mand, bos=bos,
                               q=qp.cpu(), k=k.cpu(), scale=128 ** -.5, batch=batch, floor=fl, rank="marginal")
    assert (marg.cpu() != mref).sum().item() <= 2 * batch
    em = k10.select_floored_r1(lm, mand, cap, 0, fixed=budget, **dict(kw, floor=0))
    assert torch.equal(em.sum(1).cpu(), torch.full((16 * batch,), budget + 1))


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("budget", [64, 256])
def test_cuda_floored_r1_dg_phantom_torch_commit(budget):
    gen = torch.Generator().manual_seed(budget)
    tiles = 720
    lm = torch.randn(32, tiles, 32, generator=gen) * 4
    lm[:8] *= 0.02                                              # diffuse units
    bos = torch.randn(32, 32, generator=gen) * 2
    ph = k9.bos_phantom(lm, bos)
    mand = range(716, tiles)
    cols = range(716, tiles + 1)
    cap = 2 * budget
    floor = budget // 4
    gpu = k10.select_floored_r1(ph.cuda(), cols, cap, 32 * budget, floor=floor, tiles=tiles, mandatory_tiles=mand)
    ref = k10.floor_reference(ph, cols, cap, 32 * budget, floor=floor, tiles=tiles, mandatory_tiles=mand)
    assert (gpu.cpu() != ref).sum().item() <= 2
    opt = gpu[:, :716].sum(1)
    assert int(opt.sum()) == 32 * budget and int(opt.min()) >= floor


@cuda
@pytest.mark.cuda
def test_cuda_gate110_zero_recompile_unseen_lengths_and_graph_capture():
    from experiments import gate1_8_kernels as k8
    scale = 128 ** -.5
    qa, ka, va = _llada(70000, 21)                           # lengths <= 70000
    ps = 16
    cache = torch.randn(4400, 2, ps, 1024, device="cuda").bfloat16() * 0.2
    table = torch.arange(4400, device="cuda", dtype=torch.int32)
    query = torch.randn(256, 16, 512, device="cuda").bfloat16() * 0.2

    def run(length):
        q, k = qa, ka[:, :length]
        tiles = k10.tile_count(length)
        m0 = tiles - 1
        budget = max(2, tiles // 20)
        cap = min(m0, 2 * budget)
        for probe, mode in ((8, "lse"), (8, "amax"), (4, "lse")):
            lm, _, _, _, _ = _llada_disc(q, k, length, probe, mode)
            for fl, rank, sort in ((0, "residual", None), (budget // 4, "residual", True),
                                   (budget // 4, "residual", False), (budget // 4, "marginal", None)):
                k10.select_floored_r1(lm, range(m0, tiles), cap, 16 * budget, floor=fl, rank=rank, commit_sort=sort,
                                      tiles=tiles, mandatory_tiles=range(m0, tiles), bos=True, q=q[:, 2::4], k=k,
                                      scale=scale)
        dl = length // 2 + 300
        dt = k10.tile_count(dl)
        dm0 = (dl - 256) // 64
        f8 = k10.FP8Keys(2, dl + 64, 512, "cuda").extend(cache, 64 * dm0, table)
        qd = query.transpose(0, 1)
        for mode in ("lse", "amax"):
            work = k10.QProbeWork(2, 8, k10.unit_probe_rows(256, 32, 128), 2, 32, dt, 512, "cuda")
            k10.fp8_qprobe_discovery(qd, cache, f8.buf, f8.chan, 1., dm0, dl, work=work, group=8, mode=mode,
                                     table=table, qh=qd.stride(0), qr=qd.stride(1))
        torch.cuda.synchronize()

    for length in (3001, 33000, 66000):                    # warm the pow2 buckets
        run(length)
    with Compiles() as c:
        for length in (3100, 3500, 33100, 33777, 67000):          # same pow2 buckets as the warm set
            run(length)
    assert c.count == 0, f"{c.count} recompiles on unseen lengths"

    # one CUDA graph: FP8 Q_probe discovery + floored R1 + bos + fold lists + FoldedSparse held call
    length = 33500
    q, k, v = qa, ka[:, :length], va[:, :length]
    tiles = k10.tile_count(length)
    m0 = tiles - 1
    f8 = k10.FP8Keys(4, length + 64, 128, "cuda").extend(k, 64 * m0)
    work = k10.QProbeWork(4, 4, k10.probe_index(32, 8), 1, 8, tiles, 128, "cuda")
    budget = 26
    fw = k10.FloorWorkspace(16, tiles, 8, 2 * budget, tiles, "cuda")
    sparse = k8.FoldedSparse(16, tiles, 4, scale, "cuda")

    def refresh():
        lm = k10.fp8_qprobe_discovery(q, k, f8.buf, f8.chan, scale, m0, length, work=work, group=4, mode="lse")
        keep = k10.select_floored_r1(lm, range(m0, tiles), 2 * budget, 16 * budget, floor=budget // 4, tiles=tiles,
                                     mandatory_tiles=range(m0, tiles), bos=True, q=q[:, 2::4], k=k, scale=scale,
                                     workspace=fw)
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
    ref = k8.dense_reference(q, k, v, scale, eager)
    assert (sparse.y.transpose(0, 1).float() - ref).abs().max() < 2e-2
