"""Gate 1.14 zero-rewrite kernel tests on the SDAR-8B geometry (32 query / 8 KV heads, 32-row canvas, D = 128).

The frozen kernels are imported unchanged: ``gate1_13_kernels`` (``llada_fp8_fast_lse_discovery`` with the adopted
Gate 1.13 launch table, ``select_principled(form="r1_geo_row")``), ``gate1_11_kernels`` (frozen all-row FP8 lse),
``gate1_8_kernels`` (``llada_gqa_exact_discovery``, ``FoldLists``, ``FoldedSparse``, ``SplitDenseFused``) and the
Gate 1.9 / 1.11 Exact-Mass selectors. Batched requests are flattened into heads (``U = 32 * batch``).

CUDA tests (``-m cuda``): parity against the FP64 / FP32 references at L = 4160, 32768, 65536, 131072 and batch 1, 4,
8 (both the single-launch Triton ``_floor_commit`` (``pow2(32) * bc <= 4096``) and the capture-safe
``_floor_commit_torch`` (``> 4096``, 128K) commit paths), zero Triton recompiles on 5 unseen lengths, and one CUDA graph
capture of the full refresh chain (fast lse -> select_principled -> FoldLists.pack -> FoldedSparse) at batch 1 / 4
(32K) and batch 1 (128K) with zero compiles or captures on replay.
"""
import math

import pytest
import torch

from experiments import gate1_14_common as g14

g14.configure()                                 # asserts the frozen hashes, installs the adopted fast-lse table
from experiments import gate1_8_kernels as k8   # noqa: E402
from experiments import gate1_9_kernels as k9   # noqa: E402
from experiments import gate1_10_kernels as k10  # noqa: E402
from experiments import gate1_11_kernels as k11  # noqa: E402
from experiments import gate1_12_kernels as k12  # noqa: E402
from experiments import gate1_13_kernels as k13  # noqa: E402

CUDA = torch.cuda.is_available()
cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")
SCALE = 128 ** -.5
HQ, HKV, R, D = 32, 8, 32, 128
LENGTHS = (4160, 32768, 65536, 131072)
SKIPS = (0.95, 0.90)


class Compiles:
    def __enter__(self):
        import triton.runtime.jit as jit
        self.jit, self.old, self.count, self.names = jit, jit.JITFunction._do_compile, 0, []

        def counted(instance, *a, **kw):
            self.count += 1
            self.names.append(getattr(instance, "__name__", str(instance)))
            return self.old(instance, *a, **kw)
        jit.JITFunction._do_compile = counted
        return self

    def __exit__(self, *a):
        self.jit.JITFunction._do_compile = self.old


_CACHE = {}


def _sdar(length, seed, batch=1):
    """Synthetic SDAR-layout tensors: q [32B, 32, 128], k/v [8B, L, 128] (BOS-like token-0 key)."""
    key = (length, seed, batch)
    if key not in _CACHE:
        _CACHE.clear()
        torch.cuda.empty_cache()
        gen = torch.Generator(device="cuda").manual_seed(seed)
        q = torch.randn(HQ * batch, R, D, device="cuda", generator=gen).bfloat16()
        k = torch.randn(HKV * batch, length, D, device="cuda", generator=gen).bfloat16()
        v = torch.randn(HKV * batch, length, D, device="cuda", generator=gen).bfloat16()
        k[:, 0] *= 4
        _CACHE[key] = (q, k, v)
    return _CACHE[key]


def _f8(k, length, batch=1):
    tiles = k10.tile_count(length)
    m0 = tiles - 1
    return k10.FP8Keys(HKV * batch, length + 64, D, "cuda").extend(k, 64 * m0), m0, tiles


def _budget(tiles, skip):
    from experiments.gate1_bvsa_selectors import prefix_budget
    return prefix_budget(tiles, 1, skip)


def _prefix_closed(keep, ids, m0):
    kept = keep[:, :m0].gather(1, ids.clamp_max(m0 - 1))
    first_gap = (~kept).int().argmax(1)
    return bool(((first_gap == kept.sum(1)) | kept.all(1)).all())


# ----------------------------------------------------------------------------- CPU: geometry and launch tables

def test_frozen_kernel_hashes():
    assert g14.assert_frozen() == g14.FROZEN


def test_sdar_geometry_is_llada_gqa_ratio():
    assert HQ // HKV == 4 and R == 32 and D == 128


def test_adopted_launch_table_covers_sdar_batches():
    assert k13.ADOPTION and k13.ADOPTION["adopted"]
    for batch in (1, 4, 8):
        for length in LENGTHS:
            cfg = k13.llada_fast_launch(HKV * batch, k10.tile_count(length))
            assert set(cfg) == {"tpp", "tpi", "warps", "stages"} and cfg["tpp"] % cfg["tpi"] == 0


def test_cpu_select_principled_is_reference_on_sdar_units():
    gen = torch.Generator().manual_seed(3)
    lm = torch.randn(HQ, 40, R, generator=gen) * 3
    mand = range(39, 40)
    a = k13.select_principled(lm, mand, 6, HQ * 3, form="r1_geo_row", tiles=40, mandatory_tiles=mand)
    b = k13.principled_reference(lm, mand, 6, HQ * 3, form="r1_geo_row", tiles=40, mandatory_tiles=mand)
    assert torch.equal(a, b) and int(a[:, :39].sum()) == HQ * 3


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("skip", SKIPS)
def test_commit_path_selection_matches_register_limit(length, skip):
    tiles = k10.tile_count(length)
    budget = _budget(tiles, skip)
    cap = min(tiles - 1, max(3, 2 * budget))
    torch_path = k10._pow2(HQ) * k10._pow2(max(cap, 1)) > 4096
    assert torch_path == (length >= 131072 or (length >= 65536 and skip <= 0.90))


# ----------------------------------------------------------------------------- CUDA: discovery

@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(4160, 1), (4160, 8), (32768, 1), (32768, 4), (32768, 8), (65536, 1),
                                          (65536, 4), (131072, 1), (131072, 4)])
def test_cuda_sdar_fast_lse_matches_reference_and_frozen(length, batch):
    q, k, _ = _sdar(length, length + batch, batch)
    f8, m0, tiles = _f8(k, length, batch)
    got = k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length)
    frozen = k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, mode="lse")
    assert torch.equal(torch.isfinite(got), torch.isfinite(frozen))
    assert torch.equal(got[:, m0:], frozen[:, m0:])
    fin = torch.isfinite(frozen)
    assert (got[fin] - frozen[fin]).abs().max().item() < 0.005
    if batch * length <= 4 * 32768:
        ref = k13.llada_fast_lse_reference(q, k, f8.buf, f8.chan, SCALE, m0, length)
        assert (got - ref).abs().max().item() < 2e-2
        assert (got - ref).abs().mean().item() < 2e-3


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(131072, 8)])
def test_cuda_sdar_fast_lse_batch8_128k_vs_frozen(length, batch):
    q, k, _ = _sdar(length, 5, batch)
    f8, m0, tiles = _f8(k, length, batch)
    got = k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length)
    frozen = k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, mode="lse")
    fin = torch.isfinite(frozen)
    assert torch.equal(fin, torch.isfinite(got)) and (got[fin] - frozen[fin]).abs().max().item() < 0.005


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length", [4160, 32768, 131072])
def test_cuda_sdar_exact_discovery_matches_reference(length):
    q, k, _ = _sdar(length, 11)
    table = __import__("experiments.gate1_14_policy", fromlist=["disc_table"]).disc_table()
    cfg = k8.discovery_launch(table, k10.tile_count(length))
    got = k8.llada_gqa_exact_discovery(q, k, SCALE, **cfg)
    ref = k8.llada_discovery_reference(q.cpu(), k.cpu(), SCALE)
    fin = torch.isfinite(ref)
    assert torch.equal(torch.isfinite(got.cpu()), fin)
    assert (got.cpu()[fin] - ref[fin]).abs().max().item() < 2e-3


# ----------------------------------------------------------------------------- CUDA: R1-Geo selection

@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(4160, 1), (4160, 4), (4160, 8), (32768, 1), (32768, 4), (32768, 8),
                                          (65536, 1), (65536, 4), (131072, 1), (131072, 4), (131072, 8)])
@pytest.mark.parametrize("skip", SKIPS)
def test_cuda_sdar_geo_select_matches_reference(length, batch, skip):
    q, k, _ = _sdar(length, length + 7 * batch, batch)
    f8, m0, tiles = _f8(k, length, batch)
    lm = k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length)
    mand = range(m0, tiles)
    budget = _budget(tiles, skip)
    cap = min(m0, max(3, 2 * budget))
    units = HQ * batch
    work = k13.FloorWorkspace(units, tiles, R, cap, tiles, "cuda")
    gpu = k13.select_principled(lm, mand, cap, HQ * budget, form="r1_geo_row", tiles=tiles, mandatory_tiles=mand,
                                batch=batch, bos=True, q=q, k=k, scale=SCALE, workspace=work).clone()
    opt = gpu[:, :m0]
    assert torch.equal(opt.reshape(batch, -1).sum(1).cpu(), torch.full((batch,), HQ * budget))
    assert int(opt.sum(1).max()) <= cap and bool(gpu[:, m0:].all())
    own = k12.commit_reference(work.ids[:, :cap].long().cpu(), work.rmat[:, :cap].cpu(), units, tiles, mand,
                               HQ * budget, batch=batch)
    assert torch.equal(gpu.cpu(), own)
    assert _prefix_closed(gpu.cpu(), work.ids[:, :cap].long().cpu(), m0)
    if batch * length <= 4 * 65536:
        ref = k13.principled_reference(lm.cpu(), mand, cap, HQ * budget, form="r1_geo_row", tiles=tiles,
                                       mandatory_tiles=mand, batch=batch, bos=True, q=q.cpu(), k=k.cpu(), scale=SCALE)
        assert (gpu.cpu() != ref).sum().item() <= 4 * batch


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,skip", [(4160, 0.9805), (32768, 0.95), (131072, 0.95)])
def test_cuda_sdar_exact_mass_controls_keep_fixed_quota(length, skip):
    """em (Gate 1.9 residual_select fixed quota on exact BF16) and fsem (select_floored_fast fixed on fast lse)."""
    q, k, _ = _sdar(length, 13)
    f8, m0, tiles = _f8(k, length)
    mand = range(m0, tiles)
    budget = _budget(tiles, skip)
    for mult in (1, 2):
        quota = min(m0, mult * budget)
        lm = k8.llada_gqa_exact_discovery(q, k, SCALE)
        work = k9.ResidualWorkspace(HQ, tiles, R, quota, tiles, "cuda")
        keep = k9.residual_select(lm, mand, quota, 0, fixed=quota, tiles=tiles, mandatory_tiles=mand,
                                  units_per_group=4, units_per_kv=4, workspace=work)
        assert torch.equal(keep[:, :m0].sum(1).cpu(), torch.full((HQ,), quota)) and bool(keep[:, m0:].all())
    lm = k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length)
    work = k10.FloorWorkspace(HQ, tiles, R, budget, tiles, "cuda")
    keep = k11.select_floored_fast(lm, mand, budget, 0, floor=0, tiles=tiles, mandatory_tiles=mand, bos=True, q=q,
                                   k=k, scale=SCALE, units_per_kv=4, fixed=budget, rank="residual", workspace=work)
    assert torch.equal(keep[:, :m0].sum(1).cpu(), torch.full((HQ,), budget))


# ----------------------------------------------------------------------------- CUDA: consumers

@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,splits", [(4160, 1), (32768, 1), (32768, 4), (131072, 8)])
@pytest.mark.parametrize("drop_bos", [False, True])
def test_cuda_sdar_folded_sparse_matches_dense_reference(length, splits, drop_bos):
    q, k, v = _sdar(length, 19)
    tiles = k10.tile_count(length)
    gen = torch.Generator(device="cuda").manual_seed(splits)
    keep = torch.rand(HQ, tiles, device="cuda", generator=gen) < 0.1
    keep[:, -1] = True
    keep[:, 0] = not drop_bos
    sparse = k8.FoldedSparse(HQ, tiles, splits, SCALE, "cuda")
    sparse.pack(keep.contiguous())
    y = sparse(q, k, v)
    ref = k8.dense_reference(q, k, v, SCALE, keep)
    assert (y.transpose(0, 1).float() - ref).abs().max().item() < 2e-2


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,splits", [(4160, 1), (32768, 8), (131072, 16)])
def test_cuda_sdar_split_dense_matches_reference(length, splits):
    q, k, v = _sdar(length, 23)
    dense = k8.SplitDenseFused(HQ, HKV, length, splits, SCALE, "cuda")
    y = dense(q, k, v)
    ref = k8.dense_reference(q, k, v, SCALE)
    assert (y.transpose(0, 1).float() - ref).abs().max().item() < 2e-2


@cuda
@pytest.mark.cuda
def test_cuda_sdar_allkept_folded_equals_split_dense():
    q, k, v = _sdar(32768, 29)
    tiles = k10.tile_count(32768)
    sparse = k8.FoldedSparse(HQ, tiles, 1, SCALE, "cuda")
    sparse.pack(torch.ones(HQ, tiles, dtype=torch.bool, device="cuda"))
    a = sparse(q, k, v).float()
    b = k8.SplitDenseFused(HQ, HKV, 32768, 1, SCALE, "cuda")(q, k, v).float()
    assert (a - b).abs().max().item() < 1e-2


# ----------------------------------------------------------------------------- CUDA: recompiles and graph capture

def _chain(q, k, v, length, batch, skip, f8=None, lm=None, work=None, sparse=None):
    tiles = k10.tile_count(length)
    m0 = tiles - 1
    budget = _budget(tiles, skip)
    cap = min(m0, max(3, 2 * budget))
    f8 = f8 or k10.FP8Keys(HKV * batch, length + 64, D, "cuda").extend(k, 64 * m0)
    units = HQ * batch
    lm = lm if lm is not None else torch.empty(units, tiles, R, device="cuda")
    work = work or k13.FloorWorkspace(units, tiles, R, cap, tiles, "cuda")
    sparse = sparse or k8.FoldedSparse(units, tiles, 4, SCALE, "cuda")

    def refresh():
        k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, out=lm)
        keep = k13.select_principled(lm, range(m0, tiles), cap, HQ * budget, form="r1_geo_row", tiles=tiles,
                                     mandatory_tiles=range(m0, tiles), batch=batch, bos=True, q=q, k=k, scale=SCALE,
                                     workspace=work)
        sparse.pack(keep)
        return sparse(q, k, v)
    return refresh, work, sparse


@cuda
@pytest.mark.cuda
def test_cuda_sdar_zero_recompile_unseen_lengths():
    gen = torch.Generator(device="cuda").manual_seed(31)
    qa = torch.randn(HQ, R, D, device="cuda", generator=gen).bfloat16()
    ka = torch.randn(HKV, 70000, D, device="cuda", generator=gen).bfloat16()
    va = torch.randn(HKV, 70000, D, device="cuda", generator=gen).bfloat16()

    def run(length):
        for skip in (0.95, 0.9805):
            refresh, _, _ = _chain(qa, ka[:, :length], va[:, :length], length, 1, skip)
            refresh()
        torch.cuda.synchronize()

    for length in (3001, 33000, 66000):                    # warm the pow2 buckets
        run(length)
    with Compiles() as c:
        for length in (3100, 3500, 33100, 33777, 67000):  # 5 unseen lengths, same pow2 buckets
            run(length)
    assert c.count == 0, f"{c.count} recompiles on unseen lengths: {c.names}"


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(32768, 1), (32768, 4), (131072, 1)])
def test_cuda_sdar_refresh_chain_one_graph(length, batch):
    """fast lse + R1-Geo select + bos + FoldLists.pack + FoldedSparse captured in ONE CUDA graph; replay bitwise."""
    from scripts.llada_value_compile_gate import Gate
    q, k, v = _sdar(length, 37, batch)
    refresh, work, sparse = _chain(q, k, v, length, batch, 0.95)
    y0 = refresh().clone()
    torch.cuda.synchronize()
    eager = work.keep.clone()
    graph = torch.cuda.CUDAGraph()
    with Compiles() as c:
        with torch.cuda.graph(graph):
            refresh()
        work.keep.zero_()
        with Gate() as gate:
            graph.replay()
            torch.cuda.synchronize()
            replay = gate.snapshot()
    assert c.count == 0
    assert replay == dict(triton=0, cute=0, capture=0)
    assert torch.equal(work.keep, eager)
    assert torch.equal(sparse.y, y0)
    if batch == 1:
        ref = k8.dense_reference(q, k, v, SCALE, eager)
        assert (sparse.y.transpose(0, 1).float() - ref).abs().max().item() < 2e-2


# ----------------------------------------------------------------------------- CUDA: live route schedule

@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("arm", ["geo:2:disc=fast", "fsem:1", "em:1", "em:2", "allkept_fa4"])
def test_cuda_sdar_route_refresh_schedule_and_budget(arm):
    from experiments.gate1_14_policy import SparseRoute
    length = 32768
    q, k, v = _sdar(length, 41)
    tiles = k10.tile_count(length)
    start = length - 32
    route = SparseRoute(arm, 0.95, audit=True)
    route.new_request()
    route.new_canvas(start, length)
    budget = _budget(tiles, 0.95)
    for call in range(1, 7):
        route.begin_call(call)
        out = route(0, q, k, v)
        assert out.shape == (R, HQ, D)
    s = route.acc.summary()
    refreshes = 1 if arm == "allkept_fa4" else 2                 # calls 1 and 5
    assert s["refresh_layer_calls"] == refreshes and s["denoise_layer_calls"] == 6
    m0 = start // 64
    want = {"geo:2:disc=fast": budget, "fsem:1": budget, "em:1": budget, "em:2": 2 * budget, "allkept_fa4": m0}[arm]
    assert s["kept_optional_tiles"] == 6 * HQ * want
    ref = k8.dense_reference(q, k, v, SCALE, None)
    if arm == "allkept_fa4":
        assert (out.transpose(0, 1).float() - ref).abs().max().item() < 2e-2
