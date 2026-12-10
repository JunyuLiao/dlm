"""Gate 1.12 kernel tests: the L2-MR selector (``select_l2mr``: l2_unit / l2_rowmax / l2_rowmean, no floor, cap 2B,
exact bos_subtract) and the BOS-excluded / exact-tile-0 all-row FP8 discovery (``*_t0``).

* CPU: FP64 reference properties (monotone priorities, prefix closure, exact budget, cap, l2_unit closed form) and
  the Stage 0 shared-intermediate scorer; ``TRITON_INTERPRET=1`` runs the selector kernel bodies on CPU.
* CUDA (80+): parity with the FP32/FP64 references on LLaDA / DG geometries and batches, the cummin envelope and
  prefix closure read back from the device workspace, the l2_unit closed form against the Gate 1.9 residual tail,
  ``*_t0`` discovery parity and bitwise agreement with the frozen Gate 1.11 kernels off tile 0, launch-config
  invariance, zero Triton recompiles on 5 unseen lengths and one-graph capture of the LLaDA and DG refresh chains.

CPU: ``python -m pytest -q tests/test_gate1_12_kernels.py -m "not cuda"``.
"""
import math
import os

import pytest
import torch

from experiments import gate1_9_kernels as k9
from experiments import gate1_10_kernels as k10
from experiments import gate1_11_kernels as k11
from experiments import gate1_12_kernels as k12

CUDA = torch.cuda.is_available()
cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")
INTERP = os.environ.get("TRITON_INTERPRET") == "1"
interp = pytest.mark.skipif(not INTERP, reason="TRITON_INTERPRET=1 required for CPU kernel execution")
SCALE = 128 ** -.5
MODES = tuple(k12.L2_MODES)


def _lm(units, tiles, rows, seed, sharp=True):
    gen = torch.Generator().manual_seed(seed)
    lm = torch.randn(units, tiles, rows, generator=gen) * 3
    if sharp:
        lm[:, 2] += 5
        lm[::3] = torch.randn(lm[::3].shape, generator=gen) * 0.2           # diffuse units
    return lm


def _prefix_closed(keep, ids, m0):
    """Every unit's kept optional tiles are a prefix of its sorted candidate list ``ids``."""
    kept = keep[:, :m0].gather(1, ids.clamp_max(m0 - 1))
    first_gap = (~kept).int().argmax(1)
    n = kept.sum(1)
    full = kept.all(1)
    return bool(((first_gap == n) | full).all())


# ----------------------------------------------------------------------------- CPU: references

@pytest.mark.parametrize("mode", MODES + ("lp_unit", "lp_rowmax", "kl"))
def test_reference_priorities_are_monotone(mode):
    lm = _lm(16, 50, 32, 1)
    ids, val = k12.l2mr_scores_reference(lm, range(49, 50), 20, mode, power=1.5)
    assert ids.shape == (16, 20) and (val >= 0).all()
    assert (val[:, 1:] <= val[:, :-1]).all()


def test_l2_unit_is_key_times_unit_residual():
    lm = _lm(16, 50, 32, 2)
    mand = range(49, 50)
    ids, val = k12.l2mr_scores_reference(lm, mand, 20, "l2_unit")
    ids_r, res = k9.residual_scores_reference(lm, mand, 20)
    assert torch.equal(ids, ids_r)
    key = k12.unit_probabilities(lm, mand)[3].gather(1, ids)
    assert torch.allclose(val, key * res, rtol=1e-6, atol=1e-12)


def test_lp_unit_limits_bracket_marginal_and_r1():
    """lp_unit at p = 1 is the pure marginal ranking; at p = 2 it is l2_unit."""
    lm = _lm(8, 30, 32, 3)
    mand = range(29, 30)
    _, v1 = k12.l2mr_scores_reference(lm, mand, 10, "lp_unit", power=1.0)
    _, vm = k12.l2mr_scores_reference(lm, mand, 10, "marginal")
    assert torch.allclose(v1, vm)
    _, v2 = k12.l2mr_scores_reference(lm, mand, 10, "lp_unit", power=2.0)
    _, vu = k12.l2mr_scores_reference(lm, mand, 10, "l2_unit")
    assert torch.allclose(v2, vu)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("bos", [False, True])
def test_reference_keep_is_prefix_closed_exact_budget_capped(mode, batch, bos):
    units, tiles = 16 * batch, 60
    lm = _lm(units, tiles, 32, 4 + batch)
    mand = range(tiles - 1, tiles)
    gen = torch.Generator().manual_seed(9)
    q = torch.randn(units, 32, 128, generator=gen)
    k = torch.randn(units // 4, 64 * tiles, 128, generator=gen)
    cap, quota = 12, 5
    keep = k12.l2mr_reference(lm, mand, cap, 16 * quota, mode=mode, tiles=tiles, mandatory_tiles=mand, batch=batch,
                              bos=bos, q=q, k=k, scale=SCALE)
    opt = keep[:, :tiles - 1]
    assert torch.equal(opt.reshape(batch, -1).sum(1), torch.full((batch,), 16 * quota))
    assert int(opt.sum(1).max()) <= cap and keep[:, tiles - 1].all()
    bos_logit = k12.bos_logit_reference(q, k, SCALE, 4) if bos else None
    ids, _ = k12.l2mr_scores_reference(lm, mand, cap, mode, bos_logit=bos_logit)
    assert _prefix_closed(keep, ids, tiles - 1)


def test_l2mr_starves_no_live_sharp_unit_and_skips_dead_units():
    """A dead (BOS/mandatory-only) unit gets 0 tiles without a floor; a sharp needle unit is never starved."""
    units, tiles, rows = 16, 80, 32
    lm = torch.full((units, tiles, rows), -30.)
    lm[:, tiles - 1] = 0.                                                   # mandatory
    for u in range(units):
        if u == 0:
            continue                                                         # dead unit: no optional mass
        elif u < 4:
            lm[u, 7 + u] = 2.                                                # sharp needle units
        else:
            lm[u, :tiles - 1] = torch.randn(tiles - 1, rows) * 0.05 - 2.     # diffuse units
    mand = range(tiles - 1, tiles)
    keep = k12.l2mr_reference(lm, mand, 16, 16 * 4, mode="l2_unit", tiles=tiles, mandatory_tiles=mand)
    assert int(keep[0, :tiles - 1].sum()) == 0
    for u in (1, 2, 3):
        assert bool(keep[u, 7 + u])


def test_select_cpu_path_is_reference_and_rejects_bad_geometry():
    lm = _lm(16, 40, 32, 5)
    mand = range(39, 40)
    for mode in MODES:
        a = k12.select_l2mr(lm, mand, 10, 48, mode=mode, tiles=40, mandatory_tiles=mand)
        b = k12.l2mr_reference(lm, mand, 10, 48, mode=mode, tiles=40, mandatory_tiles=mand)
        assert torch.equal(a, b)
    with pytest.raises(ValueError):
        k12.select_l2mr(lm, range(10, 20), 10, 48, tiles=40, mandatory_tiles=range(10, 20))
    with pytest.raises(ValueError):
        k12.select_l2mr(lm, mand, 10, 48, mode="l1", tiles=40, mandatory_tiles=mand)


def test_commit_reference_matches_gate110_floor_reference():
    lm = _lm(16, 50, 32, 6)
    mand = range(49, 50)
    for floor in (0, 3):
        ids, res = k9.residual_scores_reference(lm, mand, 12)
        a = k12.commit_reference(ids, res, 16, 50, mand, 64, floor=floor)
        b = k10.floor_reference(lm, mand, 12, 64, floor=floor, tiles=50, mandatory_tiles=mand)
        assert torch.equal(a, b)


def test_fp8_keys_nobos_scales_exclude_token0():
    gen = torch.Generator().manual_seed(7)
    k = torch.randn(4, 300, 128, generator=gen).bfloat16()
    k[:, 0] *= 100
    a = k10.FP8Keys(4, 400, 128, "cpu").extend(k, 256)
    b = k12.FP8KeysNoBos(4, 400, 128, "cpu").extend(k, 256)
    assert torch.allclose(b.chan, (k[:, 1:256].float().abs().amax(1) / 448).clamp_min(1e-8))
    assert (a.chan >= b.chan).all() and (a.chan > b.chan).float().mean() > 0.9


def test_t0_reference_replaces_tile0_with_exact_and_keeps_the_rest():
    gen = torch.Generator().manual_seed(8)
    q = torch.randn(16, 32, 128, generator=gen).bfloat16()
    k = torch.randn(4, 900, 128, generator=gen).bfloat16()
    tiles = k10.tile_count(900)
    m0 = tiles - 1
    f8 = k10.FP8Keys(4, 1000, 128, "cpu").extend(k, 64 * m0)
    for mode in ("amax", "lse"):
        a = k11.llada_allrow_reference(q, k, f8.buf, f8.chan, SCALE, m0, 900, mode=mode)
        b = k12.llada_allrow_t0_reference(q, k, f8.buf, f8.chan, SCALE, m0, 900, mode=mode)
        assert torch.equal(a[:, 1:], b[:, 1:])
        d = torch.einsum("hrd,hnd->hrn", q.float(), k[:, :64].float().repeat_interleave(4, 0)) * SCALE
        ex = d.amax(-1) if mode == "amax" else torch.logsumexp(d, -1)
        assert torch.allclose(b[:, 0], ex, atol=1e-5)


# ----------------------------------------------------------------------------- interpreter (kernel bodies on CPU)

@interp
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("bos", [False, True])
def test_interpreter_select_l2mr_matches_reference(mode, bos):
    units, tiles, rows = 32, 50, 32
    lm = _lm(units, tiles, rows, 11)
    mand = range(tiles - 1, tiles)
    gen = torch.Generator().manual_seed(12)
    q = torch.randn(units, rows, 128, generator=gen)
    k = torch.randn(units // 4, 64 * tiles, 128, generator=gen)
    work = k12.FloorWorkspace(units, tiles, rows, 12, tiles, "cpu")
    kw = dict(mode=mode, tiles=tiles, mandatory_tiles=mand, batch=2, bos=bos, q=q, k=k, scale=SCALE)
    got = k12.select_l2mr(lm, mand, 12, 16 * 4, workspace=work, **kw).clone()
    ref = k12.l2mr_reference(lm, mand, 12, 16 * 4, **kw)
    assert (got != ref).sum().item() <= 2
    sc = work.rmat[:, :12]
    assert (sc[:, 1:] <= sc[:, :-1]).all()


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
    k[:, 0] *= 4                                                            # BOS-like key
    return q, k, v


def _llada_lm(q, k, length, mode, batch=1):
    tiles = k10.tile_count(length)
    m0 = tiles - 1
    f8 = k10.FP8Keys(4 * batch, length + 64, 128, "cuda").extend(k, 64 * m0)
    return k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, mode=mode), m0, tiles


def _dg(n, length, seed, ps=16):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    pages = (length + ps - 1) // ps + 3
    cache = torch.randn(pages, 2, ps, 1024, device="cuda", generator=gen).bfloat16() * 0.2
    table = torch.randperm(pages, device="cuda", generator=gen)[:pages - 3].int()
    query = torch.randn(n, 16, 512, device="cuda", generator=gen).bfloat16() * 0.2
    return cache, table, query.transpose(0, 1)


# ----------------------------------------------------------------------------- CUDA: L2-MR selector parity

@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(3968, 1), (33857, 1), (33857, 4), (33857, 8), (131072, 1), (131072, 4)])
@pytest.mark.parametrize("bos", [False, True])
@pytest.mark.parametrize("mode", MODES)
def test_cuda_select_l2mr_matches_reference(length, batch, bos, mode):
    q, k, _ = _llada(length, length + 3, batch)
    lm, m0, tiles = _llada_lm(q, k, length, "lse", batch)
    mand = range(m0, tiles)
    budget = max(1, math.ceil(tiles * 0.05) - 1)
    cap = min(m0, max(3, 2 * budget))
    kw = dict(mode=mode, tiles=tiles, mandatory_tiles=mand, bos=bos, q=q, k=k, scale=SCALE, batch=batch)
    work = k12.FloorWorkspace(16 * batch, tiles, 32, cap, tiles, "cuda")
    gpu = k12.select_l2mr(lm, mand, cap, 16 * budget, workspace=work, **kw).clone()
    opt = gpu[:, :m0]
    assert torch.equal(opt.reshape(batch, -1).sum(1).cpu(), torch.full((batch,), 16 * budget))
    assert int(opt.sum(1).max()) <= cap and gpu[:, m0:].all()
    ref = k12.l2mr_reference(lm.cpu(), mand, cap, 16 * budget, **dict(kw, q=q.cpu(), k=k.cpu()))
    assert (gpu.cpu() != ref).sum().item() <= 2 * batch
    sc = work.rmat[:, :cap]
    assert bool((sc[:, 1:] <= sc[:, :-1]).all())                                # exact monotone envelope
    assert _prefix_closed(gpu.cpu(), work.ids[:, :cap].long().cpu(), m0)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("budget", [64, 256])
@pytest.mark.parametrize("dmode", ["amax", "lse"])
@pytest.mark.parametrize("mode", MODES)
def test_cuda_select_l2mr_dg_phantom_all_rows(budget, dmode, mode):
    cache, table, q = _dg(256, 46000, budget + len(mode))
    tiles = k10.tile_count(46000)
    m0 = (46000 - 256) // 64
    f8 = k10.FP8Keys(2, 46064, 512, "cuda").extend(cache, 64 * m0, table)
    ext = torch.empty(32, tiles + 1, 128, device="cuda")
    k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, 46000, mode=dmode, out=ext)
    k11.bos_phantom_inplace(ext, tiles, torch.randn(32, 128, device="cuda"))
    mand, cols = range(m0, tiles), range(m0, tiles + 1)
    cap = 2 * budget
    work = k12.FloorWorkspace(32, tiles + 1, 128, cap, tiles, "cuda")
    gpu = k12.select_l2mr(ext, cols, cap, 32 * budget, mode=mode, tiles=tiles, mandatory_tiles=mand,
                          workspace=work).clone()
    ref = k12.l2mr_reference(ext.cpu(), cols, cap, 32 * budget, mode=mode, tiles=tiles, mandatory_tiles=mand)
    assert (gpu.cpu() != ref).sum().item() <= 2
    opt = gpu[:, :m0].sum(1)
    assert int(opt.sum()) == 32 * budget and int(opt.max()) <= cap
    assert _prefix_closed(gpu.cpu(), work.ids[:, :cap].long().cpu(), m0)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(4100, 1), (33857, 4), (131072, 1)])
def test_cuda_l2_unit_is_key_times_gate19_residual(length, batch):
    """The l2_unit device priorities equal (bitwise) sort key x the Gate 1.9 residual-tail R (then cummin = id)."""
    q, k, _ = _llada(length, 17, batch)
    lm, m0, tiles = _llada_lm(q, k, length, "lse", batch)
    mand = range(m0, tiles)
    cap = min(m0, 2 * max(1, tiles // 20))
    w1 = k12.FloorWorkspace(16 * batch, tiles, 32, cap, tiles, "cuda")
    w2 = k12.FloorWorkspace(16 * batch, tiles, 32, cap, tiles, "cuda")
    k12.select_l2mr(lm, mand, cap, 16 * cap // 2, mode="l2_unit", tiles=tiles, mandatory_tiles=mand, batch=batch,
                    bos=True, q=q, k=k, scale=SCALE, workspace=w1)
    k10.select_floored_r1(lm, mand, cap, 16 * cap // 2, tiles=tiles, mandatory_tiles=mand, batch=batch, bos=True,
                          q=q, k=k, scale=SCALE, workspace=w2)
    assert torch.equal(w1.ids, w2.ids) and torch.equal(w1.sorted, w2.sorted)
    key = (w2.sorted[:, :cap] >> 32).to(torch.int32).view(torch.float32)
    expect = torch.cummin(key * w2.rmat[:, :cap], dim=1).values
    assert torch.equal(w1.rmat[:, :cap], expect)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("commit_sort", [True, False])
def test_cuda_commit_sort_and_search_agree(mode, commit_sort):
    q, k, _ = _llada(33857, 23)
    lm, m0, tiles = _llada_lm(q, k, 33857, "amax")
    mand = range(m0, tiles)
    kw = dict(mode=mode, tiles=tiles, mandatory_tiles=mand, bos=True, q=q, k=k, scale=SCALE)
    a = k12.select_l2mr(lm, mand, 52, 16 * 26, commit_sort=commit_sort, **kw).clone()
    b = k12.select_l2mr(lm, mand, 52, 16 * 26, commit_sort=not commit_sort, **kw).clone()
    assert torch.equal(a, b)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("mode", MODES)
def test_cuda_l2mr_floor_option_keeps_floor(mode):
    q, k, _ = _llada(33857, 29)
    lm, m0, tiles = _llada_lm(q, k, 33857, "lse")
    mand = range(m0, tiles)
    keep = k12.select_l2mr(lm, mand, 52, 16 * 26, mode=mode, tiles=tiles, mandatory_tiles=mand, bos=True, q=q, k=k,
                           scale=SCALE, floor=1)
    assert int(keep[:, :m0].sum(1).min()) >= 1 and int(keep[:, :m0].sum()) == 16 * 26


# ----------------------------------------------------------------------------- CUDA: t0 discovery

@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(3968, 1), (33857, 1), (33857, 4), (131072, 1)])
@pytest.mark.parametrize("mode", ["amax", "lse"])
def test_cuda_llada_t0_matches_reference(length, batch, mode):
    q, k, _ = _llada(length, length + 1, batch)
    tiles = k10.tile_count(length)
    m0 = tiles - 1
    f8 = k12.FP8KeysNoBos(4 * batch, length + 64, 128, "cuda").extend(k, 64 * m0)
    got = k12.llada_fp8_allrow_discovery_t0(q, k, f8.buf, f8.chan, SCALE, m0, length, mode=mode)
    ref = k12.llada_allrow_t0_reference(q, k, f8.buf, f8.chan, SCALE, m0, length, mode=mode)
    assert (got - ref).abs().max().item() < 2e-2
    ex = k12.llada_tile0_exact(q, k, SCALE, mode, 4)
    assert (got[:, 0] - ex).abs().max().item() < 2e-3


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length", [33857, 131072])
@pytest.mark.parametrize("mode", ["amax", "lse"])
def test_cuda_llada_t0_equals_frozen_kernel_off_tile0(length, mode):
    """Same keys/scales: the t0 kernel is bitwise the frozen Gate 1.11 kernel on tiles >= 1 (incl. mandatory)."""
    q, k, _ = _llada(length, 41)
    tiles = k10.tile_count(length)
    m0 = tiles - 1
    f8 = k10.FP8Keys(4, length + 64, 128, "cuda").extend(k, 64 * m0)
    a = k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, mode=mode)
    b = k12.llada_fp8_allrow_discovery_t0(q, k, f8.buf, f8.chan, SCALE, m0, length, mode=mode)
    assert torch.equal(a[:, 1:], b[:, 1:])


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["amax", "lse"])
@pytest.mark.parametrize("cfg", [dict(tpp=4, tpi=1, warps=4, stages=2), dict(tpp=16, tpi=4, warps=8, stages=3)])
def test_cuda_llada_t0_launch_config_is_bitwise_invariant(mode, cfg):
    q, k, _ = _llada(33857, 43)
    tiles = k10.tile_count(33857)
    m0 = tiles - 1
    f8 = k12.FP8KeysNoBos(4, 33921, 128, "cuda").extend(k, 64 * m0)
    a = k12.llada_fp8_allrow_discovery_t0(q, k, f8.buf, f8.chan, SCALE, m0, 33857, mode=mode)
    b = k12.llada_fp8_allrow_discovery_t0(q, k, f8.buf, f8.chan, SCALE, m0, 33857, mode=mode, cfg=cfg)
    assert torch.equal(a, b)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("n,length", [(256, 46000), (256, 131072), (200, 9001)])
@pytest.mark.parametrize("mode", ["amax", "lse"])
@pytest.mark.parametrize("rows", [16, 128])
def test_cuda_dg_t0_matches_reference(n, length, mode, rows):
    cache, table, q = _dg(n, length, n + length)
    tiles = k10.tile_count(length)
    m0 = (length - 256) // 64
    f8 = k12.FP8KeysNoBos(2, length + 64, 512, "cuda").extend(cache, 64 * m0, table)
    got = k12.dg_fp8_allrow_discovery_t0(q, cache, table, f8.buf, f8.chan, m0, length, mode=mode,
                                         cfg=dict(rows=rows))
    ref = k12.dg_allrow_t0_reference(q, cache, table, f8.buf, f8.chan, m0, length, mode=mode)
    fin = torch.isfinite(ref)
    assert torch.equal(fin, torch.isfinite(got))
    assert (got[fin] - ref[fin]).abs().max().item() < 2e-2


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["amax", "lse"])
def test_cuda_dg_t0_equals_frozen_kernel_off_tile0(mode):
    cache, table, q = _dg(256, 46000, 47)
    tiles = k10.tile_count(46000)
    m0 = (46000 - 256) // 64
    f8 = k10.FP8Keys(2, 46064, 512, "cuda").extend(cache, 64 * m0, table)
    a = k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, 46000, mode=mode)
    b = k12.dg_fp8_allrow_discovery_t0(q, cache, table, f8.buf, f8.chan, m0, 46000, mode=mode)
    assert torch.equal(a[:, 1:], b[:, 1:])


# ----------------------------------------------------------------------------- CUDA: recompiles and graph capture

@cuda
@pytest.mark.cuda
def test_cuda_gate112_zero_recompile_unseen_lengths():
    qa, ka, _ = _llada(70000, 21)
    cache, table, qd = _dg(256, 80000, 22)

    def run(length):
        q, k = qa, ka[:, :length]
        tiles = k10.tile_count(length)
        m0 = tiles - 1
        budget = max(2, tiles // 20)
        cap = min(m0, 2 * budget)
        f8 = k10.FP8Keys(4, length + 64, 128, "cuda").extend(k, 64 * m0)
        f8n = k12.FP8KeysNoBos(4, length + 64, 128, "cuda").extend(k, 64 * m0)
        for dm in ("amax", "lse"):
            for lm in (k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, mode=dm),
                       k12.llada_fp8_allrow_discovery_t0(q, k, f8n.buf, f8n.chan, SCALE, m0, length, mode=dm)):
                for mode in MODES:
                    k12.select_l2mr(lm, range(m0, tiles), cap, 16 * budget, mode=mode, tiles=tiles,
                                    mandatory_tiles=range(m0, tiles), bos=True, q=q, k=k, scale=SCALE)
        dl = length + 9000
        dt = k10.tile_count(dl)
        dm0 = (dl - 256) // 64
        db = 8 if dt < 300 else 64
        g8 = k10.FP8Keys(2, dl + 64, 512, "cuda").extend(cache, 64 * dm0, table)
        g8n = k12.FP8KeysNoBos(2, dl + 64, 512, "cuda").extend(cache, 64 * dm0, table)
        ext = torch.empty(32, dt + 1, 128, device="cuda")
        for dm in ("amax", "lse"):
            for fn, f in ((k11.dg_fp8_allrow_discovery, g8), (k12.dg_fp8_allrow_discovery_t0, g8n)):
                fn(qd, cache, table, f.buf, f.chan, dm0, dl, mode=dm, out=ext)
                k11.bos_phantom_inplace(ext, dt, ext[:, 1])
                for mode in MODES:
                    k12.select_l2mr(ext, range(dm0, dt + 1), 2 * db, 32 * db, mode=mode, tiles=dt,
                                    mandatory_tiles=range(dm0, dt))
        torch.cuda.synchronize()

    for length in (3001, 33000, 66000):                    # warm the pow2 buckets
        run(length)
    with Compiles() as c:
        for length in (3100, 3500, 33100, 33777, 67000):          # unseen lengths, same pow2 buckets
            run(length)
    assert c.count == 0, f"{c.count} recompiles on unseen lengths: {c.names}"


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("disc", ["afp8", "afp8t0"])
def test_cuda_llada_refresh_chain_one_graph(mode, disc):
    """All-row FP8 discovery + L2-MR + bos + FoldedSparse held call, captured in one CUDA graph."""
    from experiments import gate1_8_kernels as k8
    q, k, v = _llada(33500, 31)
    length = 33500
    tiles = k10.tile_count(length)
    m0 = tiles - 1
    cls = k12.FP8KeysNoBos if disc == "afp8t0" else k10.FP8Keys
    f8 = cls(4, length + 64, 128, "cuda").extend(k, 64 * m0)
    disc_fn = k12.llada_fp8_allrow_discovery_t0 if disc == "afp8t0" else k11.llada_fp8_allrow_discovery
    lm = torch.empty(16, tiles, 32, device="cuda")
    budget = 26
    fw = k12.FloorWorkspace(16, tiles, 32, 2 * budget, tiles, "cuda")
    sparse = k8.FoldedSparse(16, tiles, 4, SCALE, "cuda")

    def refresh():
        disc_fn(q, k, f8.buf, f8.chan, SCALE, m0, length, mode="lse", out=lm)
        keep = k12.select_l2mr(lm, range(m0, tiles), 2 * budget, 16 * budget, mode=mode, tiles=tiles,
                               mandatory_tiles=range(m0, tiles), bos=True, q=q, k=k, scale=SCALE, workspace=fw)
        sparse.pack(keep)
        return sparse(q, k, v)
    y0 = refresh().clone()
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
    assert torch.equal(sparse.y, y0)
    ref = k8.dense_reference(q, k, v, SCALE, eager)
    assert (sparse.y.transpose(0, 1).float() - ref).abs().max() < 2e-2


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("disc", ["afp8", "afp8t0"])
def test_cuda_dg_refresh_chain_one_graph(mode, disc):
    cache, table, q = _dg(256, 46000, 31)
    tiles = k10.tile_count(46000)
    m0 = (46000 - 256) // 64
    cls = k12.FP8KeysNoBos if disc == "afp8t0" else k10.FP8Keys
    f8 = cls(2, 46064, 512, "cuda").extend(cache, 64 * m0, table)
    disc_fn = k12.dg_fp8_allrow_discovery_t0 if disc == "afp8t0" else k11.dg_fp8_allrow_discovery
    ext = torch.empty(32, tiles + 1, 128, device="cuda")
    bos = torch.randn(32, 128, device="cuda")
    fw = k12.FloorWorkspace(32, tiles + 1, 128, 128, tiles, "cuda")

    def refresh():
        disc_fn(q, cache, table, f8.buf, f8.chan, m0, 46000, mode="lse", out=ext)
        k11.bos_phantom_inplace(ext, tiles, bos)
        return k12.select_l2mr(ext, range(m0, tiles + 1), 128, 32 * 64, mode=mode, tiles=tiles,
                               mandatory_tiles=range(m0, tiles), workspace=fw)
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
