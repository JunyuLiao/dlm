"""Gate 1.13 kernel tests: the zero-floor, zero-cummin principled allocator (``select_principled``) and the fast
``lse`` all-row FP8 discovery (``lg2.approx`` + FMA-polynomial ``exp2``).

* CPU: FP64 reference properties (monotone priorities of every monotone form, prefix closure, exact budget, cap, the
  closed forms of the renormalisation barrier, R1 / R1-Geo / R1-Rel relations, the r1_gf floor boost), the software
  ``exp2`` error bound, the split masks, the fast-``lse`` references against the frozen Gate 1.11 references, the
  launch tables and the adoption record; ``TRITON_INTERPRET=1`` runs the selector tail and the split / polynomial
  reduction bodies on CPU.
* CUDA (100+): device parity with the FP64 references on LLaDA / DG geometries, batches and bos; identity of the
  ``r1`` form with ``select_floored_r1`` (floor 0); form-independent sort; the commit sort / search agreement; fast
  ``lse`` parity with its reference and with the frozen e4fdf1e8 ``lse`` (< 0.005 nat, bitwise mandatory tiles, same
  -inf pattern); launch-config invariance; zero Triton recompiles on 5 unseen lengths and one-graph capture of the
  LLaDA and DG refresh chains (both discoveries).

CPU: ``python -m pytest -q tests/test_gate1_13_kernels.py -m "not cuda"``;
interpreter: ``TRITON_INTERPRET=1 python -m pytest -q tests/test_gate1_13_kernels.py -k interpreter``.
"""
import json
import math
import os

import pytest
import torch
import triton
import triton.language as tl

from experiments import gate1_9_kernels as k9
from experiments import gate1_10_kernels as k10
from experiments import gate1_11_kernels as k11
from experiments import gate1_12_kernels as k12
from experiments import gate1_13_kernels as k13

CUDA = torch.cuda.is_available()
cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")
INTERP = os.environ.get("TRITON_INTERPRET") == "1"
interp = pytest.mark.skipif(not INTERP, reason="TRITON_INTERPRET=1 required for CPU kernel execution")
SCALE = 128 ** -.5
FORMS = tuple(k13.FORMS)
MAIN = ("r1_geo_row", "r1_geo_unit", "renorm_l1_unit", "renorm_l1_wrow", "renorm_l2_unit", "renorm_l2_wrow",
        "r1_gf_005")
NUMERICS = ((1, 3), (0, 3), (4, 2), (2, 3))


def _lm(units, tiles, rows, seed, sharp=True):
    gen = torch.Generator().manual_seed(seed)
    lm = torch.randn(units, tiles, rows, generator=gen) * 3
    if sharp:
        lm[:, 2] += 5
        lm[::3] = torch.randn(lm[::3].shape, generator=gen) * 0.2           # diffuse units
    return lm


def _prefix_closed(keep, ids, m0):
    kept = keep[:, :m0].gather(1, ids.clamp_max(m0 - 1))
    first_gap = (~kept).int().argmax(1)
    n = kept.sum(1)
    full = kept.all(1)
    return bool(((first_gap == n) | full).all())


def _floor(form, quota):
    return k13.form_floor(form, quota)


ROW_TIE_GAP = 1e-4          # FP32 accumulation error of the device residual cumsum over up to cap ranks


def _score_mismatches(dev_ids, dev_scores, lm, mand, cap, form, *, bos_logit=None, floor=0):
    """(fraction of ranks whose device column equals the FP64 reference column, unexplained score mismatches).

    A device priority must match the FP64 reference within ``1e-3 * max + 1e-6`` unless the form is a worst-row
    (``*_wrow``) form whose two largest row residuals at that rank are within ``ROW_TIE_GAP``: FP32 cannot resolve
    the worst row there, and the documented tie rule (largest ``p`` among tied rows) legitimately picks another row.
    """
    inter = k13.principled_intermediates(lm, mand, cap, bos_logit=bos_logit)
    val = k13.form_scores(inter, form, floor=floor)
    same = dev_ids == inter["ids"]
    tol = 1e-3 * float(val.abs().max()) + 1e-6
    bad = same & ((dev_scores - val).abs() > tol)
    if k13.FORMS[form]["mode"] == k13.M_RENORM_WROW and bad.any():
        res = inter["res"]
        top2 = res.topk(2, dim=-1).values
        tie = (top2[..., 0] - top2[..., 1]) < ROW_TIE_GAP
        bad = bad & ~tie
    return same.float().mean().item(), int(bad.sum())


# ----------------------------------------------------------------------------- CPU: references

@pytest.mark.parametrize("form", sorted(k13.MONOTONE))
def test_reference_priorities_are_monotone_without_cummin(form):
    lm = _lm(16, 50, 32, 1)
    ids, val = k13.principled_scores_reference(lm, range(49, 50), 20, form, floor=3)
    assert ids.shape == (16, 20) and (val >= 0).all()
    assert (val[:, 1:] <= val[:, :-1] * (1 + 1e-6) + 1e-12).all()


def test_wrow_forms_are_the_only_non_monotone_forms():
    assert {f for f in FORMS if f not in k13.MONOTONE} == {"renorm_l1_wrow", "renorm_l2_wrow", "renorm_l15_wrow"}


def test_r1_form_is_gate19_residual():
    lm = _lm(16, 50, 32, 2)
    mand = range(49, 50)
    ids, val = k13.principled_scores_reference(lm, mand, 20, "r1")
    ids_r, res = k9.residual_scores_reference(lm, mand, 20)
    assert torch.equal(ids, ids_r)
    assert torch.allclose(val.double(), res.double(), rtol=1e-6, atol=1e-7)


def test_geo_row_dominates_r1_and_equals_it_without_mandatory_mass():
    lm = _lm(16, 50, 32, 3)
    mand = range(49, 50)
    _, r1 = k13.principled_scores_reference(lm, mand, 20, "r1")
    _, geo = k13.principled_scores_reference(lm, mand, 20, "r1_geo_row")
    assert (geo >= r1 * (1 - 1e-6)).all()
    lm2 = lm.clone()
    lm2[:, 49] = -math.inf                                                     # zero mandatory mass: R_{i,0} = 1
    _, r1b = k13.principled_scores_reference(lm2, mand, 20, "r1")
    _, geob = k13.principled_scores_reference(lm2, mand, 20, "r1_geo_row")
    _, geou = k13.principled_scores_reference(lm2, mand, 20, "r1_geo_unit")
    assert torch.allclose(geob, r1b, rtol=1e-6) and torch.allclose(geou, r1b, rtol=1e-6)


@pytest.mark.parametrize("beta", ["025", "075"])
def test_pow_family_interpolates_r1_and_geo(beta):
    lm = _lm(8, 40, 32, 4)
    mand = range(39, 40)
    _, r1 = k13.principled_scores_reference(lm, mand, 15, "r1")
    _, pw = k13.principled_scores_reference(lm, mand, 15, f"r1_pow_row_{beta}")
    assert (pw >= r1 * (1 - 1e-6)).all()


def test_rel_form_matches_closed_form():
    lm = _lm(8, 40, 32, 5)
    mand = range(39, 40)
    inter = k13.principled_intermediates(lm, mand, 15)
    for form, c in (("r1_rel_01", 0.1), ("r1_rel_02", 0.2)):
        expect = (inter["res"] / (inter["r0"] + c)).amax(-1).clamp_min(0).float()
        assert torch.allclose(k13.form_scores(inter, form), expect)


@pytest.mark.parametrize("q", [1.0, 1.5, 2.0])
def test_renorm_gain_closed_form_matches_direct_difference(q):
    gen = torch.Generator().manual_seed(6)
    R = torch.rand(2000, generator=gen, dtype=torch.float64)
    p = torch.rand(2000, generator=gen, dtype=torch.float64) * 1.2
    g = k13.renorm_gain(R, p, q)
    eps = k13.EPS_RENORM
    pp = torch.minimum(p, R)
    a = 1 - R + eps
    d1 = pp / (a * (a + pp))
    x, y = R / a, (R - pp) / (a + pp)
    kernel = {1.0: d1, 2.0: (1 + eps) * d1 * (x + y),
              1.5: (1 + eps) * d1 * (x + (x * y).sqrt() + y) / (x.sqrt() + y.sqrt()).clamp_min(1e-30)}[q]
    assert torch.allclose(g, kernel, rtol=1e-9, atol=1e-12)
    assert (g >= 0).all()


def test_renorm_gain_is_monotone_in_residual_and_mass():
    R = torch.linspace(0, 1, 101, dtype=torch.float64)
    for q in (1.0, 1.5, 2.0):
        g = k13.renorm_gain(R, torch.full_like(R, 0.05), q)
        assert (g[1:] >= g[:-1] - 1e-12).all()
        g2 = k13.renorm_gain(torch.full_like(R, 0.6), R, q)
        assert (g2[1:] >= g2[:-1] - 1e-12).all()


def test_gf_boost_only_below_floor_and_above_tau():
    lm = _lm(16, 50, 32, 7)
    mand = range(49, 50)
    inter = k13.principled_intermediates(lm, mand, 20)
    base = k13.form_scores(inter, "r1")
    for floor in (0, 2, 5):
        s = k13.form_scores(inter, "r1_gf_005", floor=floor)
        boosted = s > 1.5
        r = torch.arange(20)[None, :]
        assert torch.equal(boosted, (r < floor) & (base > 0.05))
        assert torch.equal(s[~boosted], base[~boosted])


def test_form_floor_is_zero_except_gf():
    for form in FORMS:
        f = k13.form_floor(form, 16)
        assert f == (k10.floor_count(16, "q") if form == "r1_gf_005" else 0)


@pytest.mark.parametrize("form", MAIN + ("r1", "r1_rel_01", "renorm_l15_unit", "r1_pow_unit_075"))
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("bos", [False, True])
def test_reference_keep_is_prefix_closed_exact_budget_capped(form, batch, bos):
    units, tiles = 16 * batch, 60
    lm = _lm(units, tiles, 32, 8 + batch)
    mand = range(tiles - 1, tiles)
    gen = torch.Generator().manual_seed(9)
    q = torch.randn(units, 32, 128, generator=gen)
    k = torch.randn(units // 4, 64 * tiles, 128, generator=gen)
    cap, quota = 12, 5
    floor = _floor(form, quota)
    keep = k13.principled_reference(lm, mand, cap, 16 * quota, form=form, tiles=tiles, mandatory_tiles=mand,
                                    batch=batch, bos=bos, q=q, k=k, scale=SCALE, floor=floor)
    opt = keep[:, :tiles - 1]
    assert torch.equal(opt.reshape(batch, -1).sum(1), torch.full((batch,), 16 * quota))
    assert int(opt.sum(1).max()) <= cap and keep[:, tiles - 1].all()
    if form in k13.MONOTONE:
        bos_logit = k12.bos_logit_reference(q, k, SCALE, 4) if bos else None
        ids, _ = k13.principled_scores_reference(lm, mand, cap, form, bos_logit=bos_logit, floor=floor)
        assert _prefix_closed(keep, ids, tiles - 1)


def test_principled_skips_dead_units_without_a_floor():
    units, tiles, rows = 16, 80, 32
    lm = torch.full((units, tiles, rows), -30.)
    lm[:, tiles - 1] = 0.
    for u in range(1, units):
        if u < 4:
            lm[u, 7 + u] = 2.
        else:
            lm[u, :tiles - 1] = torch.randn(tiles - 1, rows) * 0.05 - 2.
    mand = range(tiles - 1, tiles)
    for form in MAIN[:-1]:
        keep = k13.principled_reference(lm, mand, 16, 16 * 4, form=form, tiles=tiles, mandatory_tiles=mand)
        assert int(keep[0, :tiles - 1].sum()) <= 1, form
        for u in (1, 2, 3):
            assert bool(keep[u, 7 + u]), (form, u)


def test_select_cpu_path_is_reference_and_rejects_bad_input():
    lm = _lm(16, 40, 32, 10)
    mand = range(39, 40)
    for form in FORMS:
        a = k13.select_principled(lm, mand, 10, 48, form=form, tiles=40, mandatory_tiles=mand, floor=2)
        b = k13.principled_reference(lm, mand, 10, 48, form=form, tiles=40, mandatory_tiles=mand, floor=2)
        assert torch.equal(a, b)
    with pytest.raises(ValueError):
        k13.select_principled(lm, range(10, 20), 10, 48, tiles=40, mandatory_tiles=range(10, 20))
    with pytest.raises(ValueError):
        k13.select_principled(lm, mand, 10, 48, form="l2_rowmax", tiles=40, mandatory_tiles=mand)
    with pytest.raises(ValueError):
        k13.select_principled(lm.double(), mand, 10, 48, tiles=40, mandatory_tiles=mand)


def test_non_gf_forms_ignore_the_floor_argument():
    lm = _lm(16, 40, 32, 11)
    mand = range(39, 40)
    for form in MAIN[:-1]:
        a = k13.select_principled(lm, mand, 10, 48, form=form, tiles=40, mandatory_tiles=mand, floor=0)
        b = k13.select_principled(lm, mand, 10, 48, form=form, tiles=40, mandatory_tiles=mand, floor=4)
        assert torch.equal(a, b)


# ----------------------------------------------------------------------------- CPU: fast lse references

@pytest.mark.parametrize("deg", [2, 3, 4])
def test_ex2_poly_relative_error_bound(deg):
    x = torch.linspace(-20, 0, 400001)
    got = k13.ex2_poly_reference(x, deg).double()
    exact = torch.exp2(x.double())
    rel = ((got - exact) / exact).abs().max().item()
    assert rel <= k13.POLY_REL_ERR[deg] * 1.02 + 2e-7


def test_ex2_poly_clamps_and_is_finite():
    y = k13.ex2_poly_reference(torch.tensor([-1e4, -50., -20., -0.5, 0.]), 3)
    assert torch.isfinite(y).all() and (y > 0).all()
    assert abs(y[-1].item() - 1) < 1e-4


def test_poly_masks_fractions_and_layout():
    m = k13.poly_mask(64)
    assert [int(m[c].sum()) for c in (0, 1, 2, 4)] == [0, 16, 32, 64]
    cols = torch.nonzero(m[1]).flatten().tolist()
    assert cols == [c for c in range(64) if c % 2 == 0 and (c >> 3) % 2 == 0]
    assert bool((m[1] <= m[2]).all())


@pytest.mark.parametrize("split,deg", NUMERICS)
def test_fast_tile_values_close_to_exact_logsumexp(split, deg):
    gen = torch.Generator().manual_seed(12)
    d2 = torch.randn(6, 9, 64, generator=gen) * 4
    got = k13._fast_tile_values(d2, dict(split=split, deg=deg))
    exact = torch.logsumexp(d2.double() / k13.LOG2E, -1)
    assert (got.double() - exact).abs().max().item() < 2e-3


def _cpu_llada(length, seed):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(16, 32, 128, generator=gen).bfloat16()
    k = torch.randn(4, length, 128, generator=gen).bfloat16()
    k[:, 0] *= 4
    tiles = k10.tile_count(length)
    m0 = tiles - 1
    f8 = k10.FP8Keys(4, length + 64, 128, "cpu").extend(k, 64 * m0)
    return q, k, f8, m0, tiles


@pytest.mark.parametrize("split,deg", NUMERICS)
def test_llada_fast_reference_vs_frozen_reference(split, deg):
    q, k, f8, m0, tiles = _cpu_llada(1000, 13)
    fr = k11.llada_allrow_reference(q, k, f8.buf, f8.chan, SCALE, m0, 1000, mode="lse")
    fa = k13.llada_fast_lse_reference(q, k, f8.buf, f8.chan, SCALE, m0, 1000, numerics=dict(split=split, deg=deg))
    assert torch.equal(fa[:, m0:], fr[:, m0:])
    assert (fa - fr).abs().max().item() < 0.005


def test_llada_fast_cpu_wrapper_is_reference():
    q, k, f8, m0, tiles = _cpu_llada(900, 14)
    a = k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, SCALE, m0, 900)
    b = k13.llada_fast_lse_reference(q, k, f8.buf, f8.chan, SCALE, m0, 900)
    assert torch.equal(a, b)
    with pytest.raises(ValueError):
        k13.llada_fp8_fast_lse_discovery(q[:8], k, f8.buf, f8.chan, SCALE, m0, 900)


def test_dg_fast_reference_vs_frozen_reference():
    gen = torch.Generator().manual_seed(15)
    length, n, ps = 1300, 200, 16
    pages = (length + ps - 1) // ps + 3
    cache = torch.randn(pages, 2, ps, 1024, generator=gen).bfloat16() * 0.2
    table = torch.randperm(pages, generator=gen)[:pages - 3].int()
    q = (torch.randn(n, 16, 512, generator=gen).bfloat16() * 0.2).transpose(0, 1)
    m0 = (length - 256) // 64
    f8 = k10.FP8Keys(2, length + 64, 512, "cpu").extend(cache, 64 * m0, table)
    fr = k11.dg_allrow_reference(q, cache, table, f8.buf, f8.chan, m0, length, mode="lse")
    fa = k13.dg_fast_lse_reference(q, cache, table, f8.buf, f8.chan, m0, length)
    fin = torch.isfinite(fr)
    assert torch.equal(fin, torch.isfinite(fa))
    assert torch.equal(fa[:, m0:][fin[:, m0:]], fr[:, m0:][fin[:, m0:]])
    assert (fa[fin] - fr[fin]).abs().max().item() < 0.005


def test_launch_tables_resolve_by_kv_and_tiles():
    assert k13.llada_fast_launch(4, 66)["tpp"] == 4
    assert k13.llada_fast_launch(4, 530)["tpp"] == 16
    assert k13.llada_fast_launch(4, 2048)["tpp"] == 64
    assert k13.llada_fast_launch(16, 530) == dict(tpp=64, tpi=4, warps=8, stages=3)
    assert k13.llada_fast_launch(16, 2048) == dict(tpp=128, tpi=2, warps=4, stages=3)
    assert k13.llada_fast_launch(64, 2048) == {k: int(v) for k, v in k13.LLADA_FAST_CFG.items()}
    assert k13.dg_fast_launch(705)["rows"] == 128 and k13.dg_fast_launch(2048)["rows"] == 16


def test_install_adoption_round_trip(tmp_path):
    saved = (dict(k13.FAST_NUMERICS), k13.LLADA_FAST_TABLE, dict(k13.LLADA_FAST_CFG), k13.DG_FAST_TABLE,
             dict(k13.DG_FAST_CFG), k13.ADOPTION)
    try:
        rec = dict(adopted=True, numerics=dict(split=2, deg=3),
                   llada_table=[dict(max_kv=4, max_tiles=1 << 30, tpp=32, tpi=2, warps=8, stages=2)],
                   llada_default=dict(tpp=64, tpi=2, warps=8, stages=3),
                   dg_table=[dict(max_work=1 << 30, tpp=32, tpi=1, warps=8, stages=2, rows=64)],
                   dg_default=dict(tpp=64, tpi=1, warps=8, stages=3, rows=32))
        p = tmp_path / "fast_lse_adoption.json"
        p.write_text(json.dumps(rec))
        k13.install_adoption(p)
        assert k13.FAST_NUMERICS == dict(split=2, deg=3)
        assert k13.llada_fast_launch(4, 5000)["tpp"] == 32 and k13.dg_fast_launch(5000)["rows"] == 64
        k13.require_adoption()
        p.write_text(json.dumps(dict(adopted=False)))
        k13.install_adoption(p)
        with pytest.raises(RuntimeError):
            k13.require_adoption()
    finally:
        k13.FAST_NUMERICS.clear()
        k13.FAST_NUMERICS.update(saved[0])
        (k13.LLADA_FAST_TABLE, k13.LLADA_FAST_CFG, k13.DG_FAST_TABLE, k13.DG_FAST_CFG,
         k13.ADOPTION) = saved[1], saved[2], saved[3], saved[4], saved[5]


# ----------------------------------------------------------------------------- interpreter (kernel bodies on CPU)

@triton.jit
def _sum2_probe(X, Out, M: tl.constexpr, TPI: tl.constexpr, SPLIT: tl.constexpr, DEG: tl.constexpr):
    i = tl.arange(0, M)[:, None, None] * (TPI * 64) + tl.arange(0, TPI)[None, :, None] * 64 \
        + tl.arange(0, 64)[None, None, :]
    s = k13._tile_sum2(tl.load(X + i), M, TPI, SPLIT, DEG)
    tl.store(Out + tl.arange(0, M)[:, None] * TPI + tl.arange(0, TPI)[None, :], s)


def _sum2_expect(x, split, deg):
    pm = k13.poly_mask(64)[split]
    return torch.where(pm, k13.ex2_poly_reference(x, deg), torch.exp2(x)).double().sum(-1)


@interp
@pytest.mark.parametrize("split,deg", NUMERICS + ((1, 2), (4, 3)))
@pytest.mark.parametrize("tpi", [1, 2])
def test_interpreter_tile_sum2_split_layout(split, deg, tpi):
    gen = torch.Generator().manual_seed(16)
    x = -torch.rand(16, tpi, 64, generator=gen) * 12
    out = torch.empty(16, tpi)
    _sum2_probe[(1,)](x, out, 16, tpi, split, deg)
    assert torch.allclose(out.double(), _sum2_expect(x, split, deg), rtol=2e-6)


@interp
@pytest.mark.parametrize("form", MAIN + ("r1", "r1_rel_02", "r1_pow_unit_025", "renorm_l15_wrow"))
@pytest.mark.parametrize("bos", [False, True])
def test_interpreter_select_principled_matches_reference(form, bos):
    units, tiles, rows = 32, 50, 32
    lm = _lm(units, tiles, rows, 17)
    mand = range(tiles - 1, tiles)
    gen = torch.Generator().manual_seed(18)
    q = torch.randn(units, rows, 128, generator=gen)
    k = torch.randn(units // 4, 64 * tiles, 128, generator=gen)
    work = k13.FloorWorkspace(units, tiles, rows, 12, tiles, "cpu")
    floor = _floor(form, 4)
    kw = dict(form=form, tiles=tiles, mandatory_tiles=mand, batch=2, bos=bos, q=q, k=k, scale=SCALE, floor=floor)
    got = k13.select_principled(lm, mand, 12, 16 * 4, workspace=work, **kw).clone()
    ref = k13.principled_reference(lm, mand, 12, 16 * 4, **kw)
    assert (got != ref).sum().item() <= 2
    bos_logit = k12.bos_logit_reference(q, k, SCALE, 4) if bos else None
    frac, bad = _score_mismatches(work.ids[:, :12].long(), work.rmat[:, :12], lm, mand, 12, form,
                                  bos_logit=bos_logit, floor=floor)
    assert frac > 0.95 and bad == 0, (frac, bad)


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


_CACHE = {}


def _llada(length, seed, batch=1):
    key = ("llada", length, seed, batch)
    if key not in _CACHE:
        _CACHE.clear()
        gen = torch.Generator(device="cuda").manual_seed(seed)
        q = torch.randn(16 * batch, 32, 128, device="cuda", generator=gen).bfloat16()
        k = torch.randn(4 * batch, length, 128, device="cuda", generator=gen).bfloat16()
        v = torch.randn(4 * batch, length, 128, device="cuda", generator=gen).bfloat16()
        k[:, 0] *= 4                                                        # BOS-like key
        _CACHE[key] = (q, k, v)
    return _CACHE[key]


def _f8(k, length, batch=1):
    tiles = k10.tile_count(length)
    m0 = tiles - 1
    return k10.FP8Keys(4 * batch, length + 64, 128, "cuda").extend(k, 64 * m0), m0, tiles


def _llada_lm(q, k, length, batch=1):
    f8, m0, tiles = _f8(k, length, batch)
    return k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, mode="lse"), m0, tiles


def _dg(n, length, seed, ps=16):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    pages = (length + ps - 1) // ps + 3
    cache = torch.randn(pages, 2, ps, 1024, device="cuda", generator=gen).bfloat16() * 0.2
    table = torch.randperm(pages, device="cuda", generator=gen)[:pages - 3].int()
    query = torch.randn(n, 16, 512, device="cuda", generator=gen).bfloat16() * 0.2
    return cache, table, query.transpose(0, 1)


def _dg_ext(cache, table, q, length, dmode="lse", disc="afp8"):
    tiles = k10.tile_count(length)
    m0 = (length - 256) // 64
    f8 = k10.FP8Keys(2, length + 64, 512, "cuda").extend(cache, 64 * m0, table)
    units = 16 * ((q.shape[1] + 127) // 128)
    ext = torch.empty(units, tiles + 1, 128, device="cuda")
    if disc == "fast":
        k13.dg_fp8_fast_lse_discovery(q, cache, table, f8.buf, f8.chan, m0, length, out=ext)
    else:
        k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, length, mode=dmode, out=ext)
    return ext, f8, m0, tiles


# ----------------------------------------------------------------------------- CUDA: principled selector parity

@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(3968, 1), (33857, 1), (33857, 4), (33857, 8), (131072, 1), (131072, 4)])
@pytest.mark.parametrize("bos", [False, True])
@pytest.mark.parametrize("form", MAIN)
def test_cuda_select_principled_matches_reference(length, batch, bos, form):
    q, k, _ = _llada(length, length + 3, batch)
    lm, m0, tiles = _llada_lm(q, k, length, batch)
    mand = range(m0, tiles)
    budget = max(1, math.ceil(tiles * 0.05) - 1)
    cap = min(m0, max(3, 2 * budget))
    floor = _floor(form, budget)
    kw = dict(form=form, tiles=tiles, mandatory_tiles=mand, bos=bos, q=q, k=k, scale=SCALE, batch=batch,
              floor=floor)
    work = k13.FloorWorkspace(16 * batch, tiles, 32, cap, tiles, "cuda")
    gpu = k13.select_principled(lm, mand, cap, 16 * budget, workspace=work, **kw).clone()
    opt = gpu[:, :m0]
    assert torch.equal(opt.reshape(batch, -1).sum(1).cpu(), torch.full((batch,), 16 * budget))
    assert int(opt.sum(1).max()) <= cap and gpu[:, m0:].all()
    # the device commit is exact for the device priorities
    own = k12.commit_reference(work.ids[:, :cap].long().cpu(), work.rmat[:, :cap].cpu(), 16 * batch, tiles, mand,
                               16 * budget, batch=batch)
    assert torch.equal(gpu.cpu(), own)
    lmc, qc, kc = lm.cpu(), q.cpu(), k.cpu()
    ref = k13.principled_reference(lmc, mand, cap, 16 * budget, **dict(kw, q=qc, k=kc))
    assert (gpu.cpu() != ref).sum().item() <= 4 * batch
    bos_logit = k12.bos_logit_reference(qc, kc, SCALE, 4) if bos else None
    frac, bad = _score_mismatches(work.ids[:, :cap].long().cpu(), work.rmat[:, :cap].cpu(), lmc, mand, cap, form,
                                  bos_logit=bos_logit, floor=floor)
    assert frac > 0.97 and bad == 0, (frac, bad)
    if form in k13.MONOTONE:
        assert _prefix_closed(gpu.cpu(), work.ids[:, :cap].long().cpu(), m0)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("budget", [64, 256])
@pytest.mark.parametrize("form", MAIN)
def test_cuda_select_principled_dg_phantom_all_rows(budget, form):
    cache, table, q = _dg(256, 46000, budget + len(form))
    ext, _, m0, tiles = _dg_ext(cache, table, q, 46000)
    k11.bos_phantom_inplace(ext, tiles, torch.randn(32, 128, device="cuda"))
    mand, cols = range(m0, tiles), range(m0, tiles + 1)
    cap = 2 * budget
    floor = _floor(form, budget)
    work = k13.FloorWorkspace(32, tiles + 1, 128, cap, tiles, "cuda")
    gpu = k13.select_principled(ext, cols, cap, 32 * budget, form=form, tiles=tiles, mandatory_tiles=mand,
                                workspace=work, floor=floor).clone()
    ref = k13.principled_reference(ext.cpu(), cols, cap, 32 * budget, form=form, tiles=tiles, mandatory_tiles=mand,
                                   floor=floor)
    assert (gpu.cpu() != ref).sum().item() <= 4
    opt = gpu[:, :m0].sum(1)
    assert int(opt.sum()) == 32 * budget and int(opt.max()) <= cap
    frac, bad = _score_mismatches(work.ids[:, :cap].long().cpu(), work.rmat[:, :cap].cpu(), ext.cpu(), cols, cap,
                                  form, floor=floor)
    assert frac > 0.97 and bad == 0, (frac, bad)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(4100, 1), (33857, 4), (131072, 1)])
def test_cuda_r1_form_is_select_floored_r1(length, batch):
    """The ``r1`` form of the principled tail reproduces the Gate 1.9 residual tail and the Gate 1.10 floor-0
    selection on the same device inputs."""
    q, k, _ = _llada(length, 17, batch)
    lm, m0, tiles = _llada_lm(q, k, length, batch)
    mand = range(m0, tiles)
    cap = min(m0, 2 * max(1, tiles // 20))
    w1 = k13.FloorWorkspace(16 * batch, tiles, 32, cap, tiles, "cuda")
    w2 = k13.FloorWorkspace(16 * batch, tiles, 32, cap, tiles, "cuda")
    a = k13.select_principled(lm, mand, cap, 16 * cap // 2, form="r1", tiles=tiles, mandatory_tiles=mand,
                              batch=batch, bos=True, q=q, k=k, scale=SCALE, workspace=w1).clone()
    b = k10.select_floored_r1(lm, mand, cap, 16 * cap // 2, tiles=tiles, mandatory_tiles=mand, batch=batch,
                              bos=True, q=q, k=k, scale=SCALE, workspace=w2).clone()
    assert torch.equal(w1.ids, w2.ids) and torch.equal(w1.sorted, w2.sorted)
    assert (w1.rmat[:, :cap] - w2.rmat[:, :cap]).abs().max().item() <= 1e-6
    assert torch.equal(a, b)


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(3968, 1), (33857, 4), (131072, 1)])
def test_cuda_sort_is_form_independent_and_geo_dominates_r1(length, batch):
    q, k, _ = _llada(length, 19, batch)
    lm, m0, tiles = _llada_lm(q, k, length, batch)
    mand = range(m0, tiles)
    cap = min(m0, 2 * max(1, tiles // 20))
    works = {}
    for form in ("r1",) + MAIN:
        w = k13.FloorWorkspace(16 * batch, tiles, 32, cap, tiles, "cuda")
        k13.select_principled(lm, mand, cap, 16 * cap // 2, form=form, tiles=tiles, mandatory_tiles=mand,
                              batch=batch, bos=True, q=q, k=k, scale=SCALE, workspace=w, floor=1)
        works[form] = w
    for form, w in works.items():
        assert torch.equal(w.ids, works["r1"].ids) and torch.equal(w.sorted, works["r1"].sorted), form
    r1 = works["r1"].rmat[:, :cap]
    assert bool((works["r1_geo_row"].rmat[:, :cap] >= r1 * (1 - 1e-6)).all())
    assert bool((works["r1_geo_unit"].rmat[:, :cap] >= r1 * (1 - 1e-6)).all())


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("form", ("r1_geo_row", "renorm_l1_unit", "renorm_l2_wrow", "r1_gf_005"))
@pytest.mark.parametrize("commit_sort", [True, False])
def test_cuda_commit_sort_and_search_agree(form, commit_sort):
    q, k, _ = _llada(33857, 23)
    lm, m0, tiles = _llada_lm(q, k, 33857)
    mand = range(m0, tiles)
    kw = dict(form=form, tiles=tiles, mandatory_tiles=mand, bos=True, q=q, k=k, scale=SCALE, floor=_floor(form, 26))
    a = k13.select_principled(lm, mand, 52, 16 * 26, commit_sort=commit_sort, **kw).clone()
    b = k13.select_principled(lm, mand, 52, 16 * 26, commit_sort=not commit_sort, **kw).clone()
    assert torch.equal(a, b)


# ----------------------------------------------------------------------------- CUDA: fast lse discovery

@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(3968, 1), (33857, 1), (33857, 4), (131072, 1)])
@pytest.mark.parametrize("split,deg", NUMERICS)
def test_cuda_llada_fast_matches_reference(length, batch, split, deg):
    q, k, _ = _llada(length, length + 1, batch)
    f8, m0, tiles = _f8(k, length, batch)
    num = dict(split=split, deg=deg)
    got = k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, numerics=num)
    ref = k13.llada_fast_lse_reference(q, k, f8.buf, f8.chan, SCALE, m0, length, numerics=num)
    assert (got - ref).abs().max().item() < 2e-2
    assert (got - ref).abs().mean().item() < 2e-3
    frozen = k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, mode="lse")
    assert (got - frozen).abs().max().item() < 0.005


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("length,batch", [(3968, 1), (33857, 1), (66000, 1), (131072, 1), (33857, 4), (33857, 8),
                                          (131072, 4)])
def test_cuda_llada_fast_vs_frozen_lse(length, batch):
    """Adopted-numerics fast lse: < 0.005 nat from the e4fdf1e8 lse, bitwise mandatory tiles, same -inf pattern."""
    q, k, _ = _llada(length, 29, batch)
    f8, m0, tiles = _f8(k, length, batch)
    a = k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, mode="lse")
    b = k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length)
    assert torch.equal(torch.isfinite(a), torch.isfinite(b))
    assert torch.equal(a[:, m0:], b[:, m0:])
    fin = torch.isfinite(a)
    assert (a[fin] - b[fin]).abs().max().item() < 0.005


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("cfg", [dict(tpp=4, tpi=1, warps=4, stages=2), dict(tpp=16, tpi=4, warps=8, stages=3),
                                 dict(tpp=64, tpi=2, warps=8, stages=2), dict(tpp=128, tpi=2, warps=4, stages=3)])
def test_cuda_llada_fast_launch_config_invariant(cfg):
    q, k, _ = _llada(33857, 43)
    f8, m0, tiles = _f8(k, 33857)
    a = k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, SCALE, m0, 33857)
    b = k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, SCALE, m0, 33857, cfg=cfg)
    assert torch.equal(a[:, m0:], b[:, m0:])
    assert (a - b).abs().max().item() < 1e-5


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("n,length", [(256, 46000), (256, 131072), (200, 9001)])
@pytest.mark.parametrize("rows", [16, 128])
def test_cuda_dg_fast_matches_reference(n, length, rows):
    cache, table, q = _dg(n, length, n + length)
    m0 = (length - 256) // 64
    f8 = k10.FP8Keys(2, length + 64, 512, "cuda").extend(cache, 64 * m0, table)
    got = k13.dg_fp8_fast_lse_discovery(q, cache, table, f8.buf, f8.chan, m0, length, cfg=dict(rows=rows))
    ref = k13.dg_fast_lse_reference(q, cache, table, f8.buf, f8.chan, m0, length)
    fin = torch.isfinite(ref)
    assert torch.equal(fin, torch.isfinite(got))
    assert (got[fin] - ref[fin]).abs().max().item() < 2e-2


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("split,deg", [(0, 3), (4, 2)])
def test_cuda_dg_fast_numerics_match_reference(split, deg):
    cache, table, q = _dg(256, 46000, 61)
    m0 = (46000 - 256) // 64
    f8 = k10.FP8Keys(2, 46064, 512, "cuda").extend(cache, 64 * m0, table)
    num = dict(split=split, deg=deg)
    got = k13.dg_fp8_fast_lse_discovery(q, cache, table, f8.buf, f8.chan, m0, 46000, numerics=num)
    ref = k13.dg_fast_lse_reference(q, cache, table, f8.buf, f8.chan, m0, 46000, numerics=num)
    fin = torch.isfinite(ref)
    assert torch.equal(fin, torch.isfinite(got))
    assert (got[fin] - ref[fin]).abs().max().item() < 2e-2


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("n,length", [(256, 46000), (256, 131072), (200, 9001), (64, 46000)])
def test_cuda_dg_fast_vs_frozen_lse(n, length):
    cache, table, q = _dg(n, length, 47 + n)
    m0 = (length - 256) // 64
    f8 = k10.FP8Keys(2, length + 64, 512, "cuda").extend(cache, 64 * m0, table)
    a = k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, length, mode="lse")
    b = k13.dg_fp8_fast_lse_discovery(q, cache, table, f8.buf, f8.chan, m0, length)
    fin = torch.isfinite(a)
    assert torch.equal(fin, torch.isfinite(b))
    assert torch.equal(a[:, m0:][fin[:, m0:]], b[:, m0:][fin[:, m0:]])
    assert (a[fin] - b[fin]).abs().max().item() < 0.005


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("cfg", [dict(tpp=16, tpi=1, warps=8, stages=2, rows=16),
                                 dict(tpp=64, tpi=2, warps=8, stages=2, rows=64),        # tpi 2 x 3 stages > 227 KB smem
                                 dict(tpp=256, tpi=1, warps=8, stages=2, rows=128)])
def test_cuda_dg_fast_launch_config_invariant(cfg):
    cache, table, q = _dg(256, 46000, 53)
    m0 = (46000 - 256) // 64
    f8 = k10.FP8Keys(2, 46064, 512, "cuda").extend(cache, 64 * m0, table)
    a = k13.dg_fp8_fast_lse_discovery(q, cache, table, f8.buf, f8.chan, m0, 46000)
    b = k13.dg_fp8_fast_lse_discovery(q, cache, table, f8.buf, f8.chan, m0, 46000, cfg=cfg)
    fin = torch.isfinite(a)
    assert torch.equal(fin, torch.isfinite(b))
    assert (a[fin] - b[fin]).abs().max().item() < 1e-5


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("split,deg", [(1, 3), (4, 3)])
def test_cuda_tile_sum2_split_layout(split, deg):
    gen = torch.Generator(device="cuda").manual_seed(16)
    x = -torch.rand(16, 2, 64, device="cuda", generator=gen) * 12
    out = torch.empty(16, 2, device="cuda")
    _sum2_probe[(1,)](x, out, 16, 2, split, deg)
    assert torch.allclose(out.double().cpu(), _sum2_expect(x.cpu(), split, deg), rtol=1e-5)


# ----------------------------------------------------------------------------- CUDA: recompiles and graph capture

@cuda
@pytest.mark.cuda
def test_cuda_gate113_zero_recompile_unseen_lengths():
    gen = torch.Generator(device="cuda").manual_seed(21)
    qa = torch.randn(16, 32, 128, device="cuda", generator=gen).bfloat16()
    ka = torch.randn(4, 70000, 128, device="cuda", generator=gen).bfloat16()
    cache, table, qd = _dg(256, 80000, 22)

    def run(length):
        q, k = qa, ka[:, :length]
        tiles = k10.tile_count(length)
        m0 = tiles - 1
        budget = max(2, tiles // 20)
        cap = min(m0, 2 * budget)
        f8 = k10.FP8Keys(4, length + 64, 128, "cuda").extend(k, 64 * m0)
        for lm in (k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, mode="lse"),
                   k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length)):
            for form in FORMS:
                k13.select_principled(lm, range(m0, tiles), cap, 16 * budget, form=form, tiles=tiles,
                                      mandatory_tiles=range(m0, tiles), bos=True, q=q, k=k, scale=SCALE,
                                      floor=_floor(form, budget))
        dl = length + 9000
        dt = k10.tile_count(dl)
        dm0 = (dl - 256) // 64
        db = 8 if dt < 300 else 64
        g8 = k10.FP8Keys(2, dl + 64, 512, "cuda").extend(cache, 64 * dm0, table)
        ext = torch.empty(32, dt + 1, 128, device="cuda")
        for fast in (False, True):
            if fast:
                k13.dg_fp8_fast_lse_discovery(qd, cache, table, g8.buf, g8.chan, dm0, dl, out=ext)
            else:
                k11.dg_fp8_allrow_discovery(qd, cache, table, g8.buf, g8.chan, dm0, dl, mode="lse", out=ext)
            k11.bos_phantom_inplace(ext, dt, ext[:, 1])
            for form in FORMS:
                k13.select_principled(ext, range(dm0, dt + 1), 2 * db, 32 * db, form=form, tiles=dt,
                                      mandatory_tiles=range(dm0, dt), floor=_floor(form, db))
        torch.cuda.synchronize()

    for length in (3001, 33000, 66000):                    # warm the pow2 buckets
        run(length)
    with Compiles() as c:
        for length in (3100, 3500, 33100, 33777, 67000):          # unseen lengths, same pow2 buckets
            run(length)
    assert c.count == 0, f"{c.count} recompiles on unseen lengths: {c.names}"


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("form", ("r1_geo_row", "renorm_l1_unit", "renorm_l2_wrow", "r1_gf_005"))
@pytest.mark.parametrize("disc", ["afp8", "fast"])
def test_cuda_llada_refresh_chain_one_graph(form, disc):
    """All-row FP8 discovery (frozen or fast lse) + principled select + bos + FoldedSparse held call, captured in one
    CUDA graph."""
    from experiments import gate1_8_kernels as k8
    length = 33500
    q, k, v = _llada(length, 31)
    f8, m0, tiles = _f8(k, length)
    lm = torch.empty(16, tiles, 32, device="cuda")
    budget = 26
    fw = k13.FloorWorkspace(16, tiles, 32, 2 * budget, tiles, "cuda")
    sparse = k8.FoldedSparse(16, tiles, 4, SCALE, "cuda")

    def refresh():
        if disc == "fast":
            k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, out=lm)
        else:
            k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, SCALE, m0, length, mode="lse", out=lm)
        keep = k13.select_principled(lm, range(m0, tiles), 2 * budget, 16 * budget, form=form, tiles=tiles,
                                     mandatory_tiles=range(m0, tiles), bos=True, q=q, k=k, scale=SCALE,
                                     workspace=fw, floor=_floor(form, budget))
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
@pytest.mark.parametrize("form", ("r1_geo_row", "renorm_l1_unit", "renorm_l2_wrow", "r1_gf_005"))
@pytest.mark.parametrize("disc", ["afp8", "fast"])
def test_cuda_dg_refresh_chain_one_graph(form, disc):
    cache, table, q = _dg(256, 46000, 31)
    tiles = k10.tile_count(46000)
    m0 = (46000 - 256) // 64
    f8 = k10.FP8Keys(2, 46064, 512, "cuda").extend(cache, 64 * m0, table)
    ext = torch.empty(32, tiles + 1, 128, device="cuda")
    bos = torch.randn(32, 128, device="cuda")
    fw = k13.FloorWorkspace(32, tiles + 1, 128, 128, tiles, "cuda")

    def refresh():
        if disc == "fast":
            k13.dg_fp8_fast_lse_discovery(q, cache, table, f8.buf, f8.chan, m0, 46000, out=ext)
        else:
            k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, 46000, mode="lse", out=ext)
        k11.bos_phantom_inplace(ext, tiles, bos)
        return k13.select_principled(ext, range(m0, tiles + 1), 128, 32 * 64, form=form, tiles=tiles,
                                     mandatory_tiles=range(m0, tiles), workspace=fw, floor=_floor(form, 64))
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
