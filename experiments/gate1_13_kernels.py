"""Gate 1.13 kernels: the zero-``cummin`` first-principles allocator (``select_principled``) and the fast Hopper
``lse`` all-row FP8 discovery (``llada_fp8_fast_lse_discovery`` / ``dg_fp8_fast_lse_discovery``).

New operators (the Gate 1.7-1.12 kernels are imported read-only and reused unchanged; the frozen Gate 1.11 kernel
``experiments/gate1_11_kernels.py`` sha256 ``e4fdf1e8...`` is the reference):

* ``select_principled``: fixed budget ``K = U * B`` per request, cap ``CAP`` per unit, exact ``bos_subtract``. The
  per-unit ranking is the verified Gate 1.9/1.10 parallel path (Gate 1.7 ``_normalize_v2`` / ``_rank_v2``, Gate 1.9
  ``_bos_fix``); ``_principled_tail`` replaces Gate 1.9's ``_residual_tail`` (same descending sort of the unit key
  ``p_{u,(r)} = max_i p_{i,pi(r)}`` and the same row residuals ``R_{i,r} = 1 - p_mand,i - p_bos,i - sum_{m<r}
  p_{i,pi(m)}``, so ``R_{i,0} = 1 - p_mand,i - p_bos,i`` is the row's optional mass) and writes the priority of
  rank ``r`` of form

  - ``r1``              ``R_{u,r} = max_i R_{i,r}`` (Gate 1.9 R1; reference);
  - ``r1_pow_row(b)``   ``max_i R_{i,r} / max(R_{i,0}, 1e-6)^b`` (``r1_geo_row`` = ``b = 1/2``);
  - ``r1_pow_unit(b)``  ``R_{u,r} / max(R_{u,0}, 1e-6)^b`` with ``R_{u,0} = max_i R_{i,0}`` (``r1_geo_unit``);
  - ``r1_rel(c)``       ``max_i R_{i,r} / (R_{i,0} + c)`` (diagnostic);
  - ``renorm_unit(q)``  ``Phi_q(R) - Phi_q(R - p')`` on ``(R, p) = (R_{u,r}, p_{u,(r)})``, ``p' = min(p, R)``,
                        ``Phi_q = (R / (1 - R + eps))^q``, eps = 1e-2 fixed: ``q = 1`` is evaluated as the
                        directive's closed form ``p' / ((1 - R + eps)(1 - R + p' + eps))`` (= the exact difference
                        divided by the constant ``1 + eps``), ``q = 2`` as ``(Phi_1(R) - Phi_1(R'))(Phi_1(R) +
                        Phi_1(R'))`` and ``q = 3/2`` by the matching cancellation-free factorisation;
  - ``renorm_wrow(q)``  the same on the worst-residual row ``i* = argmax_i R_{i,r}`` (``p = p_{i*,pi(r)}``; ties: the
                        largest ``p``) - Stage 0 diagnostic of the DiffusionGemma 128-row mismatch (not monotone
                        in ``r`` in general);
  - ``r1_gf(tau)``      ``R_{u,r}``, boosted above every other key when ``r < floor`` AND ``R_{u,r} > tau``
                        (diagnostic mechanism control only).

  Every production form except ``renorm_wrow`` is a pointwise max of per-row sequences that are non-increasing in
  ``r`` (or a function non-decreasing in both ``R_{u,r}`` and the sorted key ``p_{u,(r)}``), so the priorities are
  non-increasing in rank with **no** ``cummin`` / ``tl.associative_scan``; the Gate 1.10 ``_floor_commit``
  (``FLOOR = 0``) keeps the global top-``K`` keys ``(priority bits, lower rank, lower unit)``.
* ``llada_fp8_fast_lse_discovery`` / ``dg_fp8_fast_lse_discovery``: the frozen Gate 1.11 single-launch all-row
  FP8 WGMMA ``lse`` discovery with (i) inline-PTX ``lg2.approx.ftz.f32`` in place of the ``__nv_log2f`` routine and
  (ii) FA4-style FP32-FMA polynomial ``exp2`` on a fixed register-local subset of every tile's 64 columns
  (``split``: 0 = all ``ex2.approx`` SFU, 1 = 25 % polynomial, 2 = 50 %, 4 = 100 %): ``x >= -20`` clamp,
  ``n = round(x)`` by the ``1.5 * 2^23`` magic add, ``f = x - n``, a degree-``deg`` minimax polynomial for ``2^f`` on
  ``[-1/2, 1/2]`` (Horner FMAs) and ``2^n`` by the integer exponent add ``bits(y) << 23``. The mandatory program and
  the ``amax`` path are bitwise the frozen kernel. Launch tables are ``lse``-specific (Stage 1A bench).

Runtime geometry (lengths, tile counts, caps, floors, chunking) is ``do_not_specialize``; tensor strides keep
Triton's default 16-divisibility specialisation (``cp.async`` pipelining, as Gate 1.11). Plain-torch references
(``*_reference``) are what the tests compare against.
"""
import math

import torch
import triton
import triton.language as tl

from experiments import gate1_7_dllm_kernels as g7
from experiments import gate1_9_kernels as k9
from experiments import gate1_10_kernels as k10
from experiments import gate1_11_kernels as k11
from experiments import gate1_12_kernels as k12

KV_TILE = 64
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
EPS_RENORM = 1e-2            # fixed numerical clamp of the renormalisation barrier (not tuned)
R0_FLOOR = 1e-6
INTERPRET = k9.INTERPRET
tile_count = k10.tile_count
FloorWorkspace = k10.FloorWorkspace

# kernel mode codes
M_R1, M_POW_ROW, M_POW_UNIT, M_REL, M_RENORM_UNIT, M_RENORM_WROW, M_GF = 0, 1, 2, 3, 4, 5, 6
Q_CODE = {1.0: 0, 1.5: 1, 2.0: 2}

FORMS = {
    # first-principles zero-parameter candidates
    "r1_geo_row": dict(mode=M_POW_ROW, beta=0.5),
    "r1_geo_unit": dict(mode=M_POW_UNIT, beta=0.5),
    "renorm_l1_unit": dict(mode=M_RENORM_UNIT, q=1.0),
    "renorm_l1_wrow": dict(mode=M_RENORM_WROW, q=1.0),
    "renorm_l2_unit": dict(mode=M_RENORM_UNIT, q=2.0),
    "renorm_l2_wrow": dict(mode=M_RENORM_WROW, q=2.0),
    # pre-logged Wave 2 refinement points only
    "renorm_l15_unit": dict(mode=M_RENORM_UNIT, q=1.5),
    "renorm_l15_wrow": dict(mode=M_RENORM_WROW, q=1.5),
    "r1_pow_row_025": dict(mode=M_POW_ROW, beta=0.25),
    "r1_pow_row_075": dict(mode=M_POW_ROW, beta=0.75),
    "r1_pow_unit_025": dict(mode=M_POW_UNIT, beta=0.25),
    "r1_pow_unit_075": dict(mode=M_POW_UNIT, beta=0.75),
    # diagnostic references / mechanism control
    "r1_rel_01": dict(mode=M_REL, c=0.1),
    "r1_rel_02": dict(mode=M_REL, c=0.2),
    "r1_gf_005": dict(mode=M_GF, tau=0.05, floor="q"),
    "r1": dict(mode=M_R1),
}
MONOTONE = {f for f, s in FORMS.items() if s["mode"] != M_RENORM_WROW}


def _pow2(x):
    return triton.next_power_of_2(max(int(x), 1))


def form_floor(form, quota):
    """Per-unit floor of a form at per-unit budget ``quota`` (only ``r1_gf_*``: floor(B / 4))."""
    spec = FORMS[form]
    return k10.floor_count(int(quota), spec["floor"]) if spec.get("floor") else 0


# --------------------------------------------------------------------------
# Zero-cummin principled allocator
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["T", "R", "CAP", "FLOOR", "BETA", "CREL", "TAU"])
def _principled_tail(LM, Total, Mandatory, Scores, Pbos, Sorted, Rmat, Ids, T, R, CAP, FLOOR, BETA, CREL, TAU,
                     BT: tl.constexpr, BC: tl.constexpr, BR: tl.constexpr, RB: tl.constexpr, BOS: tl.constexpr,
                     MODE: tl.constexpr, QC: tl.constexpr):
    """Per unit after the parallel normalise / rank (/ bos fix): descending sort of the tile keys, then the
    principled priority of each of the top-``CAP`` ranks -> ``Rmat`` (``-1`` = invalid), columns -> ``Ids``; the
    layout ``k10._floor_commit`` reads. No cummin / associative scan."""
    u = tl.program_id(0)
    every = tl.arange(0, BT)
    keys = tl.sort(tl.load(Scores + u.to(tl.int64) * T + every, every < T, -2), descending=True)
    tl.store(Sorted + u.to(tl.int64) * BT + every, keys)
    tl.debug_barrier()
    rank = tl.arange(0, BC)
    top = tl.load(Sorted + u.to(tl.int64) * BT + rank, (rank < CAP) & (rank < BT), -2)
    ok = (rank < CAP) & (top >= 0)
    col = tl.where(ok, T - 1 - (top & 0xFFFFFFFF).to(tl.int32), 0)
    worst = tl.full((BC,), -float("inf"), tl.float32)
    best = tl.full((BC,), -float("inf"), tl.float32)
    wp = tl.zeros((BC,), tl.float32)
    r0u = tl.max(tl.full((RB,), -float("inf"), tl.float32), 0)
    for r0 in range(0, R, RB):
        rr = r0 + tl.arange(0, RB)
        rmask = rr < R
        tot = tl.load(Total + u * R + rr, rmask, -float("inf"))
        lv = rmask & (tot > -float("inf"))
        md = tl.load(Mandatory + u * R + rr, rmask, 1.)
        lm = tl.load(LM + (u * T + col[:, None]).to(tl.int64) * R + rr[None, :], ok[:, None] & rmask[None, :],
                     -float("inf"))
        p = tl.where(lv[None, :], tl.exp(lm - tl.where(lv, tot, 0.)[None, :]), 0.)
        if BOS:
            pb = tl.load(Pbos + u * R + rr, rmask, 0.)
            p = tl.where((col == 0)[:, None], tl.maximum(p - pb[None, :], 0.), p)
        before = tl.cumsum(p, 0) - p
        res = tl.where(lv[None, :], 1. - md[None, :] - before, -float("inf"))
        cm = tl.max(res, 1)
        if MODE == 5:
            pw = tl.max(tl.where(res == cm[:, None], p, -1.), 1)
            wp = tl.where(cm > worst, pw, tl.where(cm == worst, tl.maximum(wp, pw), wp))
        worst = tl.maximum(worst, cm)
        rz = 1. - md
        if MODE == 1:
            den = tl.exp2(BETA * tl.log2(tl.maximum(rz, 1e-6)))
            best = tl.maximum(best, tl.max(res / den[None, :], 1))
        if MODE == 3:
            best = tl.maximum(best, tl.max(res / (rz + CREL)[None, :], 1))
        if MODE == 2:
            r0u = tl.maximum(r0u, tl.max(tl.where(lv, rz, -float("inf")), 0))
    rv = tl.maximum(worst, 0.)
    if MODE == 1 or MODE == 3:
        score = tl.maximum(best, 0.)
    elif MODE == 2:
        score = rv / tl.exp2(BETA * tl.log2(tl.maximum(r0u, 1e-6)))
    elif MODE == 4 or MODE == 5:
        if MODE == 4:
            pk = (top >> 32).to(tl.int32).to(tl.float32, bitcast=True)
        else:
            pk = wp
        pk = tl.where(ok, tl.maximum(pk, 0.), 0.)
        pp = tl.minimum(pk, rv)
        a = 1. - rv + 0.01
        d1 = pp / (a * (a + pp))
        if QC == 0:
            score = d1
        else:
            x = rv / a
            y = (rv - pp) / (a + pp)
            if QC == 2:
                score = 1.01 * d1 * (x + y)
            else:
                sx = tl.sqrt(x)
                sy = tl.sqrt(y)
                score = 1.01 * d1 * (x + sx * sy + y) / tl.maximum(sx + sy, 1e-30)
    elif MODE == 6:
        boost = (rank < FLOOR) & (rv > TAU)
        score = tl.where(boost, (rv.to(tl.int32, bitcast=True) | 0x40000000).to(tl.float32, bitcast=True), rv)
    else:
        score = rv
    tl.store(Rmat + u.to(tl.int64) * BC + rank, tl.where(ok, score, -1.))
    tl.store(Ids + u.to(tl.int64) * BC + rank, col)


def _tail_args(form):
    spec = FORMS[form]
    q = spec.get("q", 1.0)
    return spec["mode"], Q_CODE[q], float(spec.get("beta", 0.5)), float(spec.get("c", 0.1)), \
        float(spec.get("tau", 0.05))


def select_principled(log_mass, mandatory_cols, cap, total, *, form="r1_geo_row", tiles, mandatory_tiles, batch=1,
                      bos=False, q=None, k=None, scale=1., units_per_kv=4, workspace=None, commit_sort=None,
                      floor=0):
    """Keep map ``[U, tiles]`` of the principled form ``form`` (``FORMS``): the global top-``total`` priorities per
    request (``U / batch`` units each), cap ``cap`` per unit, **no cummin**. Identity columns with the mandatory
    columns last (``mandatory_cols.stop == width``; DiffusionGemma passes the bos-phantom column as mandatory).
    ``bos`` (LLaDA layout) moves token 0's exact probability from tile 0 into the mandatory mass (``q [U, R, D]``
    any strides, ``k [U / units_per_kv, L, D]``). ``floor`` is used only by ``r1_gf_*`` (boost of ranks
    ``< floor`` with ``R_{u,r} > tau``; pass ``form_floor(form, quota)``); every other form ignores it (zero
    floor). Same arguments as ``k12.select_l2mr`` otherwise."""
    if form not in FORMS:
        raise ValueError(f"Unknown principled form {form}")
    units, width, rows = log_mass.shape
    if not log_mass.is_contiguous() or log_mass.dtype != torch.float32:
        raise ValueError("Expected contiguous FP32 log masses")
    if units % batch or mandatory_cols.stop != width or width > 4096:
        raise ValueError("Unsupported principled geometry")
    cap = max(0, min(cap, width - len(mandatory_cols)))
    floor = min(int(floor), cap) if FORMS[form]["mode"] == M_GF else 0
    if not log_mass.is_cuda and not INTERPRET:
        return principled_reference(log_mass, mandatory_cols, cap, total, form=form, tiles=tiles,
                                    mandatory_tiles=mandatory_tiles, batch=batch, bos=bos, q=q, k=k, scale=scale,
                                    units_per_kv=units_per_kv, floor=floor)
    work = workspace or FloorWorkspace(units, width, rows, cap, tiles, log_mass.device)
    m0, m1 = mandatory_cols.start, mandatory_cols.stop
    g7._normalize_v2[(units, triton.cdiv(rows, 4))](log_mass, work.total, work.mand, width, rows, m0, m1,
                                                     _pow2(width), 4)
    g7._rank_v2[(units, triton.cdiv(width, 16))](log_mass, work.total, work.scores, width, rows, m0, m1, 16,
                                                 _pow2(rows))
    if bos:
        k9._bos_fix[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, q, k, width, rows, m0,
                              q.stride(0), q.stride(1), k.stride(0), units_per_kv, float(scale), _pow2(rows),
                              q.shape[-1], num_warps=4)
    mode, qc, beta, crel, tau = _tail_args(form)
    _principled_tail[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, work.sorted, work.rmat,
                               work.ids, width, rows, cap, floor, beta, crel, tau, work.bw, work.bc, _pow2(rows),
                               4 if rows <= 32 else 8, bos, mode, qc, num_warps=4 if width <= 256 else 8)
    per = units // batch
    if _pow2(per) * work.bc > 4096:                       # register-sort limit: capture-safe torch commit
        return k10._floor_commit_torch(work, per, batch, cap, total, None, 0, mandatory_tiles, False)
    sort = _pow2(per) * work.bc <= k10.SORT_LIMIT if commit_sort is None else commit_sort
    k10._floor_commit[(batch,)](work.rmat, work.ids, work.sorted, work.keep, per, cap, int(total), tiles,
                                mandatory_tiles.start, mandatory_tiles.stop, -1, 0, work.bw, work.bc, _pow2(per),
                                min(256, _pow2(tiles)), bool(sort), False,
                                num_warps=4 if _pow2(per) * work.bc <= 1024 else 8)
    return work.keep


# ----------------------------------------------------------------------------- FP64 references

def _phi1(r):
    return r / (1 - r + EPS_RENORM)


def renorm_gain(R, p, q):
    """FP64 exact ``Phi_q(R) - Phi_q((R - p)_+)`` scaled as the kernel (q = 1: divided by ``1 + eps``)."""
    pp = torch.minimum(p, R)
    rp = R - pp
    d = _phi1(R) ** q - _phi1(rp) ** q
    return d / (1 + EPS_RENORM) if q == 1.0 else d


def principled_intermediates(log_mass, mandatory_cols, cap, *, bos_logit=None):
    """FP64 shared intermediates of every form: sorted columns ``ids [U, cap]``, per-row ``p`` at those columns
    ``pk [U, cap, R]``, row residuals ``res [U, cap, R]`` (``-inf`` on dead rows), ``R_{i,0}`` ``r0 [U, 1, R]``,
    live rows ``liv [U, 1, R]`` and the unit key ``key [U, cap]`` (the FP32 sort key)."""
    units, width, rows = log_mass.shape
    p, mand, live, ukey = k12.unit_probabilities(log_mass, mandatory_cols, bos_logit=bos_logit)
    order = ukey.contiguous().view(torch.int32).to(torch.int64) << 32
    order = order | torch.arange(width - 1, -1, -1, device=log_mass.device)
    order[:, mandatory_cols.start:mandatory_cols.stop] = -1
    ids = order.topk(cap, dim=1).indices
    pk = p.gather(1, ids[..., None].expand(-1, -1, rows))
    liv = live.expand(-1, 1, -1)
    res = (1 - mand[:, None, :] - (pk.cumsum(1) - pk)).masked_fill(~liv, -math.inf)
    r0 = (1 - mand)[:, None, :]
    key = ukey.gather(1, ids).double()
    return dict(ids=ids, pk=pk, res=res, r0=r0, liv=liv, key=key, p=p, mand=mand, live=live)


def form_scores(inter, form, *, floor=0):
    """FP64 priorities ``[U, cap]`` (FP32 output, no cummin) of ``form`` from ``principled_intermediates``."""
    spec = FORMS[form]
    mode = spec["mode"]
    res, r0, liv, pk = inter["res"], inter["r0"], inter["liv"], inter["pk"]
    unit_res = res.amax(-1).clamp_min(0)
    if mode == M_R1:
        s = unit_res
    elif mode == M_POW_ROW:
        s = (res / r0.clamp_min(R0_FLOOR) ** spec["beta"]).amax(-1).clamp_min(0)
    elif mode == M_POW_UNIT:
        r0u = r0.masked_fill(~liv, -math.inf).amax(-1)                                  # [U, 1]
        s = unit_res / r0u.clamp_min(R0_FLOOR) ** spec["beta"]
    elif mode == M_REL:
        s = (res / (r0 + spec["c"])).amax(-1).clamp_min(0)
    elif mode == M_RENORM_UNIT:
        s = renorm_gain(unit_res, inter["key"].clamp_min(0), spec["q"])
    elif mode == M_RENORM_WROW:
        cm = res.amax(-1, keepdim=True)
        pw = torch.where(res == cm, pk, torch.full_like(pk, -1.)).amax(-1).clamp_min(0)
        s = renorm_gain(unit_res, pw, spec["q"])
    elif mode == M_GF:
        s = unit_res.float()
        r = torch.arange(s.shape[1], device=s.device)[None, :]
        boost = (r < floor) & (s > spec["tau"])
        bits = s.contiguous().view(torch.int32)
        return torch.where(boost, (bits | 0x40000000).view(torch.float32), s)
    else:
        raise ValueError(form)
    return torch.nan_to_num(s, nan=0.).clamp_min(0).float()


def principled_scores_reference(log_mass, mandatory_cols, cap, form, *, bos_logit=None, floor=0):
    """FP64 per-unit (sorted columns ``[U, cap]``, priorities ``[U, cap]`` FP32) of ``form`` (no cummin)."""
    units = log_mass.shape[0]
    if cap <= 0:
        return torch.zeros((units, 0), dtype=torch.int64, device=log_mass.device), log_mass.new_zeros((units, 0))
    inter = principled_intermediates(log_mass, mandatory_cols, cap, bos_logit=bos_logit)
    return inter["ids"], form_scores(inter, form, floor=floor)


def principled_reference(log_mass, mandatory_cols, cap, total, *, form="r1_geo_row", tiles, mandatory_tiles, batch=1,
                         bos=False, q=None, k=None, scale=1., units_per_kv=4, floor=0):
    """CPU/FP64 reference of ``select_principled`` (same 64-bit key and tie rules)."""
    cap = max(0, min(cap, log_mass.shape[1] - len(mandatory_cols)))
    floor = min(int(floor), cap) if FORMS[form]["mode"] == M_GF else 0
    bos_logit = k12.bos_logit_reference(q, k, scale, units_per_kv) if bos else None
    ids, val = principled_scores_reference(log_mass, mandatory_cols, cap, form, bos_logit=bos_logit, floor=floor)
    return k12.commit_reference(ids, val, log_mass.shape[0], tiles, mandatory_tiles, total, batch=batch, floor=0)


# --------------------------------------------------------------------------
# Fast lse discovery: lg2.approx + FA4-style FMA-polynomial exp2
# --------------------------------------------------------------------------

# minimax (relative error) polynomials for 2^f on [-1/2, 1/2] (Remez, FP32-rounded coefficients); max relative
# error 1.73e-3 (deg 2), 7.48e-5 (deg 3), 2.59e-6 (deg 4)
POLY = {2: (1.0004431009292603, 0.7034479975700378, 0.23842893540859222),
        3: (0.9999280571937561, 0.6932609677314758, 0.2426111251115799, 0.0551716685295105),
        4: (0.9999992847442627, 0.6931217908859253, 0.240247443318367, 0.05591785907745361, 0.009570102207362652)}
POLY_REL_ERR = {2: 1.725e-3, 3: 7.478e-5, 4: 2.593e-6}
CLAMP = -20.0


@triton.jit
def _ex2_poly(x, DEG: tl.constexpr):
    """FA4-style software ``2^x`` for ``x <= ~0`` on the FP32 FMA pipe (no SFU, no conversion unit)."""
    x = tl.maximum(x, -20.0)
    y = x + 12582912.0                                        # 1.5 * 2^23: round-to-nearest integer in the mantissa
    f = x - (y - 12582912.0)                                  # exact (Sterbenz), f in [-1/2, 1/2]
    if DEG == 2:
        p = tl.fma(f, 0.23842893540859222, 0.7034479975700378)
        p = tl.fma(p, f, 1.0004431009292603)
    elif DEG == 3:
        p = tl.fma(f, 0.0551716685295105, 0.2426111251115799)
        p = tl.fma(p, f, 0.6932609677314758)
        p = tl.fma(p, f, 0.9999280571937561)
    else:
        p = tl.fma(f, 0.009570102207362652, 0.05591785907745361)
        p = tl.fma(p, f, 0.240247443318367)
        p = tl.fma(p, f, 0.6931217908859253)
        p = tl.fma(p, f, 0.9999992847442627)
    bits = p.to(tl.int32, bitcast=True) + (y.to(tl.int32, bitcast=True) << 23)   # 2^n: integer exponent add
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _lg2(s, ASM: tl.constexpr):
    if ASM:
        return tl.inline_asm_elementwise("lg2.approx.ftz.f32 $0, $1;", "=f,f", [s], dtype=tl.float32,
                                         is_pure=True, pack=1)
    else:
        return tl.math.log2(s)


@triton.jit
def _tile_sum2(x, M: tl.constexpr, TPI: tl.constexpr, SPLIT: tl.constexpr, DEG: tl.constexpr):
    """``sum_j 2^{x[:, :, j]}`` over each tile's 64 columns (``x [M, TPI, 64]``, ``x <= ~0``): ``SPLIT`` = 0 all SFU
    ``ex2.approx``, 4 all FMA polynomial, 2 even columns polynomial / odd SFU, 1 the quarter (column bit 0 = 0 and
    bit 3 = 0, both register bits of the WGMMA accumulator layout) polynomial / the rest SFU."""
    if SPLIT == 0:
        s = tl.sum(tl.math.exp2(x), 2)
    elif SPLIT == 4:
        s = tl.sum(_ex2_poly(x, DEG), 2)
    elif SPLIT == 2:
        xe, xo = tl.split(tl.reshape(x, [M, TPI, 32, 2]))
        s = tl.sum(_ex2_poly(xe, DEG), 2) + tl.sum(tl.math.exp2(xo), 2)
    else:
        xe, xo = tl.split(tl.reshape(x, [M, TPI, 32, 2]))
        xa, xb = tl.split(tl.permute(tl.reshape(xe, [M, TPI, 4, 2, 4]), [0, 1, 2, 4, 3]))
        s = tl.sum(tl.sum(_ex2_poly(xa, DEG), 3), 2) + tl.sum(tl.sum(tl.math.exp2(xb), 3), 2) \
            + tl.sum(tl.math.exp2(xo), 2)
    return s


@triton.jit(do_not_specialize=["L", "M0", "T", "TPP", "NCH", "SCALE2"])
def _llada_fast_lse(Q, K, K8, Chan, Out, Scr, L, M0, T, TPP, NCH, QH, QR, KH, KT, K8H, K8T, CS, OH, SCALE2,
                    GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr, TPI: tl.constexpr, SPLIT: tl.constexpr,
                    DEG: tl.constexpr, ASM: tl.constexpr):
    """``k11._llada_allrow`` (MODE = lse) with the fast optional-tile reduction; mandatory program unchanged."""
    kvh = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.arange(0, GROUP * R)
    head = kvh * GROUP + rows // R
    row = rows % R
    dim = tl.arange(0, D)
    q = tl.load(Q + head.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :])
    obase = head.to(tl.int64) * OH + row
    if chunk == NCH:
        kb = K + kvh.to(tl.int64) * KH
        for t in tl.range(M0, T, num_stages=1):
            keys = t * 64 + tl.arange(0, 64)
            valid = keys < L
            k = tl.load(kb + keys.to(tl.int64)[:, None] * KT + dim[None, :], valid[:, None], 0.)
            d = tl.where(valid[None, :], tl.dot(q, tl.trans(k)), -float("inf"))
            m = tl.max(d, 1)
            ms = tl.where(m > -float("inf"), m * SCALE2, 0.)
            v = ms + tl.math.log2(tl.sum(tl.math.exp2(d * SCALE2 - ms[:, None]), 1))
            tl.store(Out + obase + t * R, v * 0.6931471805599453)
    else:
        qs = q.to(tl.float32) * tl.load(Chan + kvh * CS + dim)[None, :]
        s = tl.maximum(tl.max(tl.abs(qs), 1), 1e-30) / 448.
        sp = Scr + kvh.to(tl.int64) * (GROUP * R * D) + rows[:, None] * D + dim[None, :]
        tl.store(sp, tl.minimum(tl.maximum(tl.math.div_rn(qs, s[:, None]), -448.), 448.).to(K8.dtype.element_ty))
        tl.debug_barrier()
        q8 = tl.load(sp)
        rsc = s * SCALE2
        k8b = K8 + kvh.to(tl.int64) * K8H
        lane = tl.arange(0, TPI * 64)
        start = chunk * TPP
        stop = tl.minimum(start + TPP, M0)
        for t0 in range(start, stop, TPI):
            keys = t0 * 64 + lane
            k8 = tl.load(k8b + keys.to(tl.int64)[:, None] * K8T + dim[None, :], (keys < stop * 64)[:, None], 0.)
            sc = tl.reshape(tl.dot(q8, tl.trans(k8)), [GROUP * R, TPI, 64])
            m = tl.max(sc, 2) * rsc[:, None]
            x = sc * rsc[:, None, None] - m[:, :, None]
            v = m + _lg2(_tile_sum2(x, GROUP * R, TPI, SPLIT, DEG), ASM)
            tid = t0 + tl.arange(0, TPI)
            tl.store(Out + obase[:, None] + tid[None, :] * R, v * 0.6931471805599453, (tid < stop)[None, :])


# lse-specific launch tables (Stage 1A sweep; the adopted ones are installed from ``fast_lse_adoption.json``).
# LLaDA entries are keyed by (KV heads, tiles): the first entry (sorted by max_kv, max_tiles) with kv <= max_kv and
# tiles <= max_tiles; tile bins split at the geometric midpoints of the benched 4K / 32K / 128K geometries. The
# defaults below are the frozen Gate 1.11 configs of the same geometries. ``split`` / ``deg`` are global numerics
# (``FAST_NUMERICS``), never per-geometry.
FAST_NUMERICS = dict(split=1, deg=3)
TILE_BINS = (185, 1041, 1 << 30)                   # 4K | 32K (incl. 64K) | 128K
LLADA_FAST_TABLE = (dict(max_kv=4, max_tiles=185, tpp=4, tpi=1, warps=8, stages=3),
                    dict(max_kv=4, max_tiles=1041, tpp=16, tpi=4, warps=8, stages=3),
                    dict(max_kv=4, max_tiles=1 << 30, tpp=64, tpi=4, warps=8, stages=3),
                    dict(max_kv=16, max_tiles=1041, tpp=64, tpi=4, warps=8, stages=3),
                    dict(max_kv=16, max_tiles=1 << 30, tpp=128, tpi=2, warps=4, stages=3),
                    dict(max_kv=32, max_tiles=1041, tpp=64, tpi=2, warps=8, stages=3))
LLADA_FAST_CFG = dict(tpp=128, tpi=2, warps=8, stages=3)
DG_FAST_TABLE = (dict(max_work=1200, tpp=64, tpi=1, warps=8, stages=3, rows=128),)
DG_FAST_CFG = dict(tpp=128, tpi=1, warps=8, stages=3, rows=16)
ADOPTION = None              # the installed Stage 1A adoption record (``install_adoption``)


def install_adoption(path):
    """Install the frozen Stage 1A record ``fast_lse_adoption.json``: when ``adopted``, its global numerics
    (``split``, ``deg``) and ``lse``-specific launch tables become the defaults of the fast discovery. Returns the
    record."""
    import json
    global ADOPTION, LLADA_FAST_TABLE, LLADA_FAST_CFG, DG_FAST_TABLE, DG_FAST_CFG
    doc = json.loads(open(path).read())
    if doc.get("adopted"):
        FAST_NUMERICS.update(split=int(doc["numerics"]["split"]), deg=int(doc["numerics"]["deg"]))
        LLADA_FAST_TABLE = tuple(dict(e) for e in doc["llada_table"])
        LLADA_FAST_CFG = dict(doc["llada_default"])
        DG_FAST_TABLE = tuple(dict(e) for e in doc["dg_table"])
        DG_FAST_CFG = dict(doc["dg_default"])
    ADOPTION = doc
    return doc


def require_adoption():
    """GPU arms with ``disc=fast`` run only after Stage 1A adopted the fast discovery."""
    if not (ADOPTION and ADOPTION.get("adopted")):
        raise RuntimeError("disc=fast needs an adopted stage1_kernels/attempt001/fast_lse_adoption.json")


def llada_fast_launch(kv_heads, tiles, table=None):
    for entry in sorted(table if table is not None else LLADA_FAST_TABLE,
                        key=lambda e: (e["max_kv"], e["max_tiles"])):
        if kv_heads <= entry["max_kv"] and tiles <= entry["max_tiles"]:
            return {k: int(entry[k]) for k in ("tpp", "tpi", "warps", "stages")}
    return {k: int(v) for k, v in LLADA_FAST_CFG.items()}


def dg_fast_launch(tiles, table=None):
    for entry in sorted(table if table is not None else DG_FAST_TABLE, key=lambda e: e["max_work"]):
        if tiles <= entry["max_work"]:
            return {k: int(entry[k]) for k in ("tpp", "tpi", "warps", "stages", "rows")}
    return {k: int(v) for k, v in DG_FAST_CFG.items()}


def llada_fp8_fast_lse_discovery(q, k, k8, chan, scale, m0, length, *, out=None, cfg=None, numerics=None):
    """``k11.llada_fp8_allrow_discovery(..., mode="lse")`` with the fast optional-tile reduction (``numerics`` =
    ``dict(split, deg)``, default ``FAST_NUMERICS``) and the ``lse``-specific launch table. One launch."""
    if q.dim() == 4:
        q = q[0] if q.shape[0] == 1 else q.flatten(0, 1)
    if k.dim() == 4:
        k = k[0] if k.shape[0] == 1 else k.flatten(0, 1)
    heads, rows, dim = q.shape
    kv = k.shape[0]
    if heads != 4 * kv or rows != 32 or dim != 128 or q.stride(-1) != 1 or k.stride(-1) != 1:
        raise ValueError("Unsupported LLaDA all-row discovery geometry")
    if k8.shape[0] != kv or k8.shape[2] != 128 or k8.stride(-1) != 1 or (m0 > 0 and k8.shape[1] < 64 * m0):
        raise ValueError("FP8 keys do not cover the optional tiles")
    num = dict(FAST_NUMERICS, **(numerics or {}))
    tiles = tile_count(length)
    shape = (heads, tiles, rows)
    if out is None:
        out = torch.empty(shape, device=q.device, dtype=torch.float32)
    if out.shape != shape or out.dtype != torch.float32 or not out.is_contiguous():
        raise ValueError("Invalid log-mass output buffer")
    if not q.is_cuda and not INTERPRET:
        out.copy_(llada_fast_lse_reference(q, k, k8, chan, scale, m0, length, numerics=num))
        return out
    cfg = dict(llada_fast_launch(kv, tiles), **(cfg or {}))
    tpp, tpi = int(cfg["tpp"]), int(cfg["tpi"])
    if tpp % tpi:
        raise ValueError("tpi must divide tpp")
    nch = triton.cdiv(m0, tpp) if m0 > 0 else 0
    scr = k11._scratch(q.device, kv * 128 * 128)
    _llada_fast_lse[(kv, nch + 1)](q, k, k8, chan, out, scr, length, m0, tiles, tpp, nch, q.stride(0), q.stride(1),
                                   k.stride(0), k.stride(1), k8.stride(0), k8.stride(1), chan.stride(0),
                                   out.stride(0), float(scale) * LOG2E, 4, 32, 128, tpi, int(num["split"]),
                                   int(num["deg"]), not INTERPRET,
                                   num_warps=int(cfg["warps"]), num_stages=int(cfg["stages"]))
    return out


@triton.jit(do_not_specialize=["N", "L", "M0", "T", "TPP", "NCH", "QB", "SCALE2"])
def _dg_fast_lse(Q, K, Table, K8, Chan, Out, Scr, N, L, M0, T, TPP, NCH, QB, QH, QR, KS0, KS1, KS2, PS, K8H, K8T, CS,
                 OU, OT, SCALE2, GROUP: tl.constexpr, R: tl.constexpr, TPI: tl.constexpr, SPLIT: tl.constexpr,
                 DEG: tl.constexpr, ASM: tl.constexpr):
    """``k11._dg_allrow`` (MODE = lse) with the fast optional-tile reduction; mandatory program unchanged."""
    rb = tl.program_id(0)
    kvh = tl.program_id(1)
    chunk = tl.program_id(2)
    HB: tl.constexpr = 128 // R
    SUB: tl.constexpr = 128 // R
    hg = rb // (QB * SUB)
    rem = rb % (QB * SUB)
    qtile = rem // SUB
    sub = rem % SUB
    g = tl.arange(0, 128)
    row = sub * R + g % R
    tok = qtile * 128 + row
    head = kvh * GROUP + hg * HB + g // R
    rlive = tok < N
    qoff = head.to(tl.int64) * QH + tok.to(tl.int64) * QR
    obase = (head * QB + qtile).to(tl.int64) * OU + row
    c0 = tl.arange(0, 128)
    if chunk == NCH:
        for t in tl.range(M0, T, num_stages=1):
            keys = t * 64 + tl.arange(0, 64)
            kv = keys < L
            page = tl.load(Table + keys // PS, kv, 0)
            koff = page.to(tl.int64) * KS0 + kvh * KS1 + (keys % PS).to(tl.int64) * KS2
            acc = tl.zeros((128, 64), tl.float32)
            for c in tl.static_range(4):
                dc = c * 128 + c0
                qb = tl.load(Q + qoff[:, None] + dc[None, :], rlive[:, None], 0.)
                kb = tl.load(K + koff[:, None] + dc[None, :], kv[:, None], 0.)
                acc = tl.dot(qb, tl.trans(kb), acc)
            d = tl.where(kv[None, :] & rlive[:, None], acc, -float("inf"))
            m = tl.max(d, 1)
            ms = tl.where(m > -float("inf"), m * SCALE2, 0.)
            v = ms + tl.math.log2(tl.sum(tl.math.exp2(d * SCALE2 - ms[:, None]), 1))
            tl.store(Out + obase + t * OT, v * 0.6931471805599453)
    else:
        cb = Chan + kvh * CS
        amax = tl.zeros((128,), tl.float32)
        for c in tl.static_range(4):
            x = tl.load(Q + qoff[:, None] + (c * 128 + c0)[None, :], rlive[:, None], 0.).to(tl.float32) \
                * tl.load(cb + c * 128 + c0)[None, :]
            amax = tl.maximum(amax, tl.max(tl.abs(x), 1))
        s = tl.maximum(amax, 1e-30) / 448.
        sp = Scr + (kvh * tl.num_programs(0) + rb).to(tl.int64) * (128 * 512) + g[:, None] * 512 + c0[None, :]
        for c in tl.static_range(4):
            x = tl.load(Q + qoff[:, None] + (c * 128 + c0)[None, :], rlive[:, None], 0.).to(tl.float32) \
                * tl.load(cb + c * 128 + c0)[None, :]
            tl.store(sp + c * 128,
                     tl.minimum(tl.maximum(tl.math.div_rn(x, s[:, None]), -448.), 448.).to(K8.dtype.element_ty))
        tl.debug_barrier()
        c512 = tl.arange(0, 512)
        q8 = tl.load(Scr + (kvh * tl.num_programs(0) + rb).to(tl.int64) * (128 * 512) + g[:, None] * 512
                     + c512[None, :])
        rsc = s * SCALE2
        k8b = K8 + kvh.to(tl.int64) * K8H
        lane = tl.arange(0, TPI * 64)
        start = chunk * TPP
        stop = tl.minimum(start + TPP, M0)
        for t0 in range(start, stop, TPI):
            keys = t0 * 64 + lane
            live = (keys < stop * 64)[:, None]
            kp = k8b + keys.to(tl.int64)[:, None] * K8T + c512[None, :]
            sc = tl.dot(q8, tl.trans(tl.load(kp, live, 0.)))
            sc = tl.reshape(sc, [128, TPI, 64])
            m = tl.max(sc, 2) * rsc[:, None]
            xt = sc * rsc[:, None, None] - m[:, :, None]           # (``x`` is the quantisation tile above)
            v = m + _lg2(_tile_sum2(xt, 128, TPI, SPLIT, DEG), ASM)
            v = tl.where(rlive[:, None], v, -float("inf"))
            tid = t0 + tl.arange(0, TPI)
            tl.store(Out + obase[:, None] + tid[None, :] * OT, v * 0.6931471805599453, (tid < stop)[None, :])


def dg_fp8_fast_lse_discovery(q, cache, table, k8, chan, m0, length, *, out=None, scale=1., cfg=None, qh=None,
                              qr=None, numerics=None):
    """``k11.dg_fp8_allrow_discovery(..., mode="lse")`` with the fast optional-tile reduction and the
    ``lse``-specific launch table. One launch."""
    heads, n, dim = q.shape
    kv = cache.shape[1]
    if dim != 512 or heads != 8 * kv or q.stride(-1) != 1 or k8.shape[0] != kv or k8.shape[2] != 512:
        raise ValueError("Unsupported DiffusionGemma all-row discovery geometry")
    if m0 > 0 and k8.shape[1] < 64 * m0:
        raise ValueError("FP8 keys do not cover the optional tiles")
    num = dict(FAST_NUMERICS, **(numerics or {}))
    qb = (n + 127) // 128
    tiles = tile_count(length)
    if out is None:
        out = torch.empty((heads * qb, tiles, 128), device=q.device, dtype=torch.float32)
    if out.shape[0] != heads * qb or out.shape[1] < tiles or out.shape[2] != 128 or out.stride(2) != 1:
        raise ValueError("Invalid DG log-mass output buffer")
    qh = q.stride(0) if qh is None else qh
    qr = q.stride(1) if qr is None else qr
    if not q.is_cuda and not INTERPRET:
        out[:, :tiles].copy_(dg_fast_lse_reference(q, cache, table, k8, chan, m0, length, scale=scale, numerics=num))
        return out
    cfg = dict(dg_fast_launch(tiles), **(cfg or {}))
    tpp, tpi, r = int(cfg["tpp"]), int(cfg["tpi"]), int(cfg["rows"])
    if tpp % tpi or r not in (16, 32, 64, 128):
        raise ValueError("Unsupported DG launch config")
    nch = triton.cdiv(m0, tpp) if m0 > 0 else 0
    blocks = (8 // (128 // r)) * qb * (128 // r)
    scr = k11._scratch(q.device, kv * blocks * 128 * 512)
    _dg_fast_lse[(blocks, kv, nch + 1)](q, cache, table, k8, chan, out, scr, n, length, m0, tiles, tpp, nch, qb, qh, qr,
                                        cache.stride(0), cache.stride(1), cache.stride(2), cache.shape[2],
                                        k8.stride(0), k8.stride(1), chan.stride(0), out.stride(0), out.stride(1),
                                        float(scale) * LOG2E, 8, r, tpi, int(num["split"]), int(num["deg"]),
                                        not INTERPRET, num_warps=int(cfg["warps"]), num_stages=int(cfg["stages"]))
    return out


# ----------------------------------------------------------------------------- fast lse references

def ex2_poly_reference(x, deg):
    """FP32 torch emulation of ``_ex2_poly`` (same clamp, magic rounding, Horner order and exponent add)."""
    x = torch.clamp(x.float(), min=CLAMP)
    y = x + 12582912.0
    f = x - (y - 12582912.0)
    c = POLY[deg]
    p = torch.full_like(f, c[-1])
    for coef in reversed(c[:-1]):
        p = p * f + coef
    bits = p.view(torch.int32) + (y.view(torch.int32) << 23)
    return bits.view(torch.float32)


def poly_mask(width=64):
    """Boolean ``[width]`` of the columns the polynomial evaluates under each split code."""
    c = torch.arange(width)
    return {0: torch.zeros(width, dtype=torch.bool), 4: torch.ones(width, dtype=torch.bool), 2: c % 2 == 0,
            1: (c % 2 == 0) & ((c >> 3) % 2 == 0)}


def _fast_tile_values(d2, numerics):
    """``[..., T, 64]`` base-2 scaled logits -> natural-log tile ``lse`` with the fast numerics (FP32 emulation)."""
    m = d2.amax(-1, keepdim=True)
    x = d2 - m
    pm = poly_mask(64)[int(numerics["split"])].to(d2.device)
    e = torch.where(pm, ex2_poly_reference(x, int(numerics["deg"])), torch.exp2(x))
    return (m[..., 0] + torch.log2(e.sum(-1))) * LN2


def llada_fast_lse_reference(q, k, k8, chan, scale, m0, length, *, numerics=None):
    """FP32 torch reference of ``llada_fp8_fast_lse_discovery`` (exact ``lse`` for the mandatory tiles)."""
    num = dict(FAST_NUMERICS, **(numerics or {}))
    out = k11.llada_allrow_reference(q, k, k8, chan, scale, m0, length, mode="lse")
    if m0 <= 0:
        return out
    heads, rows, dim = q.shape
    kv = k8.shape[0]
    group = heads // kv
    qg = q.float().reshape(kv, group, rows, dim)
    q8, sc = k11._quantize_rows(qg, chan.float()[:, None, None, :])
    d = torch.einsum("gjrd,gnd->gjrn", q8, k8[:, :64 * m0].float()) * sc * scale * LOG2E
    v = _fast_tile_values(d.view(kv, group, rows, m0, 64), num)                      # [KV, G, R, m0]
    out[:, :m0] = v.reshape(heads, rows, m0).transpose(1, 2)
    return out


def dg_fast_lse_reference(q, cache, table, k8, chan, m0, length, *, scale=1., numerics=None):
    """FP32 torch reference of ``dg_fp8_fast_lse_discovery`` ``[U, T, 128]`` (rows past N are -inf)."""
    num = dict(FAST_NUMERICS, **(numerics or {}))
    out = k11.dg_allrow_reference(q, cache, table, k8, chan, m0, length, mode="lse", scale=scale)
    if m0 <= 0:
        return out
    heads, n, dim = q.shape
    kv = k8.shape[0]
    group = heads // kv
    qb = (n + 127) // 128
    q8, sc = k11._quantize_rows(q.float().contiguous().view(kv, group, n, dim), chan.float()[:, None, None, :])
    d = torch.einsum("gjrd,gnd->gjrn", q8, k8[:, :64 * m0].float()) * sc * scale * LOG2E
    v = _fast_tile_values(d.view(kv, group, n, m0, 64), num).reshape(heads, n, m0)
    full = torch.full((heads, qb * 128, m0), -math.inf, device=q.device)
    full[:, :n] = v
    out[:, :m0] = full.view(heads, qb, 128, m0).permute(0, 1, 3, 2).reshape(heads * qb, m0, 128)
    return out
