"""Gate 1.12 kernels: the convex l2 marginal-residual allocator (``select_l2mr``) and the optional BOS-excluded /
exact-tile-0 all-row FP8 discovery (``*_t0``).

New operators (the Gate 1.7-1.11 kernels are imported read-only and reused unchanged):

* ``select_l2mr``: parameter-free ``L2-MR`` selection. Fixed budget ``K = U * B`` per request, cap ``CAP`` per
  unit, **no floor**, exact ``bos_subtract``. The per-unit ranking is the verified Gate 1.9/1.10 parallel path
  (Gate 1.7 ``_normalize_v2`` / ``_rank_v2``, Gate 1.9 ``_bos_fix``); ``_l2mr_tail`` replaces Gate 1.9's
  ``_residual_tail``: same descending sort of the unit key ``p_{u,(r)} = max_i p_{i,pi(r)}`` and the same row
  residuals ``R_{i,r} = 1 - p_mand,i - p_bos,i - sum_{m<r} p_{i,pi(m)}``, then the priority of rank ``r``:

  - ``l2_unit``    ``G = p_{u,(r)} * R_{u,r}`` with ``R_{u,r} = max_i R_{i,r}`` (the unit-level gradient of
    ``1/2 sum_u R_u^2``; a product of two non-increasing non-negative sequences, so already monotone);
  - ``l2_rowmax``  ``G = max_i p_{i,pi(r)} (2 R_{i,r} - p_{i,pi(r)})`` (worst-row exact energy reduction);
  - ``l2_rowmean`` ``G = mean_{live i} p_{i,pi(r)} (2 R_{i,r} - p_{i,pi(r)})``.

  Every mode applies the exact monotone envelope ``G <- cummin_r G`` (a no-op for ``l2_unit`` in exact
  arithmetic; it also absorbs float rounding), so every unit's priorities are non-increasing in rank. The
  Gate 1.10 ``_floor_commit`` (``FLOOR = 0``) then keeps the global top-``K`` keys ``(G bits, lower rank, lower
  unit)``: the kept set is prefix-closed per unit and has exactly ``min(K, available)`` optional tiles.
* ``FP8KeysNoBos`` + ``llada_fp8_allrow_discovery_t0`` / ``dg_fp8_allrow_discovery_t0`` (Stage 0 candidate
  ``fp8_nobos_t0``): per-(KV head, channel) key scales from tokens ``[1, upto)`` (token 0 = BOS excluded; its FP8
  copy saturates and is never read), and tile 0 computed exactly from the BF16 keys by the mandatory program of
  the same launch (the optional pass skips storing tile 0). Otherwise identical to the frozen Gate 1.11 kernels.

Runtime geometry (lengths, tile counts, caps, chunking) is ``do_not_specialize``; tensor strides keep Triton's
default 16-divisibility specialization (``cp.async`` pipelining, as Gate 1.11). Plain-torch references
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

KV_TILE = 64
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
FP8_MAX = 448.
L2_MODES = {"l2_unit": 0, "l2_rowmax": 1, "l2_rowmean": 2}
MODES = k11.MODES
tile_count = k10.tile_count
FloorWorkspace = k10.FloorWorkspace


def _pow2(x):
    return triton.next_power_of_2(max(int(x), 1))


# --------------------------------------------------------------------------
# L2-MR selector
# --------------------------------------------------------------------------

@triton.jit
def _min_combine(a, b):
    return tl.minimum(a, b)


@triton.jit(do_not_specialize=["T", "R", "CAP"])
def _l2mr_tail(LM, Total, Mandatory, Scores, Pbos, Sorted, Rmat, Ids, T, R, CAP,
               BT: tl.constexpr, BC: tl.constexpr, BR: tl.constexpr, RB: tl.constexpr, BOS: tl.constexpr,
               MODE: tl.constexpr):
    """Per unit after the parallel normalise / rank (/ bos fix): descending sort of the tile keys, then the L2-MR
    priority of each of the top-``CAP`` ranks with the monotone (cummin) envelope -> ``Rmat`` (``-1`` = invalid),
    columns -> ``Ids``; the layout ``_floor_commit`` reads."""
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
    gmax = tl.zeros((BC,), tl.float32)
    gsum = tl.zeros((BC,), tl.float32)
    nlive = tl.zeros((BC,), tl.float32)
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
        worst = tl.maximum(worst, tl.max(res, 1))
        if MODE != 0:
            g = tl.where(lv[None, :], p * (2. * res - p), 0.)
            gmax = tl.maximum(gmax, tl.max(g, 1))
            gsum += tl.sum(g, 1)
            nlive += tl.sum(lv.to(tl.float32), 0)
    if MODE == 0:
        pk = tl.where(ok, (top >> 32).to(tl.int32).to(tl.float32, bitcast=True), 0.)
        score = pk * tl.maximum(worst, 0.)
    elif MODE == 1:
        score = tl.maximum(gmax, 0.)
    else:
        score = tl.maximum(gsum / tl.maximum(nlive, 1.), 0.)
    score = tl.associative_scan(score, 0, _min_combine)          # exact monotone non-increasing envelope
    tl.store(Rmat + u.to(tl.int64) * BC + rank, tl.where(ok, score, -1.))
    tl.store(Ids + u.to(tl.int64) * BC + rank, col)


def select_l2mr(log_mass, mandatory_cols, cap, total, *, mode="l2_unit", tiles, mandatory_tiles, batch=1, bos=False,
                q=None, k=None, scale=1., units_per_kv=4, workspace=None, commit_sort=None, floor=0):
    """Keep map ``[U, tiles]`` of L2-MR (no floor): the global top-``total`` L2-MR priorities per request (``U /
    batch`` units each), cap ``cap`` per unit. Identity columns with the mandatory columns last
    (``mandatory_cols.stop == width``; DiffusionGemma passes the bos-phantom column as mandatory). ``bos`` (LLaDA
    layout) moves token 0's exact probability from tile 0 into the mandatory mass (``q [U, R, D]`` any strides,
    ``k [U / units_per_kv, L, D]``). Same arguments as ``k10.select_floored_r1`` without ``fixed``; ``floor``
    defaults to 0 (L2-MR has no floor; a positive value is only the pre-logged Stage 2 refinement diagnostic)."""
    if mode not in L2_MODES:
        raise ValueError(f"Unknown L2-MR mode {mode}")
    units, width, rows = log_mass.shape
    if not log_mass.is_contiguous() or log_mass.dtype != torch.float32:
        raise ValueError("Expected contiguous FP32 log masses")
    if units % batch or mandatory_cols.stop != width or width > 4096:
        raise ValueError("Unsupported L2-MR geometry")
    cap = max(0, min(cap, width - len(mandatory_cols)))
    floor = min(int(floor), cap)
    if not log_mass.is_cuda and not k9.INTERPRET:
        return l2mr_reference(log_mass, mandatory_cols, cap, total, mode=mode, tiles=tiles,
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
    _l2mr_tail[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, work.sorted, work.rmat, work.ids,
                         width, rows, cap, work.bw, work.bc, _pow2(rows), 4 if rows <= 32 else 8, bos,
                         L2_MODES[mode], num_warps=4 if width <= 256 else 8)
    per = units // batch
    if _pow2(per) * work.bc > 4096:                       # register-sort limit: capture-safe torch commit
        return k10._floor_commit_torch(work, per, batch, cap, total, None, floor, mandatory_tiles, False)
    sort = _pow2(per) * work.bc <= k10.SORT_LIMIT if commit_sort is None else commit_sort
    k10._floor_commit[(batch,)](work.rmat, work.ids, work.sorted, work.keep, per, cap, int(total), tiles,
                                mandatory_tiles.start, mandatory_tiles.stop, -1, floor, work.bw, work.bc, _pow2(per),
                                min(256, _pow2(tiles)), bool(sort), False,
                                num_warps=4 if _pow2(per) * work.bc <= 1024 else 8)
    return work.keep


def unit_probabilities(log_mass, mandatory_cols, *, bos_logit=None):
    """FP64 per-row probabilities ``p [U, W, R]`` (tile 0 minus ``p_bos`` when ``bos_logit`` is given), the
    mandatory (+ BOS) mass ``[U, R]``, live rows ``[U, 1, R]`` and the FP32 unit key ``max_i p`` ``[U, W]``."""
    lm = log_mass.double()
    total = lm.logsumexp(1, keepdim=True)
    live = total.isfinite()
    p = torch.where(live, (lm - total.masked_fill(~live, 0)).exp(), torch.zeros_like(lm))
    mand = p[:, mandatory_cols.start:mandatory_cols.stop].sum(1)
    if bos_logit is not None:
        pbos = torch.where(live[:, 0], (bos_logit.double() - total[:, 0].masked_fill(~live[:, 0], 0)).exp(),
                           torch.zeros_like(mand))
        mand = mand + pbos
        p[:, 0] = (p[:, 0] - pbos).clamp_min(0)
    return p, mand, live, p.float().amax(-1)


def l2mr_scores_reference(log_mass, mandatory_cols, cap, mode="l2_unit", *, bos_logit=None, power=2.0):
    """FP64 per-unit (sorted columns ``[U, cap]``, priorities ``[U, cap]`` FP32) of the L2-MR rule.

    ``mode``: ``l2_unit`` / ``l2_rowmax`` / ``l2_rowmean`` (production) and the Stage 0 diagnostics ``lp_unit``
    (``p_{u,(r)} R_{u,r}^{power - 1}``; ``power = 1`` is the pure marginal, ``power -> inf`` ranks by ``R``),
    ``lp_rowmax`` (``max_i R_{i,r}^power - (R_{i,r} - p)^power``), ``kl`` (``max_i log(1 - R_{i,r+1} + 1e-3) -
    log(1 - R_{i,r} + 1e-3)``), ``r1`` (``R_{u,r}``) and ``marginal`` (``p_{u,(r)}``). Every mode takes the
    cummin envelope except ``r1`` / ``marginal`` (already monotone)."""
    units, width, rows = log_mass.shape
    p, mand, live, key = unit_probabilities(log_mass, mandatory_cols, bos_logit=bos_logit)
    order = key.contiguous().view(torch.int32).to(torch.int64) << 32
    order = order | torch.arange(width - 1, -1, -1, device=log_mass.device)
    order[:, mandatory_cols.start:mandatory_cols.stop] = -1
    if cap <= 0:
        return order.new_zeros((units, 0)), log_mass.new_zeros((units, 0))
    ids = order.topk(cap, dim=1).indices
    pk = p.gather(1, ids[..., None].expand(-1, -1, rows))
    res = 1 - mand[:, None, :] - (pk.cumsum(1) - pk)
    liv = live.expand(-1, 1, -1)
    unit_res = res.masked_fill(~liv, -math.inf).amax(-1).clamp_min(0)
    kv = key.gather(1, ids).double()
    if mode == "l2_unit":
        score = kv * unit_res
    elif mode == "lp_unit":
        score = kv * unit_res ** (power - 1)
    elif mode == "r1":
        return ids, unit_res.float()
    elif mode == "marginal":
        return ids, kv.float()
    elif mode in ("l2_rowmax", "l2_rowmean"):
        g = pk * (2 * res - pk)
        if mode == "l2_rowmax":
            score = g.masked_fill(~liv, -math.inf).amax(-1).clamp_min(0)
        else:
            score = (g.masked_fill(~liv, 0).sum(-1) / liv.sum(-1).clamp_min(1)).clamp_min(0)
    elif mode == "lp_rowmax":
        r = res.clamp_min(0)
        g = r ** power - (r - pk).clamp_min(0) ** power
        score = g.masked_fill(~liv, -math.inf).amax(-1).clamp_min(0)
    elif mode == "kl":
        g = torch.log(1 - (res - pk) + 1e-3) - torch.log(1 - res + 1e-3)
        score = g.masked_fill(~liv, -math.inf).amax(-1).clamp_min(0)
    else:
        raise ValueError(f"Unknown mode {mode}")
    score = torch.nan_to_num(score, nan=0.)
    return ids, torch.cummin(score, dim=1).values.float()


def commit_reference(ids, val, units, tiles, mandatory_tiles, total, *, batch=1, floor=0):
    """Global top-``total`` per request of the 64-bit keys ``(val bits [| floor boost], lower rank, lower unit)``
    -> keep map ``[U, tiles]`` (Gate 1.10 ``floor_reference`` commit; ``val >= 0``)."""
    dev = ids.device
    cap = ids.shape[1]
    keep = torch.zeros((units, tiles), dtype=torch.bool, device=dev)
    keep[:, mandatory_tiles.start:mandatory_tiles.stop] = True
    if cap <= 0:
        return keep
    per = units // batch
    bc, bu = _pow2(cap), _pow2(per)
    r = torch.arange(cap, device=dev)
    chosen = torch.zeros((units, cap), dtype=torch.bool, device=dev)
    for b in range(batch):
        sl = slice(b * per, (b + 1) * per)
        bits = val[sl].clamp_min(0).contiguous().view(torch.int32).to(torch.int64)
        hi = torch.where(r[None, :] < floor, bits | 0x40000000, bits)
        uu = torch.arange(per, device=dev)[:, None]
        tie = (bc - 1 - r[None, :]) * bu + (bu - 1 - uu)
        flat = ((hi << 32) | tie).flatten()
        n = min(int(total), flat.numel())
        if n > 0:
            c = torch.zeros_like(flat, dtype=torch.bool)
            c[flat.topk(n).indices] = True
            chosen[sl] = c.view(per, cap)
    keep.scatter_(1, ids, chosen | keep.gather(1, ids))
    return keep


def bos_logit_reference(q, k, scale, units_per_kv):
    """LLaDA layout: ``scale * q . k_0`` ``[U, R]`` (``q [U, R, D]``, ``k [U / units_per_kv, L, D]``)."""
    k0 = k[:, 0].float().repeat_interleave(units_per_kv, 0)
    return scale * (q.float() * k0[:, None, :]).sum(-1)


def l2mr_reference(log_mass, mandatory_cols, cap, total, *, mode="l2_unit", tiles, mandatory_tiles, batch=1, bos=False,
                   q=None, k=None, scale=1., units_per_kv=4, power=2.0, floor=0):
    """CPU/FP64 reference of ``select_l2mr`` (same 64-bit key and tie rules); also evaluates the Stage 0
    diagnostic modes of ``l2mr_scores_reference`` and an optional floor (diagnostic only)."""
    units, width, rows = log_mass.shape
    cap = max(0, min(cap, width - len(mandatory_cols)))
    bos_logit = bos_logit_reference(q, k, scale, units_per_kv) if bos else None
    ids, val = l2mr_scores_reference(log_mass, mandatory_cols, cap, mode, bos_logit=bos_logit, power=power)
    return commit_reference(ids, val, units, tiles, mandatory_tiles, total, batch=batch, floor=min(floor, cap))


# --------------------------------------------------------------------------
# Stage 0 candidate fp8_nobos_t0: BOS-excluded channel scales + exact BF16 tile 0
# --------------------------------------------------------------------------

class FP8KeysNoBos(k10.FP8Keys):
    """``k10.FP8Keys`` whose fixed first-build per-(KV head, channel) scales come from tokens ``[1, upto)``: the
    BOS key (token 0) no longer sets the channel ranges; its own e4m3 copy saturates and is never read by the
    ``*_t0`` discovery (tile 0 is exact BF16)."""

    def scales(self, k, upto, table=None):
        if table is None:
            keys = k[:, 1:upto]
        else:
            ps = k.shape[2]
            pages = table[:(upto + ps - 1) // ps].long()
            keys = k[pages, :, :, :self.buf.shape[2]].transpose(0, 1).flatten(1, 2)[:, 1:upto]
        self.chan.copy_((keys.float().abs().amax(1) / FP8_MAX).clamp_min(1e-8))


@triton.jit
def _llada_exact_tile(q, kb, t, L, KT, dim, SCALE2, MODE: tl.constexpr):
    keys = t * 64 + tl.arange(0, 64)
    valid = keys < L
    k = tl.load(kb + keys.to(tl.int64)[:, None] * KT + dim[None, :], valid[:, None], 0.)
    d = tl.where(valid[None, :], tl.dot(q, tl.trans(k)), -float("inf"))
    m = tl.max(d, 1)
    if MODE == 0:
        v = m * SCALE2
    else:
        ms = tl.where(m > -float("inf"), m * SCALE2, 0.)
        v = ms + tl.math.log2(tl.sum(tl.math.exp2(d * SCALE2 - ms[:, None]), 1))
    return v * 0.6931471805599453


@triton.jit(do_not_specialize=["L", "M0", "T", "TPP", "NCH", "SCALE2"])
def _llada_allrow_t0(Q, K, K8, Chan, Out, Scr, L, M0, T, TPP, NCH, QH, QR, KH, KT, K8H, K8T, CS, OH, SCALE2,
                     GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr, TPI: tl.constexpr, MODE: tl.constexpr):
    """``k11._llada_allrow`` with tile 0 computed exactly by the mandatory program (optional pass skips it)."""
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
        if M0 > 0:
            tl.store(Out + obase, _llada_exact_tile(q, kb, 0, L, KT, dim, SCALE2, MODE))
        for t in tl.range(M0, T, num_stages=1):
            tl.store(Out + obase + t * R, _llada_exact_tile(q, kb, t, L, KT, dim, SCALE2, MODE))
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
            if MODE == 0:
                v = m
            else:
                v = m + tl.math.log2(tl.sum(tl.math.exp2(sc * rsc[:, None, None] - m[:, :, None]), 2))
            tid = t0 + tl.arange(0, TPI)
            tl.store(Out + obase[:, None] + tid[None, :] * R, v * 0.6931471805599453,
                     ((tid < stop) & (tid > 0))[None, :])


def llada_fp8_allrow_discovery_t0(q, k, k8, chan, scale, m0, length, *, out=None, mode="amax", cfg=None):
    """``k11.llada_fp8_allrow_discovery`` with exact BF16 tile 0 (pair with ``FP8KeysNoBos``). One launch."""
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
    tiles = tile_count(length)
    shape = (heads, tiles, rows)
    if out is None:
        out = torch.empty(shape, device=q.device, dtype=torch.float32)
    if out.shape != shape or out.dtype != torch.float32 or not out.is_contiguous():
        raise ValueError("Invalid log-mass output buffer")
    if not q.is_cuda:
        out.copy_(llada_allrow_t0_reference(q, k, k8, chan, scale, m0, length, mode=mode))
        return out
    cfg = dict(k11.llada_launch(kv, tiles), **(cfg or {}))
    tpp, tpi = int(cfg["tpp"]), int(cfg["tpi"])
    if tpp % tpi:
        raise ValueError("tpi must divide tpp")
    nch = triton.cdiv(m0, tpp) if m0 > 0 else 0
    scr = k11._scratch(q.device, kv * 128 * 128)
    _llada_allrow_t0[(kv, nch + 1)](q, k, k8, chan, out, scr, length, m0, tiles, tpp, nch, q.stride(0), q.stride(1),
                                    k.stride(0), k.stride(1), k8.stride(0), k8.stride(1), chan.stride(0),
                                    out.stride(0), float(scale) * LOG2E, 4, 32, 128, tpi, MODES[mode],
                                    num_warps=int(cfg["warps"]), num_stages=int(cfg["stages"]))
    return out


def llada_tile0_exact(q, k, scale, mode, group=4):
    """Exact (FP32 accumulation of the BF16 values) natural-log tile-0 value ``[H, R]`` (LLaDA layout)."""
    kv = k.shape[0]
    n0 = min(64, k.shape[1])
    d = torch.einsum("hrd,hnd->hrn", q.float(), k[:, :n0].float().repeat_interleave(group, 0)) * scale
    return d.amax(-1) if mode == "amax" else torch.logsumexp(d, -1)


def llada_allrow_t0_reference(q, k, k8, chan, scale, m0, length, *, mode="amax"):
    out = k11.llada_allrow_reference(q, k, k8, chan, scale, m0, length, mode=mode)
    if m0 > 0:
        out[:, 0] = llada_tile0_exact(q, k[:, :length], scale, mode, q.shape[0] // k.shape[0])
    return out


@triton.jit
def _dg_exact_tile(Q, qoff, rlive, K, Table, t, L, PS, KS0, KS1, KS2, kvh, c0, SCALE2, MODE: tl.constexpr):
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
    if MODE == 0:
        v = m * SCALE2
    else:
        ms = tl.where(m > -float("inf"), m * SCALE2, 0.)
        v = ms + tl.math.log2(tl.sum(tl.math.exp2(d * SCALE2 - ms[:, None]), 1))
    return v * 0.6931471805599453


@triton.jit(do_not_specialize=["N", "L", "M0", "T", "TPP", "NCH", "QB", "SCALE2"])
def _dg_allrow_t0(Q, K, Table, K8, Chan, Out, Scr, N, L, M0, T, TPP, NCH, QB, QH, QR, KS0, KS1, KS2, PS, K8H, K8T,
                  CS, OU, OT, SCALE2, GROUP: tl.constexpr, R: tl.constexpr, TPI: tl.constexpr, MODE: tl.constexpr):
    """``k11._dg_allrow`` with tile 0 computed exactly by the mandatory program (optional pass skips it)."""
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
        if M0 > 0:
            tl.store(Out + obase, _dg_exact_tile(Q, qoff, rlive, K, Table, 0, L, PS, KS0, KS1, KS2, kvh, c0, SCALE2,
                                                 MODE))
        for t in tl.range(M0, T, num_stages=1):
            tl.store(Out + obase + t * OT, _dg_exact_tile(Q, qoff, rlive, K, Table, t, L, PS, KS0, KS1, KS2, kvh, c0,
                                                          SCALE2, MODE))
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
            if MODE == 0:
                v = m
            else:
                v = m + tl.math.log2(tl.sum(tl.math.exp2(sc * rsc[:, None, None] - m[:, :, None]), 2))
            v = tl.where(rlive[:, None], v, -float("inf"))
            tid = t0 + tl.arange(0, TPI)
            tl.store(Out + obase[:, None] + tid[None, :] * OT, v * 0.6931471805599453,
                     ((tid < stop) & (tid > 0))[None, :])


def dg_fp8_allrow_discovery_t0(q, cache, table, k8, chan, m0, length, *, out=None, mode="amax", scale=1., cfg=None,
                               qh=None, qr=None):
    """``k11.dg_fp8_allrow_discovery`` with exact BF16 tile 0 (pair with ``FP8KeysNoBos``). One launch."""
    heads, n, dim = q.shape
    kv = cache.shape[1]
    if dim != 512 or heads != 8 * kv or q.stride(-1) != 1 or k8.shape[0] != kv or k8.shape[2] != 512:
        raise ValueError("Unsupported DiffusionGemma all-row discovery geometry")
    if m0 > 0 and k8.shape[1] < 64 * m0:
        raise ValueError("FP8 keys do not cover the optional tiles")
    qb = (n + 127) // 128
    tiles = tile_count(length)
    if out is None:
        out = torch.empty((heads * qb, tiles, 128), device=q.device, dtype=torch.float32)
    if out.shape[0] != heads * qb or out.shape[1] < tiles or out.shape[2] != 128 or out.stride(2) != 1:
        raise ValueError("Invalid DG log-mass output buffer")
    qh = q.stride(0) if qh is None else qh
    qr = q.stride(1) if qr is None else qr
    if not q.is_cuda:
        out[:, :tiles].copy_(dg_allrow_t0_reference(q, cache, table, k8, chan, m0, length, mode=mode, scale=scale))
        return out
    cfg = dict(k11.dg_launch(tiles), **(cfg or {}))
    tpp, tpi, r = int(cfg["tpp"]), int(cfg["tpi"]), int(cfg["rows"])
    if tpp % tpi or r not in (16, 32, 64, 128):
        raise ValueError("Unsupported DG launch config")
    nch = triton.cdiv(m0, tpp) if m0 > 0 else 0
    blocks = (8 // (128 // r)) * qb * (128 // r)
    scr = k11._scratch(q.device, kv * blocks * 128 * 512)
    _dg_allrow_t0[(blocks, kv, nch + 1)](q, cache, table, k8, chan, out, scr, n, length, m0, tiles, tpp, nch, qb, qh,
                                         qr, cache.stride(0), cache.stride(1), cache.stride(2), cache.shape[2],
                                         k8.stride(0), k8.stride(1), chan.stride(0), out.stride(0), out.stride(1),
                                         float(scale) * LOG2E, 8, r, tpi, MODES[mode],
                                         num_warps=int(cfg["warps"]), num_stages=int(cfg["stages"]))
    return out


def dg_tile0_exact(q, cache, table, mode, scale=1.):
    """Exact natural-log tile-0 value ``[U, 128]`` of every unit row (DG layout; rows past N are -inf)."""
    heads, n, dim = q.shape
    kv = cache.shape[1]
    ps = cache.shape[2]
    pages = table[:(64 + ps - 1) // ps].long()
    k0 = cache[pages, :, :, :dim].transpose(0, 1).flatten(1, 2)[:, :64].float()          # [KV, 64, 512]
    d = torch.einsum("hrd,hnd->hrn", q.float(), k0.repeat_interleave(heads // kv, 0)) * scale
    v = d.amax(-1) if mode == "amax" else torch.logsumexp(d, -1)
    qb = (n + 127) // 128
    out = torch.full((heads, qb * 128), -math.inf, device=q.device)
    out[:, :n] = v
    return out.view(heads * qb, 128)


def dg_allrow_t0_reference(q, cache, table, k8, chan, m0, length, *, mode="amax", scale=1.):
    out = k11.dg_allrow_reference(q, cache, table, k8, chan, m0, length, mode=mode, scale=scale)
    if m0 > 0:
        out[:, 0] = dg_tile0_exact(q, cache, table, mode, scale)
    return out
