"""Gate 1.9 kernels: sub-linear (coarse-to-fine) discovery, zero-calibration residual-mass budget selection,
and the Direction B fused dense-with-summary probe.

New operators (Gate 1.8 kernels are imported read-only and reused unchanged):

* ``build_summaries``: commit-time tile summaries. ``S`` summary keys per KV64
  tile of the static prompt prefix: sub-block means (A2), the max-norm real key
  of each sub-block (A3) or strided real keys (A3s). Built once when a tile is
  committed; the per-step amortized cost is reported separately.
* ``coarse_scores``: per (KV group, optional tile) coarse priority. One CTA
  owns a KV head and its ``G x R = 128`` query rows (GQA, as the Gate 1.8
  discovery kernel) and a chunk of tiles; logits against the ``S`` summaries
  are reduced per tile (``amax`` or ``lse + log2(64/S)``), normalized per row by
  the exact log-mass of the mandatory (current-block) tile, and maxed over rows.
* ``topm_pool``: one CTA per KV group sorts the coarse priorities and writes
  the top-``M`` candidate tiles plus the mandatory tile (``pool_idx [HK, M+1]``),
  the input of ``gate1_8_kernels.llada_gqa_exact_discovery(pool_idx=...)``.
* ``residual_select``: the zero-calibration exact-budget residual-mass rule.
  Kernel A (one CTA per unit) normalizes the unit's columns, ranks optional
  columns by the Wave key ``max_i p[i, c]`` (ties to the lower column), takes
  the top ``CAP`` and computes ``R[u, r] = max_i (1 - p_mand[i] - sum_{m<r}
  p[i, pi(m)])``. Kernel B (one CTA per request-layer) keeps the global top
  ``K`` of ``R`` (64-bit keys: value, then lower rank, then lower unit, so the
  kept set is prefix closed per unit and has exactly ``min(K, available)``
  tiles) and writes the keep map. ``fixed >= 0`` keeps the top ``fixed`` per
  unit instead (same-kernel Exact Mass). ``bos=True`` moves token 0's exact
  probability ``exp(s q.k_0 - Z)`` from tile 0 into the mandatory mass.
* ``fused_dense_summary``: Direction B probe: split-KV GQA dense attention that
  also writes the exact per-(head, tile, row) log-mass (the discovery output)
  while streaming K and V once; partitions are combined by the Gate 1.8
  ``fused_split_merge``.

Every runtime geometry argument is ``do_not_specialize``; only model constants
and block sizes are ``tl.constexpr``. Plain-torch references (``*_reference``)
are what the tests compare against.
"""
import math
import os

import torch
import triton
import triton.language as tl

KV_TILE = 64
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"   # CPU interpreter tests run the kernels
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
SUMMARY_MODES = {"mean": 0, "maxnorm": 1, "stride": 2}


def _pow2(x):
    return triton.next_power_of_2(max(int(x), 1))


def tile_count(length):
    return (length + KV_TILE - 1) // KV_TILE


# --------------------------------------------------------------------------
# Commit-time tile summaries
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["L", "T0", "KH", "KT", "OH", "OT"])
def _build_summary(K, Out, L, T0, KH, KT, OH, OT, S: tl.constexpr, D: tl.constexpr, MODE: tl.constexpr):
    kvh = tl.program_id(0)
    tile = T0 + tl.program_id(1)
    SUB: tl.constexpr = 64 // S
    tok = tile * 64 + tl.arange(0, 64)
    valid = tok < L
    dim = tl.arange(0, D)
    k = tl.load(K + kvh.to(tl.int64) * KH + tok.to(tl.int64)[:, None] * KT + dim[None, :], valid[:, None], 0.)
    k3 = tl.reshape(k.to(tl.float32), [S, SUB, D])
    v2 = tl.reshape(valid, [S, SUB])
    if MODE == 0:
        cnt = tl.sum(v2.to(tl.float32), 1)
        out = tl.sum(k3, 1) / tl.maximum(cnt, 1.)[:, None]
    elif MODE == 1:
        norm = tl.where(v2, tl.sum(k3 * k3, 2), -1.)
        best = tl.argmax(norm, 1)
        pick = tl.arange(0, SUB)[None, :] == best[:, None]
        out = tl.sum(tl.where(pick[:, :, None], k3, 0.), 1)
    else:
        pick = tl.arange(0, SUB)[None, :] == 0
        out = tl.sum(tl.where(pick[:, :, None], k3, 0.), 1)
    slot = tile * S + tl.arange(0, S)
    tl.store(Out + kvh.to(tl.int64) * OH + slot.to(tl.int64)[:, None] * OT + dim[None, :],
             out.to(Out.dtype.element_ty))


def build_summaries(k, out, *, first_tile=0, tiles=None, S=8, mode="maxnorm"):
    """Summaries of tiles ``[first_tile, first_tile + tiles)`` of ``k [HK, L, D]`` into ``out [HK, T_cap * S, D]``."""
    if k.dim() == 4:
        k = k[0] if k.shape[0] == 1 else k.flatten(0, 1)
    kv, length, dim = k.shape
    if tiles is None:
        tiles = tile_count(length) - first_tile
    if tiles <= 0:
        return out
    if 64 % S or out.shape[0] != kv or out.shape[2] != dim or out.stride(-1) != 1 or k.stride(-1) != 1:
        raise ValueError("Unsupported summary geometry")
    if not k.is_cuda and not INTERPRET:
        ref = summary_reference(k, S, mode)
        out[:, first_tile * S:(first_tile + tiles) * S] = ref[:, first_tile * S:(first_tile + tiles) * S].to(out.dtype)
        return out
    _build_summary[(kv, tiles)](k, out, length, first_tile, k.stride(0), k.stride(1), out.stride(0), out.stride(1),
                                S, dim, SUMMARY_MODES[mode], num_warps=4)
    return out


def summary_reference(k, S, mode):
    kv, length, dim = k.shape
    tiles = tile_count(length)
    kf = torch.nn.functional.pad(k.float(), (0, 0, 0, tiles * 64 - length))
    sub = 64 // S
    kk = kf.view(kv, tiles, S, sub, dim)
    valid = (torch.arange(tiles * 64, device=k.device) < length).view(tiles, S, sub)
    if mode == "mean":
        cnt = valid.sum(-1).clamp_min(1).float()
        out = (kk * valid[None, ..., None]).sum(3) / cnt[None, ..., None]
    elif mode == "maxnorm":
        norm = (kk * kk).sum(-1).masked_fill(~valid[None], -1.)
        idx = norm.argmax(-1)
        out = kk.gather(3, idx[..., None, None].expand(-1, -1, -1, 1, dim)).squeeze(3)
    else:
        out = kk[:, :, :, 0]
    return out.reshape(kv, tiles * S, dim)


# --------------------------------------------------------------------------
# Coarse per-(KV group, tile) priorities and top-M candidate pools (LLaDA layout)
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["L", "M0", "TPP", "QH", "QR", "KH", "KT", "SH", "ST", "OS", "OR", "OT", "CS",
                               "SCALE2"])
def _coarse_scores(Q, K, Summ, Chan, Score, L, M0, TPP, QH, QR, KH, KT, SH, ST, OS, OR, OT, CS, SCALE2,
                   GROUP: tl.constexpr, QP: tl.constexpr, QSTEP: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
                   TPI: tl.constexpr, MODE: tl.constexpr, SCALED: tl.constexpr, ROWOUT: tl.constexpr):
    """Coarse priority of optional tiles for one KV group: probe rows ``QP`` per head (stride ``QSTEP``),
    ``S`` summary keys per tile (``S = 64``: every key, e.g. the FP8 key copy), per-channel key scales
    ``Chan [HK, D]`` (``SCALED``), tile ``amax`` (``MODE 0``) or ``lse + log2(64/S)``; per-row
    normalization by the exact mandatory-tile log2-mass; max over the group's probe rows."""
    kvh = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.arange(0, GROUP * QP)
    head = kvh * GROUP + rows // QP
    row = (rows % QP) * QSTEP + QSTEP // 2
    dim = tl.arange(0, D)
    q = tl.load(Q + head.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :])
    if ROWOUT:
        norm = tl.zeros((GROUP * QP,), tl.float32)
        if chunk == 0:                                    # exact (BF16) mandatory tile values -> columns >= M0
            kb = K + kvh.to(tl.int64) * KH
            for t in range(M0, tl.cdiv(L, 64)):
                keys = t * 64 + tl.arange(0, 64)
                kvalid = keys < L
                km = tl.load(kb + keys.to(tl.int64)[:, None] * KT + dim[None, :], kvalid[:, None], 0.)
                dm = tl.where(kvalid[None, :], tl.dot(q, tl.trans(km)) * SCALE2, -float("inf"))
                mx = tl.max(dm, 1)
                if MODE == 0:
                    mv = mx
                else:
                    mv = mx + tl.math.log2(tl.sum(tl.math.exp2(dm - mx[:, None]), 1))
                tl.store(Score + kvh.to(tl.int64) * OS + rows * OR + t * OT, mv)
    else:
        kb = K + kvh.to(tl.int64) * KH
        keys = M0 * 64 + tl.arange(0, 64)
        kvalid = keys < L
        km = tl.load(kb + keys.to(tl.int64)[:, None] * KT + dim[None, :], kvalid[:, None], 0.)
        dm = tl.where(kvalid[None, :], tl.dot(q, tl.trans(km)) * SCALE2, -float("inf"))
        mx = tl.max(dm, 1)
        norm = mx + tl.math.log2(tl.sum(tl.math.exp2(dm - mx[:, None]), 1))      # mandatory log2-mass per row
    if SCALED:
        sc = tl.load(Chan + kvh.to(tl.int64) * CS + dim)
        qs = (q.to(tl.float32) * sc[None, :]).to(q.dtype)
    else:
        qs = q
    sb = Summ + kvh.to(tl.int64) * SH
    start = chunk * TPP
    stop = tl.minimum(start + TPP, M0)
    lane = tl.arange(0, TPI * S)
    local = tl.arange(0, TPI)
    for t0 in range(start, stop, TPI):
        live = t0 + lane // S < stop
        sm = tl.load(sb + (t0 * S + lane).to(tl.int64)[:, None] * ST + dim[None, :], live[:, None], 0.)
        d = tl.reshape(tl.dot(qs, tl.trans(sm.to(q.dtype))) * SCALE2, [GROUP * QP, TPI, S])
        m = tl.max(d, 2)
        if MODE == 0:
            v = m
        else:
            v = m + tl.math.log2(tl.sum(tl.math.exp2(d - m[:, :, None]), 2)) + tl.math.log2(64. / S)
        tid = t0 + local
        if ROWOUT:
            tl.store(Score + kvh.to(tl.int64) * OS + rows[:, None] * OR + tid[None, :] * OT, v,
                     (tid < stop)[None, :])
        else:
            best = tl.max(v - norm[:, None], 0)
            tl.store(Score + kvh.to(tl.int64) * OS + tid, best, tid < stop)


def coarse_scores(q, k, summ, scale, m0, *, out, S=64, mode="amax", probe=8, chan_scale=None, tpp=8, tpi=1,
                  warps=4, stages=3, rowout=False):
    """Coarse priorities ``out [HK, >= m0]`` (log2 units) of optional tiles ``[0, m0)`` per KV group.

    ``q`` ``[H, 32, 128]`` (or ``[B*16, 32, 128]``), ``k`` ``[HK, L, 128]`` (mandatory tile ``m0``
    read exactly), ``summ`` ``[HK, >= m0 * S, 128]`` (``S = 64``: the full key copy, e.g. FP8 with
    ``chan_scale [HK, 128]``; ``S < 64``: ``build_summaries`` landmarks). ``probe`` query rows per head.
    ``rowout=True``: write the unnormalized per-probe-row tile values ``out [HK, 4 * probe, >= tiles]`` (any
    strides; a tile-major buffer viewed as ``buf [HK, tiles, NR].transpose(1, 2)`` gives coalesced stores)
    instead, mandatory tiles ``[m0, tiles)`` computed exactly from ``k`` (row normalization over all tiles
    and the pool then come from ``topm_rownorm``; this is the screened ``A1_qp8_stride_amax_fp8`` proxy).
    """
    if q.dim() == 4:
        q = q[0] if q.shape[0] == 1 else q.flatten(0, 1)
    if k.dim() == 4:
        k = k[0] if k.shape[0] == 1 else k.flatten(0, 1)
    heads, rows, dim = q.shape
    kv, length = k.shape[:2]
    if (heads != 4 * kv or rows % probe or dim != 128 or (tpi * S) < 16 or tpp % tpi or 4 * probe < 16
            or summ.shape[0] != kv):
        raise ValueError("Unsupported coarse-score geometry")
    if not q.is_cuda and not INTERPRET:
        if rowout:
            ref = coarse_rows_reference(q, summ, scale, m0, S=S, mode=mode, probe=probe, chan_scale=chan_scale, k=k)
            out[..., :ref.shape[-1]] = ref
        else:
            out[:, :m0] = coarse_reference(q, k, summ, scale, m0, S=S, mode=mode, probe=probe,
                                           chan_scale=chan_scale)
        return out
    scaled = chan_scale is not None
    cs = chan_scale if scaled else out
    grid = (kv, triton.cdiv(m0, tpp))
    _coarse_scores[grid](q, k, summ, cs, out, length, m0, tpp, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                         summ.stride(0), summ.stride(1), out.stride(0), out.stride(1) if rowout else 0,
                         out.stride(2) if rowout else 1,
                         cs.stride(0) if scaled else 0, float(scale) * LOG2E, 4, probe, rows // probe, dim, S, tpi,
                         0 if mode == "amax" else 1, scaled, rowout, num_warps=warps, num_stages=stages)
    return out


def fp8_keys(k, out=None, chan_scale=None):
    """FP8 e4m3 key copy ``[HK, L, D]`` with per-(KV head, channel) scales ``amax / 448`` (saturating)."""
    if k.dim() == 4:
        k = k[0] if k.shape[0] == 1 else k.flatten(0, 1)
    if chan_scale is None:
        chan_scale = (k.float().abs().amax(1) / 448.).clamp_min(1e-8)
    q8 = (k.float() / chan_scale[:, None, :]).clamp(-448., 448.).to(torch.float8_e4m3fn)
    if out is None:
        return q8, chan_scale
    out[:, :k.shape[1]].copy_(q8)
    return out, chan_scale


def coarse_reference(q, k, summ, scale, m0, *, S=64, mode="amax", probe=8, chan_scale=None):
    """FP32 reference of ``coarse_scores`` (log2 units), [HK, m0]."""
    heads, rows, dim = q.shape
    kv, length = k.shape[:2]
    g = heads // kv
    step = rows // probe
    idx = torch.arange(probe, device=q.device) * step + step // 2
    qp = q[:, idx].float()                                               # [H, P, D]
    qf = qp.view(kv, g * probe, dim)
    km = k[:, 64 * m0:length].float()
    dm = torch.einsum("hrd,hld->hrl", qf, km) * scale * LOG2E
    norm = torch.logsumexp(dm * LN2, -1) * LOG2E
    if chan_scale is not None:
        qs = (qf * chan_scale.float()[:, None, :]).to(q.dtype).float()
    else:
        qs = qf.to(q.dtype).float()
    sm = summ[:, :m0 * S].float()
    d = (torch.einsum("hrd,hnd->hrn", qs, sm) * scale * LOG2E).view(kv, g * probe, m0, S)
    if mode == "amax":
        v = d.amax(-1)
    else:
        v = torch.logsumexp(d * LN2, -1) * LOG2E + math.log2(64. / S)
    return (v - norm[..., None]).amax(1)


def coarse_rows_reference(q, summ, scale, m0, *, S=64, mode="amax", probe=8, chan_scale=None, k=None):
    """[HK, 4 * probe, m0] unnormalized per-probe-row coarse tile values (log2 units); with ``k``, also the
    exact mandatory tile values ``[m0, tiles)`` -> ``[HK, 4 * probe, tiles]``."""
    heads, rows, dim = q.shape
    kv = summ.shape[0]
    g = heads // kv
    step = rows // probe
    idx = torch.arange(probe, device=q.device) * step + step // 2
    qf = q[:, idx].float().view(kv, g * probe, dim)
    qs = (qf * chan_scale.float()[:, None, :]) if chan_scale is not None else qf
    qs = qs.to(q.dtype).float()
    d = (torch.einsum("hrd,hnd->hrn", qs, summ[:, :m0 * S].float()) * scale * LOG2E).view(kv, g * probe, m0, S)
    if mode == "amax":
        out = d.amax(-1)
    else:
        out = torch.logsumexp(d * LN2, -1) * LOG2E + math.log2(64. / S)
    if k is None:
        return out
    length = k.shape[1]
    tiles = tile_count(length)
    q0 = q[:, idx].to(q.dtype).float().view(kv, g * probe, dim)
    tail = torch.nn.functional.pad(k[:, 64 * m0:].float(), (0, 0, 0, 64 * tiles - length))
    dm = torch.einsum("hrd,hnd->hrn", q0, tail) * scale * LOG2E
    dm[..., length - 64 * m0:] = -math.inf
    dm = dm.view(kv, g * probe, tiles - m0, 64)
    mand = dm.amax(-1) if mode == "amax" else torch.logsumexp(dm * LN2, -1) * LOG2E
    return torch.cat((out, mand), -1)


@triton.jit(do_not_specialize=["M0", "NT", "M", "RS0", "RS1", "RST", "PS"])
def _topm_rownorm(RowScore, Scratch, Pool, M0, NT, M, RS0, RS1, RST, PS, NR: tl.constexpr, BT: tl.constexpr,
                  CH: tl.constexpr):
    """Per KV group: row-normalize the per-probe-row tile values (log2-sum-exp2 over all ``NT`` tiles),
    take the max over rows per optional tile ``[0, M0)``, sort, write the top-``M`` tiles + tile ``M0``."""
    g = tl.program_id(0)
    rows = tl.arange(0, NR)
    base = RowScore + g.to(tl.int64) * RS0
    m = tl.full((NR,), -float("inf"), tl.float32)
    s = tl.zeros((NR,), tl.float32)
    for t0 in range(0, NT, CH):
        t = t0 + tl.arange(0, CH)
        a = tl.load(base + rows[:, None] * RS1 + t[None, :] * RST, (t < NT)[None, :], -float("inf"))
        nm = tl.maximum(m, tl.max(a, 1))
        shift = tl.where(nm == -float("inf"), 0., nm)
        s = s * tl.math.exp2(m - shift) + tl.sum(tl.math.exp2(a - shift[:, None]), 1)
        m = nm
    norm = tl.where(s > 0., tl.where(m == -float("inf"), 0., m) + tl.math.log2(tl.where(s > 0., s, 1.)), 0.)
    sbase = Scratch + g.to(tl.int64) * BT
    for t0 in range(0, M0, CH):
        t = t0 + tl.arange(0, CH)
        a = tl.load(base + rows[:, None] * RS1 + t[None, :] * RST, (t < M0)[None, :], -float("inf"))
        sc = tl.max(a - norm[:, None], 0)
        bits = sc.to(tl.int32, bitcast=True)
        # order-preserving map of FP32 to [0, 2^32), then a unique non-negative key < 2^62
        mono = tl.where(bits < 0, (bits ^ -1).to(tl.int64) & 0xFFFFFFFF, bits.to(tl.int64) | 2147483648)
        key = (mono << 30) | (BT - 1 - t).to(tl.int64)
        tl.store(sbase + t, key, t < M0)
    tl.debug_barrier()
    every = tl.arange(0, BT)
    keys = tl.load(sbase + every, every < M0, -1)
    lo = tl.zeros([1], tl.int64)
    hi = tl.full([1], 4611686018427387904, tl.int64)
    for _ in range(62):
        mid = lo + (hi - lo + 1) // 2
        take = tl.sum((keys[:, None] >= mid[None, :]).to(tl.int32), 0) >= M
        lo = tl.where(take, mid, lo)
        hi = tl.where(take, hi, mid - 1)
    sel = (keys >= tl.max(lo, 0)) & (keys >= 0) & (M > 0)
    pos = tl.cumsum(sel.to(tl.int32), 0) - 1
    tl.store(Pool + g.to(tl.int64) * PS + pos, every, sel)
    tl.store(Pool + g.to(tl.int64) * PS + M, M0)


def topm_rownorm(row_score, m0, size, *, tiles, out, scratch=None):
    """Pool ``out [G, size + 1]`` from per-probe-row coarse values ``row_score [G, NR, >= tiles]`` (log2
    units; columns ``[m0, tiles)`` are the mandatory tiles, used only in the row normalizer)."""
    kv, nr = row_score.shape[:2]
    if (out.shape != (kv, size + 1) or out.dtype != torch.int32 or not out.is_contiguous() or size > m0
            or row_score.shape[2] < tiles):
        raise ValueError("Invalid pool buffer")
    if not row_score.is_cuda and not INTERPRET:
        out.copy_(topm_reference(rownorm_reference(row_score, m0, tiles), m0, size, tile_order=True))
        return out
    bt = _pow2(m0)
    if scratch is None or scratch.numel() < kv * bt:
        scratch = torch.empty(kv * bt, dtype=torch.int64, device=row_score.device)
    _topm_rownorm[(kv,)](row_score, scratch, out, m0, tiles, size, row_score.stride(0), row_score.stride(1),
                         row_score.stride(2),
                         out.stride(0), nr, bt, 128, num_warps=4)
    return out


def rownorm_reference(row_score, m0, tiles):
    a = row_score[..., :tiles].float()
    norm = torch.logsumexp(a * LN2, -1, keepdim=True) * LOG2E
    return (a[..., :m0] - norm).amax(1)


@triton.jit(do_not_specialize=["M0", "M", "SS", "PS"])
def _topm_pool(Score, Pool, M0, M, SS, PS, BT: tl.constexpr):
    kvh = tl.program_id(0)
    t = tl.arange(0, BT)
    s = tl.load(Score + kvh.to(tl.int64) * SS + t, t < M0, -float("inf"))
    bits = s.to(tl.int32, bitcast=True)
    mono = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    key = (mono.to(tl.int64) << 32) | (BT - 1 - t).to(tl.int64)
    key = tl.where(t < M0, key, -9223372036854775807)
    srt = tl.sort(key, descending=True)
    tile = BT - 1 - (srt & 0xFFFFFFFF).to(tl.int32)
    tl.store(Pool + kvh.to(tl.int64) * PS + t, tile, t < M)
    tl.store(Pool + kvh.to(tl.int64) * PS + M, M0)


def topm_pool(score, m0, size, *, out):
    """Top-``size`` optional tiles per KV group by coarse priority (ties to the lower tile) + mandatory tile ``m0``."""
    kv = score.shape[0]
    if out.shape != (kv, size + 1) or out.dtype != torch.int32 or not out.is_contiguous() or size > m0:
        raise ValueError("Invalid pool buffer")
    if not score.is_cuda and not INTERPRET:
        out.copy_(topm_reference(score, m0, size))
        return out
    _topm_pool[(kv,)](score, out, m0, size, score.stride(0), out.stride(0), _pow2(m0), num_warps=4)
    return out


def topm_reference(score, m0, size, tile_order=False):
    """Top-``size`` tiles per row (ties: lower tile first) + tile ``m0``; ``tile_order``: ascending tile ids
    (the ``topm_rownorm`` pool layout) instead of descending score."""
    kv = score.shape[0]
    s = score[:, :m0].float()
    order = torch.argsort(-s, dim=1, stable=True)[:, :size]
    if tile_order:
        order = order.sort(dim=1).values
    return torch.cat((order, torch.full((kv, 1), m0, device=score.device)), 1).to(torch.int32)


# --------------------------------------------------------------------------
# Zero-calibration residual-mass budget selection (R1) and same-kernel Exact Mass
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["W", "R", "MC0", "MC1", "CAP", "UPG", "PS", "QH", "QR", "KH", "UPK", "SCALE"])
def _residual_rank(LM, Pool, Q, K, Keys, Rmat, Ids, W, R, MC0, MC1, CAP, UPG, PS, QH, QR, KH, UPK, SCALE,
                   BW: tl.constexpr, BC: tl.constexpr, BR: tl.constexpr, CH: tl.constexpr, RB: tl.constexpr,
                   POOL: tl.constexpr, BOS: tl.constexpr, D: tl.constexpr):
    u = tl.program_id(0)
    base = u.to(tl.int64) * W
    rows = tl.arange(0, BR)
    rlive = rows < R
    m = tl.full((BR,), -float("inf"), tl.float32)
    s = tl.zeros((BR,), tl.float32)
    for c0 in range(0, W, CH):
        col = c0 + tl.arange(0, CH)
        lm = tl.load(LM + (base + col[:, None]) * R + rows[None, :], (col[:, None] < W) & rlive[None, :],
                     -float("inf"))
        nm = tl.maximum(m, tl.max(lm, 0))
        shift = tl.where(nm == -float("inf"), 0., nm)
        s = s * tl.exp(m - shift) + tl.sum(tl.exp(lm - shift[None, :]), 0)
        m = nm
    live = rlive & (s > 0.)
    total = tl.where(live, tl.where(m == -float("inf"), 0., m) + tl.log(tl.where(live, s, 1.)), 0.)
    mand = tl.zeros((BR,), tl.float32)
    for c in range(MC0, MC1):
        lm = tl.load(LM + (base + c) * R + rows, rlive, -float("inf"))
        mand += tl.where(live, tl.exp(lm - total), 0.)
    pbos = tl.zeros((BR,), tl.float32)
    if BOS:
        dim = tl.arange(0, D)
        q = tl.load(Q + u.to(tl.int64) * QH + rows[:, None] * QR + dim[None, :], rlive[:, None], 0.)
        k0 = tl.load(K + (u // UPK).to(tl.int64) * KH + dim)
        l0 = SCALE * tl.sum(q.to(tl.float32) * k0.to(tl.float32)[None, :], 1)
        pbos = tl.where(live, tl.exp(l0 - total), 0.)
        mand += pbos
    pbase = Pool + (u // UPG).to(tl.int64) * PS
    kbase = Keys + u.to(tl.int64) * BW
    for c0 in range(0, W, CH):
        col = c0 + tl.arange(0, CH)
        cin = col < W
        lm = tl.load(LM + (base + col[:, None]) * R + rows[None, :], cin[:, None] & rlive[None, :], -float("inf"))
        p = tl.where(live[None, :], tl.exp(lm - total[None, :]), 0.)
        if BOS:
            if POOL:
                tile = tl.load(pbase + col, cin, 1)
            else:
                tile = col
            p = tl.where((tile == 0)[:, None], tl.maximum(p - pbos[None, :], 0.), p)
        key = tl.max(p, 1)
        order = (key.to(tl.int32, bitcast=True).to(tl.int64) << 32) | (BW - 1 - col).to(tl.int64)
        must = (col >= MC0) & (col < MC1)
        tl.store(kbase + col, tl.where(must, -1, order), cin)
    tl.debug_barrier()
    # top-CAP keys without a full sort: exact CAP-th largest (unique 64-bit keys < 2^62) by binary search,
    # compaction in column order, then a sort of only BC keys
    every = tl.arange(0, BW)
    keys = tl.load(kbase + every, every < W, -2)
    need = tl.minimum(CAP, tl.sum((keys >= 0).to(tl.int32), 0))
    lo = tl.zeros([1], tl.int64)
    hi = tl.full([1], 4611686018427387904, tl.int64)
    for _ in range(62):
        mid = lo + (hi - lo + 1) // 2
        take = tl.sum((keys[:, None] >= mid[None, :]).to(tl.int32), 0) >= need
        lo = tl.where(take, mid, lo)
        hi = tl.where(take, hi, mid - 1)
    sel = (keys >= tl.max(lo, 0)) & (keys >= 0) & (need > 0)
    pos = tl.cumsum(sel.to(tl.int32), 0) - 1
    tl.debug_barrier()
    tl.store(kbase + pos, keys, sel)
    tl.debug_barrier()
    rank = tl.arange(0, BC)
    top = tl.sort(tl.load(kbase + rank, rank < need, -2), descending=True)
    ok = (rank < CAP) & (top >= 0)
    col = tl.where(ok, BW - 1 - (top & 0xFFFFFFFF).to(tl.int32), 0)
    if BOS:
        if POOL:
            tile = tl.load(pbase + col, ok, 1)
        else:
            tile = col
        is0 = tile == 0
    worst = tl.full((BC,), -float("inf"), tl.float32)
    for r0 in range(0, R, RB):
        rr = r0 + tl.arange(0, RB)
        rmask = rr < R
        tot = tl.sum(tl.where(rows[None, :] == rr[:, None], total[None, :], 0.), 1)
        lv = tl.sum(tl.where(rows[None, :] == rr[:, None], live.to(tl.float32)[None, :], 0.), 1) > 0.
        md = tl.sum(tl.where(rows[None, :] == rr[:, None], mand[None, :], 0.), 1)
        lm = tl.load(LM + (base + col[:, None]) * R + rr[None, :], ok[:, None] & rmask[None, :], -float("inf"))
        p = tl.where(lv[None, :], tl.exp(lm - tot[None, :]), 0.)
        if BOS:
            pb = tl.sum(tl.where(rows[None, :] == rr[:, None], pbos[None, :], 0.), 1)
            p = tl.where(is0[:, None], tl.maximum(p - pb[None, :], 0.), p)
        before = tl.cumsum(p, 0) - p
        res = tl.where(lv[None, :] & rmask[None, :], 1. - md[None, :] - before, -float("inf"))
        worst = tl.maximum(worst, tl.max(res, 1))
    out = tl.where(ok, tl.maximum(worst, 0.), -1.)
    tl.store(Rmat + u.to(tl.int64) * BC + rank, out)
    tl.store(Ids + u.to(tl.int64) * BC + rank, col)


@triton.jit(do_not_specialize=["UB", "CAP", "KTOT", "T", "M0", "M1", "UPG", "PS", "FIXED"])
def _residual_commit(Rmat, Ids, Pool, Keep, UB, CAP, KTOT, T, M0, M1, UPG, PS, FIXED,
                     BC: tl.constexpr, BU: tl.constexpr, BT: tl.constexpr, POOL: tl.constexpr,
                     SORT: tl.constexpr = False):
    b = tl.program_id(0)
    uu = tl.arange(0, BU)
    rr = tl.arange(0, BC)
    ul = uu < UB
    unit = b * UB + uu
    res = tl.load(Rmat + unit.to(tl.int64)[:, None] * BC + rr[None, :], ul[:, None] & (rr[None, :] < CAP), -1.)
    valid = ul[:, None] & (rr[None, :] < CAP) & (res >= 0.)
    if FIXED >= 0:
        chosen = valid & (rr[None, :] < FIXED)
    else:
        tie = (BC - 1 - rr[None, :]) * BU + (BU - 1 - uu[:, None])
        key = tl.where(valid, (res.to(tl.int32, bitcast=True).to(tl.int64) << 32) | tie.to(tl.int64), -1)
        flat = tl.reshape(key, [BU * BC])
        n_valid = tl.sum(tl.sum(valid.to(tl.int32), 1), 0)
        need = tl.minimum(KTOT, n_valid)
        if SORT:                                  # one register sort of the BU * BC keys (small requests)
            top = tl.sort(flat, descending=True)
            pos = tl.arange(0, BU * BC)
            thr = tl.max(tl.where(pos == need - 1, top, -1), 0)
        else:
            lo = tl.zeros([1], tl.int64)
            hi = tl.full([1], 4611686018427387904, tl.int64)
            for _ in range(62):
                mid = lo + (hi - lo + 1) // 2
                take = tl.sum((flat[:, None] >= mid[None, :]).to(tl.int32), 0) >= need
                lo = tl.where(take, mid, lo)
                hi = tl.where(take, hi, mid - 1)
            thr = tl.max(lo, 0)
        chosen = valid & (key >= thr) & (need > 0)
    for t0 in range(0, T, BT):
        t = t0 + tl.arange(0, BT)
        tl.store(Keep + unit.to(tl.int64)[:, None] * T + t[None, :], (t[None, :] >= M0) & (t[None, :] < M1),
                 ul[:, None] & (t[None, :] < T))
    tl.debug_barrier()
    ids = tl.load(Ids + unit.to(tl.int64)[:, None] * BC + rr[None, :], chosen, 0)
    if POOL:
        tile = tl.load(Pool + (unit // UPG).to(tl.int64)[:, None] * PS + ids, chosen, 0)
    else:
        tile = ids
    tl.store(Keep + unit.to(tl.int64)[:, None] * T + tile, chosen, chosen)


@triton.jit(do_not_specialize=["T", "R", "M0", "QH", "QR", "KH", "UPK", "SCALE"])
def _bos_fix(LM, Total, Mandatory, Scores, Pbos, Q, K, T, R, M0, QH, QR, KH, UPK, SCALE,
             BR: tl.constexpr, D: tl.constexpr):
    """bos_subtract after the parallel normalise / rank (LLaDA layout): token 0's exact probability per row
    moves from tile 0 into the mandatory mass; tile 0's rank key is recomputed from ``max(p0 - p_bos, 0)``."""
    u = tl.program_id(0)
    rows = tl.arange(0, BR)
    rlive = rows < R
    total = tl.load(Total + u * R + rows, rlive, -float("inf"))
    live = rlive & (total > -float("inf"))
    shift = tl.where(live, total, 0.)
    dim = tl.arange(0, D)
    q = tl.load(Q + u.to(tl.int64) * QH + rows[:, None] * QR + dim[None, :], rlive[:, None], 0.)
    k0 = tl.load(K + (u // UPK).to(tl.int64) * KH + dim)
    l0 = SCALE * tl.sum(q.to(tl.float32) * k0.to(tl.float32)[None, :], 1)
    pbos = tl.where(live, tl.exp(l0 - shift), 0.)
    tl.store(Pbos + u * R + rows, pbos, rlive)
    mand = tl.load(Mandatory + u * R + rows, rlive, 1.)
    tl.store(Mandatory + u * R + rows, mand + pbos, rlive)
    lm0 = tl.load(LM + (u * T).to(tl.int64) * R + rows, rlive, -float("inf"))
    p0 = tl.where(live, tl.maximum(tl.exp(lm0 - shift) - pbos, 0.), 0.)
    key = tl.max(p0, 0)
    order = (key.to(tl.int32, bitcast=True).to(tl.int64) << 32) | (T - 1).to(tl.int64)
    if M0 > 0:
        tl.store(Scores + u * T, order)


@triton.jit(do_not_specialize=["T", "R", "CAP"])
def _residual_tail(LM, Total, Mandatory, Scores, Pbos, Sorted, Rmat, Ids, T, R, CAP,
                   BT: tl.constexpr, BC: tl.constexpr, BR: tl.constexpr, RB: tl.constexpr, BOS: tl.constexpr):
    """Per unit after the parallel normalise / rank: descending sort of the tile keys, then the residuals
    ``R_{u,r} = max_i (1 - mandatory_i - sum_{m<r} p_{i,pi(m)})`` of the top-``CAP`` tiles (``-1`` = invalid),
    as ``_residual_rank`` writes them for ``_residual_commit``."""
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
    out = tl.where(ok, tl.maximum(worst, 0.), -1.)
    tl.store(Rmat + u.to(tl.int64) * BC + rank, out)
    tl.store(Ids + u.to(tl.int64) * BC + rank, col)


class ResidualWorkspace:
    """Buffers of ``residual_select`` for ``units`` units, ``width`` columns, rows ``rows`` and cap ``cap``."""

    def __init__(self, units, width, rows, cap, tiles, device):
        self.units, self.width, self.rows, self.cap, self.tiles = units, width, rows, cap, tiles
        self.bw, self.bc = _pow2(width), _pow2(max(cap, 1))
        self.keys = torch.empty((units, self.bw), dtype=torch.int64, device=device)
        self.rmat = torch.empty((units, self.bc), dtype=torch.float32, device=device)
        self.ids = torch.empty((units, self.bc), dtype=torch.int32, device=device)
        self.keep = torch.empty((units, tiles), dtype=torch.bool, device=device)
        self.total = torch.empty((units, rows), dtype=torch.float32, device=device)       # fast path
        self.mand = torch.empty((units, rows), dtype=torch.float32, device=device)
        self.pbos = torch.zeros((units, rows), dtype=torch.float32, device=device)
        self.scores = torch.empty((units, width), dtype=torch.int64, device=device)


def bos_phantom(log_mass, bos_logit, out=None):
    """bos_subtract for layouts without an in-kernel BOS input (DiffusionGemma paged cache): ``[U, W + 1, R]``
    log masses where column 0 loses token 0's exact weight (``log(exp(a0) - exp(l0))``) and a phantom last column
    carries it (``l0``). With the phantom column counted as mandatory, the normaliser is unchanged and R1 ranks
    exactly as the in-kernel ``bos=True`` path (tile 0 probability ``max(p0 - p_bos, 0)``, mandatory += p_bos)."""
    units, width, rows = log_mass.shape
    if out is None:
        out = torch.empty((units, width + 1, rows), dtype=torch.float32, device=log_mass.device)
    out[:, :width].copy_(log_mass)
    a = log_mass[:, 0]
    b = torch.minimum(bos_logit.float(), a)
    finite = torch.isfinite(a)
    ratio = torch.where(finite, torch.exp(b - torch.where(finite, a, 0.)), torch.zeros_like(a))
    out[:, 0] = torch.where(finite, a + torch.log1p(-ratio.clamp(max=1 - 2 ** -20)), a)
    out[:, width] = torch.where(finite, b, a)
    return out


def residual_select(log_mass, mandatory_cols, cap, total, *, tiles, mandatory_tiles, batch=1, pool_idx=None,
                    units_per_group=4, bos=False, q=None, k=None, scale=1., units_per_kv=4, fixed=None,
                    workspace=None, warps=4, fast=False, commit_sort=None):
    """Keep map ``[U, tiles]``: R1 (global top-``total`` residuals per request) or Exact Mass (``fixed``).

    ``log_mass`` ``[U, W, R]`` FP32 natural-log tile masses over columns ``W``
    (identity columns = tiles, or ``pool_idx [G, W]`` columns of each unit's KV
    group ``u // units_per_group``). ``mandatory_cols`` / ``mandatory_tiles`` are
    contiguous ranges in column / tile space. ``total`` is the per-request
    optional budget (``U / batch`` units each). ``bos`` (LLaDA layout) moves token
    0's exact probability out of tile 0 into the mandatory mass (``q [U, R, D]``,
    ``k [U / units_per_kv, L, D]``).

    ``fast`` (identity columns, CUDA, <= 4096 columns): the per-unit ranking runs as the Gate 1.7/1.8
    parallel normalise (``_normalize_v2``) and rank (``_rank_v2``) launches, an optional ``_bos_fix`` and a
    sort-based ``_residual_tail``; same keep map up to float near-ties. ``commit_sort`` selects the register
    sort (True) or the 62-step binary search (False) for the global commit (default: sort when
    ``BU * BC <= 2048``).
    """
    units, width, rows = log_mass.shape
    if not log_mass.is_contiguous() or log_mass.dtype != torch.float32:
        raise ValueError("Expected contiguous FP32 log masses")
    if units % batch:
        raise ValueError("Units must split evenly over requests")
    cap = max(0, min(cap, width - len(mandatory_cols)))
    if not log_mass.is_cuda and not INTERPRET:
        return residual_reference(log_mass, mandatory_cols, cap, total, tiles=tiles, mandatory_tiles=mandatory_tiles,
                                  batch=batch, pool_idx=pool_idx, units_per_group=units_per_group, bos=bos, q=q,
                                  k=k, scale=scale, units_per_kv=units_per_kv, fixed=fixed)
    work = workspace or ResidualWorkspace(units, width, rows, cap, tiles, log_mass.device)
    pooled = pool_idx is not None
    pool = pool_idx if pooled else work.ids
    ps = pool_idx.stride(0) if pooled else 0
    qq = q if bos else log_mass
    kk = k if bos else log_mass
    qh, qr = (q.stride(0), q.stride(1)) if bos else (0, 0)
    kh = k.stride(0) if bos else 0
    dim = q.shape[-1] if bos else 16
    rb = 4 if rows <= 32 else 8
    m0, m1 = mandatory_cols.start, mandatory_cols.stop
    if fast and not pooled and width <= 4096 and m1 == width and not INTERPRET:
        from experiments import gate1_7_dllm_kernels as g7
        g7._normalize_v2[(units, triton.cdiv(rows, 4))](log_mass, work.total, work.mand, width, rows, m0, m1,
                                                         _pow2(width), 4)
        g7._rank_v2[(units, triton.cdiv(width, 16))](log_mass, work.total, work.scores, width, rows, m0, m1, 16,
                                                     _pow2(rows))
        if bos:
            _bos_fix[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, q, k, width, rows, m0,
                               qh, qr, kh, units_per_kv, float(scale), _pow2(rows), dim, num_warps=4)
        _residual_tail[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, work.keys, work.rmat,
                                 work.ids,
                                 width, rows, cap, work.bw, work.bc, _pow2(rows), rb, bos,
                                 num_warps=4 if width <= 256 else 8)
    else:
        _residual_rank[(units,)](log_mass, pool, qq, kk, work.keys, work.rmat, work.ids, width, rows,
                                 m0, m1, cap, units_per_group, ps, qh, qr, kh,
                                 units_per_kv, float(scale), work.bw, work.bc, _pow2(rows), 64, rb, pooled, bos,
                                 dim, num_warps=warps)
    per = units // batch
    if _pow2(per) * work.bc > 4096:                       # register-sort limit: capture-safe torch commit
        return _commit_torch(work, pool_idx, per, batch, cap, total, fixed, mandatory_tiles, units_per_group)
    sort = _pow2(per) * work.bc <= 2048 if commit_sort is None else commit_sort
    _residual_commit[(batch,)](work.rmat, work.ids, pool, work.keep, per, cap, int(total), tiles,
                               mandatory_tiles.start, mandatory_tiles.stop, units_per_group, ps,
                               -1 if fixed is None else int(fixed), work.bc, _pow2(per), min(256, _pow2(tiles)),
                               pooled, bool(sort and fast), num_warps=warps)
    return work.keep


def _commit_torch(work, pool_idx, per, batch, cap, total, fixed, mandatory_tiles, units_per_group):
    """Kernel B semantics in torch (device ops only, no host sync): exact top-``total`` by the 64-bit
    (residual bits, lower rank, lower unit) key per request, or the top-``fixed`` ranks per unit."""
    units = work.keep.shape[0]
    dev = work.keep.device
    keep = work.keep
    keep.zero_()
    keep[:, mandatory_tiles.start:mandatory_tiles.stop] = True
    if cap <= 0:
        return keep
    res = work.rmat[:, :cap]
    rank = torch.arange(cap, device=dev)
    valid = res >= 0
    if fixed is not None and fixed >= 0:
        chosen = (rank[None, :] < fixed) & valid
    else:
        bc, bu = work.bc, _pow2(per)
        uu = (torch.arange(units, device=dev) % per)[:, None]
        tie = (bc - 1 - rank[None, :]) * bu + (bu - 1 - uu)
        key = (res.contiguous().view(torch.int32).to(torch.int64) << 32) | tie
        key = torch.where(valid, key, torch.full_like(key, -(1 << 62))).view(batch, per * cap)
        n = min(int(total), per * cap)
        chosen = torch.zeros((batch, per * cap), dtype=torch.bool, device=dev)
        if n > 0:
            chosen.scatter_(1, key.topk(n, dim=1).indices, True)
        chosen = chosen.view(units, cap) & valid
    ids = work.ids[:, :cap].long()
    if pool_idx is not None:
        g = pool_idx.long().repeat_interleave(units_per_group, 0)
        ids = g.gather(1, ids.clamp(0, g.shape[1] - 1))
    ids = torch.where(chosen, ids, torch.full_like(ids, mandatory_tiles.start))
    keep.scatter_(1, ids, True)
    return keep


def residual_scores_reference(log_mass, mandatory_cols, cap, *, col_tiles=None, bos_logit=None):
    """FP32 per-unit (sorted columns [U, cap], residuals R [U, cap]) of the residual rule (CPU/GPU torch)."""
    units, width, rows = log_mass.shape
    lm = log_mass.double()
    total = lm.logsumexp(1, keepdim=True)
    live = total.isfinite()
    p = torch.where(live, (lm - total.masked_fill(~live, 0)).exp(), torch.zeros_like(lm))
    mand = p[:, mandatory_cols.start:mandatory_cols.stop].sum(1)
    if bos_logit is not None:
        pbos = torch.where(live[:, 0], (bos_logit.double() - total[:, 0].masked_fill(~live[:, 0], 0)).exp(),
                           torch.zeros_like(mand))
        mand = mand + pbos
        tiles = col_tiles if col_tiles is not None else torch.arange(width, device=lm.device).expand(units, -1)
        zero = (tiles == 0)
        p = torch.where(zero[..., None], (p - pbos[:, None, :]).clamp_min(0), p)
    key = p.float().amax(-1)
    order = key.contiguous().view(torch.int32).to(torch.int64) << 32
    order = order | torch.arange(width - 1, -1, -1, device=lm.device)
    order[:, mandatory_cols.start:mandatory_cols.stop] = -1
    if cap <= 0:
        return order.new_zeros((units, 0)), lm.new_zeros((units, 0))
    ids = order.topk(cap, dim=1).indices
    pk = p.gather(1, ids[..., None].expand(-1, -1, rows))
    before = pk.cumsum(1) - pk
    res = (1 - mand[:, None, :] - before).masked_fill(~live.expand(-1, 1, -1), -math.inf).amax(-1)
    return ids, res.clamp_min(0).float()


def residual_reference(log_mass, mandatory_cols, cap, total, *, tiles, mandatory_tiles, batch=1, pool_idx=None,
                       units_per_group=4, bos=False, q=None, k=None, scale=1., units_per_kv=4, fixed=None):
    """CPU/FP32 reference of ``residual_select`` (same 64-bit tie rules)."""
    units, width, rows = log_mass.shape
    dev = log_mass.device
    col_tiles = None
    if pool_idx is not None:
        col_tiles = pool_idx.long().repeat_interleave(units_per_group, 0)
    bos_logit = None
    if bos:
        k0 = k[:, 0].float().repeat_interleave(units_per_kv, 0)
        bos_logit = scale * (q.float() * k0[:, None, :]).sum(-1)
    keep = torch.zeros((units, tiles), dtype=torch.bool, device=dev)
    keep[:, mandatory_tiles.start:mandatory_tiles.stop] = True
    ids, res = residual_scores_reference(log_mass, mandatory_cols, cap, col_tiles=col_tiles, bos_logit=bos_logit)
    if cap <= 0:
        return keep
    per = units // batch
    bc = _pow2(cap)
    bu = _pow2(per)
    rank = torch.arange(cap, device=dev)
    chosen = torch.zeros((units, cap), dtype=torch.bool, device=dev)
    for b in range(batch):
        r = res[b * per:(b + 1) * per]
        if fixed is not None:
            chosen[b * per:(b + 1) * per] = rank[None, :] < fixed
            continue
        uu = torch.arange(per, device=dev)[:, None]
        tie = (bc - 1 - rank[None, :]) * bu + (bu - 1 - uu)
        key = (r.contiguous().view(torch.int32).to(torch.int64) << 32) | tie
        flat = key.flatten()
        n = min(int(total), flat.numel())
        if n > 0:
            pick = flat.topk(n).indices
            c = torch.zeros_like(flat, dtype=torch.bool)
            c[pick] = True
            chosen[b * per:(b + 1) * per] = c.view(per, cap)
    tile_ids = ids if col_tiles is None else col_tiles.gather(1, ids)
    keep.scatter_(1, tile_ids, chosen | keep.gather(1, tile_ids))
    return keep


# --------------------------------------------------------------------------
# Direction B probe: split-KV GQA dense attention + exact tile log-mass summary
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["L", "T", "TPS", "QH", "QR", "KH", "KT", "VH", "VT", "OP", "OR", "OH", "LP", "LH",
                               "SCALE2"])
def _dense_summary(Q, K, V, LM, Out, Lse, L, T, TPS, QH, QR, KH, KT, VH, VT, OP, OR, OH, LP, LH, SCALE2,
                   GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr, SUMMARY: tl.constexpr):
    kvh = tl.program_id(0)
    split = tl.program_id(1)
    rows = tl.arange(0, GROUP * R)
    head = kvh * GROUP + rows // R
    row = rows % R
    dim = tl.arange(0, D)
    q = tl.load(Q + head.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :])
    kb = K + kvh.to(tl.int64) * KH
    vb = V + kvh.to(tl.int64) * VH
    m = tl.full((GROUP * R,), -float("inf"), tl.float32)
    s = tl.zeros((GROUP * R,), tl.float32)
    acc = tl.zeros((GROUP * R, D), tl.float32)
    start = split * TPS
    stop = tl.minimum(start + TPS, T)
    for tile in range(start, stop):
        keys = tile * 64 + tl.arange(0, 64)
        valid = keys < L
        k = tl.load(kb + keys.to(tl.int64)[:, None] * KT + dim[None, :], valid[:, None], 0.)
        dots = tl.where(valid[None, :], tl.dot(q, tl.trans(k)) * SCALE2, -float("inf"))
        tmax = tl.max(dots, 1)
        e = tl.math.exp2(dots - tmax[:, None])
        tsum = tl.sum(e, 1)
        if SUMMARY:
            tl.store(LM + (head.to(tl.int64) * T + tile) * R + row, (tmax + tl.math.log2(tsum)) * 0.6931471805599453)
        nm = tl.maximum(m, tmax)
        a = tl.math.exp2(m - nm)
        b = tl.math.exp2(tmax - nm)
        v = tl.load(vb + keys.to(tl.int64)[:, None] * VT + dim[None, :], valid[:, None], 0.)
        acc = acc * a[:, None] + tl.dot((e * b[:, None]).to(v.dtype), v)
        s = s * a + tsum * b
        m = nm
    has = s > 0.
    out = acc / tl.where(has, s, 1.)[:, None]
    lse = tl.where(has, (m + tl.math.log2(tl.where(has, s, 1.))) * 0.6931471805599453, -float("inf"))
    piece = split.to(tl.int64)
    tl.store(Out + piece * OP + row.to(tl.int64)[:, None] * OR + head.to(tl.int64)[:, None] * OH + dim[None, :],
             out.to(Out.dtype.element_ty))
    tl.store(Lse + piece * LP + head.to(tl.int64) * LH + row, lse)


class DenseSummary:
    """Direction B: split-KV GQA dense attention that also emits exact tile log-masses ``[U, T, 32]``.

    ``q`` ``[U, 32, 128]`` (batched requests flattened into heads), ``k``/``v``
    ``[U / 4, L, 128]``. ``splits`` contiguous tile ranges per KV head; the
    partitions are merged by ``gate1_8_kernels.fused_split_merge`` (one launch).
    ``summary=False`` is the same kernel without the log-mass store (dense only).
    """

    def __init__(self, units, length, splits, scale, device, *, rows=32, dim=128, dtype=torch.bfloat16,
                 summary=True, warps=8, stages=2):
        self.units, self.length, self.rows, self.dim, self.scale = units, length, rows, dim, scale
        self.tiles = tile_count(length)
        self.tps = triton.cdiv(self.tiles, splits)
        self.splits = triton.cdiv(self.tiles, self.tps)
        self.summary, self.warps, self.stages = summary, warps, stages
        self.out = torch.empty((self.splits, rows, units, dim), device=device, dtype=dtype)
        self.lse = torch.empty((self.splits, units, rows), device=device, dtype=torch.float32)
        self.lm = torch.empty((units, self.tiles, rows), device=device, dtype=torch.float32)
        self.y = torch.empty((rows, units, dim), device=device, dtype=dtype)

    def __call__(self, q, k, v):
        from experiments.gate1_8_kernels import fused_split_merge
        kv = k.shape[0]
        _dense_summary[(kv, self.splits)](
            q, k, v, self.lm, self.out, self.lse, self.length, self.tiles, self.tps, q.stride(0), q.stride(1),
            k.stride(0), k.stride(1), v.stride(0), v.stride(1), self.out.stride(0), self.out.stride(1),
            self.out.stride(2), self.lse.stride(0), self.lse.stride(1), float(self.scale) * LOG2E, 4, self.rows,
            self.dim, self.summary, num_warps=self.warps, num_stages=self.stages)
        o, l, y = self.out, self.lse, self.y
        return fused_split_merge(o, l, batch=1, splits=self.splits, heads=self.units, rows=self.rows, y=y,
                                 out_strides=(o.stride(0), o.stride(1), o.stride(2)),
                                 lse_strides=(l.stride(0), l.stride(1), l.stride(2)),
                                 y_strides=(0, y.stride(0), y.stride(1)))
