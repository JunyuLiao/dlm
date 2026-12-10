"""Gate 1.10 kernels: one-stage native-FP8 Q_probe discovery and the floored R1 + bos_subtract selector.

New operators (Gate 1.7-1.9 kernels are imported read-only and reused unchanged):

* ``FP8Keys`` / ``_fp8_commit``: an FP8 e4m3 copy of the committed key prefix
  ``[KV, L_cap, D]`` with per-(KV head, channel) scales ``amax / 448`` fixed at
  the request's first build (saturating), extended incrementally as blocks
  commit. Contiguous (LLaDA ``[KV, L, D]``) or paged (DiffusionGemma
  ``[page, KV, page token, 512 + 512]``) BF16 sources.
* ``fp8_qprobe_discovery``: one launch. Each CTA owns a KV head, a block of
  probe rows (``Q_probe`` stride rows per unit for each of the ``G`` query
  heads that read the KV head) and a chunk of optional tiles. The probe rows
  are multiplied by the channel scales in FP32 and quantized per row to e4m3
  in registers (D = 128) or by ``_qprobe_quant`` (D = 512); scores are a
  native FP8 x FP8 tensor-core ``tl.dot`` (no FP8 -> BF16 register unpack),
  rescaled per row. Output ``[U, T, Q_probe]`` FP32 natural-log tile values:
  ``lse`` (probe-row log-mass over the tile's 64 keys) or ``amax`` (max logit);
  the mandatory tiles ``[M0, T)`` are computed exactly from the BF16 keys in
  the same mode by one extra program per (row block, KV head). No top-M, no
  second-stage pool.
* ``select_floored_r1``: R1 residual-mass selection with a per-unit floor.
  The per-unit ranking is the verified Gate 1.9 parallel path (Gate 1.7
  ``_normalize_v2`` / ``_rank_v2``, Gate 1.9 ``_bos_fix`` and
  ``_residual_tail``); ``_floor_commit`` keeps ranks ``< floor`` of every unit
  first (their keys are boosted above every other key) and then the global
  top residuals up to ``K = U * B`` per request (cap ``CAP`` per unit); the
  K-th key is found by a register sort (``BU * BC <= SORT_LIMIT``) or a
  31-step int32 search on the value bits plus one tie cumsum.
  ``rank="marginal"`` ranks the same candidates by the individual tile key
  ``p_{u,(r)}`` instead of ``R_{u,r}`` (ablation). ``fixed`` gives same-kernel
  Exact Mass (top ``fixed`` per unit).

Every runtime geometry argument is ``do_not_specialize``; only model constants and block sizes are
``tl.constexpr``. Plain-torch references (``*_reference``) are what the tests compare against.
"""
import math

import torch
import triton
import triton.language as tl

from experiments import gate1_7_dllm_kernels as g7
from experiments import gate1_9_kernels as k9

KV_TILE = 64
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
FP8_MAX = 448.
SORT_LIMIT = 2048
MODES = {"amax": 0, "lse": 1}


def _pow2(x):
    return triton.next_power_of_2(max(int(x), 1))


def tile_count(length):
    return (length + KV_TILE - 1) // KV_TILE


def probe_index(rows, probe):
    """Stride probe rows of a unit with ``rows`` query rows (rows repeat when ``probe > rows``)."""
    if probe >= rows:
        return [j % rows for j in range(probe)]
    step = rows / probe
    return [int(step * j + step / 2) for j in range(probe)]


def unit_probe_rows(n, probe, unit_rows):
    """Token indices ``[QB * probe]`` of the probe rows of each ``unit_rows`` query block of ``n`` rows."""
    out = []
    for qb in range((n + unit_rows - 1) // unit_rows):
        lo = qb * unit_rows
        out += [lo + i for i in probe_index(min(unit_rows, n - lo), probe)]
    return out


# --------------------------------------------------------------------------
# FP8 key copy (commit time)
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["S0", "S1", "KS0", "KS1", "KS2", "PS", "OH", "OT", "CS"])
def _fp8_commit(K, Table, Chan, Out, S0, S1, KS0, KS1, KS2, PS, OH, OT, CS,
                D: tl.constexpr, BD: tl.constexpr, PAGED: tl.constexpr):
    kvh = tl.program_id(0)
    tok = S0 + tl.program_id(1) * 64 + tl.arange(0, 64)
    live = tok < S1
    if PAGED:
        page = tl.load(Table + tok // PS, live, 0)
        base = page.to(tl.int64) * KS0 + kvh * KS1 + (tok % PS).to(tl.int64) * KS2
    else:
        base = kvh.to(tl.int64) * KS1 + tok.to(tl.int64) * KS2
    for c in tl.static_range(D // BD):
        dim = c * BD + tl.arange(0, BD)
        k = tl.load(K + base[:, None] + dim[None, :], live[:, None], 0.).to(tl.float32)
        sc = tl.load(Chan + kvh * CS + dim)
        v = tl.minimum(tl.maximum(tl.math.div_rn(k, sc[None, :]), -448.), 448.)
        tl.store(Out + kvh.to(tl.int64) * OH + tok.to(tl.int64)[:, None] * OT + dim[None, :],
                 v.to(Out.dtype.element_ty), live[:, None])


class FP8Keys:
    """FP8 e4m3 copy ``buf [KV, cap, D]`` of the committed key prefix with fixed per-channel scales."""

    def __init__(self, kv, capacity, dim, device):
        self.buf = torch.empty((kv, capacity, dim), dtype=torch.float8_e4m3fn, device=device)
        self.chan = torch.empty((kv, dim), dtype=torch.float32, device=device)
        self.filled = 0

    @staticmethod
    def _view(k, table):
        """(tensor, table, KS0, KS1, KS2, PS, paged) for a contiguous ``[KV, L, D]`` or paged source."""
        if table is None:
            return k, k, 0, k.stride(0), k.stride(1), 1, False
        return k, table, k.stride(0), k.stride(1), k.stride(2), k.shape[2], True

    def scales(self, k, upto, table=None):
        """Channel scales from the first ``upto`` keys (one torch pass at the request's first build)."""
        if table is None:
            keys = k[:, :upto]
        else:
            ps = k.shape[2]
            pages = table[:(upto + ps - 1) // ps].long()
            keys = k[pages, :, :, :self.buf.shape[2]].transpose(0, 1).flatten(1, 2)[:, :upto]
        self.chan.copy_((keys.float().abs().amax(1) / FP8_MAX).clamp_min(1e-8))

    def extend(self, k, upto, table=None):
        """Quantize keys ``[filled, upto)`` (scales set on the first call)."""
        if upto <= self.filled:
            return self
        if upto > self.buf.shape[1]:
            raise ValueError("FP8 key buffer too small")
        if self.filled == 0:
            self.scales(k, upto, table)
        src, tab, ks0, ks1, ks2, ps, paged = self._view(k, table)
        dim = self.buf.shape[2]
        if not k.is_cuda:
            ref = self.reference_keys(k, upto, table)
            self.buf[:, self.filled:upto] = ref[:, self.filled:upto]
        else:
            _fp8_commit[(self.buf.shape[0], triton.cdiv(upto - self.filled, 64))](
                src, tab, self.chan, self.buf, self.filled, upto, ks0, ks1, ks2, ps, self.buf.stride(0),
                self.buf.stride(1), self.chan.stride(0), dim, min(dim, 128), paged, num_warps=4)
        self.filled = upto
        return self

    def reference_keys(self, k, upto, table=None):
        if table is None:
            keys = k[:, :upto]
        else:
            ps = k.shape[2]
            pages = table[:(upto + ps - 1) // ps].long()
            keys = k[pages, :, :, :self.buf.shape[2]].transpose(0, 1).flatten(1, 2)[:, :upto]
        return (keys.float() / self.chan[:, None, :]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)


# --------------------------------------------------------------------------
# One-stage native-FP8 Q_probe discovery
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["L", "M0", "TILES", "NR", "RPH", "QPU", "QB", "QH", "QR", "KS0", "KS1", "KS2",
                               "PS", "CS", "OU", "OT", "SCALE2"])
def _qprobe_prep(Q, RowIdx, Chan, K, Table, Q8, QS, Cmax, Out, L, M0, TILES, NR, RPH, QPU, QB, QH, QR,
                 KS0, KS1, KS2, PS, CS, OU, OT, SCALE2,
                 GROUP: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr, MODE: tl.constexpr,
                 PAGED: tl.constexpr):
    """Per (KV head, row block): probe rows -> e4m3 with the channel scales absorbed (``QS`` = row scale x
    SCALE2); exact BF16 mandatory tiles ``[M0, TILES)`` -> ``Out``; ``Cmax`` = the rows' max mandatory logit
    (base 2), the exponent shift of the optional-tile pass."""
    kvh = tl.program_id(0)
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    live = rows < NR
    j = rows % RPH
    head = kvh * GROUP + rows // RPH
    tok = tl.load(RowIdx + j, live, 0)
    qoff = head.to(tl.int64) * QH + tok.to(tl.int64) * QR
    dim = tl.arange(0, D)
    q = tl.load(Q + qoff[:, None] + dim[None, :], live[:, None], 0.)
    qs = q.to(tl.float32) * tl.load(Chan + kvh * CS + dim)[None, :]
    s = tl.maximum(tl.max(tl.abs(qs), 1), 1e-30) / 448.
    tl.store(Q8 + (kvh * NR + rows).to(tl.int64)[:, None] * D + dim[None, :],
             tl.math.div_rn(qs, s[:, None]).to(Q8.dtype.element_ty), live[:, None])
    tl.store(QS + kvh * NR + rows, s * SCALE2, live)
    obase = (head * QB + j // QPU).to(tl.int64) * OU + j % QPU
    cmax = tl.full((BM,), -float("inf"), tl.float32)
    for t in range(M0, TILES):
        keys = t * 64 + tl.arange(0, 64)
        kv = keys < L
        if PAGED:
            page = tl.load(Table + keys // PS, kv, 0)
            koff = page.to(tl.int64) * KS0 + kvh * KS1 + (keys % PS).to(tl.int64) * KS2
        else:
            koff = kvh.to(tl.int64) * KS1 + keys.to(tl.int64) * KS2
        acc = tl.zeros((BM, 64), tl.float32)
        for c in tl.static_range(D // BD):
            dc = c * BD + tl.arange(0, BD)
            qb = tl.load(Q + qoff[:, None] + dc[None, :], live[:, None], 0.)
            kb = tl.load(K + koff[:, None] + dc[None, :], kv[:, None], 0.)
            acc = tl.dot(qb, tl.trans(kb), acc)
        d = tl.where(kv[None, :], acc * SCALE2, -float("inf"))
        m = tl.max(d, 1)
        cmax = tl.maximum(cmax, m)
        if MODE == 0:
            v = m
        else:
            v = m + tl.math.log2(tl.sum(tl.math.exp2(d - m[:, None]), 1))
        tl.store(Out + obase + t * OT, v * 0.6931471805599453, live)
    tl.store(Cmax + kvh * NR + rows, tl.where(cmax > -float("inf"), cmax, 0.), live)


@triton.jit(do_not_specialize=["M0", "TPP", "NR", "RPH", "QPU", "QB", "K8H", "K8T", "OU", "OT"])
def _qprobe_scores(Q8, QS, Cmax, K8, Out, M0, TPP, NR, RPH, QPU, QB, K8H, K8T, OU, OT,
                   GROUP: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr,
                   TPI: tl.constexpr, MODE: tl.constexpr):
    """Optional tiles ``[0, M0)``: native FP8 x FP8 ``tl.dot`` rescaled per probe row; per-tile ``lse`` or
    ``amax``. (A per-row-shift + indicator-MMA tile sum was measured slower: 26 vs 18 us at 32K batch 1.)"""
    rb = tl.program_id(0)
    kvh = tl.program_id(1)
    chunk = tl.program_id(2)
    rows = rb * BM + tl.arange(0, BM)
    rlive = rows < NR
    j = rows % RPH
    head = kvh * GROUP + rows // RPH
    obase = (head * QB + j // QPU).to(tl.int64) * OU + j % QPU
    start = chunk * TPP
    stop = tl.minimum(start + TPP, M0)
    rsc = tl.load(QS + kvh * NR + rows, rlive, 0.)
    qrow = (kvh * NR + rows).to(tl.int64)
    if BD == D:
        q8 = tl.load(Q8 + qrow[:, None] * D + tl.arange(0, D)[None, :], rlive[:, None], 0.)
    k8b = K8 + kvh.to(tl.int64) * K8H
    lane = tl.arange(0, TPI * 64)
    for t0 in range(start, stop, TPI):
        keys = t0 * 64 + lane
        live = keys < stop * 64
        if BD == D:
            k8 = tl.load(k8b + keys.to(tl.int64)[:, None] * K8T + tl.arange(0, D)[None, :], live[:, None], 0.)
            s = tl.dot(q8, tl.trans(k8))
        else:
            s = tl.zeros((BM, TPI * 64), tl.float32)
            for c in tl.static_range(D // BD):
                dc = c * BD + tl.arange(0, BD)
                q8c = tl.load(Q8 + qrow[:, None] * D + dc[None, :], rlive[:, None], 0.)
                k8 = tl.load(k8b + keys.to(tl.int64)[:, None] * K8T + dc[None, :], live[:, None], 0.)
                s = tl.dot(q8c, tl.trans(k8), s)
        d = tl.reshape(s * rsc[:, None], [BM, TPI, 64])
        m = tl.max(d, 2)
        if MODE == 0:
            v = m
        else:
            v = m + tl.math.log2(tl.sum(tl.math.exp2(d - m[:, :, None]), 2))
        tid = t0 + tl.arange(0, TPI)
        tl.store(Out + obase[:, None] + tid.to(tl.int64)[None, :] * OT, v * 0.6931471805599453,
                 rlive[:, None] & (tid < stop)[None, :])


class QProbeWork:
    """Per-geometry buffers of ``fp8_qprobe_discovery`` (row table, quantized probe rows, shifts, output)."""

    def __init__(self, kv, group, row_idx, qb, qpu, tiles, dim, device):
        self.row_idx = torch.tensor(row_idx, dtype=torch.int32, device=device)
        self.rph = len(row_idx)
        self.nr = group * self.rph
        self.qb, self.qpu = qb, qpu
        self.q8 = torch.empty((kv, self.nr, dim), dtype=torch.float8_e4m3fn, device=device)
        self.qs = torch.empty((kv, self.nr), dtype=torch.float32, device=device)
        self.cmax = torch.empty((kv, self.nr), dtype=torch.float32, device=device)
        self.out = torch.empty((kv * group * qb, tiles, qpu), dtype=torch.float32, device=device)


LLADA_CFG = dict(tpp=2, tpi=1, warps=1, stages=3, bm=32)
DG_CFG = dict(tpp=8, tpi=1, warps=4, stages=3, bm=128)


def fp8_qprobe_discovery(q, k, k8, chan, scale, m0, length, *, work, group, mode="lse", table=None, cfg=None,
                         qh=None, qr=None):
    """``work.out [U, T, QPU]`` FP32 natural-log probe-row tile values (optional tiles from ``k8``, mandatory
    tiles ``[m0, T)`` exact from the BF16 keys ``k``). Two launches: ``_qprobe_prep`` + ``_qprobe_scores``.

    ``q``: BF16 queries addressed as ``q + head * qh + token * qr + d``. ``k``: contiguous-layout ``[KV, L, D]``
    (``table is None``) or paged ``[page, KV, page token, >= D]`` with ``table`` (page ids). ``k8`` ``[KV, cap, D]``
    e4m3 with ``chan [KV, D]`` (``FP8Keys``) covering ``[0, 64 * m0)``. ``work``: a ``QProbeWork``.
    """
    cfg = dict(LLADA_CFG if q.shape[-1] == 128 else DG_CFG, **(cfg or {}))
    kv, dim = k8.shape[0], k8.shape[2]
    tiles = tile_count(length)
    out = work.out
    if out.shape[1] != tiles or cfg["tpi"] > 16:
        raise ValueError("QProbeWork tile count does not match the length")
    qh = q.stride(0) if qh is None else qh
    qr = q.stride(1) if qr is None else qr
    if not q.is_cuda:
        out.copy_(qprobe_reference(q, k, k8, chan, scale, m0, length, work=work, group=group, mode=mode, table=table,
                                   qh=qh, qr=qr))
        return out
    if table is not None:
        ks0, ks1, ks2, ps, tab = k.stride(0), k.stride(1), k.stride(2), k.shape[2], table
    else:
        ks0, ks1, ks2, ps, tab = 0, k.stride(0), k.stride(1), 1, k
    bd = min(dim, 128)
    scale2 = float(scale) * LOG2E
    bmq = min(32, _pow2(work.nr))
    _qprobe_prep[(kv, triton.cdiv(work.nr, bmq))](
        q, work.row_idx, chan, k, tab, work.q8, work.qs, work.cmax, out, length, m0, tiles, work.nr, work.rph,
        work.qpu, work.qb, qh, qr, ks0, ks1, ks2, ps, chan.stride(0), out.stride(0), out.stride(1), scale2,
        group, dim, bd, bmq, MODES[mode], table is not None, num_warps=4)
    if m0 > 0:
        bm = min(cfg["bm"], _pow2(work.nr))
        grid = (triton.cdiv(work.nr, bm), kv, triton.cdiv(m0, cfg["tpp"]))
        _qprobe_scores[grid](work.q8, work.qs, work.cmax, k8, out, m0, cfg["tpp"], work.nr, work.rph, work.qpu,
                             work.qb, k8.stride(0), k8.stride(1), out.stride(0), out.stride(1),
                             group, dim, bd, bm, cfg["tpi"], MODES[mode],
                             num_warps=cfg["warps"], num_stages=cfg["stages"])
    return out


def qprobe_reference(q, k, k8, chan, scale, m0, length, *, work, group, mode="lse", table=None, qh=None, qr=None):
    """FP32 torch reference of ``fp8_qprobe_discovery`` (same e4m3 rounding of the scaled probe rows)."""
    kv, _, dim = k8.shape
    tiles = tile_count(length)
    rph, qb, qpu = work.rph, work.qb, work.qpu
    idx = work.row_idx.long().to(q.device)
    heads = kv * group
    qh = q.stride(0) if qh is None else qh
    qr = q.stride(1) if qr is None else qr
    qv = torch.as_strided(q, (heads, int(idx.max()) + 1, dim), (qh, qr, 1))[:, idx].float()     # [H, RPH, D]
    qg = qv.view(kv, group, rph, dim)
    qs = qg * chan.float()[:, None, None, :]
    sc = qs.abs().amax(-1, keepdim=True).clamp_min(1e-30) / FP8_MAX
    q8 = (qs / sc).to(torch.float8_e4m3fn).float()
    kf = k8[:, :64 * m0].float()
    d = torch.einsum("gjrd,gnd->gjrn", q8, kf) * sc * scale * LOG2E                        # base-2 logits
    d = d.view(kv, group, rph, m0, 64)
    if table is None:
        kb = k[:, :length].float()
    else:
        ps = k.shape[2]
        pages = table[:(length + ps - 1) // ps].long()
        kb = k[pages, :, :, :dim].transpose(0, 1).flatten(1, 2)[:, :length].float()
    tail = torch.nn.functional.pad(kb[:, 64 * m0:], (0, 0, 0, 64 * tiles - length))
    dm = torch.einsum("gjrd,gnd->gjrn", qg.to(q.dtype).float(), tail) * scale * LOG2E
    dm[..., length - 64 * m0:] = -math.inf
    dm = dm.view(kv, group, rph, tiles - m0, 64)
    if mode == "amax":
        v = torch.cat((d.amax(-1), dm.amax(-1)), -1)
    else:
        v = torch.cat((torch.logsumexp(d * LN2, -1) * LOG2E, torch.logsumexp(dm * LN2, -1) * LOG2E), -1)
    v = v * LN2                                                                            # [KV, G, RPH, T]
    return v.reshape(heads, qb, qpu, tiles).permute(0, 1, 3, 2).reshape(heads * qb, tiles, qpu).contiguous()


# --------------------------------------------------------------------------
# Floored R1 commit (fast threshold) and the full floored selector
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["UB", "CAP", "KTOT", "T", "M0", "M1", "FIXED", "FLOOR", "SB"])
def _floor_commit(Rmat, Ids, Sorted, Keep, UB, CAP, KTOT, T, M0, M1, FIXED, FLOOR, SB,
                  BC: tl.constexpr, BU: tl.constexpr, BT: tl.constexpr, SORT: tl.constexpr,
                  MARGINAL: tl.constexpr):
    b = tl.program_id(0)
    uu = tl.arange(0, BU)
    rr = tl.arange(0, BC)
    ul = uu < UB
    unit = b * UB + uu
    inb = ul[:, None] & (rr[None, :] < CAP)
    if MARGINAL:
        sk = tl.load(Sorted + unit.to(tl.int64)[:, None] * SB + rr[None, :], inb, -1)
        valid = inb & (sk >= 0)
        bits = tl.where(valid, (sk >> 32).to(tl.int32), 0)
    else:
        res = tl.load(Rmat + unit.to(tl.int64)[:, None] * BC + rr[None, :], inb, -1.)
        valid = inb & (res >= 0.)
        bits = tl.where(valid, res, 0.).to(tl.int32, bitcast=True)
    if FIXED >= 0:
        chosen = valid & (rr[None, :] < FIXED)
    else:
        hi = tl.where(rr[None, :] < FLOOR, bits | 0x40000000, bits)       # floor ranks above every other key
        hi = tl.where(valid, hi, -1)
        n_valid = tl.sum(tl.sum(valid.to(tl.int32), 1), 0)
        need = tl.minimum(KTOT, n_valid)
        if SORT:
            tie = (BC - 1 - rr[None, :]) * BU + (BU - 1 - uu[:, None])
            key = tl.where(valid, (hi.to(tl.int64) << 32) | tie.to(tl.int64), -1)
            top = tl.sort(tl.reshape(key, [BU * BC]), descending=True)
            pos = tl.arange(0, BU * BC)
            thr = tl.max(tl.where(pos == need - 1, top, -1), 0)
            chosen = valid & (key >= thr) & (need > 0)
        else:
            flat = tl.reshape(hi, [BU * BC])
            lo = tl.zeros([1], tl.int32)
            up = tl.full([1], 0x7F800000, tl.int32)
            for _ in range(31):                            # largest v with count(hi >= v) >= need
                mid = lo + (up - lo + 1) // 2
                take = tl.sum((flat[:, None] >= mid[None, :]).to(tl.int32), 0) >= need
                lo = tl.where(take, mid, lo)
                up = tl.where(take, up, mid - 1)
            v = tl.max(lo, 0)
            gt = valid & (hi > v)
            extra = need - tl.sum(tl.sum(gt.to(tl.int32), 1), 0)
            eq = valid & (hi == v)
            # ties at the threshold: lower rank first, then lower unit (rank-major cumsum)
            eqt = tl.reshape(tl.trans(eq.to(tl.int32)), [BC * BU])
            order = tl.reshape(tl.trans(tl.reshape(tl.cumsum(eqt, 0), [BC, BU])), [BU, BC])
            chosen = (gt | (eq & (order <= extra))) & (need > 0)
    for t0 in range(0, T, BT):
        t = t0 + tl.arange(0, BT)
        tl.store(Keep + unit.to(tl.int64)[:, None] * T + t[None, :], (t[None, :] >= M0) & (t[None, :] < M1),
                 ul[:, None] & (t[None, :] < T))
    tl.debug_barrier()
    tile = tl.load(Ids + unit.to(tl.int64)[:, None] * BC + rr[None, :], chosen, 0)
    tl.store(Keep + unit.to(tl.int64)[:, None] * T + tile, chosen, chosen)


class FloorWorkspace:
    """Buffers of ``select_floored_r1`` for ``units`` units, ``width`` columns, ``rows`` rows and cap ``cap``."""

    def __init__(self, units, width, rows, cap, tiles, device):
        self.units, self.width, self.rows, self.cap, self.tiles = units, width, rows, cap, tiles
        self.bw, self.bc = _pow2(width), _pow2(max(cap, 1))
        self.sorted = torch.empty((units, self.bw), dtype=torch.int64, device=device)
        self.rmat = torch.empty((units, self.bc), dtype=torch.float32, device=device)
        self.ids = torch.empty((units, self.bc), dtype=torch.int32, device=device)
        self.keep = torch.empty((units, tiles), dtype=torch.bool, device=device)
        self.total = torch.empty((units, rows), dtype=torch.float32, device=device)
        self.mand = torch.empty((units, rows), dtype=torch.float32, device=device)
        self.pbos = torch.zeros((units, rows), dtype=torch.float32, device=device)
        self.scores = torch.empty((units, width), dtype=torch.int64, device=device)


def floor_count(budget, floor):
    """Per-unit floor: ``"q"`` = floor(B / 4), ``"m"`` = max(1, B // 4) for B >= 2, an int, or 0."""
    if floor == "q":
        return int(budget) // 4
    if floor == "m":
        return max(1, int(budget) // 4) if budget >= 2 else int(budget) // 4
    return int(floor or 0)


def select_floored_r1(log_mass, mandatory_cols, cap, total, *, floor=0, tiles, mandatory_tiles, batch=1, bos=False,
                      q=None, k=None, scale=1., units_per_kv=4, fixed=None, rank="residual", workspace=None,
                      commit_sort=None):
    """Keep map ``[U, tiles]``: floored R1 (``floor`` ranks per unit first, then the global top-``total``
    residuals per request, cap ``cap`` per unit), floored marginal top-K (``rank="marginal"``) or Exact Mass
    (``fixed``). Identity columns with the mandatory columns last (``mandatory_cols.stop == width``);
    ``bos`` (LLaDA layout) moves token 0's exact probability from tile 0 into the mandatory mass
    (``q [U, R, D]`` any strides, ``k [U / units_per_kv, L, D]``)."""
    units, width, rows = log_mass.shape
    if not log_mass.is_contiguous() or log_mass.dtype != torch.float32:
        raise ValueError("Expected contiguous FP32 log masses")
    if units % batch or mandatory_cols.stop != width or width > 4096:
        raise ValueError("Unsupported floored-R1 geometry")
    cap = max(0, min(cap, width - len(mandatory_cols)))
    floor = min(int(floor), cap)
    marginal = rank == "marginal"
    if not log_mass.is_cuda:
        return floor_reference(log_mass, mandatory_cols, cap, total, floor=floor, tiles=tiles,
                               mandatory_tiles=mandatory_tiles, batch=batch, bos=bos, q=q, k=k, scale=scale,
                               units_per_kv=units_per_kv, fixed=fixed, rank=rank)
    work = workspace or FloorWorkspace(units, width, rows, cap, tiles, log_mass.device)
    m0, m1 = mandatory_cols.start, mandatory_cols.stop
    qq = q if bos else log_mass
    kk = k if bos else log_mass
    qh, qr = (q.stride(0), q.stride(1)) if bos else (0, 0)
    kh = k.stride(0) if bos else 0
    dim = q.shape[-1] if bos else 16
    g7._normalize_v2[(units, triton.cdiv(rows, 4))](log_mass, work.total, work.mand, width, rows, m0, m1,
                                                     _pow2(width), 4)
    g7._rank_v2[(units, triton.cdiv(width, 16))](log_mass, work.total, work.scores, width, rows, m0, m1, 16,
                                                 _pow2(rows))
    if bos:
        k9._bos_fix[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, qq, kk, width, rows, m0,
                              qh, qr, kh, units_per_kv, float(scale), _pow2(rows), dim, num_warps=4)
    k9._residual_tail[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, work.sorted, work.rmat,
                                work.ids, width, rows, cap, work.bw, work.bc, _pow2(rows), 4 if rows <= 32 else 8,
                                bos, num_warps=4 if width <= 256 else 8)
    per = units // batch
    if _pow2(per) * work.bc > 4096:
        return _floor_commit_torch(work, per, batch, cap, total, fixed, floor, mandatory_tiles, marginal)
    sort = _pow2(per) * work.bc <= SORT_LIMIT if commit_sort is None else commit_sort
    _floor_commit[(batch,)](work.rmat, work.ids, work.sorted, work.keep, per, cap, int(total), tiles,
                            mandatory_tiles.start, mandatory_tiles.stop, -1 if fixed is None else int(fixed), floor,
                            work.bw, work.bc, _pow2(per), min(256, _pow2(tiles)), bool(sort), marginal,
                            num_warps=4 if _pow2(per) * work.bc <= 1024 else 8)
    return work.keep


def _floor_commit_torch(work, per, batch, cap, total, fixed, floor, mandatory_tiles, marginal):
    """``_floor_commit`` semantics in torch (device ops only, no host sync)."""
    units = work.keep.shape[0]
    dev = work.keep.device
    keep = work.keep
    keep.zero_()
    keep[:, mandatory_tiles.start:mandatory_tiles.stop] = True
    if cap <= 0:
        return keep
    rank = torch.arange(cap, device=dev)
    if marginal:
        sk = work.sorted[:, :cap]
        valid = sk >= 0
        bits = torch.where(valid, sk >> 32, torch.zeros_like(sk))
    else:
        res = work.rmat[:, :cap]
        valid = res >= 0
        bits = res.clamp_min(0).contiguous().view(torch.int32).to(torch.int64)
    if fixed is not None and fixed >= 0:
        chosen = (rank[None, :] < fixed) & valid
    else:
        bc, bu = work.bc, _pow2(per)
        hi = torch.where(rank[None, :] < floor, bits | 0x40000000, bits)
        uu = (torch.arange(units, device=dev) % per)[:, None]
        tie = (bc - 1 - rank[None, :]) * bu + (bu - 1 - uu)
        key = torch.where(valid, (hi << 32) | tie, torch.full_like(hi, -(1 << 62))).view(batch, per * cap)
        n = min(int(total), per * cap)
        chosen = torch.zeros((batch, per * cap), dtype=torch.bool, device=dev)
        if n > 0:
            chosen.scatter_(1, key.topk(n, dim=1).indices, True)
        chosen = chosen.view(units, cap) & valid
    ids = work.ids[:, :cap].long()
    ids = torch.where(chosen, ids, torch.full_like(ids, mandatory_tiles.start))
    keep.scatter_(1, ids, True)
    return keep


def floor_reference(log_mass, mandatory_cols, cap, total, *, floor=0, tiles, mandatory_tiles, batch=1, bos=False,
                    q=None, k=None, scale=1., units_per_kv=4, fixed=None, rank="residual"):
    """CPU/FP32 reference of ``select_floored_r1`` (same 64-bit key and tie rules)."""
    units, width, rows = log_mass.shape
    dev = log_mass.device
    cap = max(0, min(cap, width - len(mandatory_cols)))
    floor = min(int(floor), cap)
    keep = torch.zeros((units, tiles), dtype=torch.bool, device=dev)
    keep[:, mandatory_tiles.start:mandatory_tiles.stop] = True
    if cap <= 0:
        return keep
    bos_logit = None
    if bos:
        k0 = k[:, 0].float().repeat_interleave(units_per_kv, 0)
        bos_logit = scale * (q.float() * k0[:, None, :]).sum(-1)
    ids, res = k9.residual_scores_reference(log_mass, mandatory_cols, cap, bos_logit=bos_logit)
    if rank == "marginal":
        lm = log_mass.double()
        tot = lm.logsumexp(1, keepdim=True)
        live = tot.isfinite()
        p = torch.where(live, (lm - tot.masked_fill(~live, 0)).exp(), torch.zeros_like(lm))
        if bos_logit is not None:
            pbos = torch.where(live[:, 0], (bos_logit.double() - tot[:, 0].masked_fill(~live[:, 0], 0)).exp(),
                               torch.zeros_like(p[:, 0]))
            p[:, 0] = (p[:, 0] - pbos).clamp_min(0)
        val = p.float().amax(-1).gather(1, ids)
    else:
        val = res
    per = units // batch
    bc, bu = _pow2(cap), _pow2(per)
    r = torch.arange(cap, device=dev)
    chosen = torch.zeros((units, cap), dtype=torch.bool, device=dev)
    for b in range(batch):
        sl = slice(b * per, (b + 1) * per)
        if fixed is not None:
            chosen[sl] = r[None, :] < fixed
            continue
        bits = val[sl].contiguous().view(torch.int32).to(torch.int64)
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
