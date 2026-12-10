"""Gate 1.11 kernels: single-launch all-row native-FP8 WGMMA discovery and the lean floored selector.

New operators (Gate 1.7-1.10 kernels are imported read-only and reused unchanged):

* ``llada_fp8_allrow_discovery``: one launch for LLaDA2.2-mini (``D = 128``).
  Every CTA owns one KV head and ALL ``4 x 32 = 128`` query rows that read it
  (no query subsampling), so each FP8 KV64 tile is read once per KV head and
  the score is a ``[128, TPI * 64]`` FP8 x FP8 tensor-core ``tl.dot`` (Hopper
  WGMMA needs ``M >= 64`` and 4 warps). The query rows are multiplied by the
  per-(KV head, channel) key scales in FP32 and quantized per row to e4m3 inside
  the CTA (no ``_qprobe_prep`` launch, no global ``Q8``). The per-row rescale
  ``rsc = s_row * scale * log2(e)`` is applied once after the tile max
  (``max_j(s_j * rsc) == rsc * max_j(s_j)`` because ``rsc > 0``): ``amax`` is
  one max per logit; ``lse`` is one FFMA + ``exp2`` per logit. One extra
  program per KV head computes the mandatory tiles ``[M0, T)`` exactly from the
  BF16 keys in the same mode, inside the same launch. Output ``[H, T, 32]``
  FP32 natural-log tile values, the exact-discovery layout.
* ``dg_fp8_allrow_discovery``: the same for DiffusionGemma (``D = 512``, 8 query
  heads per KV head, units = head x Q128 block, all 128 rows of every unit).
  Each CTA owns 128 rows (``128 / R`` heads x ``R`` rows) of one KV head and a
  chunk of optional tiles of the contiguous ``FP8Keys`` buffer ``[KV, L, 512]``
  (no page-table gather); row blocks are the fastest grid axis, so the row
  blocks of a KV head stream the same FP8 chunk through L2 together. Mandatory
  tiles are exact BF16 from the paged cache. Output ``[U, T, 128]`` (any unit /
  tile strides, e.g. the first ``T`` columns of a ``[U, T + 1, 128]``
  bos-phantom buffer, filled in place by ``bos_phantom_inplace``).
* ``select_floored_fast``: floored R1 (``rank="residual"``, the Gate 1.10
  ``select_floored_r1`` path) or floored marginal (``rank="marginal"``): for the
  marginal rank the per-unit ``_residual_tail`` (sort + 32/128-row residual
  cumsum) is replaced by ``_sort_top`` (sort + top-``CAP`` ids only), and the
  Gate 1.10 ``_floor_commit`` keeps ``floor`` ranks per unit, then the global
  top-``K`` tile keys.

Every runtime geometry argument (lengths, tile counts, chunking) is ``do_not_specialize``; only model constants
and block sizes are ``tl.constexpr``. Tensor strides are left to Triton's default integer specialization: they are
always multiples of 16 (model dims 128 / 512), so the specialization key is the same for every length, and the
divisible-by-16 fact lets Triton prove 16-byte alignment, emit ``cp.async`` and software-pipeline the key stream
(with ``do_not_specialize`` strides the loop is not pipelined at all). Plain-torch references (``*_reference``)
are what the tests compare against.
"""
import math

import torch
import triton
import triton.language as tl

from experiments import gate1_7_dllm_kernels as g7
from experiments import gate1_9_kernels as k9
from experiments import gate1_10_kernels as k10

KV_TILE = 64
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
FP8_MAX = 448.
MODES = {"amax": 0, "lse": 1}

tile_count = k10.tile_count
FP8Keys = k10.FP8Keys
floor_count = k10.floor_count
FloorWorkspace = k10.FloorWorkspace


def _pow2(x):
    return triton.next_power_of_2(max(int(x), 1))


# --------------------------------------------------------------------------
# LLaDA: all-row FP8 discovery (one launch)
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["L", "M0", "T", "TPP", "NCH", "SCALE2"])
def _llada_allrow(Q, K, K8, Chan, Out, Scr, L, M0, T, TPP, NCH, QH, QR, KH, KT, K8H, K8T, CS, OH, SCALE2,
                  GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr, TPI: tl.constexpr, MODE: tl.constexpr):
    kvh = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.arange(0, GROUP * R)
    head = kvh * GROUP + rows // R
    row = rows % R
    dim = tl.arange(0, D)
    q = tl.load(Q + head.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :])
    obase = head.to(tl.int64) * OH + row
    if chunk == NCH:
        # mandatory tiles [M0, T): exact BF16 keys, same mode
        kb = K + kvh.to(tl.int64) * KH
        for t in tl.range(M0, T, num_stages=1):                  # a single mandatory tile: no multi-buffering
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
            tl.store(Out + obase + t * R, v * 0.6931471805599453)
    else:
        # in-CTA per-row e4m3 quantization of the channel-scaled query rows; the e4m3 rows are staged through a
        # per-KV-head scratch (every chunk CTA of the head writes identical bytes) so the WGMMA A operand is read
        # from shared memory instead of occupying registers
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
            m = tl.max(sc, 2) * rsc[:, None]                     # post-max rescale (rsc > 0)
            if MODE == 0:
                v = m
            else:
                v = m + tl.math.log2(tl.sum(tl.math.exp2(sc * rsc[:, None, None] - m[:, :, None]), 2))
            tid = t0 + tl.arange(0, TPI)
            tl.store(Out + obase[:, None] + tid[None, :] * R, v * 0.6931471805599453, (tid < stop)[None, :])


_SCRATCH = {}


def _scratch(device, numel):
    """Per-device e4m3 staging buffer (allocated on first use, reused inside CUDA graphs)."""
    key = (str(device), int(numel))
    buf = _SCRATCH.get(key)
    if buf is None:
        buf = _SCRATCH[key] = torch.empty(int(numel), dtype=torch.float8_e4m3fn, device=device)
    return buf


LLADA_CFG = dict(tpp=128, tpi=2, warps=8, stages=3)
# per-geometry launch table, keyed by KV heads x tiles (Stage 1 sweep tune_try003_pipelined; outputs are bitwise
# identical across launch configs, asserted by the kernel tests)
LLADA_TABLE = (dict(max_work=512, tpp=4, tpi=1, warps=8, stages=3),        # 4K B=1
               dict(max_work=4096, tpp=16, tpi=4, warps=8, stages=3),      # 32K B=1
               dict(max_work=8192, tpp=64, tpi=4, warps=8, stages=3),      # 32K B=4, 128K B=1
               dict(max_work=16384, tpp=64, tpi=2, warps=8, stages=3),     # 32K B=8, 64K B=4
               dict(max_work=32768, tpp=128, tpi=2, warps=4, stages=3))    # 128K B=4; default 128K B=8


def llada_launch(kv_heads, tiles, table=None):
    """Launch config for ``kv_heads * tiles`` (batch x 4 KV heads x tiles)."""
    for entry in sorted(table if table is not None else LLADA_TABLE, key=lambda e: e["max_work"]):
        if kv_heads * tiles <= entry["max_work"]:
            return {k: int(entry[k]) for k in ("tpp", "tpi", "warps", "stages")}
    return dict(LLADA_CFG)


def llada_fp8_allrow_discovery(q, k, k8, chan, scale, m0, length, *, out=None, mode="amax", cfg=None):
    """``out [H, T, 32]`` FP32 natural-log tile values of all 32 rows of every query head: optional tiles
    ``[0, m0)`` from the e4m3 keys ``k8 [KV, cap, 128]`` (``FP8Keys``, scales ``chan [KV, 128]``) with in-CTA
    per-row query quantization; mandatory tiles ``[m0, T)`` exact from the BF16 keys ``k [KV, L, 128]``.
    ``q [H, 32, 128]`` (any head / row strides), ``H = 4 * KV`` (batched requests flattened into heads).
    One kernel launch."""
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
        out.copy_(llada_allrow_reference(q, k, k8, chan, scale, m0, length, mode=mode))
        return out
    cfg = dict(llada_launch(kv, tiles), **(cfg or {}))
    tpp, tpi = int(cfg["tpp"]), int(cfg["tpi"])
    if tpp % tpi:
        raise ValueError("tpi must divide tpp")
    nch = triton.cdiv(m0, tpp) if m0 > 0 else 0
    scr = _scratch(q.device, kv * 128 * 128)
    _llada_allrow[(kv, nch + 1)](q, k, k8, chan, out, scr, length, m0, tiles, tpp, nch, q.stride(0), q.stride(1),
                                 k.stride(0), k.stride(1), k8.stride(0), k8.stride(1), chan.stride(0),
                                 out.stride(0), float(scale) * LOG2E, 4, 32, 128, tpi, MODES[mode],
                                 num_warps=int(cfg["warps"]), num_stages=int(cfg["stages"]))
    return out


def _quantize_rows(qf, chan):
    """e4m3 rows of ``qf * chan`` (``[..., D]`` FP32) and their per-row scales (FP32 torch reference)."""
    qs = qf * chan
    sc = qs.abs().amax(-1, keepdim=True).clamp_min(1e-30) / FP8_MAX
    return (qs / sc).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float(), sc


def llada_allrow_reference(q, k, k8, chan, scale, m0, length, *, mode="amax"):
    """FP32 torch reference of ``llada_fp8_allrow_discovery`` (same e4m3 rounding of the scaled rows)."""
    heads, rows, dim = q.shape
    kv = k8.shape[0]
    group = heads // kv
    tiles = tile_count(length)
    qg = q.float().reshape(kv, group, rows, dim)
    q8, sc = _quantize_rows(qg, chan.float()[:, None, None, :])
    d = torch.einsum("gjrd,gnd->gjrn", q8, k8[:, :64 * m0].float()) * sc * scale * LOG2E
    d = d.view(kv, group, rows, m0, 64)
    tail = torch.nn.functional.pad(k[:, 64 * m0:length].float(), (0, 0, 0, 64 * tiles - length))
    dm = torch.einsum("gjrd,gnd->gjrn", qg.to(q.dtype).float(), tail) * scale * LOG2E
    dm[..., length - 64 * m0:] = -math.inf
    dm = dm.view(kv, group, rows, tiles - m0, 64)
    if mode == "amax":
        v = torch.cat((d.amax(-1), dm.amax(-1)), -1)
    else:
        v = torch.cat((torch.logsumexp(d * LN2, -1) * LOG2E, torch.logsumexp(dm * LN2, -1) * LOG2E), -1)
    return (v * LN2).reshape(heads, rows, tiles).transpose(1, 2).contiguous()          # [H, T, R]


# --------------------------------------------------------------------------
# DiffusionGemma: all-row FP8 discovery over contiguous FP8 keys (one launch)
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["N", "L", "M0", "T", "TPP", "NCH", "QB", "SCALE2"])
def _dg_allrow(Q, K, Table, K8, Chan, Out, Scr, N, L, M0, T, TPP, NCH, QB, QH, QR, KS0, KS1, KS2, PS, K8H, K8T, CS,
               OU, OT, SCALE2, GROUP: tl.constexpr, R: tl.constexpr, TPI: tl.constexpr, MODE: tl.constexpr):
    """D = 512 in four 128-channel chunks; 128 rows = (128 / R) heads x R rows of one Q128 block."""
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
        for t in tl.range(M0, T, num_stages=1):                  # ~4 mandatory tiles: no multi-buffering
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
            tl.store(Out + obase + t * OT, v * 0.6931471805599453)
    else:
        # per-row e4m3 quantization (channel scales absorbed), staged through a per-(KV head, row block) scratch so
        # the four 128-channel A operands are read from shared memory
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
                     + c512[None, :])                            # [128, 512] e4m3 A operand (shared memory)
        rsc = s * SCALE2
        k8b = K8 + kvh.to(tl.int64) * K8H
        lane = tl.arange(0, TPI * 64)
        start = chunk * TPP
        stop = tl.minimum(start + TPP, M0)
        for t0 in range(start, stop, TPI):
            keys = t0 * 64 + lane
            live = (keys < stop * 64)[:, None]
            kp = k8b + keys.to(tl.int64)[:, None] * K8T + c512[None, :]
            sc = tl.dot(q8, tl.trans(tl.load(kp, live, 0.)))      # one K = 512 dot: one WGMMA wait per tile
            sc = tl.reshape(sc, [128, TPI, 64])
            m = tl.max(sc, 2) * rsc[:, None]                     # post-max rescale (rsc > 0)
            if MODE == 0:
                v = m
            else:
                v = m + tl.math.log2(tl.sum(tl.math.exp2(sc * rsc[:, None, None] - m[:, :, None]), 2))
            v = tl.where(rlive[:, None], v, -float("inf"))
            tid = t0 + tl.arange(0, TPI)
            tl.store(Out + obase[:, None] + tid[None, :] * OT, v * 0.6931471805599453, (tid < stop)[None, :])


DG_CFG = dict(tpp=128, tpi=1, warps=8, stages=3, rows=16)                  # 128K (tune_try003_pipelined)
DG_TABLE = (dict(max_work=1024, tpp=64, tpi=1, warps=8, stages=3, rows=128),)  # 45K


def dg_launch(tiles, table=None):
    for entry in sorted(table if table is not None else DG_TABLE, key=lambda e: e["max_work"]):
        if tiles <= entry["max_work"]:
            return {k: int(entry[k]) for k in ("tpp", "tpi", "warps", "stages", "rows")}
    return dict(DG_CFG)


def dg_fp8_allrow_discovery(q, cache, table, k8, chan, m0, length, *, out=None, mode="amax", scale=1., cfg=None,
                            qh=None, qr=None):
    """``out [U, T, 128]`` (U = 16 heads x Q128 blocks; unit / tile strides free, row stride 1) FP32 natural-log
    tile values of every query row: optional tiles ``[0, m0)`` from contiguous e4m3 keys ``k8 [KV, cap, 512]``
    (``FP8Keys``), mandatory tiles ``[m0, T)`` exact BF16 from the paged cache ``[page, KV, page token, >= 512]``
    with ``table``. ``q`` addressed as ``q + head * qh + token * qr + d`` (``[H, N, 512]``). Rows past ``N`` are
    ``-inf``. One kernel launch."""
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
        out[:, :tiles].copy_(dg_allrow_reference(q, cache, table, k8, chan, m0, length, mode=mode, scale=scale))
        return out
    cfg = dict(dg_launch(tiles), **(cfg or {}))
    tpp, tpi, r = int(cfg["tpp"]), int(cfg["tpi"]), int(cfg["rows"])
    if tpp % tpi or r not in (16, 32, 64, 128):
        raise ValueError("Unsupported DG launch config")
    nch = triton.cdiv(m0, tpp) if m0 > 0 else 0
    blocks = (8 // (128 // r)) * qb * (128 // r)          # row blocks per KV head
    scr = _scratch(q.device, kv * blocks * 128 * 512)
    _dg_allrow[(blocks, kv, nch + 1)](q, cache, table, k8, chan, out, scr, n, length, m0, tiles, tpp, nch, qb, qh, qr,
                                      cache.stride(0), cache.stride(1), cache.stride(2), cache.shape[2],
                                      k8.stride(0), k8.stride(1), chan.stride(0), out.stride(0), out.stride(1),
                                      float(scale) * LOG2E, 8, r, tpi, MODES[mode],
                                      num_warps=int(cfg["warps"]), num_stages=int(cfg["stages"]))
    return out


def dg_allrow_reference(q, cache, table, k8, chan, m0, length, *, mode="amax", scale=1.):
    """FP32 torch reference of ``dg_fp8_allrow_discovery`` ``[U, T, 128]`` (rows past N are -inf)."""
    heads, n, dim = q.shape
    kv = k8.shape[0]
    group = heads // kv
    qb = (n + 127) // 128
    tiles = tile_count(length)
    qf = q.float().contiguous()
    q8, sc = _quantize_rows(qf.view(kv, group, n, dim), chan.float()[:, None, None, :])
    d = torch.einsum("gjrd,gnd->gjrn", q8, k8[:, :64 * m0].float()) * sc * scale * LOG2E
    d = d.view(kv, group, n, m0, 64)
    ps = cache.shape[2]
    pages = table[:(length + ps - 1) // ps].long()
    kb = cache[pages, :, :, :dim].transpose(0, 1).flatten(1, 2)[:, :length].float()
    tail = torch.nn.functional.pad(kb[:, 64 * m0:], (0, 0, 0, 64 * tiles - length))
    dm = torch.einsum("gjrd,gnd->gjrn", qf.view(kv, group, n, dim).to(q.dtype).float(), tail) * scale * LOG2E
    dm[..., length - 64 * m0:] = -math.inf
    dm = dm.view(kv, group, n, tiles - m0, 64)
    if mode == "amax":
        v = torch.cat((d.amax(-1), dm.amax(-1)), -1)
    else:
        v = torch.cat((torch.logsumexp(d * LN2, -1) * LOG2E, torch.logsumexp(dm * LN2, -1) * LOG2E), -1)
    v = (v * LN2).reshape(heads, n, tiles)
    out = torch.full((heads, qb * 128, tiles), -math.inf, device=q.device)
    out[:, :n] = v
    return out.view(heads, qb, 128, tiles).permute(0, 1, 3, 2).reshape(heads * qb, tiles, 128).contiguous()


def bos_phantom_inplace(ext, width, bos_logit):
    """``k9.bos_phantom`` on a buffer whose first ``width`` columns already hold the log masses: column 0 loses
    token 0's exact weight and column ``width`` (the phantom, counted as mandatory) carries it. ``ext [U, W+1, R]``,
    ``bos_logit [U, R]``. Same arithmetic as ``k9.bos_phantom`` (device ops only)."""
    a = ext[:, 0]
    b = torch.minimum(bos_logit.float(), a)
    finite = torch.isfinite(a)
    ratio = torch.where(finite, torch.exp(b - torch.where(finite, a, 0.)), torch.zeros_like(a))
    ext[:, width] = torch.where(finite, b, a)
    ext[:, 0] = torch.where(finite, a + torch.log1p(-ratio.clamp(max=1 - 2 ** -20)), a)
    return ext


# --------------------------------------------------------------------------
# Lean floored selector
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["T", "CAP"])
def _sort_top(Scores, Sorted, Ids, T, CAP, BT: tl.constexpr, BC: tl.constexpr):
    """Per unit: descending sort of the tile keys; the top ``BC`` keys -> ``Sorted`` and their columns -> ``Ids``
    (the floored-marginal commit needs no residual)."""
    u = tl.program_id(0)
    every = tl.arange(0, BT)
    keys = tl.sort(tl.load(Scores + u.to(tl.int64) * T + every, every < T, -2), descending=True)
    tl.store(Sorted + u.to(tl.int64) * BT + every, keys)
    tl.debug_barrier()
    rank = tl.arange(0, BC)
    top = tl.load(Sorted + u.to(tl.int64) * BT + rank, (rank < CAP) & (rank < BT), -2)
    ok = (rank < CAP) & (top >= 0)
    tl.store(Ids + u.to(tl.int64) * BC + rank, tl.where(ok, T - 1 - (top & 0xFFFFFFFF).to(tl.int32), 0))


def select_floored_fast(log_mass, mandatory_cols, cap, total, *, floor=0, tiles, mandatory_tiles, batch=1, bos=False,
                        q=None, k=None, scale=1., units_per_kv=4, fixed=None, rank="residual", workspace=None,
                        commit_sort=None):
    """Keep map ``[U, tiles]`` of floored R1 (``rank="residual"``: identical to ``k10.select_floored_r1``) or the
    floored marginal top-K (``rank="marginal"``: lean path, no residual pass); ``fixed`` = same-kernel Exact Mass.
    Arguments as ``k10.select_floored_r1``."""
    if rank != "marginal" or fixed is not None or not log_mass.is_cuda:
        return k10.select_floored_r1(log_mass, mandatory_cols, cap, total, floor=floor, tiles=tiles,
                                     mandatory_tiles=mandatory_tiles, batch=batch, bos=bos, q=q, k=k, scale=scale,
                                     units_per_kv=units_per_kv, fixed=fixed, rank=rank, workspace=workspace,
                                     commit_sort=commit_sort)
    units, width, rows = log_mass.shape
    if not log_mass.is_contiguous() or log_mass.dtype != torch.float32:
        raise ValueError("Expected contiguous FP32 log masses")
    if units % batch or mandatory_cols.stop != width or width > 4096:
        raise ValueError("Unsupported floored geometry")
    cap = max(0, min(cap, width - len(mandatory_cols)))
    floor = min(int(floor), cap)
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
    _sort_top[(units,)](work.scores, work.sorted, work.ids, width, cap, work.bw, work.bc,
                        num_warps=4 if width <= 256 else 8)
    per = units // batch
    if _pow2(per) * work.bc > 4096:
        return k10._floor_commit_torch(work, per, batch, cap, total, None, floor, mandatory_tiles, True)
    sort = _pow2(per) * work.bc <= k10.SORT_LIMIT if commit_sort is None else commit_sort
    k10._floor_commit[(batch,)](work.rmat, work.ids, work.sorted, work.keep, per, cap, int(total), tiles,
                                mandatory_tiles.start, mandatory_tiles.stop, -1, floor, work.bw, work.bc, _pow2(per),
                                min(256, _pow2(tiles)), bool(sort), True,
                                num_warps=4 if _pow2(per) * work.bc <= 1024 else 8)
    return work.keep


floor_reference = k10.floor_reference
