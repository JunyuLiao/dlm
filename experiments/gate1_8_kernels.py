"""Gate 1.8 kernels: GQA-grouped LLaDA discovery, candidate-pool discovery and fused split-KV combines.

New operators (frozen Gate 1.5B-1.7 sources stay untouched):

* ``llada_gqa_exact_discovery``: exact BF16 QK tile log-mass for LLaDA2.2-mini.
  One CTA owns one KV head and all ``G = 4`` query heads that read it
  (``4 x 32 = 128`` query rows), so every KV64 key tile is read once per KV
  head instead of once per query head (the legacy ``_summaries`` grid is
  ``(16, tiles)``: a 4x redundant K stream). Each CTA walks ``TPP`` tiles,
  so its Q tile is loaded once. There is no ``BAD`` store and no V branch.
  Batched serving with ``B`` equal-length requests is the same call with
  ``B * 4`` KV heads (``q`` as ``[B * 16, 32, 128]``, ``k`` as ``[B * 4, L, 128]``).
  With ``pool_idx`` the same kernel scores only the listed tiles per KV head
  (candidate-pool refresh) and writes a compact ``[H, M, 32]`` output.
* ``dg_pool_exact_discovery``: candidate-pool version of the Gate 1.6
  DiffusionGemma paged D512 GQA discovery (same arithmetic, same layout).
* ``fused_split_merge``: one launch that reduces ``s`` split-KV partial
  outputs ``(out, lse)`` in FP32 and, with ``bos=True``, folds the exact
  zero-copy BOS-0 logit for units whose tile 0 is not kept. Used by
  ``FoldedSparse`` (sparse, BOS) and ``SplitDenseFused`` (dense, no BOS).
* ``fold_pack``: one launch that turns a ``[U, T]`` keep map into FA4 block
  lists dealt round-robin over ``s`` copies, into preallocated buffers.

Every runtime geometry argument is ``do_not_specialize``; only model
constants and block sizes are ``tl.constexpr``. Reference implementations
(``*_reference``) are plain torch and are what the tests compare against.
"""
import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

KV_TILE = 64


def tile_count(length, width=KV_TILE):
    return (length + width - 1) // width


def _pow2(x):
    return triton.next_power_of_2(max(int(x), 1))


# --------------------------------------------------------------------------
# LLaDA GQA-grouped exact discovery (full or candidate pool)
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["L", "T", "M", "TPP", "QH", "QR", "KH", "KT", "SCALE"])
def _llada_gqa_discovery(Q, K, Pool, Groups, LM, L, T, M, TPP, QH, QR, KH, KT, SCALE,
                         GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr, POOL: tl.constexpr,
                         SEL: tl.constexpr):
    if SEL:
        kvh = tl.load(Groups + tl.program_id(0))
    else:
        kvh = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.arange(0, GROUP * R)
    head = kvh * GROUP + rows // R
    row = rows % R
    dim = tl.arange(0, D)
    q = tl.load(Q + head.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :])
    k_base = K + kvh.to(tl.int64) * KH
    width = M if POOL else T
    start = chunk * TPP
    stop = tl.minimum(start + TPP, width)
    for slot in range(start, stop):
        if POOL:
            tile = tl.load(Pool + kvh * M + slot)
        else:
            tile = slot
        keys = tile * 64 + tl.arange(0, 64)
        valid = keys < L
        k = tl.load(k_base + keys.to(tl.int64)[:, None] * KT + dim[None, :], valid[:, None], 0.)
        logits = tl.dot(q, tl.trans(k)) * SCALE
        logits = tl.where(valid[None, :], logits, -float("inf"))
        maximum = tl.max(logits, 1)
        anchor = tl.where(maximum > -float("inf"), maximum, 0.)
        weight = tl.sum(libdevice.exp(logits - anchor[:, None]), 1)
        lm = tl.where(weight > 0., anchor + libdevice.log(weight), -float("inf"))
        tl.store(LM + (head.to(tl.int64) * width + slot) * R + row, lm)


@triton.jit(do_not_specialize=["L", "T", "M", "TPP", "QH", "QR", "KH", "KT", "SCALE"])
def _llada_gqa_discovery_multi(Q, K, Pool, Groups, LM, L, T, M, TPP, QH, QR, KH, KT, SCALE,
                               GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr, POOL: tl.constexpr,
                               SEL: tl.constexpr, TPI: tl.constexpr):
    """``_llada_gqa_discovery`` with TPI KV64 tiles per MMA ([128, TPI*64] logits per iteration)."""
    if SEL:
        kvh = tl.load(Groups + tl.program_id(0))
    else:
        kvh = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.arange(0, GROUP * R)
    head = kvh * GROUP + rows // R
    row = rows % R
    dim = tl.arange(0, D)
    q = tl.load(Q + head.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :])
    k_base = K + kvh.to(tl.int64) * KH
    width = M if POOL else T
    start = chunk * TPP
    stop = tl.minimum(start + TPP, width)
    lane = tl.arange(0, TPI)
    col = tl.arange(0, 64)
    for slot0 in range(start, stop, TPI):
        slots = slot0 + lane
        live = slots < stop
        if POOL:
            tiles = tl.load(Pool + kvh * M + slots, live, 0)
        else:
            tiles = slots
        keys = tl.reshape(tiles[:, None] * 64 + col[None, :], [TPI * 64])
        valid = tl.reshape(live[:, None] & (tiles[:, None] * 64 + col[None, :] < L), [TPI * 64])
        k = tl.load(k_base + keys.to(tl.int64)[:, None] * KT + dim[None, :], valid[:, None], 0.)
        logits = tl.dot(q, tl.trans(k)) * SCALE
        logits = tl.where(valid[None, :], logits, -float("inf"))
        logits = tl.reshape(logits, [GROUP * R, TPI, 64])
        maximum = tl.max(logits, 2)
        anchor = tl.where(maximum > -float("inf"), maximum, 0.)
        weight = tl.sum(libdevice.exp(logits - anchor[:, :, None]), 2)
        lm = tl.where(weight > 0., anchor + libdevice.log(weight), -float("inf"))
        tl.store(LM + (head.to(tl.int64)[:, None] * width + slots[None, :]) * R + row[:, None], lm,
                 live[None, :])


@triton.jit(do_not_specialize=["L", "T", "M", "TPP", "QH", "QR", "KH", "KT", "SCALE2"])
def _llada_gqa_discovery_exp2(Q, K, Pool, Groups, LM, L, T, M, TPP, QH, QR, KH, KT, SCALE2,
                              GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr, POOL: tl.constexpr,
                              SEL: tl.constexpr):
    """``_llada_gqa_discovery`` in base 2: max on the raw dot, one FFMA + ``ex2.approx`` per logit,
    ``log2`` once per (row, tile); ``SCALE2 = scale * log2(e)``; output in natural log units."""
    if SEL:
        kvh = tl.load(Groups + tl.program_id(0))
    else:
        kvh = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.arange(0, GROUP * R)
    head = kvh * GROUP + rows // R
    row = rows % R
    dim = tl.arange(0, D)
    q = tl.load(Q + head.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :])
    k_base = K + kvh.to(tl.int64) * KH
    width = M if POOL else T
    start = chunk * TPP
    stop = tl.minimum(start + TPP, width)
    for slot in range(start, stop):
        if POOL:
            tile = tl.load(Pool + kvh * M + slot)
        else:
            tile = slot
        keys = tile * 64 + tl.arange(0, 64)
        valid = keys < L
        k = tl.load(k_base + keys.to(tl.int64)[:, None] * KT + dim[None, :], valid[:, None], 0.)
        dots = tl.where(valid[None, :], tl.dot(q, tl.trans(k)), -float("inf"))
        maximum = tl.max(dots, 1)
        anchor = tl.where(maximum > -float("inf"), maximum * SCALE2, 0.)
        weight = tl.sum(tl.math.exp2(dots * SCALE2 - anchor[:, None]), 1)
        lm = tl.where(weight > 0., (anchor + tl.math.log2(weight)) * 0.6931471805599453, -float("inf"))
        tl.store(LM + (head.to(tl.int64) * width + slot) * R + row, lm)


def llada_gqa_exact_discovery(q, k, scale, *, out=None, pool_idx=None, groups=None, tpp=4, warps=4, stages=2, tpi=1, fast=False):
    """Exact tile log-masses ``[H, T, 32]`` (or ``[H, M, 32]`` over ``pool_idx [HK, M]``).

    ``groups`` (int32 ``[n]`` on device) restricts the launch to those KV
    heads; only their query heads' rows of ``out`` are written.

    ``q`` is ``[H, 32, 128]`` (any row/head strides, unit last stride) and
    ``k`` is ``[HK, L, 128]`` with ``H = 4 * HK``; pass ``[1, H, 32, 128]`` /
    ``[1, HK, L, 128]`` (the LLaDA runtime layout) or batched equal-length
    requests flattened into heads. Rows are row-major ``(head, tile, row)``,
    identical to the legacy ``_summaries`` log-mass layout.
    """
    if q.dim() == 4:
        q = q[0] if q.shape[0] == 1 else q.flatten(0, 1)
    if k.dim() == 4:
        k = k[0] if k.shape[0] == 1 else k.flatten(0, 1)
    heads, rows, dim = q.shape
    kv_heads, length = k.shape[:2]
    if (heads != 4 * kv_heads or rows != 32 or dim != 128 or k.shape[2] != 128 or q.stride(-1) != 1
            or k.stride(-1) != 1 or length < 1 or q.dtype != k.dtype):
        raise ValueError("Unsupported LLaDA GQA discovery geometry")
    tiles = tile_count(length)
    pooled = pool_idx is not None
    if pooled:
        if pool_idx.shape[0] != kv_heads or pool_idx.dtype != torch.int32 or not pool_idx.is_contiguous():
            raise ValueError("pool_idx must be contiguous int32 [HK, M]")
        width = pool_idx.shape[1]
    else:
        width = tiles
    shape = (heads, width, rows)
    if out is None:
        out = torch.empty(shape, device=q.device, dtype=torch.float32)
    if out.shape != shape or out.dtype != torch.float32 or not out.is_contiguous():
        raise ValueError("Invalid log-mass output buffer")
    if not q.is_cuda:
        if groups is not None:
            raise ValueError("Group-subset discovery is CUDA only")
        return llada_discovery_reference(q, k, scale, pool_idx=pool_idx, out=out)
    selected = groups is not None
    grid = (groups.numel() if selected else kv_heads, triton.cdiv(width, tpp))
    args = (q, k, pool_idx if pooled else out, groups if selected else out, out, length,
            tiles, width, tpp, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
            float(scale), 4, rows, dim, pooled, selected)
    if fast:
        if tpi != 1:
            raise ValueError("The exp2 discovery kernel uses one tile per iteration")
        _llada_gqa_discovery_exp2[grid](*args[:13], float(scale) * 1.4426950408889634, *args[14:],
                                        num_warps=warps, num_stages=stages)
    elif tpi == 1:
        _llada_gqa_discovery[grid](*args, num_warps=warps, num_stages=stages)
    else:
        if tpi not in (2, 4) or tpp % tpi:
            raise ValueError("tpi must be 2 or 4 and divide tpp")
        _llada_gqa_discovery_multi[grid](*args, tpi, num_warps=warps, num_stages=stages)
    return out


def discovery_launch(table, tiles, pool=False):
    """Launch keywords for ``llada_gqa_exact_discovery`` from a frozen per-length table.

    ``table``: entries ``{"max_tiles", "tpp", "tpi", "warps", "stages"}``; the first entry
    (by ``max_tiles``) covering ``tiles`` applies; none -> the Stage 1 defaults. ``tiles`` is
    batch x tiles for flattened batched requests (the grid scales with both). Pool launches
    use at most 4 tiles per program (pools hold tens to hundreds of tiles).
    """
    for entry in sorted(table, key=lambda e: e["max_tiles"]):
        if tiles <= entry["max_tiles"]:
            cfg = {key: int(entry[key]) for key in ("tpp", "tpi", "warps", "stages")}
            if entry.get("fast"):
                cfg["fast"] = True
            break
    else:
        return {}
    if pool:
        cfg["tpp"] = max(cfg["tpi"], min(cfg["tpp"], 4))
    return cfg


def llada_discovery_reference(q, k, scale, *, pool_idx=None, out=None):
    """FP32 ``logsumexp(scale * q k^T)`` per (head, tile, row); FP32 reference for the kernels."""
    heads, rows, dim = q.shape
    kv_heads, length = k.shape[:2]
    group = heads // kv_heads
    tiles = tile_count(length)
    kf = torch.nn.functional.pad(k.float(), (0, 0, 0, tiles * 64 - length))
    s = torch.einsum("hrd,htd->hrt", q.float(), kf.repeat_interleave(group, 0)) * scale
    s[..., length:] = -math.inf
    lm = s.view(heads, rows, tiles, 64).logsumexp(-1).transpose(1, 2)        # [H, T, R]
    if pool_idx is not None:
        idx = pool_idx.long().repeat_interleave(group, 0)                        # [H, M]
        lm = lm.gather(1, idx[..., None].expand(-1, -1, rows))
    lm = lm.contiguous()
    if out is not None:
        out.copy_(lm)
        return out
    return lm


# --------------------------------------------------------------------------
# DiffusionGemma paged D512 candidate-pool discovery
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["N", "L", "M"])
def _dg_pool_discover(Q, K, Table, Pool, LM, N, L, M, QB: tl.constexpr,
                      GROUP: tl.constexpr, PS: tl.constexpr, SCALE: tl.constexpr,
                      QS0: tl.constexpr, QS1: tl.constexpr, KS0: tl.constexpr,
                      KS1: tl.constexpr, KS2: tl.constexpr, KS3: tl.constexpr,
                      R: tl.constexpr, BD: tl.constexpr):
    kv_head = tl.program_id(0)
    slot = tl.program_id(1)
    query_tile = tl.program_id(2) // (128 // R)
    subblock = tl.program_id(2) % (128 // R)
    tile = tl.load(Pool + kv_head * M + slot)
    grouped_row = tl.arange(0, GROUP * R)
    row = subblock * R + grouped_row % R
    query_row = query_tile * 128 + row
    head = kv_head * GROUP + grouped_row // R
    key_row = tile * 64 + tl.arange(0, 64)
    page = tl.load(Table + key_row // PS, key_row < L, 0)
    key_offset = page.to(tl.int64) * KS0 + kv_head * KS1 + (key_row % PS) * KS2
    query_offset = query_row * QS0 + head * QS1
    dim = tl.arange(0, BD)
    dot = tl.full((GROUP * R, 64), 0., tl.float32)
    for chunk in range(512 // BD):
        d = chunk * BD + dim
        q = tl.load(Q + query_offset[:, None] + d[None, :], query_row[:, None] < N, 0.)
        k = tl.load(K + key_offset[None, :] + d[:, None] * KS3, key_row[None, :] < L, 0.)
        dot = tl.dot(q, k, dot)
    scores = tl.where((query_row[:, None] < N) & (key_row[None, :] < L), dot * SCALE, -float("inf"))
    maximum = tl.max(scores, 1)
    shift = tl.where(maximum == -float("inf"), 0., maximum)
    total = tl.sum(libdevice.exp(scores - shift[:, None]), 1)
    lm = tl.where(total > 0, shift + libdevice.log(total), -float("inf"))
    tl.store(LM + ((head * QB + query_tile) * M + slot).to(tl.int64) * 128 + row, lm)


def dg_pool_exact_discovery(q, cache, page_table, length, pool_idx, scale=1., *, out=None, rows=16,
                            block_d=64, stages=3, warps=4):
    """Compact ``[H * QB, M, 128]`` FP32 log masses over ``pool_idx [KV, M]`` tiles (DG paged D512).

    Same arithmetic and layout as ``gate1_6_dg_gqa_discovery.dg_gqa_exact_discovery``,
    restricted to the listed tiles of each KV head.
    """
    n, heads, dim = q.shape
    kv_heads, page_size = cache.shape[1:3]
    group = heads // kv_heads
    if (dim != 512 or heads != 8 * kv_heads or q.stride(-1) != 1 or q.dtype != torch.bfloat16
            or cache.dtype != q.dtype or n < 1 or length < 1 or page_table.stride(0) != 1
            or pool_idx.shape[0] != kv_heads or pool_idx.dtype != torch.int32 or not pool_idx.is_contiguous()):
        raise ValueError("Unsupported DiffusionGemma pool discovery geometry")
    qb, width = triton.cdiv(n, 128), pool_idx.shape[1]
    shape = (heads * qb, width, 128)
    if out is None:
        out = torch.empty(shape, device=q.device, dtype=torch.float32)
    if out.shape != shape or out.dtype != torch.float32 or not out.is_contiguous():
        raise ValueError("Invalid log-mass output buffer")
    _dg_pool_discover[(kv_heads, width, qb * (128 // rows))](
        q, cache, page_table, pool_idx, out, n, length, width, qb, group, page_size, scale,
        *q.stride()[:2], *cache.stride(), rows, block_d, num_warps=warps, num_stages=stages)
    return out


# --------------------------------------------------------------------------
# Fused split-KV LSE combine (+ exact zero-copy BOS-0 fold)
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["S", "H", "R", "TILES", "OP", "OR", "OH", "LP", "LH", "LR",
                               "QH", "QR", "KH", "VH", "YB", "YR", "YH", "SCALE"])
def _split_merge(Out, Lse, Q, K, V, Keep, Y, S, H, R, TILES, OP, OR, OH, LP, LH, LR,
                 QH, QR, KH, VH, YB, YR, YH, SCALE,
                 GROUP: tl.constexpr, D: tl.constexpr, BR: tl.constexpr, BOS: tl.constexpr):
    unit = tl.program_id(0)                 # batch * H + head
    b = unit // H
    h = unit % H
    row = tl.program_id(1) * BR + tl.arange(0, BR)
    live = row < R
    dim = tl.arange(0, D)
    m = tl.full((BR,), -float("inf"), tl.float32)
    for s in range(S):
        piece = (b * S + s).to(tl.int64)
        m = tl.maximum(m, tl.load(Lse + piece * LP + h * LH + row * LR, live, -float("inf")))
    shift = tl.where(m == -float("inf"), 0., m)
    acc = tl.zeros((BR, D), tl.float32)
    total = tl.zeros((BR,), tl.float32)
    for s in range(S):
        piece = (b * S + s).to(tl.int64)
        w = tl.exp(tl.load(Lse + piece * LP + h * LH + row * LR, live, -float("inf")) - shift)
        o = tl.load(Out + piece * OP + row[:, None] * OR + h * OH + dim[None, :], live[:, None], 0.)
        acc += tl.where(w[:, None] > 0., w[:, None] * o.to(tl.float32), 0.)
        total += w
    value = acc / tl.where(total > 0., total, 1.)[:, None]
    if BOS:
        z = shift + tl.log(total)
        omitted = tl.load(Keep + unit.to(tl.int64) * TILES).to(tl.int1) == 0
        if omitted:
            hk = (unit // GROUP).to(tl.int64)
            q = tl.load(Q + unit.to(tl.int64) * QH + row[:, None] * QR + dim[None, :], live[:, None], 0.)
            k0 = tl.load(K + hk * KH + dim).to(tl.float32)
            v0 = tl.load(V + hk * VH + dim).to(tl.float32)
            bos = SCALE * tl.sum(q.to(tl.float32) * k0[None, :], 1)
            value += tl.sigmoid(bos - z)[:, None] * (v0[None, :] - value)
    tl.store(Y + b.to(tl.int64) * YB + row[:, None] * YR + h * YH + dim[None, :], value, live[:, None])


def fused_split_merge(out, lse, *, batch, splits, heads, rows, y, out_strides, lse_strides, y_strides,
                      q=None, k=None, v=None, keep=None, scale=1., bos=False, block_rows=16):
    """Reduce ``batch * splits`` partitions into ``y`` with one launch.

    Partition ``p = b * splits + s`` of unit ``(b, h)`` row ``r`` is
    ``out[p * OP + r * OR + h * OH + d]`` with log-normalizer
    ``lse[p * LP + h * LH + r * LR]``; the result goes to
    ``y[b * YB + r * YR + h * YH + d]``. With ``bos=True`` the exact BOS-0
    logit ``scale * q.k_0`` and value ``v_0`` are folded for every unit
    ``u = b * heads + h`` whose ``keep[u, 0]`` is false; ``q`` is
    ``[batch * heads, rows, D]`` and ``k``/``v`` are ``[KV, L, D]`` with
    ``KV = batch * heads / G``. Empty partitions (lse = -inf) contribute 0.
    """
    dim = y.shape[-1]
    group = 1
    if bos:
        group = q.shape[0] // k.shape[0]
        qh, qr = q.stride(0), q.stride(1)
        kh, vh = k.stride(0), v.stride(0)
        tiles = keep.shape[1]
        args = (q, k, v, keep)
    else:
        qh = qr = kh = vh = tiles = 0
        args = (lse, lse, lse, lse)
    _split_merge[(batch * heads, triton.cdiv(rows, block_rows))](
        out, lse, *args, y, splits, heads, rows, tiles, *out_strides, *lse_strides, qh, qr, kh, vh,
        *y_strides, float(scale), group, dim, block_rows, bos, num_warps=4)
    return y


def split_merge_reference(parts, lses, q=None, k0=None, v0=None, bos_omitted=None, scale=1.):
    """parts [S, U, R, D], lses [S, U, R] -> FP32 [U, R, D] exact combine (+ BOS-0 fold per unit)."""
    m = lses.amax(0)
    shift = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    w = (lses - shift).exp()
    total = w.sum(0)
    value = (w[..., None] * parts.float().nan_to_num(0.)).sum(0) / total.clamp_min(1e-30)[..., None]
    if bos_omitted is None:
        return value
    z = shift + total.log()
    bos = scale * (q.float() * k0.float()[:, None]).sum(-1)
    folded = value + torch.sigmoid(bos - z)[..., None] * (v0.float()[:, None] - value)
    return torch.where(bos_omitted[:, None, None], folded, value)


# --------------------------------------------------------------------------
# Round-robin FA4 block lists in one launch
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["T", "S", "H", "W"])
def _fold_pack(Keep, Cnt, Idx, T, S, H, W, BT: tl.constexpr):
    unit = tl.program_id(0)
    b = unit // H
    h = unit % H
    base = 0
    for t0 in range(0, T, BT):
        tile = t0 + tl.arange(0, BT)
        kept = tl.load(Keep + unit.to(tl.int64) * T + tile, tile < T, 0).to(tl.int32)
        rank = base + tl.cumsum(kept, 0) - kept
        split = rank % S
        tl.store(Idx + (((b * S + split) * H + h).to(tl.int64) * W + rank // S), tile, kept > 0)
        base += tl.sum(kept, 0)
    for s in range(S):
        tl.store(Cnt + (b * S + s) * H + h, tl.maximum(base - s + S - 1, 0) // S)


class FoldLists:
    """Preallocated FA4 block lists for ``batch * splits`` copies of ``heads`` single-Q-block units."""

    def __init__(self, batch, heads, tiles, splits, device):
        from experiments.numerical_qk_reuse import v27_fa4
        v27_fa4.load()
        from vllm.vllm_flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
        self.batch, self.heads, self.tiles, self.splits = batch, heads, tiles, splits
        self.width = triton.cdiv(tiles, splits)
        copies = batch * splits
        i32 = dict(device=device, dtype=torch.int32)
        self.cnt = torch.zeros((copies, heads, 1), **i32)
        self.idx = torch.zeros((copies, heads, 1, self.width), **i32)
        self.lists = BlockSparseTensorsTorch(
            mask_block_cnt=torch.zeros((copies, heads, 1), **i32),
            mask_block_idx=torch.zeros((copies, heads, 1, 1), **i32),
            full_block_cnt=self.cnt, full_block_idx=self.idx, block_size=(128, 64))

    def pack(self, keep):
        """keep [batch * heads, tiles] bool (contiguous) -> self.lists (in place, one launch)."""
        if keep.shape != (self.batch * self.heads, self.tiles) or not keep.is_contiguous():
            raise ValueError("Keep map does not match the preallocated fold lists")
        _fold_pack[(self.batch * self.heads,)](keep, self.cnt, self.idx, self.tiles, self.splits, self.heads,
                                               self.width, min(1024, _pow2(self.tiles)), num_warps=4)
        return self.lists


def fold_pack_reference(keep, splits, batch=1):
    """[B*H, T] keep -> (cnt [B*S, H], {(copy, head): tile list}) dealt round-robin over splits."""
    units, tiles = keep.shape
    heads = units // batch
    cnt = torch.zeros((batch * splits, heads), dtype=torch.int32)
    lists = {}
    for u in range(units):
        b, h = divmod(u, heads)
        kept = torch.nonzero(keep[u].cpu()).flatten().tolist()
        for s in range(splits):
            part = kept[s::splits]
            cnt[b * splits + s, h] = len(part)
            lists[(b * splits + s, h)] = part
    return cnt, lists


# --------------------------------------------------------------------------
# Consumers: folded sparse FA4 + fused merge/BOS-0, split-KV dense FA4 + fused combine
# --------------------------------------------------------------------------

class FoldedSparse:
    """Exact block-sparse attention for LLaDA-layout units, KV range dealt over ``splits`` copies.

    ``q`` is ``[U, 32, D]`` with ``U = batch * H`` (batched requests flattened
    into heads), ``k``/``v`` are ``[U / G, L, D]``. Each unit's kept-tile list
    is dealt round-robin over ``splits`` FA4 batch copies that read q/k/v
    through stride-0 views (no copy); one fused launch merges the partitions
    by LSE and folds the exact BOS-0 logit when tile 0 is not kept.
    ``splits = 1`` is the plain consumer followed by the same fused merge.
    """

    def __init__(self, units, tiles, splits, scale, device, *, rows=32, dim=128, dtype=torch.bfloat16, bos=True):
        from experiments.numerical_qk_reuse import v27_fa4
        self.fwd = v27_fa4.load()
        self.units, self.tiles, self.splits, self.scale, self.bos = units, tiles, splits, scale, bos
        self.rows, self.dim = rows, dim
        self.lists = FoldLists(1, units, tiles, splits, device)
        self.y = torch.empty((rows, units, dim), device=device, dtype=dtype)      # [R, U, D] runtime layout
        self.keep = None

    def pack(self, keep):
        self.keep = keep
        return self.lists.pack(keep)

    def __call__(self, q, k, v):
        s = self.splits
        qb = q.transpose(0, 1)[None].expand(s, -1, -1, -1)                     # [s, R, U, D]
        kb = k.transpose(0, 1)[None].expand(s, -1, -1, -1)
        vb = v.transpose(0, 1)[None].expand(s, -1, -1, -1)
        out, lse, *_ = self.fwd(qb, kb, vb, softmax_scale=self.scale, causal=False,
                                block_sparse_tensors=self.lists.lists, tile_mn=(128, 64), return_lse=True)
        # out [s, R, U, D], lse [s, U, R]
        return fused_split_merge(out, lse, batch=1, splits=s, heads=self.units, rows=self.rows, y=self.y,
                                 out_strides=(out.stride(0), out.stride(1), out.stride(2)),
                                 lse_strides=(lse.stride(0), lse.stride(1), lse.stride(2)),
                                 y_strides=(0, self.y.stride(0), self.y.stride(1)),
                                 q=q, k=k, v=v, keep=self.keep, scale=self.scale, bos=self.bos)


class SplitDenseFused:
    """Exact split-KV dense attention for LLaDA-layout units with a fused one-launch combine.

    ``q`` ``[U, 32, D]``, ``k``/``v`` ``[U / G, L, D]`` (batched requests
    flattened into heads). The KV range is split into ``splits`` contiguous
    varlen chunks of the unmodified cache (zero-copy), the query rows are
    replicated per chunk, and ``fused_split_merge`` combines the chunks.
    ``splits = 1`` runs FA4 once (no combine).
    """

    def __init__(self, units, kv_units, length, splits, scale, device, *, rows=32, dim=128, dtype=torch.bfloat16):
        from experiments.numerical_qk_reuse import v27_fa4
        self.fwd = v27_fa4.load()
        self.units, self.rows, self.dim, self.scale, self.length = units, rows, dim, scale, length
        chunk = -(-length // splits)
        chunk = -(-chunk // 128) * 128
        bounds = [min(i * chunk, length) for i in range(splits + 1)]
        self.pieces = sum(1 for i in range(splits) if bounds[i + 1] > bounds[i])
        self.cuk = torch.tensor(bounds[:self.pieces + 1], device=device, dtype=torch.int32)
        self.cuq = torch.arange(self.pieces + 1, device=device, dtype=torch.int32) * rows
        self.max_k = max(bounds[i + 1] - bounds[i] for i in range(self.pieces))
        self.qrep = torch.empty(self.pieces, rows, units, dim, device=device, dtype=dtype)
        self.y = torch.empty((rows, units, dim), device=device, dtype=dtype)

    def __call__(self, q, k, v):
        qs = q.transpose(0, 1)                                                  # [R, U, D]
        ks, vs = k.transpose(0, 1), v.transpose(0, 1)                           # [L, KV, D]
        if self.pieces == 1:
            out = self.fwd(qs[None], ks[None], vs[None], softmax_scale=self.scale, causal=False)[0]
            return out[0]
        self.qrep.copy_(qs.expand(self.pieces, -1, -1, -1))
        out, lse, *_ = self.fwd(self.qrep.view(-1, self.units, self.dim), ks, vs, cu_seqlens_q=self.cuq,
                                cu_seqlens_k=self.cuk, max_seqlen_q=self.rows, max_seqlen_k=self.max_k,
                                softmax_scale=self.scale, causal=False, return_lse=True, num_splits=1)
        # out [pieces * R, U, D]; lse [U, pieces * R]
        r, u, d = self.rows, self.units, self.dim
        return fused_split_merge(out, lse, batch=1, splits=self.pieces, heads=u, rows=r, y=self.y,
                                 out_strides=(r * out.stride(0), out.stride(0), out.stride(1)),
                                 lse_strides=(r * lse.stride(1), lse.stride(0), lse.stride(1)),
                                 y_strides=(0, self.y.stride(0), self.y.stride(1)))


def dense_reference(q, k, v, scale, keep=None):
    """FP32 exact attention for [U, R, D] q, [KV, L, D] k/v; with a [U, T] keep map, block-sparse
    attention over kept KV64 tiles plus the exact BOS-0 token whenever tile 0 is not kept."""
    units, rows, dim = q.shape
    kv, length = k.shape[:2]
    group = units // kv
    s = torch.einsum("urd,uld->url", q.float(), k.float().repeat_interleave(group, 0)) * scale
    if keep is not None:
        allowed = keep.repeat_interleave(64, 1)[:, :length].clone()
        allowed[:, 0] = True                                          # BOS-0 always attended
        s = s.masked_fill(~allowed[:, None, :], -math.inf)
    p = torch.softmax(s, -1)
    return torch.einsum("url,uld->urd", p, v.float().repeat_interleave(group, 0))


# --------------------------------------------------------------------------
# Fused Wave / Exact-Mass selection (rank + sort + prefix + scatter in one launch)
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["T", "R", "M0", "M1", "CAP", "TARGET", "FIXED"])
def _select_tail(LM, Total, Mandatory, Scores, Sorted, Keep, T, R, M0, M1, CAP, TARGET, FIXED,
                 BT: tl.constexpr, BC: tl.constexpr, BR: tl.constexpr, CHUNK: tl.constexpr):
    """One program per unit, after the legacy ``_normalize_v2``.

    Keys are the ``_rank_v2`` keys (max over rows is order independent, so bit
    identical); the descending ``tl.sort`` of unique keys equals the legacy
    sorted ``torch.topk``; the per-row prefix replays ``_prefix_v2`` in the same
    [BC, 4] row blocks; ``FIXED >= 0`` keeps exactly ``min(FIXED, CAP)`` top
    tiles instead (Exact Mass). Writes the full keep row (mandatory + chosen).
    """
    unit = tl.program_id(0)
    rows = tl.arange(0, BR)
    total = tl.load(Total + unit * R + rows, rows < R, -float("inf"))
    shift = tl.where(total == -float("inf"), 0., total)
    for t0 in range(0, T, CHUNK):
        tile = t0 + tl.arange(0, CHUNK)
        lm = tl.load(LM + (unit * T + tile[:, None]).to(tl.int64) * R + rows[None, :],
                     (tile[:, None] < T) & (rows[None, :] < R), -float("inf"))
        score = tl.max(tl.exp(lm - shift[None, :]), 1)
        order = (score.to(tl.int32, bitcast=True).to(tl.int64) << 32) | (T - 1 - tile).to(tl.int64)
        must = (tile >= M0) & (tile < M1)
        tl.store(Scores + unit * T + tile, tl.where(must, -1, order), tile < T)
        tl.store(Keep + unit * T + tile, must, tile < T)
    tl.debug_barrier()
    every = tl.arange(0, BT)
    keys = tl.sort(tl.load(Scores + unit * T + every, every < T, -2), descending=True)
    tl.store(Sorted + unit * BT + every, keys)
    tl.debug_barrier()
    rank = tl.arange(0, BC)
    top = tl.load(Sorted + unit * BT + rank, rank < CAP, 0)
    tile = T - 1 - top.to(tl.int32)                 # low word of the key (truncation)
    if FIXED >= 0:
        n = tl.minimum(FIXED, CAP)
    else:
        n = 0
        for r0 in range(0, R, 4):
            row = r0 + tl.arange(0, 4)
            tot = tl.load(Total + unit * R + row, row < R, -float("inf"))
            tot = tl.where(tot == -float("inf"), 0., tot)
            mandatory = tl.load(Mandatory + unit * R + row, row < R, 1.)
            lm = tl.load(LM + (unit * T + tile[:, None]).to(tl.int64) * R + row[None, :],
                         (rank[:, None] < CAP) & (row[None, :] < R), -float("inf"))
            retained = tl.cumsum(tl.exp(lm - tot[None, :]), 0) + mandatory[None, :]
            below = tl.sum(((rank[:, None] < CAP) & (retained < TARGET)).to(tl.int32), 0)
            count = tl.where(mandatory >= TARGET, 0, tl.minimum(below + 1, CAP))
            n = tl.maximum(n, tl.max(tl.where(row < R, count, 0), 0))
    tl.debug_barrier()
    tl.store(Keep + unit * T + tile, True, (rank < CAP) & (rank < n))


@triton.jit(do_not_specialize=["T", "R", "M0", "M1", "CAP", "TARGET", "FIXED"])
def _select_tail_sorted(LM, Total, Mandatory, Scores, Sorted, Keep, T, R, M0, M1, CAP, TARGET, FIXED,
                        BT: tl.constexpr, BC: tl.constexpr, BR: tl.constexpr):
    """``_select_tail`` after the legacy parallel ``_rank_v2`` has written the tile-order keys:
    one vector load + descending sort, one keep-init store, the [BC, 4] prefix blocks unrolled."""
    unit = tl.program_id(0)
    every = tl.arange(0, BT)
    keys = tl.sort(tl.load(Scores + unit * T + every, every < T, -2), descending=True)
    tl.store(Sorted + unit * BT + every, keys)
    tl.store(Keep + unit * T + every, (every >= M0) & (every < M1), every < T)
    tl.debug_barrier()
    rank = tl.arange(0, BC)
    top = tl.load(Sorted + unit * BT + rank, rank < CAP, 0)
    tile = T - 1 - top.to(tl.int32)
    if FIXED >= 0:
        n = tl.minimum(FIXED, CAP)
    else:
        n = 0
        for r0 in tl.static_range(0, BR, 4):
            row = r0 + tl.arange(0, 4)
            tot = tl.load(Total + unit * R + row, row < R, -float("inf"))
            tot = tl.where(tot == -float("inf"), 0., tot)
            mandatory = tl.load(Mandatory + unit * R + row, row < R, 1.)
            lm = tl.load(LM + (unit * T + tile[:, None]).to(tl.int64) * R + row[None, :],
                         (rank[:, None] < CAP) & (row[None, :] < R), -float("inf"))
            retained = tl.cumsum(tl.exp(lm - tot[None, :]), 0) + mandatory[None, :]
            below = tl.sum(((rank[:, None] < CAP) & (retained < TARGET)).to(tl.int32), 0)
            count = tl.where(mandatory >= TARGET, 0, tl.minimum(below + 1, CAP))
            n = tl.maximum(n, tl.max(tl.where(row < R, count, 0), 0))
    tl.debug_barrier()
    tl.store(Keep + unit * T + tile, True, (rank < CAP) & (rank < n))


INLINE_RANK_TILES = 256


class SelectWorkspace:
    """Buffers of ``select_fused``: per-row totals and mandatory mass, per-tile keys
    (``scores``, tile order, as in ``WaveWorkspaceV2`` for pool construction), sorted
    keys and the keep map."""

    def __init__(self, log_mass, cap):
        units, tiles, rows = log_mass.shape
        d = log_mass.device
        self.cap, self.tiles, self.bt = cap, tiles, _pow2(tiles)
        self.total = torch.empty((units, rows), dtype=torch.float32, device=d)
        self.mandatory_mass = torch.empty_like(self.total)
        self.scores = torch.empty((units, tiles), dtype=torch.int64, device=d)
        self.sorted = torch.empty((units, self.bt), dtype=torch.int64, device=d)
        self.keep = torch.empty((units, tiles), dtype=torch.bool, device=d)


MAX_FUSED_TILES = 4096


def select_fused(log_mass, mandatory, eps, k_max, *, workspace=None, fixed=None, warps=None):
    """Frozen Wave rule (``fixed=None``) or Exact Mass top-``fixed`` in two launches.

    Same contract and keep map as ``gate1_7_dllm_kernels.wave_select_v2``
    (unit-tested bit identity); with ``fixed`` the optional tiles kept per unit
    are the top ``min(fixed, cap)`` by the same keys (max-row probability, ties
    to the lower tile), i.e. the Exact Mass selector with a deterministic tie rule.
    """
    from experiments import gate1_7_dllm_kernels as g7
    units, tiles, rows = log_mass.shape
    if (not isinstance(mandatory, range) or mandatory.step != 1
            or not 0 <= mandatory.start < mandatory.stop <= tiles):
        raise ValueError("Expected a nonempty contiguous mandatory tile interval")
    if not 0 <= eps <= 1 or k_max < 0:
        raise ValueError("Expected epsilon in [0, 1] and a nonnegative cap")
    if not log_mass.is_contiguous() or log_mass.dtype != torch.float32:
        raise ValueError("Expected contiguous FP32 log masses")
    cap = min(k_max, tiles - len(mandatory))
    if fixed is not None:
        cap = min(cap, int(fixed)) if fixed >= 0 else cap
    if not log_mass.is_cuda or tiles > MAX_FUSED_TILES:
        if fixed is None:
            return g7.wave_select_v2(log_mass, mandatory, eps, cap) if log_mass.is_cuda else \
                g7.cpu_wave_select(log_mass, mandatory, eps, cap)
        return select_reference(log_mass, mandatory, eps, cap, fixed=fixed)
    work = workspace if workspace is not None else SelectWorkspace(log_mass, max(cap, 1))
    if work.keep.shape != (units, tiles) or work.cap < cap:
        raise ValueError("Workspace does not match the log-mass geometry and cap")
    m0, m1 = mandatory.start, mandatory.stop
    if cap == 0:
        g7._init_v2[(units, triton.cdiv(tiles, 256))](work.keep, tiles, m0, m1, 256)
        return work.keep
    g7._normalize_v2[(units, triton.cdiv(rows, 4))](
        log_mass, work.total, work.mandatory_mass, tiles, rows, m0, m1, g7._pow2(tiles), 4)
    target, count = float(1 - eps), -1 if fixed is None else int(fixed)
    if warps is None:                         # frozen from Stage 1 tuning (tune_attempt002)
        warps = 4 if tiles <= INLINE_RANK_TILES else 8
    if tiles <= INLINE_RANK_TILES:            # short contexts: rank inside the tail (2 launches)
        _select_tail[(units,)](log_mass, work.total, work.mandatory_mass, work.scores, work.sorted, work.keep,
                               tiles, rows, m0, m1, cap, target, count, work.bt, _pow2(cap), _pow2(rows), 64,
                               num_warps=warps)
    else:                                     # long contexts: parallel legacy rank + loop-free tail (3 launches)
        g7._rank_v2[(units, triton.cdiv(tiles, 16))](log_mass, work.total, work.scores, tiles, rows, m0, m1, 16,
                                                     g7._pow2(rows))
        _select_tail_sorted[(units,)](log_mass, work.total, work.mandatory_mass, work.scores, work.sorted,
                                      work.keep, tiles, rows, m0, m1, cap, target, count, work.bt, _pow2(cap),
                                      _pow2(rows), num_warps=warps)
    return work.keep


def select_reference(log_mass, mandatory, eps, cap, *, fixed=None):
    """CPU/FP32 reference of ``select_fused`` (Wave: ``cpu_wave_select``; Exact Mass: top keys)."""
    from experiments import gate1_7_dllm_kernels as g7
    if fixed is None:
        return g7.cpu_wave_select(log_mass.cpu(), mandatory, eps, cap).to(log_mass.device)
    units, tiles, rows = log_mass.shape
    keep = torch.zeros((units, tiles), dtype=torch.bool, device=log_mass.device)
    keep[:, mandatory.start:mandatory.stop] = True
    n = min(int(fixed), cap)
    if n <= 0:
        return keep
    total = log_mass.logsumexp(1, keepdim=True)
    total = total.masked_fill(~total.isfinite(), 0)
    order = g7._order_keys((log_mass - total).exp().amax(-1), tiles)
    order.masked_fill_(keep, -1)
    keep.scatter_(1, order.topk(n, dim=1).indices, True)
    return keep
