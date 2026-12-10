"""JDTC workspace and Hopper kernels for grouped Q128 / KV64 attention."""
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

KV_TILE = 64
Q_TILE = 128


def _tile_count(length, width):
    return (length + width - 1) // width


@dataclass
class KVCache:
    """Flat [head, token, dim] or paged [page, token, head, dim] K/V views."""

    key: torch.Tensor
    value: torch.Tensor
    page_table: torch.Tensor | None = None

    @property
    def heads(self):
        return self.key.shape[0 if self.page_table is None else 2]

    @property
    def dim(self):
        return self.key.shape[-1]

    def strides(self, x):
        # In flat storage, a logical token always belongs to page 0.
        return (0, x.stride(1), x.stride(0)) if self.page_table is None else x.stride()[:3]

    @property
    def page_size(self):
        return 0 if self.page_table is None else self.key.shape[1]


@dataclass
class TileMetadata:
    key: torch.Tensor
    value: torch.Tensor
    count: torch.Tensor
    low: torch.Tensor | None = None
    high: torch.Tensor | None = None

    @classmethod
    def allocate(cls, cache, tiles, *, envelope=False):
        shape = (cache.heads, tiles, cache.dim)
        key = cache.key.new_zeros(shape)
        value = torch.zeros_like(key)
        count = torch.zeros(tiles, device=key.device, dtype=torch.int32)
        return cls(key, value, count, torch.zeros_like(key) if envelope else None,
                   torch.zeros_like(key) if envelope else None)


@dataclass
class TailWorkspace:
    anchor: torch.Tensor
    log_z: torch.Tensor
    mean_v: torch.Tensor
    mean_k: torch.Tensor
    output: torch.Tensor
    logits: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def allocate(cls, q, kv_heads, tiles):
        heads, rows, dim = q.shape
        anchor = q.new_empty(q.shape)
        logits = torch.empty((kv_heads, heads // kv_heads * rows, tiles),
                             device=q.device, dtype=torch.float32)
        return cls(anchor, torch.empty((heads, rows), device=q.device, dtype=torch.float32),
                   torch.empty_like(anchor), torch.empty_like(anchor), torch.empty_like(anchor),
                   logits, torch.empty_like(logits, dtype=torch.bfloat16))


@dataclass
class EnvelopeWorkspace:
    query: torch.Tensor
    logits: torch.Tensor
    other: torch.Tensor
    bos_scores: torch.Tensor
    scores: torch.Tensor
    values: torch.Tensor
    indices: torch.Tensor
    keep: torch.Tensor

    @classmethod
    def allocate(cls, q, kv_heads, tiles, budget):
        heads, rows, dim = q.shape
        groups = (kv_heads, heads // kv_heads * rows)
        units = heads * _tile_count(rows, Q_TILE)
        opts = dict(device=q.device, dtype=torch.float32)
        logits = torch.empty((*groups, tiles), **opts)
        return cls(q.new_empty((*groups, dim)), logits, torch.empty_like(logits),
                   torch.empty((heads, rows), **opts), torch.empty((units, tiles), **opts),
                   torch.empty((units, budget), **opts),
                   torch.empty((units, budget), device=q.device, dtype=torch.int64),
                   torch.empty((units, tiles), device=q.device, dtype=torch.bool))


@triton.jit
def _cache_rows(PageTable, token, active, PAGE_SIZE: tl.constexpr):
    if PAGE_SIZE:
        page = tl.load(PageTable + token // PAGE_SIZE, active, 0)
        return page, token % PAGE_SIZE
    return tl.full(token.shape, 0, tl.int32), token


@triton.jit
def _update_tiles(K, V, Table, MeanK, MeanV, Count, Low, High,
                  FIRST: tl.constexpr, LENGTH: tl.constexpr, TILES: tl.constexpr,
                  D: tl.constexpr, PAGE_SIZE: tl.constexpr, KP: tl.constexpr, KT: tl.constexpr,
                  KH: tl.constexpr, VP: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr,
                  ENVELOPE: tl.constexpr, BD: tl.constexpr):
    tile = FIRST + tl.program_id(0)
    head = tl.program_id(1)
    dim = tl.program_id(2) * BD + tl.arange(0, BD)
    token = tile * 64 + tl.arange(0, 64)
    active = (token != 0) & (token < LENGTH)
    count = tl.sum(active.to(tl.int32), 0)
    page, row = _cache_rows(Table, token, active, PAGE_SIZE)
    k = tl.load(K + (page * KP + row * KT + head * KH)[:, None] + dim[None, :],
                active[:, None], 0).to(tl.float32)
    v = tl.load(V + (page * VP + row * VT + head * VH)[:, None] + dim[None, :],
                active[:, None], 0).to(tl.float32)
    target = (head * TILES + tile) * D + dim
    divisor = tl.maximum(count, 1).to(tl.float32)
    tl.store(MeanK + target, tl.sum(k, 0) / divisor)
    tl.store(MeanV + target, tl.sum(v, 0) / divisor)
    if ENVELOPE:
        low = tl.min(tl.where(active[:, None], k, float("inf")), 0)
        tl.store(Low + target, tl.where(count > 0, low, 0.))
        high = tl.max(tl.where(active[:, None], k, -float("inf")), 0)
        tl.store(High + target, tl.where(count > 0, high, 0.))
    if head == 0 and tl.program_id(2) == 0:
        tl.store(Count + tile, count)


def update_tile_metadata(cache, metadata, *, length, first=0, stop=None):
    """Write committed tiles in [first, stop), excluding logical BOS position 0."""
    tiles = metadata.count.numel()
    stop = _tile_count(length, KV_TILE) if stop is None else stop
    if not 0 <= first <= stop <= min(tiles, _tile_count(length, KV_TILE)):
        raise ValueError("Invalid logical tile update range")
    if first == stop:
        return metadata
    bd = min(64, cache.dim)
    _update_tiles[(stop - first, cache.heads, cache.dim // bd)](
        cache.key, cache.value, cache.page_table, metadata.key, metadata.value,
        metadata.count, metadata.low, metadata.high, first, length, tiles, cache.dim,
        cache.page_size, *cache.strides(cache.key), *cache.strides(cache.value),
        metadata.low is not None, bd)
    return metadata


@triton.jit
def _masked_weights(Logits, Keep, Count, Weights, LogZ, SCALE: tl.constexpr,
                    Q: tl.constexpr, QB: tl.constexpr, TILES: tl.constexpr, BJ: tl.constexpr):
    row = tl.program_id(0)
    unit = (row // Q) * QB + (row % Q) // 128
    tile = tl.arange(0, BJ)
    valid = tile < TILES
    count = tl.load(Count + tile, valid, 0)
    keep = tl.load(Keep + unit * TILES + tile, valid, 1)
    omitted = (count > 0) & ~keep
    x = tl.load(Logits + row * TILES + tile, omitted, 0).to(tl.float32)
    x = tl.where(omitted, x * SCALE + tl.log(count.to(tl.float32)), -float("inf"))
    maximum = tl.max(x, 0)
    shift = tl.where(maximum == -float("inf"), 0., maximum)
    weights = tl.exp(x - shift)
    total = tl.sum(weights, 0)
    tl.store(LogZ + row, shift + tl.log(total))
    tl.store(Weights + row * TILES + tile, weights / tl.where(total == 0., 1., total), valid)


def bf16_tail_summary(q, metadata, keep, scale, workspace, *, drift=True):
    """Refresh the omitted partition using BF16 inputs and FP32 softmax."""
    heads, rows, dim = q.shape
    kv_heads, tiles, _ = metadata.key.shape
    if keep.shape != (heads * _tile_count(rows, Q_TILE), tiles):
        raise ValueError("Keep map must be [query head × Q128 tile, KV64 tile]")
    workspace.anchor.copy_(q)
    grouped_q = workspace.anchor.view(kv_heads, -1, dim)
    torch.bmm(grouped_q, metadata.key.transpose(1, 2), out_dtype=torch.float32,
              out=workspace.logits)
    _masked_weights[(heads * rows,)](
        workspace.logits, keep, metadata.count, workspace.weights, workspace.log_z,
        scale, rows, _tile_count(rows, Q_TILE), tiles, triton.next_power_of_2(tiles))
    torch.bmm(workspace.weights, metadata.value, out=workspace.mean_v.view(kv_heads, -1, dim))
    if drift:
        torch.bmm(workspace.weights, metadata.key, out=workspace.mean_k.view(kv_heads, -1, dim))
    return workspace


@triton.jit
def _bos_scores(Q, K, Table, Scores, ROWS: tl.constexpr, GROUP: tl.constexpr,
                QH: tl.constexpr, QR: tl.constexpr, KH: tl.constexpr, KP: tl.constexpr,
                PAGED: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr):
    h, row = tl.program_id(0), tl.program_id(1)
    dim = tl.arange(0, D)
    page = tl.load(Table) if PAGED else 0
    q = tl.load(Q + h * QH + row * QR + dim).to(tl.float32)
    k = tl.load(K + page * KP + (h // GROUP) * KH + dim).to(tl.float32)
    tl.store(Scores + h * ROWS + row, SCALE * tl.sum(q * k, 0))


@triton.jit
def _envelope_rank(Pos, Neg, Bos, Count, Scores, ROWS: tl.constexpr, QB: tl.constexpr,
                   TILES: tl.constexpr, M0: tl.constexpr, M1: tl.constexpr,
                   SCALE: tl.constexpr, R: tl.constexpr, BJ: tl.constexpr):
    unit, block = tl.program_id(0), tl.program_id(1)
    head = unit // QB
    row = unit % QB * 128 + tl.arange(0, R)
    tile = block * BJ + tl.arange(0, BJ)
    valid = (row[:, None] < ROWS) & (tile[None, :] < TILES)
    index = (head * ROWS + row[:, None]) * TILES + tile[None, :]
    positive = tl.load(Pos + index, valid, 0.)
    negative = tl.load(Neg + index, valid, 0.)
    count = tl.load(Count + tile, tile < TILES, 0)
    score = tl.where(count[None, :] > 0, (positive + negative) * SCALE, -float("inf"))
    if block == 0:
        bos = tl.load(Bos + head * ROWS + row, row < ROWS, -float("inf"))
        score = tl.where(tile[None, :] == 0, tl.maximum(score, bos[:, None]), score)
    score = tl.max(tl.where(valid, score, -float("inf")), 0)
    score = tl.where((tile >= M0) & (tile < M1), -float("inf"), score)
    tl.store(Scores + unit * TILES + tile, score, tile < TILES)


def envelope_scores(q, cache, metadata, mandatory, scale, workspace):
    """Compute the worst live query-row envelope per head/Q128 unit."""
    heads, rows, dim = q.shape
    qblocks = _tile_count(rows, Q_TILE)
    if metadata.low is None or metadata.high is None or scale <= 0:
        raise ValueError("Envelope requires both key bounds and positive scale")
    query = workspace.query.view(q.shape)
    torch.clamp_min(q, 0, out=query)
    torch.bmm(workspace.query, metadata.high.transpose(1, 2), out_dtype=torch.float32,
              out=workspace.logits)
    torch.clamp_max(q, 0, out=query)
    torch.bmm(workspace.query, metadata.low.transpose(1, 2), out_dtype=torch.float32,
              out=workspace.other)
    kp, _, kh = cache.strides(cache.key)
    _bos_scores[(heads, rows)](q, cache.key, cache.page_table, workspace.bos_scores,
                              rows, heads // cache.heads, *q.stride()[:2], kh, kp,
                              cache.page_table is not None, dim, scale)
    tiles = metadata.count.numel()
    _envelope_rank[(heads * qblocks, triton.cdiv(tiles, 32))](
        workspace.logits, workspace.other, workspace.bos_scores, metadata.count, workspace.scores,
        rows, qblocks, tiles, mandatory.start, mandatory.stop, scale,
        min(128, triton.next_power_of_2(rows)), 32)
    return workspace.scores


def select_envelope(mandatory, budget, workspace):
    if workspace.indices.shape[1] != budget or not 0 <= budget <= workspace.keep.shape[1] - len(mandatory):
        raise ValueError("Invalid envelope quota or workspace")
    workspace.keep.zero_()
    workspace.keep[:, mandatory.start:mandatory.stop].fill_(True)
    if budget:
        torch.topk(workspace.scores, budget, dim=1, sorted=False,
                   out=(workspace.values, workspace.indices))
        workspace.keep.scatter_(1, workspace.indices, True)
    return workspace.keep


def bf16_envelope_discovery(q, cache, metadata, mandatory, budget, scale, workspace):
    """Return the exact uniform quota using BF16 envelope scores."""
    envelope_scores(q, cache, metadata, mandatory, scale, workspace)
    return select_envelope(mandatory, budget, workspace)


@triton.jit
def _merge(Q, Anchor, MeanK, MeanV, LogZ, K, V, Table, Keep, Kept, LSE, Out,
           ROWS: tl.constexpr, GROUP: tl.constexpr, QB: tl.constexpr, TILES: tl.constexpr,
           QH: tl.constexpr, QR: tl.constexpr, KH: tl.constexpr, KP: tl.constexpr,
           VH: tl.constexpr, VP: tl.constexpr, UH: tl.constexpr, UR: tl.constexpr,
           ZH: tl.constexpr, ZR: tl.constexpr, PAGED: tl.constexpr, D: tl.constexpr,
           SCALE: tl.constexpr, DRIFT: tl.constexpr):
    h, row = tl.program_id(0), tl.program_id(1)
    dim = tl.arange(0, D)
    flat = h * ROWS + row
    anchor_offset = flat * D + dim
    z = tl.load(LogZ + flat)
    bos_omitted = ~tl.load(Keep + (h * QB + row // 128) * TILES)
    kept = tl.load(Kept + h * UH + row * UR + dim).to(tl.float32)
    if (z != -float("inf")) | bos_omitted:
        q = tl.load(Q + h * QH + row * QR + dim).to(tl.float32)
        if DRIFT:
            q0 = tl.load(Anchor + anchor_offset).to(tl.float32)
            key = tl.load(MeanK + anchor_offset).to(tl.float32)
            z += SCALE * tl.sum((q - q0) * key, 0)
        mean = tl.load(MeanV + anchor_offset).to(tl.float32)
        if bos_omitted:
            page = tl.load(Table) if PAGED else 0
            hk = h // GROUP
            k0 = tl.load(K + page * KP + hk * KH + dim).to(tl.float32)
            v0 = tl.load(V + page * VP + hk * VH + dim).to(tl.float32)
            bos = SCALE * tl.sum(q * k0, 0)
            fraction = tl.sigmoid(bos - z)
            mean = mean + fraction * (v0 - mean)
            z = tl.maximum(z, bos) + tl.log(1. + tl.exp(-tl.abs(z - bos)))
        kept_z = tl.load(LSE + h * ZH + row * ZR)
        kept += tl.sigmoid(z - kept_z) * (mean - kept)
    tl.store(Out + anchor_offset, kept)


def fused_drift_bos_merge(q, cache, keep, kept, kept_lse, scale, workspace, *, drift=True):
    """Join the tail and exact natural-log FA4 partitions in one GPU launch."""
    heads, rows, dim = q.shape
    kp, _, kh = cache.strides(cache.key)
    vp, _, vh = cache.strides(cache.value)
    _merge[(heads, rows)](
        q, workspace.anchor, workspace.mean_k, workspace.mean_v, workspace.log_z,
        cache.key, cache.value, cache.page_table, keep, kept, kept_lse, workspace.output,
        rows, heads // cache.heads, _tile_count(rows, Q_TILE), keep.shape[-1],
        *q.stride()[:2], kh, kp, vh, vp, *kept.stride()[:2], *kept_lse.stride(),
        cache.page_table is not None, dim, scale, drift)
    return workspace.output
