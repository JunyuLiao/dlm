"""Exact BF16 QK discovery for DiffusionGemma's paged D512 GQA layers."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["L", "TILES"])
def _discover(Q, K, Table, LM, N: tl.constexpr, L, TILES, QB: tl.constexpr,
              GROUP: tl.constexpr, PS: tl.constexpr, SCALE: tl.constexpr,
              QS0: tl.constexpr, QS1: tl.constexpr, KS0: tl.constexpr,
              KS1: tl.constexpr, KS2: tl.constexpr, KS3: tl.constexpr,
              R: tl.constexpr, BD: tl.constexpr):
    kv_head = tl.program_id(0)
    tile = tl.program_id(1)
    query_tile = tl.program_id(2) // (128 // R)
    subblock = tl.program_id(2) % (128 // R)
    grouped_row = tl.arange(0, GROUP * R)
    row = subblock * R + grouped_row % R
    query_row = query_tile * 128 + row
    head = kv_head * GROUP + grouped_row // R
    key_row = tile * 64 + tl.arange(0, 64)
    page = tl.load(Table + key_row // PS, key_row < L, 0)
    key_offset = page * KS0 + kv_head * KS1 + (key_row % PS) * KS2
    query_offset = query_row * QS0 + head * QS1
    dim = tl.arange(0, BD)
    dot = tl.full((GROUP * R, 64), 0., tl.float32)
    for chunk in range(512 // BD):
        d = chunk * BD + dim
        q = tl.load(Q + query_offset[:, None] + d[None, :], query_row[:, None] < N, 0.)
        k = tl.load(K + key_offset[None, :] + d[:, None] * KS3, key_row[None, :] < L, 0.)
        dot = tl.dot(q, k, dot)
    scores = tl.where((query_row[:, None] < N) & (key_row[None, :] < L),
                      dot * SCALE, -float("inf"))
    maximum = tl.max(scores, 1)
    shift = tl.where(maximum == -float("inf"), 0., maximum)
    total = tl.sum(libdevice.exp(scores - shift[:, None]), 1)
    lm = tl.where(total > 0, shift + libdevice.log(total), -float("inf"))
    tl.store(LM + ((head * QB + query_tile) * TILES + tile) * 128 + row, lm)


def dg_gqa_exact_discovery(q, cache, page_table, length, scale=1., *, out=None,
                           rows=16, block_d=64, stages=3, warps=4):
    """Return [query head × Q128 block, KV64 tile, 128] FP32 log masses.

    Q is [token, query head, 512]. Cache is native [page, KV head,
    page token, 512 or 1024] with K in the first 512 channels.
    """
    n, heads, dim = q.shape
    kv_heads, page_size = cache.shape[1:3]
    group = heads // kv_heads
    if (dim != 512 or heads != 8 * kv_heads or q.stride(-1) != 1
            or q.dtype != torch.bfloat16 or cache.dtype != q.dtype or n < 1 or length < 1
            or len(page_table) < triton.cdiv(length, page_size) or page_table.stride(0) != 1):
        raise ValueError("Unsupported DiffusionGemma GQA geometry")
    if rows not in (4, 8, 16, 32) or block_d not in (64, 128):
        raise ValueError("Unsupported grouped tile shape")
    qb, tiles = triton.cdiv(n, 128), triton.cdiv(length, 64)
    shape = (heads * qb, tiles, 128)
    if out is None:
        out = torch.empty(shape, device=q.device, dtype=torch.float32)
    if out.shape != shape or out.dtype != torch.float32 or not out.is_contiguous():
        raise ValueError("Invalid log-mass output buffer")
    _discover[(kv_heads, tiles, qb * (128 // rows))](
        q, cache, page_table, out, n, length, tiles, qb, group, page_size, scale,
        *q.stride()[:2], *cache.stride(), rows, block_d, num_warps=warps, num_stages=stages)
    return out
