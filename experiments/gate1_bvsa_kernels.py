"""Bounded BF16 QK and PV on shortlisted native KV64 tiles."""
import math

import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice


@tr.jit
def _omission(Q, K, V, O, IDS, LOG_MASS, LOG_TOTAL, OUT, ORDINARY, PAGE_TABLE,
              LENGTH, TILES, CANDIDATES, SCALE: tl.constexpr,
              NQ: tl.constexpr, D: tl.constexpr, QH: tl.constexpr, GQA: tl.constexpr,
              QB: tl.constexpr, STAT_ROWS: tl.constexpr, PAGE_SIZE: tl.constexpr,
              QS: tl.constexpr, OS: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
              ROWS: tl.constexpr, PARTS: tl.constexpr,
              RELATIVE: tl.constexpr, WITH_ORDINARY: tl.constexpr):
    unit, rank, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    head = unit // QB
    kv = head // GQA
    row = part * ROWS + tl.arange(0, ROWS)
    qr = unit % QB * 128 + row
    d = tl.arange(0, D)
    tile = tl.load(IDS + unit * CANDIDATES + rank)
    pos = tile * 64 + tl.arange(0, 64)
    valid_k = pos < LENGTH
    q = tl.load(Q + qr[:, None] * QS[0] + head * QS[1] + d[None, :],
                (qr < NQ)[:, None], 0)
    if PAGE_SIZE:
        page = tl.load(PAGE_TABLE + pos // PAGE_SIZE, valid_k, 0)
        ko = page * KS[0] + kv * KS[1] + pos % PAGE_SIZE * KS[2]
        vo = page * VS[0] + kv * VS[1] + pos % PAGE_SIZE * VS[2]
    else:
        ko = pos * KS[0] + kv * KS[1]
        vo = pos * VS[0] + kv * VS[1]
    k = tl.load(K + ko[None, :] + d[:, None], valid_k[None, :], 0)
    v = tl.load(V + vo[:, None] + d[None, :], valid_k[:, None], 0)
    logits = tl.where(valid_k[None, :], tl.dot(q, k) * SCALE, -float("inf"))
    weight = tl.exp(logits - tl.max(logits, 1)[:, None])
    probability = weight / tl.sum(weight, 1)[:, None]
    mu = tl.dot(probability.to(tl.bfloat16), v).to(tl.bfloat16).to(tl.float32)
    ref = tl.load(O + qr[:, None] * OS[0] + head * OS[1] + d[None, :],
                  (qr < NQ)[:, None], 0).to(tl.float32)
    mass = tl.load(LOG_MASS + (unit * TILES + tile) * STAT_ROWS + row,
                   row < STAT_ROWS, -float("inf"))
    total = tl.load(LOG_TOTAL + unit * STAT_ROWS + row, row < STAT_ROWS, 0)
    delta = mu - ref
    log_p = mass - total
    impact = tl.exp(log_p) * tl.sqrt(tl.sum(delta * delta, 1))
    out = (unit * CANDIDATES + rank) * PARTS + part
    if WITH_ORDINARY:
        ordinary = tl.max(tl.where(qr < NQ, impact, 0), 0)
        tl.store(ORDINARY + out, ordinary)
    if RELATIVE:
        remaining = tl.maximum(-libdevice.expm1(log_p), 1.0e-6)
        ref_norm = tl.maximum(tl.sqrt(tl.sum(ref * ref, 1)), 1.0e-6)
        impact = impact / remaining / ref_norm
    score = tl.max(tl.where(qr < NQ, impact, 0), 0)
    tl.store(OUT + out, score)


def shortlist_omission(q, k, v, reference, candidates, log_mass, log_total, scale, *,
                       page_table=None, length=None, relative=False, with_ordinary=False):
    """Score only candidate tiles, reading pages through the native table."""
    nq, heads, dim = q.shape
    qb = math.ceil(nq / 128)
    page_size = k.shape[2] if page_table is not None else 0
    if page_table is None:
        length = k.shape[0]
    units, count = candidates.shape
    if (units != qb * heads or q.dtype != torch.bfloat16 or
            k.dtype != q.dtype or v.dtype != q.dtype or reference.shape != q.shape or
            any(x.stride(-1) != 1 for x in (q, k, v, reference))):
        raise ValueError("Unsupported shortlist layout")
    rows = 16 if dim == 512 else 32
    parts = math.ceil(min(nq, 128) / rows)
    partial = torch.empty((units, count, parts), dtype=torch.float32, device=q.device)
    ordinary = torch.empty_like(partial) if with_ordinary else partial
    _omission[(units, count, parts)](
        q, k, v, reference, candidates, log_mass, log_total, partial, ordinary,
        k if page_table is None else page_table,
        length, log_mass.shape[1], count, scale, nq, dim, heads, heads // k.shape[1],
        qb, log_mass.shape[2], page_size, q.stride(), reference.stride(), k.stride(), v.stride(),
        rows, parts, relative, with_ordinary, num_warps=8 if dim == 512 else 4, num_stages=1,
    )
    def finish(values):
        return values.amax(-1) if parts > 1 else values.squeeze(-1)

    return (finish(partial), finish(ordinary)) if with_ordinary else finish(partial)
