"""Gate 1.7 production kernels for static-tail sparse attention on Q128 x KV64 maps.

Changes relative to the frozen Gate 1.5B/1.6 sources (which stay untouched):

* Static tail only. There is no ``drift`` switch and no ``anchor``/``mean_k``
  buffer. The refresh query is passed to ``torch.bmm`` as a zero-copy grouped
  view when its layout allows it. Otherwise it is staged once into a single
  transient buffer that is reused by every layer.
* Every geometry that changes from request to request (first tile, length,
  tile count, rows, mandatory interval, cap, strides) is a runtime argument
  with ``do_not_specialize``. Only fixed head/tile block sizes and model
  constants are ``tl.constexpr``. Block sizes that depend on the tile count or
  cap are rounded up to powers of two, so a new length compiles only when it
  crosses a power-of-two bucket.
* Commit-time metadata also caches three FP32 value-dispersion scalars per
  (KV head, tile): the centroid norm, the RMS dispersion and the maximum
  radius, plus an optional diagonal key variance. These come from the same
  single read of the committed K/V that produces the centroids, and they
  exclude logical BOS token 0.
* Tail modes: ``jensen`` (mean-key logit, Wave-JTC), ``exact_lse`` (exact
  omitted tile log-masses from discovery), ``estra_var`` (variance-corrected
  mean-key logit, clamped to the exact tile log-mass), ``none`` (BOS-0 only)
  and ``flashblock`` (exact omitted residual from raw K/V, an oracle).
* Zero-calibration exact-budget selection (``budget_select``) and
  compensability scores for the Gate 1.7 exploration.

All public functions have a CPU path that mirrors the Triton path; tests use
it as the reference.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from experiments.gate1_5b_jdtc_kernels import KVCache  # noqa: F401  frozen container, read-only

KV_TILE = 64
Q_TILE = 128
TAIL_MODES = ("jensen", "exact_lse", "estra_var", "none", "flashblock")
_MODE_ID = {"jensen": 0, "exact_lse": 1, "estra_var": 2}


def tile_count(length, width=KV_TILE):
    return (length + width - 1) // width


def _pow2(x):
    return triton.next_power_of_2(max(int(x), 1))


# --------------------------------------------------------------------------
# Commit-time tile metadata
# --------------------------------------------------------------------------

@dataclass
class TileMetadataV2:
    """Per (KV head, tile) centroids, BOS-excluded counts and dispersion scalars."""

    key: torch.Tensor          # [kv, tiles, D] cache dtype
    value: torch.Tensor        # [kv, tiles, D] cache dtype
    count: torch.Tensor        # [tiles] int32
    v_norm: torch.Tensor       # [kv, tiles] fp32, ||v_bar||
    v_std: torch.Tensor        # [kv, tiles] fp32, RMS ||v - v_bar||
    v_rad: torch.Tensor        # [kv, tiles] fp32, max ||v - v_bar||
    k_var: torch.Tensor | None = None  # [kv, tiles, D] fp32 diagonal key variance

    @classmethod
    def allocate(cls, cache, tiles, *, key_variance=False):
        shape = (cache.heads, tiles, cache.dim)
        key = cache.key.new_zeros(shape)
        scalars = dict(device=key.device, dtype=torch.float32)
        return cls(key, torch.zeros_like(key), torch.zeros(tiles, device=key.device, dtype=torch.int32),
                   torch.zeros((cache.heads, tiles), **scalars), torch.zeros((cache.heads, tiles), **scalars),
                   torch.zeros((cache.heads, tiles), **scalars),
                   torch.zeros(shape, **scalars) if key_variance else None)

    def prefix(self, tiles):
        """View of the first ``tiles`` logical tiles. Base pointers are unchanged."""
        return TileMetadataV2(self.key[:, :tiles], self.value[:, :tiles], self.count[:tiles],
                              self.v_norm[:, :tiles], self.v_std[:, :tiles], self.v_rad[:, :tiles],
                              None if self.k_var is None else self.k_var[:, :tiles])


@triton.jit
def _rows_of(PageTable, token, active, PAGE_SIZE: tl.constexpr):
    if PAGE_SIZE:
        page = tl.load(PageTable + token // PAGE_SIZE, active, 0)
        return page, token % PAGE_SIZE
    return tl.full(token.shape, 0, tl.int32), token


@triton.jit(do_not_specialize=["FIRST", "LENGTH", "TILES", "KP", "KT", "KH", "VP", "VT", "VH"])
def _update_tiles_v2(K, V, Table, MeanK, MeanV, Count, VNorm, VStd, VRad, KVar,
                     FIRST, LENGTH, TILES, KP, KT, KH, VP, VT, VH,
                     D: tl.constexpr, PAGE_SIZE: tl.constexpr, BD: tl.constexpr, KEY_VAR: tl.constexpr):
    tile = FIRST + tl.program_id(0)
    head = tl.program_id(1)
    token = tile * 64 + tl.arange(0, 64)
    active = (token != 0) & (token < LENGTH)
    count = tl.sum(active.to(tl.int32), 0)
    divisor = tl.maximum(count, 1).to(tl.float32)
    page, row = _rows_of(Table, token, active, PAGE_SIZE)
    k_base = page.to(tl.int64) * KP + row.to(tl.int64) * KT + head.to(tl.int64) * KH
    v_base = page.to(tl.int64) * VP + row.to(tl.int64) * VT + head.to(tl.int64) * VH
    deviation = tl.zeros((64,), tl.float32)
    squares = tl.zeros((BD,), tl.float32)
    for chunk in range(D // BD):
        dim = chunk * BD + tl.arange(0, BD)
        k = tl.load(K + k_base[:, None] + dim[None, :], active[:, None], 0).to(tl.float32)
        v = tl.load(V + v_base[:, None] + dim[None, :], active[:, None], 0).to(tl.float32)
        mean_k = tl.sum(k, 0) / divisor
        mean_v = tl.sum(v, 0) / divisor
        target = (head * TILES + tile).to(tl.int64) * D + dim
        tl.store(MeanK + target, mean_k)
        tl.store(MeanV + target, mean_v)
        centered = tl.where(active[:, None], v - mean_v[None, :], 0.)
        deviation += tl.sum(centered * centered, 1)
        squares += mean_v * mean_v
        if KEY_VAR:
            ck = tl.where(active[:, None], k - mean_k[None, :], 0.)
            tl.store(KVar + target, tl.sum(ck * ck, 0) / divisor)
    scalar = head * TILES + tile
    tl.store(VNorm + scalar, tl.sqrt(tl.sum(squares, 0)))
    tl.store(VStd + scalar, tl.sqrt(tl.sum(deviation, 0) / divisor))
    tl.store(VRad + scalar, tl.sqrt(tl.max(tl.where(active, deviation, 0.), 0)))
    if head == 0:
        tl.store(Count + tile, count)


def _gather_tokens(x, cache, tokens):
    """[kv, n, D] rows of flat [kv, L, D] or paged [page, slot, kv, D] storage."""
    if cache.page_table is None:
        return x[:, tokens]
    ps = cache.page_size
    pages = cache.page_table[tokens // ps].long()
    return x[pages, tokens % ps].transpose(0, 1)


def _cpu_update(cache, meta, length, first, stop):
    for tile in range(first, stop):
        tokens = torch.arange(tile * 64, min((tile + 1) * 64, length), device=cache.key.device)
        tokens = tokens[tokens != 0]
        n = len(tokens)
        meta.count[tile] = n
        if n == 0:
            for x in (meta.key, meta.value):
                x[:, tile] = 0
            for x in (meta.v_norm, meta.v_std, meta.v_rad):
                x[:, tile] = 0
            if meta.k_var is not None:
                meta.k_var[:, tile] = 0
            continue
        k = _gather_tokens(cache.key, cache, tokens).float()
        v = _gather_tokens(cache.value, cache, tokens).float()
        mk, mv = k.mean(1), v.mean(1)
        meta.key[:, tile] = mk.to(meta.key.dtype)
        meta.value[:, tile] = mv.to(meta.value.dtype)
        dev = (v - mv[:, None]).square().sum(-1)
        meta.v_norm[:, tile] = mv.norm(dim=-1)
        meta.v_std[:, tile] = dev.mean(1).sqrt()
        meta.v_rad[:, tile] = dev.amax(1).sqrt()
        if meta.k_var is not None:
            meta.k_var[:, tile] = (k - mk[:, None]).square().mean(1)


def update_tile_metadata_v2(cache, meta, *, length, first=0, stop=None):
    """Write committed tiles [first, stop) excluding logical BOS token 0."""
    tiles = meta.count.numel()
    stop = tile_count(length) if stop is None else stop
    if not 0 <= first <= stop <= min(tiles, tile_count(length)):
        raise ValueError("Invalid logical tile update range")
    if first == stop:
        return meta
    if not cache.key.is_cuda:
        _cpu_update(cache, meta, length, first, stop)
        return meta
    dim = cache.dim
    bd = min(64, dim)
    kv = meta.k_var if meta.k_var is not None else meta.v_norm
    _update_tiles_v2[(stop - first, cache.heads)](
        cache.key, cache.value, cache.page_table, meta.key, meta.value, meta.count,
        meta.v_norm, meta.v_std, meta.v_rad, kv, first, length, tiles,
        *cache.strides(cache.key), *cache.strides(cache.value),
        dim, cache.page_size, bd, meta.k_var is not None, num_warps=4)
    return meta


class CommittedV2:
    """Per-layer immutable tile summaries; the extent resets per request."""

    def __init__(self, cache, capacity, *, key_variance=False):
        self.storage = TileMetadataV2.allocate(cache, capacity, key_variance=key_variance)
        self.committed = 0

    def extend(self, cache, length, stop, tiles):
        if self.committed > stop or tiles > len(self.storage.count):
            raise ValueError("Unexpected immutable cache extent")
        update_tile_metadata_v2(cache, self.storage, length=length, first=self.committed, stop=stop)
        self.committed = stop
        return self.storage.prefix(tiles)


# --------------------------------------------------------------------------
# Static omitted tail
# --------------------------------------------------------------------------

@dataclass
class TailWorkspaceV2:
    """Static tail state for one layer's cycle. No anchor, no key centroid."""

    log_z: torch.Tensor     # [H, rows] fp32
    mean_v: torch.Tensor    # [H, rows, D] q dtype
    output: torch.Tensor    # [H, rows, D] q dtype
    logits: torch.Tensor    # [kv, G*rows, tiles] fp32 (raw q.k_bar, unscaled)
    weights: torch.Tensor   # [kv, G*rows, tiles] bf16

    @classmethod
    def allocate(cls, q, kv_heads, tiles):
        heads, rows, dim = q.shape
        logits = torch.empty((kv_heads, heads // kv_heads * rows, tiles), device=q.device, dtype=torch.float32)
        mean_v = torch.empty((heads, rows, dim), device=q.device, dtype=q.dtype)
        return cls(torch.empty((heads, rows), device=q.device, dtype=torch.float32), mean_v,
                   torch.empty_like(mean_v), logits, torch.empty_like(logits, dtype=torch.bfloat16))


class Staging:
    """One transient query buffer shared by all layers, used only when needed."""

    def __init__(self):
        self.buffer = None
        self.staged_calls = 0
        self.view_calls = 0

    def grouped(self, q, kv_heads):
        heads, rows, dim = q.shape
        if q.is_contiguous():
            self.view_calls += 1
            return q.view(kv_heads, -1, dim)
        if self.buffer is None or self.buffer.numel() < q.numel() or self.buffer.dtype != q.dtype:
            self.buffer = torch.empty(q.numel(), device=q.device, dtype=q.dtype)
        staged = self.buffer[:q.numel()].view(q.shape)
        staged.copy_(q)
        self.staged_calls += 1
        return staged.view(kv_heads, -1, dim)


def _matmul_f32(a, b, out=None):
    if a.is_cuda:
        return torch.bmm(a, b, out_dtype=torch.float32, out=out)
    result = torch.bmm(a.float(), b.float())
    if out is not None:
        out.copy_(result)
        return out
    return result


def tile0_nobos_log_mass(grouped_q, cache, scale, length):
    """log sum_{tau=1..63} exp(s q.k_tau) per [H, rows] (tile 0 without BOS)."""
    kv = grouped_q.shape[0]
    stop = min(64, length)
    if stop <= 1:
        return grouped_q.new_full((grouped_q.shape[1] * kv,), -math.inf, dtype=torch.float32)
    tokens = torch.arange(1, stop, device=grouped_q.device)
    k0 = _gather_tokens(cache.key, cache, tokens)
    logits = _matmul_f32(grouped_q, k0.transpose(1, 2).to(grouped_q.dtype)) * scale
    return logits.logsumexp(-1).reshape(-1)


@triton.jit(do_not_specialize=["ROWS", "QB", "TILES", "SCALE"])
def _tail_weights(Logits, VarLogits, LM, L0, Keep, Count, Weights, LogZ, ROWS, QB, TILES, SCALE,
                  R: tl.constexpr, MODE: tl.constexpr, BJ: tl.constexpr):
    flat = tl.program_id(0)
    head = flat // ROWS
    row = flat % ROWS
    unit = head * QB + row // 128
    tile = tl.arange(0, BJ)
    valid = tile < TILES
    count = tl.load(Count + tile, valid, 0)
    keep = tl.load(Keep + unit * TILES + tile, valid, 1).to(tl.int1)
    omitted = (count > 0) & (keep == 0) & valid
    if MODE == 0:
        x = tl.load(Logits + flat.to(tl.int64) * TILES + tile, omitted, 0.) * SCALE + tl.log(count.to(tl.float32))
    else:
        lm = tl.load(LM + (unit * TILES + tile).to(tl.int64) * R + row % 128, omitted, 0.)
        lm = tl.where(tile == 0, tl.load(L0 + flat), lm)
        if MODE == 1:
            x = lm
        else:
            a = tl.load(Logits + flat.to(tl.int64) * TILES + tile, omitted, 0.) * SCALE + tl.log(count.to(tl.float32))
            var = tl.load(VarLogits + flat.to(tl.int64) * TILES + tile, omitted, 0.)
            x = tl.minimum(a + 0.5 * SCALE * SCALE * var, lm)
    x = tl.where(omitted, x, -float("inf"))
    maximum = tl.max(x, 0)
    shift = tl.where(maximum == -float("inf"), 0., maximum)
    w = tl.exp(x - shift)
    total = tl.sum(w, 0)
    tl.store(LogZ + flat, tl.where(total > 0, shift + tl.log(total), -float("inf")))
    tl.store(Weights + flat.to(tl.int64) * TILES + tile, w / tl.where(total == 0., 1., total), valid)


def unit_rows(per_unit, heads, rows):
    """[H*QB, ...] per-unit tensor -> [H, rows, ...] per row."""
    qb = tile_count(rows, Q_TILE)
    x = per_unit.reshape(heads, qb, *per_unit.shape[1:])
    return x.repeat_interleave(Q_TILE, 1)[:, :rows]


def _cpu_tail_weights(logits, var_logits, log_mass, l0, keep, count, scale, heads, rows, mode):
    kv, grows, tiles = logits.shape
    omitted = unit_rows(~keep, heads, rows) & (count > 0)          # [H, rows, T]
    if mode == "jensen":
        x = logits.view(heads, rows, tiles) * scale + count.float().log()
    else:
        lm = per_row_log_mass(log_mass, heads, rows).clone()
        lm[..., 0] = l0.view(heads, rows)
        if mode == "exact_lse":
            x = lm
        else:
            a = logits.view(heads, rows, tiles) * scale + count.float().log()
            x = torch.minimum(a + 0.5 * scale * scale * var_logits.view(heads, rows, tiles), lm)
    x = x.masked_fill(~omitted, -math.inf)
    z = x.logsumexp(-1)
    w = torch.where(torch.isfinite(z)[..., None], (x - z.nan_to_num(neginf=0.)[..., None]).exp(),
                    torch.zeros_like(x))
    return z, w.view(kv, grows, tiles)


def per_row_log_mass(log_mass, heads, rows):
    """[H*QB, T, R] discovery log-masses -> [H, rows, T]."""
    units, tiles, r = log_mass.shape
    qb = units // heads
    x = log_mass.view(heads, qb, tiles, r).transpose(-1, -2).reshape(heads, qb * r, tiles)
    return x[:, :rows]


def tail_summary_v2(q, metadata, keep, scale, workspace, staging, *, mode="jensen", log_mass=None,
                    l0=None, logits_ready=False):
    """Static refresh-time omitted-tail summary.

    ``q`` is [H, rows, D] at refresh, ``keep`` the [H*QB, T] support map.
    ``exact_lse``/``estra_var`` also need the discovery log-masses
    ``[H*QB, T, R]`` and the BOS-free tile-0 log-mass ``l0`` ([H*rows]).
    Pass ``logits_ready=True`` if ``workspace.logits`` already holds q.k_bar
    for this refresh (selection may have computed it).
    """
    if mode not in _MODE_ID:
        raise ValueError(f"Unsupported static tail mode {mode}")
    heads, rows, dim = q.shape
    kv_heads, tiles, _ = metadata.key.shape
    qb = tile_count(rows, Q_TILE)
    if keep.shape != (heads * qb, tiles):
        raise ValueError("Keep map must be [query head x Q128 tile, KV64 tile]")
    needs_exact = mode != "jensen"
    if needs_exact and (log_mass is None or l0 is None):
        raise ValueError("Exact-LSE and variance-corrected tails need discovery log masses")
    grouped = None
    if mode != "exact_lse" and not logits_ready:
        grouped = staging.grouped(q, kv_heads)
        _matmul_f32(grouped, metadata.key.transpose(1, 2), out=workspace.logits)
    var_logits = None
    if mode == "estra_var":
        if metadata.k_var is None:
            raise ValueError("Variance-corrected tail needs cached diagonal key variance")
        grouped = staging.grouped(q, kv_heads) if grouped is None else grouped
        var_logits = torch.bmm(grouped.float().square(), metadata.k_var.transpose(1, 2))
    if not q.is_cuda:
        z, w = _cpu_tail_weights(workspace.logits, var_logits, log_mass, l0, keep, metadata.count, scale,
                                 heads, rows, mode)
        workspace.log_z.copy_(z)
        workspace.weights.copy_(w)
    else:
        dummy = workspace.logits
        r = 1 if log_mass is None else log_mass.shape[-1]
        _tail_weights[(heads * rows,)](
            workspace.logits, dummy if var_logits is None else var_logits,
            dummy if log_mass is None else log_mass, workspace.log_z if l0 is None else l0,
            keep, metadata.count, workspace.weights, workspace.log_z, rows, qb, tiles, float(scale),
            r, _MODE_ID[mode], _pow2(tiles), num_warps=4)
    out = workspace.mean_v.view(kv_heads, -1, dim)
    if q.is_cuda:
        torch.bmm(workspace.weights, metadata.value, out=out)
    else:
        out.copy_(torch.bmm(workspace.weights.float(), metadata.value.float()).to(out.dtype))
    return workspace


def exact_omitted_residual(q, cache, keep, scale, length, workspace, *, chunk_tiles=128):
    """FlashBlock-style exact static residual over omitted non-BOS tokens (oracle).

    Reads every omitted raw K/V token once at refresh and writes the exact
    omitted log-normalizer and conditional output into the workspace.
    """
    heads, rows, dim = q.shape
    kv = cache.heads
    group = heads // kv
    tiles = keep.shape[1]
    omitted = unit_rows(~keep, heads, rows)                    # [H, rows, T]
    qg = q.float().reshape(kv, group, rows, dim).reshape(kv, group * rows, dim)
    z = torch.full((heads, rows), -math.inf, device=q.device)
    out = torch.zeros((heads, rows, dim), device=q.device)
    for t0 in range(0, tiles, chunk_tiles):
        t1 = min(tiles, t0 + chunk_tiles)
        tokens = torch.arange(t0 * 64, min(t1 * 64, length), device=q.device)
        if not omitted[..., t0:t1].any():
            continue
        k = _gather_tokens(cache.key, cache, tokens).float()
        v = _gather_tokens(cache.value, cache, tokens).float()
        x = torch.bmm(qg, k.transpose(1, 2)) * scale        # [kv, G*rows, n]
        mask = omitted[..., t0:t1].repeat_interleave(64, -1)[..., :len(tokens)]
        mask = mask & (tokens != 0)
        x = x.view(heads, rows, -1).masked_fill(~mask, -math.inf)
        cz = x.logsumexp(-1)
        live = torch.isfinite(cz)
        p = torch.where(live[..., None], (x - cz.nan_to_num(neginf=0.)[..., None]).exp(), torch.zeros_like(x))
        cu = torch.bmm(p.view(kv, group * rows, -1), v).view(heads, rows, dim)
        nz = torch.logaddexp(z, cz)
        a = torch.where(torch.isfinite(nz), (z - nz.nan_to_num(neginf=0.)).exp(), torch.zeros_like(z))
        b = torch.where(torch.isfinite(nz), (cz - nz.nan_to_num(neginf=0.)).exp(), torch.zeros_like(z))
        out = a[..., None] * out + b[..., None] * cu
        z = nz
    workspace.log_z.copy_(z)
    workspace.mean_v.copy_(out.to(workspace.mean_v.dtype))
    return workspace


def no_tail(workspace):
    workspace.log_z.fill_(-math.inf)
    return workspace


# --------------------------------------------------------------------------
# Exact-LSE merge with zero-copy BOS-0 fold
# --------------------------------------------------------------------------

@triton.jit(do_not_specialize=["ROWS", "QB", "TILES", "QH", "QR", "KH", "KP", "VH", "VP",
                               "UH", "UR", "ZH", "ZR", "SCALE"])
def _merge_v2(Q, MeanV, LogZ, K, V, Table, Keep, Kept, LSE, Out, ROWS, QB, TILES,
              QH, QR, KH, KP, VH, VP, UH, UR, ZH, ZR, SCALE,
              GROUP: tl.constexpr, PAGED: tl.constexpr, D: tl.constexpr, TAIL: tl.constexpr):
    h, row = tl.program_id(0), tl.program_id(1)
    dim = tl.arange(0, D)
    flat = h * ROWS + row
    offset = flat.to(tl.int64) * D + dim
    if TAIL:
        z = tl.load(LogZ + flat)
    else:
        z = tl.full([], float("-inf"), tl.float32)
    bos_omitted = tl.load(Keep + (h * QB + row // 128) * TILES).to(tl.int1) == 0
    kept = tl.load(Kept + h * UH + row * UR + dim).to(tl.float32)
    if (z != -float("inf")) | bos_omitted:
        if TAIL:
            mean = tl.load(MeanV + offset).to(tl.float32)
        else:
            mean = tl.zeros((D,), tl.float32)
        if bos_omitted:
            q = tl.load(Q + h * QH + row * QR + dim).to(tl.float32)
            page = tl.load(Table).to(tl.int64) if PAGED else 0
            hk = h // GROUP
            k0 = tl.load(K + page * KP + hk * KH + dim).to(tl.float32)
            v0 = tl.load(V + page * VP + hk * VH + dim).to(tl.float32)
            bos = SCALE * tl.sum(q * k0, 0)
            mean = mean + tl.sigmoid(bos - z) * (v0 - mean)
            z = tl.maximum(z, bos) + tl.log(1. + tl.exp(-tl.abs(z - bos)))
        kept_z = tl.load(LSE + h * ZH + row * ZR)
        kept += tl.sigmoid(z - kept_z) * (mean - kept)
    tl.store(Out + offset, kept)


def _cpu_merge(q, cache, keep, kept, kept_lse, scale, workspace, tail):
    heads, rows, dim = q.shape
    group = heads // cache.heads
    z = workspace.log_z.clone() if tail else torch.full((heads, rows), -math.inf)
    mean = workspace.mean_v.float() if tail else torch.zeros((heads, rows, dim))
    bos_omitted = unit_rows(~keep[:, 0], heads, rows)
    k0 = _gather_tokens(cache.key, cache, torch.tensor([0]))[:, 0].float().repeat_interleave(group, 0)
    v0 = _gather_tokens(cache.value, cache, torch.tensor([0]))[:, 0].float().repeat_interleave(group, 0)
    bos = scale * (q.float() * k0[:, None]).sum(-1)
    folded_mean = mean + torch.sigmoid(bos - z)[..., None] * (v0[:, None] - mean)
    folded_z = torch.logaddexp(z, bos)
    mean = torch.where(bos_omitted[..., None], folded_mean, mean)
    z = torch.where(bos_omitted, folded_z, z)
    active = torch.isfinite(z)
    k = kept.float()
    alpha = torch.sigmoid(z - kept_lse.float())
    merged = torch.where(active[..., None], k + alpha[..., None] * (mean - k), k)
    workspace.output.copy_(merged.to(workspace.output.dtype))
    return workspace.output


def bos_merge_v2(q, cache, keep, kept, kept_lse, scale, workspace, *, tail=True):
    """Fold the static tail and the exact BOS-0 logit into the kept FA4 partition."""
    heads, rows, dim = q.shape
    if not q.is_cuda:
        return _cpu_merge(q, cache, keep, kept, kept_lse, scale, workspace, tail)
    kp, _, kh = cache.strides(cache.key)
    vp, _, vh = cache.strides(cache.value)
    table = cache.page_table if cache.page_table is not None else workspace.log_z
    _merge_v2[(heads, rows)](
        q, workspace.mean_v, workspace.log_z, cache.key, cache.value, table, keep, kept, kept_lse,
        workspace.output, rows, tile_count(rows, Q_TILE), keep.shape[-1], *q.stride()[:2],
        kh, kp, vh, vp, *kept.stride()[:2], *kept_lse.stride(), float(scale),
        heads // cache.heads, cache.page_table is not None, dim, tail, num_warps=4)
    return workspace.output


# --------------------------------------------------------------------------
# Wave-clipped selection without geometry specialization
# --------------------------------------------------------------------------

@dataclass
class WaveWorkspaceV2:
    total: torch.Tensor
    mandatory_mass: torch.Tensor
    scores: torch.Tensor
    top_scores: torch.Tensor
    indices: torch.Tensor
    row_counts: torch.Tensor
    keep: torch.Tensor

    @classmethod
    def allocate(cls, log_mass, cap):
        units, tiles, rows = log_mass.shape
        d = log_mass.device
        total = torch.empty((units, rows), dtype=torch.float32, device=d)
        return cls(total, torch.empty_like(total), torch.empty((units, tiles), dtype=torch.int64, device=d),
                   torch.empty((units, cap), dtype=torch.int64, device=d),
                   torch.empty((units, cap), dtype=torch.int64, device=d),
                   torch.empty((units, rows), dtype=torch.int32, device=d),
                   torch.empty((units, tiles), dtype=torch.bool, device=d))


@triton.jit(do_not_specialize=["T", "R", "M0", "M1"])
def _normalize_v2(LM, Total, Mandatory, T, R, M0, M1, BT: tl.constexpr, BR: tl.constexpr):
    unit = tl.program_id(0)
    tile = tl.arange(0, BT)
    row = tl.program_id(1) * BR + tl.arange(0, BR)
    lm = tl.load(LM + (unit * T + tile[:, None]).to(tl.int64) * R + row[None, :],
                 (tile[:, None] < T) & (row[None, :] < R), -float("inf"))
    maximum = tl.max(lm, 0)
    shift = tl.where(maximum == -float("inf"), 0., maximum)
    w = tl.exp(lm - shift[None, :])
    total = tl.sum(w, 0)
    mandatory = tl.sum(tl.where((tile[:, None] >= M0) & (tile[:, None] < M1), w, 0.), 0)
    tl.store(Total + unit * R + row, shift + tl.log(total), row < R)
    tl.store(Mandatory + unit * R + row, tl.where(total > 0, mandatory / total, 1.), row < R)


@triton.jit(do_not_specialize=["T", "R", "M0", "M1"])
def _rank_v2(LM, Total, Scores, T, R, M0, M1, BT: tl.constexpr, BR: tl.constexpr):
    unit = tl.program_id(0)
    tile = tl.program_id(1) * BT + tl.arange(0, BT)
    row = tl.arange(0, BR)
    total = tl.load(Total + unit * R + row, row < R, -float("inf"))
    shift = tl.where(total == -float("inf"), 0., total)
    lm = tl.load(LM + (unit * T + tile[:, None]).to(tl.int64) * R + row[None, :],
                 (tile[:, None] < T) & (row[None, :] < R), -float("inf"))
    score = tl.max(tl.exp(lm - shift[None, :]), 1)
    order = (score.to(tl.int32, bitcast=True).to(tl.int64) << 32) | (T - 1 - tile).to(tl.int64)
    tl.store(Scores + unit * T + tile, tl.where((tile >= M0) & (tile < M1), -1, order), tile < T)


@triton.jit(do_not_specialize=["T", "R", "CAP", "Target"])
def _prefix_v2(LM, Total, Mandatory, Ids, Counts, Target, T, R, CAP, BC: tl.constexpr, BR: tl.constexpr):
    unit = tl.program_id(0)
    rank = tl.arange(0, BC)
    row = tl.program_id(1) * BR + tl.arange(0, BR)
    tile = tl.load(Ids + unit * CAP + rank, rank < CAP, 0)
    total = tl.load(Total + unit * R + row, row < R, -float("inf"))
    total = tl.where(total == -float("inf"), 0., total)
    mandatory = tl.load(Mandatory + unit * R + row, row < R, 1.)
    lm = tl.load(LM + (unit * T + tile[:, None]).to(tl.int64) * R + row[None, :],
                 (rank[:, None] < CAP) & (row[None, :] < R), -float("inf"))
    retained = tl.cumsum(tl.exp(lm - total[None, :]), 0) + mandatory[None, :]
    below = tl.sum(((rank[:, None] < CAP) & (retained < Target)).to(tl.int32), 0)
    count = tl.where(mandatory >= Target, 0, tl.minimum(below + 1, CAP))
    tl.store(Counts + unit * R + row, count, row < R)


@triton.jit(do_not_specialize=["T", "M0", "M1"])
def _init_v2(Keep, T, M0, M1, BT: tl.constexpr):
    unit = tl.program_id(0)
    tile = tl.program_id(1) * BT + tl.arange(0, BT)
    tl.store(Keep + unit * T + tile, (tile >= M0) & (tile < M1), tile < T)


@triton.jit(do_not_specialize=["T", "R", "CAP"])
def _scatter_v2(Ids, Counts, Keep, T, R, CAP, BR: tl.constexpr, BC: tl.constexpr):
    unit = tl.program_id(0)
    row = tl.arange(0, BR)
    count = tl.max(tl.load(Counts + unit * R + row, row < R, 0), 0)
    rank = tl.arange(0, BC)
    active = (rank < CAP) & (rank < count)
    tile = tl.load(Ids + unit * CAP + rank, active, 0)
    tl.store(Keep + unit * T + tile, True, active)


def _order_keys(scores, tiles):
    """Monotone int64 keys: nonnegative float bits, ties broken by lower tile index."""
    key = scores.contiguous().view(torch.int32).to(torch.int64) << 32
    return key | torch.arange(tiles - 1, -1, -1, device=scores.device)


def cpu_wave_select(log_mass, mandatory, eps, cap):
    units, tiles, rows = log_mass.shape
    keep = torch.zeros((units, tiles), dtype=torch.bool, device=log_mass.device)
    keep[:, mandatory.start:mandatory.stop] = True
    if cap == 0:
        return keep
    total = log_mass.logsumexp(1, keepdim=True)
    live = total.isfinite()
    probs = (log_mass - total.masked_fill(~live, 0)).exp()
    mandatory_mass = probs[:, mandatory.start:mandatory.stop].sum(1)
    order = _order_keys(probs.amax(-1), tiles)
    order.masked_fill_(keep, -1)
    ids = order.topk(cap, dim=1).indices
    picked = probs.gather(1, ids[..., None].expand(-1, -1, rows))
    below = ((picked.cumsum(1) + mandatory_mass[:, None] < 1 - eps) & live)
    needs = torch.where((mandatory_mass < 1 - eps) & live.squeeze(1), below.sum(1) + 1, 0)
    keep.scatter_(1, ids, torch.arange(cap, device=log_mass.device) < needs.amax(-1, keepdim=True))
    return keep


def wave_select_v2(log_mass, mandatory, eps, k_max, *, workspace=None):
    """Frozen Wave-JTC selection rule with runtime geometry (no per-length JIT)."""
    units, tiles, rows = log_mass.shape
    if (not isinstance(mandatory, range) or mandatory.step != 1
            or not 0 <= mandatory.start < mandatory.stop <= tiles):
        raise ValueError("Expected a nonempty contiguous mandatory tile interval")
    if not 0 <= eps <= 1 or k_max < 0:
        raise ValueError("Expected epsilon in [0, 1] and a nonnegative cap")
    if not log_mass.is_contiguous() or log_mass.dtype != torch.float32:
        raise ValueError("Expected contiguous FP32 log masses")
    cap = min(k_max, tiles - len(mandatory))
    if not log_mass.is_cuda:
        return cpu_wave_select(log_mass, mandatory, eps, cap)
    work = workspace if workspace is not None else WaveWorkspaceV2.allocate(log_mass, cap)
    if work.indices.shape != (units, cap) or work.keep.shape != (units, tiles):
        raise ValueError("Workspace does not match the log-mass geometry and cap")
    m0, m1 = mandatory.start, mandatory.stop
    _init_v2[(units, triton.cdiv(tiles, 256))](work.keep, tiles, m0, m1, 256)
    if cap:
        _normalize_v2[(units, triton.cdiv(rows, 4))](
            log_mass, work.total, work.mandatory_mass, tiles, rows, m0, m1, _pow2(tiles), 4)
        _rank_v2[(units, triton.cdiv(tiles, 16))](
            log_mass, work.total, work.scores, tiles, rows, m0, m1, 16, _pow2(rows))
        torch.topk(work.scores, cap, dim=1, sorted=True, out=(work.top_scores, work.indices))
        _prefix_v2[(units, triton.cdiv(rows, 4))](
            log_mass, work.total, work.mandatory_mass, work.indices, work.row_counts,
            float(1 - eps), tiles, rows, cap, _pow2(cap), 4)
        _scatter_v2[(units,)](work.indices, work.row_counts, work.keep, tiles, rows, cap, _pow2(rows), _pow2(cap))
    return work.keep


# --------------------------------------------------------------------------
# Zero-calibration exact-budget selection and scores (Gate 1.7 exploration)
# --------------------------------------------------------------------------

def budget_select(scores, mandatory, total, cap):
    """Keep the global top-``total`` optional (unit, tile) pairs, at most ``cap`` per unit.

    ``scores`` is [units, tiles], nonnegative. Ties break by lower tile index,
    then lower unit index, so the result is deterministic and has exactly
    ``total`` optional tiles whenever ``total <= units * min(cap, optional)``.
    """
    units, tiles = scores.shape
    optional = tiles - len(mandatory)
    keep = torch.zeros((units, tiles), dtype=torch.bool, device=scores.device)
    keep[:, mandatory.start:mandatory.stop] = True
    cap = min(cap, optional)
    total = min(total, units * cap)
    if total <= 0 or cap <= 0:
        return keep
    # nan -> 0 and -0.0 + 0.0 == +0.0 keep every key nonnegative and monotone.
    canonical = scores.float().nan_to_num(0., 0., 0.).clamp_min(0) + 0.
    bits = canonical.contiguous().view(torch.int32).to(torch.int64) << 32
    tie = (torch.arange(tiles - 1, -1, -1, device=scores.device)[None, :] * units
           + torch.arange(units - 1, -1, -1, device=scores.device)[:, None])
    key = (bits | tie).masked_fill(keep, -1)
    values, ids = key.topk(cap, dim=1, sorted=True)
    chosen = torch.zeros(units * cap, dtype=torch.bool, device=scores.device)
    chosen[values.flatten().topk(total, sorted=False).indices] = True
    keep.scatter_(1, ids, chosen.view(units, cap) | keep.gather(1, ids))
    return keep


def row_probabilities(log_mass, l0=None, heads=None, rows=None):
    """[H*QB, T, R] per-row tile probabilities. With ``l0``, tile 0 excludes BOS."""
    total = log_mass.logsumexp(1, keepdim=True)
    live = torch.isfinite(total)
    lm = log_mass
    if l0 is not None:
        lm = log_mass.clone()
        lm[:, 0] = unit_layout(l0.view(heads, rows, 1), heads, rows, log_mass.shape[-1])[:, 0]
    return torch.where(live, (lm - total.masked_fill(~live, 0)).exp(), torch.zeros_like(lm))


def unit_layout(x, heads, rows, r):
    """[H, rows, T] -> [H*QB, T, R] (padding rows filled with -inf)."""
    t = x.shape[-1]
    qb = tile_count(rows, Q_TILE)
    width = qb * r if qb > 1 else r
    x = F.pad(x, (0, 0, 0, width - rows), value=-math.inf)
    return x.view(heads, qb, r, t).transpose(-1, -2).reshape(heads * qb, t, r)


def clamped_gamma(a, lm):
    """gamma = min(1, exp(a - l)): finite-precision Jensen damping ratio in (0, 1]."""
    g = (a - lm).clamp_max(0).exp()
    return torch.where(torch.isfinite(lm), g, torch.zeros_like(g))


def compensability_errors(kind, probs, gamma, *, v_norm=None, v_rad=None, v_std=None, distance=None):
    """Per-row omission error proxies e_ij from the exact merged-output identity.

    probs, gamma, distance: [units, T, R]; v_*: [units, T] broadcast per unit.
    kind: ``mass`` (p), ``a0`` (p(1-g)), ``a1`` (value-radius bound) or ``a2``
    (directional distance + RMS dispersion).
    """
    if kind == "mass":
        return probs
    if kind == "a0":
        return probs * (1 - gamma)
    log_inv = (-gamma.clamp_min(1e-30).log()).clamp_min(0)
    if kind == "a1":
        r = v_rad[..., None]
        num = probs * (1 - gamma) * (v_norm[..., None] + r) + probs * gamma * (2 * log_inv).sqrt().clamp_max(1) * r
        den = (probs * (v_norm[..., None] + r)).sum(1, keepdim=True).clamp_min(1e-30)
        return num / den
    if kind == "a2":
        s = v_std[..., None]
        num = probs * (1 - gamma) * distance + probs * gamma * (2 * log_inv).sqrt().clamp_max(2) * s
        den = (probs * v_norm[..., None]).sum(1, keepdim=True).clamp_min(1e-30)
        return num / den
    raise ValueError(f"Unknown compensability score {kind}")


def unit_scores(errors, mandatory, *, aggregate="max"):
    """[units, T, R] row errors -> [units, T] tile scores (mandatory tiles -> 0)."""
    if aggregate == "max":
        s = errors.amax(-1)
    elif aggregate == "mean":
        live = errors.sum(1, keepdim=True) > 0
        s = (errors * live).sum(-1) / live.sum(-1).clamp_min(1)
    else:
        raise ValueError(aggregate)
    s = s.clone()
    s[:, mandatory.start:mandatory.stop] = 0
    return s.nan_to_num(0., 0., 0.).clamp_min(0)
