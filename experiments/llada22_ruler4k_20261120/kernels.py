"""Fixed 32-live-row selector kernels for LLaDA2.2-mini denoising."""
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["L", "J"])
def _summaries(Q, K, V, LM, MAX, MU, BAD, L, J, QH, QQ, KS, VS, SCALE: tl.constexpr,
               R: tl.constexpr, NEED_MASS: tl.constexpr, NEED_MAX: tl.constexpr,
               KT: tl.constexpr, VT: tl.constexpr):
    head, tile = tl.program_id(0), tl.program_id(1)
    row, dim = tl.arange(0, 32), tl.arange(0, 128)
    keys = tile * 64 + tl.arange(0, 64)
    q = tl.load(Q + head * QH + row[:, None] * QQ + dim[None, :])
    k = tl.load(K + (head // 4) * KS + keys[:, None] * KT + dim[None, :], keys[:, None] < L, 0)
    logits = tl.dot(q, tl.trans(k)) * SCALE
    logits = tl.where(keys[None, :] < L, logits, -float("inf"))
    maximum = tl.max(logits, 1)
    bad = tl.sum(((logits != logits) | (logits == float("inf"))).to(tl.int32), 1) > 0
    base = (head * J + tile) * 32 + row
    if NEED_MAX:
        tl.store(MAX + base, maximum)
    if NEED_MASS:
        anchor = tl.where(maximum > -float("inf"), maximum, 0.)
        expon = libdevice.exp(logits - anchor[:, None])
        weight = tl.sum(expon, 1)
        tl.store(LM + base, tl.where(weight > 0., anchor + libdevice.log(weight), -float("inf")))
        if R:
            channel = tl.arange(0, R)
            val = tl.load(V + (head // 4) * VS + keys[:, None] * VT + channel[None, :],
                          keys[:, None] < L, 0).to(tl.float32)
            result = tl.dot(expon / tl.maximum(weight, 1e-30)[:, None], val, input_precision="tf32x3")
            bad |= tl.sum(((result != result) | (tl.abs(result) == float("inf"))).to(tl.int32), 1) > 0
            tl.store(MU + base[:, None] * R + channel[None, :], result)
    tl.store(BAD + base, bad)


class Workspace:
    def __init__(self):
        self.buffers = {}

    def take(self, name, shape, dtype, device):
        size = 1
        for dim in shape:
            size *= dim
        storage = self.buffers.get(name)
        if storage is None or storage.numel() < size:
            storage = torch.empty(size, dtype=dtype, device=device)
            self.buffers[name] = storage
        return storage[:size].view(shape)


def summaries(q, k, value, scale, buffers, *, maximum=False):
    assert q.shape == (1, 16, 32, 128) and q.stride(-1) == 1
    assert k.shape[:2] == (1, 4) and k.stride(-1) == 1
    length = k.shape[2]
    tiles = triton.cdiv(length, 64)
    shape = (16, tiles, 32)
    rank = 0 if value is None else value.shape[-1]
    logits = buffers.take("lm", shape, torch.float32, q.device)
    maxima = buffers.take("max", shape, torch.float32, q.device)
    means = buffers.take("mean", (*shape, max(1, rank)), torch.float32, q.device)
    bad = buffers.take("bad", shape, torch.bool, q.device)
    value = k if value is None else value
    _summaries[(16, tiles)](q, k, value, logits, maxima, means, bad, length, tiles,
        q.stride(1), q.stride(2), k.stride(1), value.stride(1), scale, rank, not maximum, maximum,
        k.stride(2), value.stride(2), num_warps=4)
    return SimpleNamespace(log_mass=logits, maxima=maxima, mean=means, invalid=bad)


@triton.jit(do_not_specialize=["J", "TAU"])
def _blasst(MAX, BAD, KEEP, FALLBACK, J, TAU):
    head = tl.program_id(0)
    row = tl.arange(0, 32)
    terminal = (head * J + J - 1) * 32 + row
    seen = tl.load(MAX + terminal)
    bad = tl.load(BAD + terminal)
    tl.store(KEEP + head * J + J - 1, True)
    for tile in range(J - 1):
        idx = (head * J + tile) * 32 + row
        maximum = tl.load(MAX + idx)
        take = tl.max(maximum - seen, 0) >= TAU
        tl.store(KEEP + head * J + tile, take)
        seen = tl.maximum(seen, maximum)
        bad |= tl.load(BAD + idx)
    tl.store(FALLBACK + head, tl.sum(bad.to(tl.int32), 0) != 0)


@triton.jit(do_not_specialize=["J", "TAU"])
def _v2(LM, MU, NU, BAD, KEEP, FALLBACK, J, TAU):
    head = tl.program_id(0)
    row, dim = tl.arange(0, 32), tl.arange(0, 32)
    idx = (head * J + J - 1) * 32 + row
    mass = tl.load(LM + idx)
    state = tl.load(MU + idx[:, None] * 32 + dim[None, :])
    norm = tl.maximum(tl.load(NU + head // 4), 1e-12)
    bad = tl.load(BAD + idx)
    tl.store(KEEP + head * J + J - 1, True)
    for tile in range(J - 1):
        idx = (head * J + tile) * 32 + row
        lm = tl.load(LM + idx)
        mu = tl.load(MU + idx[:, None] * 32 + dim[None, :])
        top = tl.maximum(mass, lm)
        combined = top + libdevice.log(libdevice.exp(mass - top) + libdevice.exp(lm - top))
        eta = libdevice.exp(lm - combined)
        diff = mu - state
        risk = eta * tl.sqrt(tl.sum(diff * diff, 1)) / norm
        take = tl.max(risk, 0) >= TAU
        tl.store(KEEP + head * J + tile, take)
        state = tl.where(take, (1 - eta[:, None]) * state + eta[:, None] * mu, state)
        mass = combined
        bad |= tl.load(BAD + idx)
    tl.store(FALLBACK + head, tl.sum(bad.to(tl.int32), 0) != 0)


@triton.jit(do_not_specialize=["J", "TAU"])
def _bound(P, COST, ORDER, KEEP, J, TAU):
    head = tl.program_id(0)
    rows = tl.arange(0, 32)
    mass = tl.full((32,), 0., tl.float32)
    cost = mass
    for i in range(J):
        j = tl.load(ORDER + head * J + i)
        idx = (head * J + j) * 32 + rows
        new_mass = mass + tl.load(P + idx)
        new_cost = cost + tl.load(COST + idx)
        can_skip = (new_mass < 1.) & (new_cost / tl.maximum(1 - new_mass, 1e-30) < TAU)
        skip = (j != J - 1) & (tl.sum((~can_skip).to(tl.int32), 0) == 0)
        tl.store(KEEP + head * J + j, ~skip)
        mass = tl.where(skip, new_mass, mass)
        cost = tl.where(skip, new_cost, cost)


def mass_mask(log_mass):
    tile_count = log_mass.shape[1]
    quota = (3 * tile_count + 9) // 10
    normalized = log_mass - torch.logsumexp(log_mass, 1, keepdim=True)
    scores = normalized.amax(-1)
    # All finite logits are nonpositive. Stable order resolves ties by tile ID.
    scores[:, -1] = torch.inf
    order = scores.argsort(dim=1, descending=True, stable=True)
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(1, order[:, :quota], True)


def v2_mask(stats, norms, threshold):
    tiles = stats.log_mass.shape[1]
    keep = torch.empty((16, tiles), dtype=torch.bool, device=norms.device)
    bad = torch.empty((16,), dtype=torch.bool, device=norms.device)
    _v2[(16,)](stats.log_mass, stats.mean, norms, stats.invalid, keep, bad, tiles, threshold, num_warps=4)
    bad = bad | ~torch.isfinite(norms.repeat_interleave(4))
    return keep | bad[:, None], bad


def blasst_mask(stats, threshold):
    tiles = stats.maxima.shape[1]
    keep = torch.empty((16, tiles), dtype=torch.bool, device=stats.maxima.device)
    bad = torch.empty((16,), dtype=torch.bool, device=stats.maxima.device)
    _blasst[(16,)](stats.maxima, stats.invalid, keep, bad, tiles, threshold, num_warps=1)
    return keep | bad[:, None], bad


def cumulative_mask(stats, norms, threshold):
    p = (stats.log_mass - torch.logsumexp(stats.log_mass, 1, keepdim=True)).exp()
    exact = (p[..., None] * stats.mean).sum(1)
    cost = p * (stats.mean - exact[:, None]).norm(dim=-1) / norms.repeat_interleave(4)[:, None, None].clamp_min(1e-12)
    order_score = cost.amax(-1)
    order_score[:, -1] = torch.inf
    order = order_score.argsort(dim=1, stable=True).to(torch.int32)
    keep = torch.empty_like(order, dtype=torch.bool)
    _bound[(16,)](p, cost, order, keep, order.shape[1], threshold, num_warps=4)
    bad = stats.invalid.any((1, 2)) | ~torch.isfinite(cost).all((1, 2))
    return keep | bad[:, None], bad
