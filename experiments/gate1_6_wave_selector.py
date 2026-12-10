"""Wave-clipped cumulative mass selection on Q128 × KV64 log masses."""
from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass
class WaveWorkspace:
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
        device = log_mass.device
        total = torch.empty((units, rows), dtype=torch.float32, device=device)
        return cls(total, torch.empty_like(total),
                   torch.empty((units, tiles), dtype=torch.int64, device=device),
                   torch.empty((units, cap), dtype=torch.int64, device=device),
                   torch.empty((units, cap), dtype=torch.int64, device=device),
                   torch.empty((units, rows), dtype=torch.int32, device=device),
                   torch.empty((units, tiles), dtype=torch.bool, device=device))


@triton.jit
def _normalize(LM, Total, Mandatory, T: tl.constexpr, R: tl.constexpr,
               M0: tl.constexpr, M1: tl.constexpr, BT: tl.constexpr, BR: tl.constexpr):
    unit = tl.program_id(0)
    tile = tl.arange(0, BT)
    row = tl.program_id(1) * BR + tl.arange(0, BR)
    log_mass = tl.load(LM + (unit * T + tile[:, None]) * R + row[None, :],
                       (tile[:, None] < T) & (row[None, :] < R), -float("inf"))
    maximum = tl.max(log_mass, 0)
    shift = tl.where(maximum == -float("inf"), 0., maximum)
    weights = tl.exp(log_mass - shift[None, :])
    total = tl.sum(weights, 0)
    mandatory = tl.sum(tl.where((tile[:, None] >= M0) & (tile[:, None] < M1), weights, 0.), 0)
    tl.store(Total + unit * R + row, shift + tl.log(total), row < R)
    tl.store(Mandatory + unit * R + row, tl.where(total > 0, mandatory / total, 1.), row < R)


@triton.jit
def _rank(LM, Total, Scores, T: tl.constexpr, R: tl.constexpr,
          M0: tl.constexpr, M1: tl.constexpr, BT: tl.constexpr, BR: tl.constexpr):
    unit = tl.program_id(0)
    tile = tl.program_id(1) * BT + tl.arange(0, BT)
    row = tl.arange(0, BR)
    total = tl.load(Total + unit * R + row, row < R, -float("inf"))
    shift = tl.where(total == -float("inf"), 0., total)
    log_mass = tl.load(LM + (unit * T + tile[:, None]) * R + row[None, :],
                       (tile[:, None] < T) & (row[None, :] < R), -float("inf"))
    score = tl.max(tl.exp(log_mass - shift[None, :]), 1)
    # Float32 probability bits sort monotonically. Break ties by logical tile index.
    order = (score.to(tl.int32, bitcast=True).to(tl.int64) << 32) | (T - 1 - tile).to(tl.int64)
    tl.store(Scores + unit * T + tile, tl.where((tile >= M0) & (tile < M1), -1, order), tile < T)


@triton.jit
def _prefix(LM, Total, Mandatory, Ids, Counts, Target, T: tl.constexpr, R: tl.constexpr,
            CAP: tl.constexpr, BC: tl.constexpr, BR: tl.constexpr):
    unit = tl.program_id(0)
    rank = tl.arange(0, BC)
    row = tl.program_id(1) * BR + tl.arange(0, BR)
    tile = tl.load(Ids + unit * CAP + rank, rank < CAP, 0)
    total = tl.load(Total + unit * R + row, row < R, -float("inf"))
    total = tl.where(total == -float("inf"), 0., total)
    mandatory = tl.load(Mandatory + unit * R + row, row < R, 1.)
    log_mass = tl.load(LM + (unit * T + tile[:, None]) * R + row[None, :],
                       (rank[:, None] < CAP) & (row[None, :] < R), -float("inf"))
    retained = tl.cumsum(tl.exp(log_mass - total[None, :]), 0) + mandatory[None, :]
    below = tl.sum(((rank[:, None] < CAP) & (retained < Target)).to(tl.int32), 0)
    count = tl.where(mandatory >= Target, 0, tl.minimum(below + 1, CAP))
    tl.store(Counts + unit * R + row, count, row < R)


@triton.jit
def _init(Keep, T: tl.constexpr, M0: tl.constexpr, M1: tl.constexpr, BT: tl.constexpr):
    unit = tl.program_id(0)
    tile = tl.program_id(1) * BT + tl.arange(0, BT)
    tl.store(Keep + unit * T + tile, (tile >= M0) & (tile < M1), tile < T)


@triton.jit
def _scatter(Ids, Counts, Keep, T: tl.constexpr, R: tl.constexpr,
             CAP: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    unit = tl.program_id(0)
    row = tl.arange(0, BR)
    count = tl.max(tl.load(Counts + unit * R + row, row < R, 0), 0)
    rank = tl.arange(0, BC)
    active = (rank < CAP) & (rank < count)
    tile = tl.load(Ids + unit * CAP + rank, active, 0)
    tl.store(Keep + unit * T + tile, True, active)


def _cpu_select(log_mass, mandatory, eps, cap):
    units, tiles, rows = log_mass.shape
    keep = torch.zeros((units, tiles), dtype=torch.bool, device=log_mass.device)
    keep[:, mandatory.start:mandatory.stop] = True
    if cap == 0:
        return keep
    total = log_mass.logsumexp(1, keepdim=True)
    live = total.isfinite()
    probs = (log_mass - total.masked_fill(~live, 0)).exp()
    mandatory_mass = probs[:, mandatory.start:mandatory.stop].sum(1)
    scores = probs.amax(-1)
    order = (scores.contiguous().view(torch.int32).to(torch.int64) << 32)
    order |= torch.arange(tiles - 1, -1, -1, device=log_mass.device)
    order.masked_fill_(keep, -1)
    ids = order.topk(cap, dim=1).indices
    picked = probs.gather(1, ids[..., None].expand(-1, -1, rows))
    below = ((picked.cumsum(1) + mandatory_mass[:, None] < 1 - eps) & live)
    needs = torch.where((mandatory_mass < 1 - eps) & live.squeeze(1), below.sum(1) + 1, 0)
    keep.scatter_(1, ids, torch.arange(cap, device=log_mass.device) < needs.amax(-1, keepdim=True))
    return keep


def wave_clipped_select(log_mass, mandatory, eps, k_max, *, workspace=None):
    """Keep mandatory tiles and the smallest passing prefix up to k_max.

    Input is contiguous FP32 [head × Q-block, KV tile, query row]. A row
    containing only -inf is padding. Pass a CUDA workspace for allocation-free
    capture. The returned map aliases that workspace until its next use.
    """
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
        return _cpu_select(log_mass, mandatory, eps, cap)
    work = workspace if workspace is not None else WaveWorkspace.allocate(log_mass, cap)
    if work.indices.shape != (units, cap) or work.keep.shape != (units, tiles) or work.total.shape != (units, rows):
        raise ValueError("Workspace does not match the log-mass geometry and cap")
    m0, m1 = mandatory.start, mandatory.stop
    _init[(units, triton.cdiv(tiles, 256))](work.keep, tiles, m0, m1, 256)
    if cap:
        _normalize[(units, triton.cdiv(rows, 4))](
            log_mass, work.total, work.mandatory_mass, tiles, rows, m0, m1,
            triton.next_power_of_2(tiles), 4)
        _rank[(units, triton.cdiv(tiles, 16))](
            log_mass, work.total, work.scores, tiles, rows, m0, m1, 16, triton.next_power_of_2(rows))
        torch.topk(work.scores, cap, dim=1, sorted=True, out=(work.top_scores, work.indices))
        _prefix[(units, triton.cdiv(rows, 4))](
            log_mass, work.total, work.mandatory_mass, work.indices, work.row_counts,
            1 - eps, tiles, rows, cap, triton.next_power_of_2(cap), 4)
        _scatter[(units,)](work.indices, work.row_counts, work.keep, tiles, rows,
                          cap, triton.next_power_of_2(rows), triton.next_power_of_2(cap))
    return work.keep
