"""Coarse Gate 1 budget laws and the native unmask-progress clock."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import torch


def length_budget(optional_tiles, effective_skip, floor):
    if floor not in (1, 2, 3) or not 0 <= effective_skip <= 1 or optional_tiles < 0:
        raise ValueError("Invalid Gate 1 length budget")
    return min(optional_tiles, floor + round((1 - effective_skip) * max(0, optional_tiles - floor)))


def calibrate_length_budget(optional_counts, target_skip, floor):
    """Fit the monotone length law on a disjoint tile-length histogram.

    Each histogram count is a physical attention invocation with one
    mandatory tile, weighted by the number of head/query units used.
    """
    if not optional_counts or not 0 <= target_skip < 1:
        raise ValueError("Missing histogram or invalid target sparsity")
    if any(tiles < 0 or count <= 0 for tiles, count in optional_counts.items()):
        raise ValueError("Expected nonnegative tile counts and positive weights")
    eligible = sum((tiles + 1) * count for tiles, count in optional_counts.items())

    def skip(parameter):
        kept = sum((length_budget(tiles, parameter, floor) + 1) * count
                   for tiles, count in optional_counts.items())
        return 1 - kept / eligible

    lo, hi = 0.0, 1.0
    for _ in range(54):
        mid = (lo + hi) / 2
        actual = skip(mid)
        if actual == target_skip:
            return mid, actual
        if actual < target_skip:
            lo = mid
        else:
            hi = mid
    return min(((x, skip(x)) for x in (lo, hi)), key=lambda row: abs(row[1] - target_skip))


def phase_budget(optional_tiles, baseline, unmasked, canvas_tokens, *, early=1.5, late=.5, threshold=.5):
    if optional_tiles == 0:
        return 0
    if unmasked < threshold * canvas_tokens:
        return min(optional_tiles, max(1, math.ceil(baseline * early)))
    return min(optional_tiles, max(0, math.floor(baseline * late)))


def layer_budgets(tail_errors, baseline, optional_tiles, *, bounds=None):
    """Apportion an integer cross-layer quota by calibrated tail error."""
    if not 0 <= baseline <= optional_tiles or not tail_errors:
        raise ValueError("Invalid layer budget")
    if any(not math.isfinite(v) or v < 0 for v in tail_errors):
        raise ValueError("Layer errors must be finite nonnegative marginals")
    if baseline in (0, optional_tiles) or not any(tail_errors):
        return (baseline,) * len(tail_errors)
    floor, cap = quota_bounds(baseline, optional_tiles) if bounds is None else bounds
    if not 0 <= floor <= baseline <= cap <= optional_tiles:
        raise ValueError("Invalid layer quota bounds")
    quotas = [floor] * len(tail_errors)
    # Highest averages apportionment gives the greater calibrated error a
    # larger quota while respecting the floor, cap and exact pooled count.
    priorities = [(-error / (floor + 1), layer) for layer, error in enumerate(tail_errors)]
    heapq.heapify(priorities)
    for _ in range(len(tail_errors) * (baseline - floor)):
        _, layer = heapq.heappop(priorities)
        quotas[layer] += 1
        if quotas[layer] < cap:
            heapq.heappush(priorities, (-tail_errors[layer] / (quotas[layer] + 1), layer))
    return tuple(quotas)


def quota_bounds(baseline, optional_tiles):
    return (0 if baseline <= 2 else baseline // 2), min(optional_tiles, max(3, 2 * baseline))


def tight_head_bounds(baseline, optional_tiles):
    floor, cap = quota_bounds(baseline, optional_tiles)
    return (min(baseline, 1) if optional_tiles <= 4 else floor), cap


def nonzero_layer_bounds(baseline, optional_tiles):
    return max(1, baseline // 2), min(optional_tiles, max(3, 2 * baseline - 1))


def head_budgets(marginals, baseline, *, bounds=None):
    """Allocate one cap/floor-bounded quota per head on device.

    The head-by-rank scores are probabilities over all tiles or relative LOTO
    errors. Their magnitudes remain meaningful across heads.
    """
    heads, optional_tiles = marginals.shape
    if not 0 <= baseline <= optional_tiles:
        raise ValueError("Invalid head budget")
    floor, cap = quota_bounds(baseline, optional_tiles) if bounds is None else bounds
    if not 0 <= floor <= baseline <= cap <= optional_tiles:
        raise ValueError("Invalid head quota bounds")
    if baseline <= floor or baseline == optional_tiles:
        return torch.full((heads,), baseline, device=marginals.device, dtype=torch.long)
    slots = heads * (baseline - floor)
    residual = marginals[:, floor:cap]
    # Rank-major ties preserve each head's prefix and share tied work across heads.
    order = residual.T.flatten().argsort(descending=True, stable=True)[:slots]
    return torch.full((heads,), floor, device=marginals.device, dtype=torch.long).scatter_add_(
        0, order % heads, torch.ones_like(order),
    )


@dataclass
class RefreshClock:
    policy: str
    delta: float | None = None
    last_unmasked: int = 0

    def __post_init__(self):
        if self.policy not in ("refresh_oneshot", "refresh_r4", "refresh_progress"):
            raise ValueError("Unknown refresh policy")
        if self.policy == "refresh_progress" and self.delta not in (.25, .35):
            raise ValueError("Unknown progress threshold")

    def refresh(self, call, unmasked, canvas_tokens):
        if not 0 <= unmasked <= canvas_tokens or call < 0:
            raise ValueError("Invalid native canvas progress")
        if self.policy == "refresh_r4":
            return call % 4 == 0
        if call == 0:
            self.last_unmasked = unmasked
            return True
        if self.policy == "refresh_progress" and (
            unmasked - self.last_unmasked >= math.ceil(canvas_tokens * self.delta)
        ):
            self.last_unmasked = unmasked
            return True
        return False
