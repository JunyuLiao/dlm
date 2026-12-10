"""Native Gate 0 selector plugins used by the clean model runners.

The selectors operate on the score tensor immediately before the shared FA4
consumer.  They return a fixed-shape tile map and never own KV storage.  The
implementation is deliberately small so the schedule and budget semantics
are testable independently of either model runner.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

EXTERNAL = ("sparse_d", "mage", "mage_sparse_s0", "risa_plan", "step_dllm")
STEP_DLLM = ("step_dllm", "step_dllm_dense_anchor")


@dataclass(frozen=True)
class SelectorState:
    call: int = 0
    previous: Any = None


@dataclass(frozen=True)
class SelectorConfig:
    name: str
    optional_budget: int
    seed_calls: int = 0
    refresh_period: int = 1
    grace_tiles: int = 0

    def refresh(self, state: SelectorState) -> bool:
        if state.previous is None or state.call == self.seed_calls:
            return True
        return not self.seed_calls and state.call % self.refresh_period == 0

    def dense_anchor(self, state: SelectorState) -> bool:
        return self.name == "step_dllm_dense_anchor" and state.call % self.refresh_period == 0

    def __post_init__(self) -> None:
        names = {"dense", "all_kept", *EXTERNAL, *STEP_DLLM,
                 "exact_mass", "blasst_cti", "v2_cti", "cumulative_full_d"}
        if self.name not in names:
            raise ValueError(f"unsupported selector {self.name}")
        if self.optional_budget < 0 or self.seed_calls < 0 or self.refresh_period < 1:
            raise ValueError("invalid selector budget or schedule")


def config(name: str, optional_budget: int, *, block_size: int = 32) -> SelectorConfig:
    if name == "sparse_d":
        return SelectorConfig(name, optional_budget, seed_calls=1 if block_size == 32 else 2,
                              refresh_period=10**9)
    if name == "mage":
        return SelectorConfig(name, optional_budget, seed_calls=1, refresh_period=10**9)
    if name == "mage_sparse_s0":
        return SelectorConfig(name, optional_budget, seed_calls=0, refresh_period=10**9)
    if name == "risa_plan":
        grace = min(optional_budget // 10, max(0, optional_budget - 1))
        return SelectorConfig(name, optional_budget, seed_calls=0, refresh_period=10**9,
                              grace_tiles=grace)
    if name in STEP_DLLM:
        return SelectorConfig(name, optional_budget, seed_calls=0, refresh_period=4)
    return SelectorConfig(name, optional_budget)


def _shape(scores: list[list[list[float]]]) -> tuple[int, int, int]:
    units = len(scores)
    tiles = len(scores[0]) if units else 0
    rows = len(scores[0][0]) if tiles else 0
    if any(len(unit) != tiles for unit in scores):
        raise ValueError("scores must have a rectangular tile dimension")
    if any(len(tile) != rows for unit in scores for tile in unit):
        raise ValueError("scores must have a rectangular row dimension")
    return units, tiles, rows


def _cpu_scores(unit: list[list[float]], key: str) -> list[float]:
    if key == "max":
        return [max(float(x) for x in tile) for tile in unit]
    return [sum(max(float(x), 0.0) for x in tile) for tile in unit]


def _mask(units: int, tiles: int, chosen: list[list[int]], mandatory: set[int]) -> tuple[tuple[bool, ...], ...]:
    return tuple(tuple(tile in mandatory or tile in chosen[u] for tile in range(tiles)) for u in range(units))


def _cpu_select(config_: SelectorConfig, scores: list[list[list[float]]], mandatory: Iterable[int],
                state: SelectorState) -> tuple[tuple[bool, ...], ...]:
    units, tiles, _ = _shape(scores)
    mandatory_set = {int(x) for x in mandatory}
    if not mandatory_set.issubset(set(range(tiles))):
        raise ValueError("mandatory tile outside score tensor")
    optional = [tile for tile in range(tiles) if tile not in mandatory_set]
    if config_.name in {"dense", "all_kept"} or state.call < config_.seed_calls:
        chosen = [optional for _ in range(units)]
    elif not config_.refresh(state):
        return state.previous
    elif config_.name in STEP_DLLM:
        budget = min(config_.optional_budget, len(optional))
        chosen = [[] for _ in range(units)]
        k_min = min(budget, max(1, budget // 4)) if budget else 0
        selected = set()
        for u in range(units):
            ranked = sorted(optional, key=lambda t: (-max(float(x) for x in scores[u][t]), t))
            chosen[u].extend(ranked[:k_min])
            selected.update((u, t) for t in ranked[:k_min])
        remaining = units * (budget - k_min)
        flat = sorted((-max(float(x) for x in scores[u][t]), u, t)
                      for u in range(units) for t in optional if (u, t) not in selected)
        for _, u, t in flat[:remaining]:
            chosen[u].append(t)
    else:
        key = "max" if config_.name in {"blasst_cti", "v2_cti", "cumulative_full_d"} else "mass"
        chosen = []
        for unit in scores:
            ranked = sorted(optional, key=lambda t: (-_cpu_scores(unit, key)[t], t))
            keep = ranked[:min(config_.optional_budget, len(ranked))]
            if config_.name == "risa_plan" and config_.grace_tiles:
                recent = optional[-config_.grace_tiles:]
                keep = list(dict.fromkeys(recent + keep))[:config_.optional_budget]
            chosen.append(keep)
    return _mask(units, tiles, chosen, mandatory_set)


def select_cpu(name: str, scores: list[list[list[float]]], mandatory: Iterable[int], *,
               optional_budget: int, state: SelectorState = SelectorState(), block_size: int = 32) -> tuple[tuple[bool, ...], ...]:
    """Reference implementation used by unit tests and receipt generation."""
    return _cpu_select(config(name, optional_budget, block_size=block_size), scores, mandatory, state)


def tile_probabilities(log_mass):
    """Normalize across eligible tiles independently for each live query row."""
    return (log_mass - log_mass.logsumexp(dim=1, keepdim=True)).exp().masked_fill(
        log_mass.isneginf(), 0
    )


def select_torch(name: str, scores, mandatory, *, optional_budget: int, state: SelectorState = SelectorState(),
                 block_size: int = 32):
    """CUDA implementation with the same schedule and exact global budget.

    ``scores`` is ``[units, tiles, rows]``.  All ranking stays on device and
    the returned boolean map is consumed directly by the FA4 list builder.
    """
    import torch

    cfg = config(name, optional_budget, block_size=block_size)
    units, tiles, _ = scores.shape
    if not cfg.refresh(state):
        return torch.as_tensor(state.previous, device=scores.device, dtype=torch.bool)
    if name in {"dense", "all_kept"} or state.call < cfg.seed_calls:
        return torch.ones((units, tiles), device=scores.device, dtype=torch.bool)
    # Tile coordinates are known on the host from the runtime's canvas bounds.
    mandatory = sorted(set(mandatory))
    if any(tile < 0 or tile >= tiles for tile in mandatory):
        raise ValueError("mandatory tile outside score tensor")
    mandatory_set = set(mandatory)
    optional = torch.tensor([i for i in range(tiles) if i not in mandatory_set],
                            device=scores.device, dtype=torch.long)
    keep = torch.zeros((units, tiles), device=scores.device, dtype=torch.bool)
    keep[:, mandatory] = True
    if optional.numel() == 0:
        return keep
    if name in STEP_DLLM:
        budget = min(cfg.optional_budget, optional.numel())
        k_min = min(budget, max(1, budget // 4)) if budget else 0
        unit_scores = scores.amax(-1).index_select(1, optional)
        floor_idx = unit_scores.argsort(dim=1, descending=True, stable=True)[:, :k_min]
        if k_min:
            keep.scatter_(1, optional[floor_idx], True)
        remaining = units * (budget - k_min)
        if remaining:
            floor_mask = torch.zeros_like(unit_scores, dtype=torch.bool)
            if k_min:
                floor_mask.scatter_(1, floor_idx, True)
            order = unit_scores.flatten().argsort(descending=True, stable=True)
            # Sort preselected entries last even when valid logits are -inf.
            unselected_first = floor_mask.flatten()[order].to(torch.int8).argsort(stable=True)
            chosen_flat = order[unselected_first[:remaining]]
            rows = chosen_flat // optional.numel()
            cols = chosen_flat % optional.numel()
            keep[rows, optional[cols]] = True
    else:
        rank = scores.clamp_min(0).sum(-1)
        if name in {"blasst_cti", "v2_cti", "cumulative_full_d"}:
            rank = scores.amax(-1)
        budget = min(cfg.optional_budget, optional.numel())
        if name == "risa_plan" and cfg.grace_tiles:
            grace = min(cfg.grace_tiles, budget)
            cut = optional.numel() - grace
            keep[:, optional[cut:]] = True
            optional, budget = optional[:cut], budget - grace
        values = rank.index_select(1, optional)
        idx = values.argsort(dim=1, descending=True, stable=True)[:, :budget]
        keep.scatter_(1, optional[idx], True)
    return keep


def receipt(name: str, optional_budget: int, *, block_size: int = 32) -> dict[str, object]:
    c = config(name, optional_budget, block_size=block_size)
    return {"selector": name, "optional_budget": optional_budget, "seed_calls": c.seed_calls,
            "refresh_period": c.refresh_period, "grace_tiles": c.grace_tiles,
            "global_cross_head_competition": name in STEP_DLLM,
            "dense_anchor": name == "step_dllm_dense_anchor",
            "recoverable_full_kv": name == "risa_plan", "shared_fa4_consumer": True}
