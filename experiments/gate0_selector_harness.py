"""Gate 0 selector-plugin contract.

The harness deliberately keeps selection separate from the FA4 consumer.  A
consumer can provide a three-dimensional score tensor ``[unit, tile, row]``
and receive a fixed-shape boolean map.  This makes the external baselines
comparable without changing the native sampler or the shared kernel path.

The implementations are protocol ports for screening and replay.  They are
not claims about the private upstream implementations of the named methods.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence


ScoreTensor = Sequence[Sequence[Sequence[float]]]


def _shape(scores: ScoreTensor) -> tuple[int, int, int]:
    units = len(scores)
    tiles = len(scores[0]) if units else 0
    rows = len(scores[0][0]) if tiles else 0
    if any(len(unit) != tiles for unit in scores):
        raise ValueError("scores must have a rectangular tile dimension")
    if any(len(tile) != rows for unit in scores for tile in unit):
        raise ValueError("scores must have a rectangular row dimension")
    return units, tiles, rows


def _tile_mass(unit: Sequence[Sequence[float]], tile: int) -> float:
    rows = unit[tile]
    return sum(max(float(value), 0.0) for value in rows)


def _tile_max(unit: Sequence[Sequence[float]], tile: int) -> float:
    return max(float(value) for value in unit[tile])


def _rank(unit: Sequence[Sequence[float]], candidates: Iterable[int], key: str) -> list[int]:
    if key == "mass":
        score = lambda tile: _tile_mass(unit, tile)
    elif key == "max":
        score = lambda tile: _tile_max(unit, tile)
    else:
        raise ValueError(f"unknown ranking key {key}")
    return sorted(candidates, key=lambda tile: (-score(tile), tile))


@dataclass(frozen=True)
class SelectorState:
    call: int = 0
    canvas: int = 0
    previous: tuple[tuple[int, ...], ...] | None = None


@dataclass(frozen=True)
class Selection:
    mask: tuple[tuple[bool, ...], ...]
    selector: str
    refresh: bool
    optional_budget: int
    achieved_skip: float
    metadata: dict[str, object] = field(default_factory=dict)


class SelectorPlugin:
    """Protocol-compatible selector with a shared output shape."""

    def __init__(self, name: str, optional_budget: int, *, seed_calls: int = 0,
                 refresh_period: int = 1, grace_tiles: int = 0):
        if optional_budget < 0 or refresh_period < 1 or seed_calls < 0 or grace_tiles < 0:
            raise ValueError("invalid selector schedule")
        self.name = name
        self.optional_budget = optional_budget
        self.seed_calls = seed_calls
        self.refresh_period = refresh_period
        self.grace_tiles = grace_tiles

    def _refresh(self, state: SelectorState) -> bool:
        return state.call < self.seed_calls or state.previous is None or state.call % self.refresh_period == 0

    def _choose(self, unit: Sequence[Sequence[float]], optional: list[int], state: SelectorState) -> list[int]:
        if self.name in {"dense", "all_kept"}:
            return optional
        if self.name in {"sparse_d", "mage"}:
            return _rank(unit, optional, "mass")[: self.optional_budget]
        if self.name == "risa_plan":
            recent = optional[-self.grace_tiles:] if self.grace_tiles else []
            remaining = [tile for tile in optional if tile not in recent]
            return recent + _rank(unit, remaining, "mass")[: max(0, self.optional_budget - len(recent))]
        if self.name == "step_dllm":
            # Cross-unit competition approximates the uncalibrated head-adaptive
            # allocation while keeping the global optional budget fixed.
            return _rank(unit, optional, "max")[: self.optional_budget]
        if self.name in {"exact_mass", "blasst_cti", "v2_cti", "cumulative_full_d"}:
            key = "mass" if self.name == "exact_mass" else "max"
            return _rank(unit, optional, key)[: self.optional_budget]
        raise ValueError(f"unknown selector {self.name}")

    def select(self, scores: ScoreTensor, mandatory: Iterable[int], state: SelectorState = SelectorState()) -> Selection:
        units, tiles, _ = _shape(scores)
        mandatory_set = {int(tile) for tile in mandatory}
        if not mandatory_set.issubset(set(range(tiles))):
            raise ValueError("mandatory tile is outside score tensor")
        optional = [tile for tile in range(tiles) if tile not in mandatory_set]
        refresh = self._refresh(state)
        if refresh:
            chosen = [self._choose(scores[unit], optional, state) for unit in range(units)]
        if not refresh and state.previous is not None:
            mask_rows = [tuple(bool(value) for value in row) for row in state.previous]
        else:
            chosen = [self._choose(scores[unit], optional, state) for unit in range(units)]
            mask_rows = []
            for unit in range(units):
                keep = set(mandatory_set) | set(chosen[unit])
                mask_rows.append(tuple(tile in keep for tile in range(tiles)))
        kept = sum(sum(row) for row in mask_rows)
        eligible = units * tiles
        return Selection(tuple(mask_rows), self.name, refresh, self.optional_budget,
                         1.0 - kept / eligible if eligible else 0.0,
                         {"mandatory_tiles": sorted(mandatory_set), "seed_calls": self.seed_calls,
                          "refresh_period": self.refresh_period, "grace_tiles": self.grace_tiles})


def build_selector(name: str, optional_budget: int, **kwargs: int) -> SelectorPlugin:
    names = {"dense", "all_kept", "sparse_d", "mage", "risa_plan", "step_dllm",
             "exact_mass", "blasst_cti", "v2_cti", "cumulative_full_d"}
    if name not in names:
        raise ValueError(f"unsupported Gate 0 selector: {name}")
    defaults = {"sparse_d": {"seed_calls": 1, "refresh_period": 10},
                "mage": {"seed_calls": 1, "refresh_period": 10},
                "risa_plan": {"seed_calls": 1, "refresh_period": 10, "grace_tiles": 1},
                "step_dllm": {"refresh_period": 4}}
    params = dict(defaults.get(name, {}))
    params.update(kwargs)
    return SelectorPlugin(name, optional_budget, **params)


def replay_parity(scores: ScoreTensor, mandatory: Iterable[int], optional_budget: int) -> dict[str, bool]:
    """Return control parity checks used by the Gate 0 receipt."""
    dense = build_selector("dense", optional_budget).select(scores, mandatory)
    all_kept = build_selector("all_kept", optional_budget).select(scores, mandatory)
    return {"dense_equals_all_kept": dense.mask == all_kept.mask,
            "mandatory_preserved": all(all(row[tile] for tile in mandatory) for row in dense.mask),
            "shape_stable": len(dense.mask) == len(all_kept.mask)}
