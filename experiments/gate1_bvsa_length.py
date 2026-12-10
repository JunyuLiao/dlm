"""Count-only length-law calibration and native selector composition."""
from __future__ import annotations

from dataclasses import dataclass

from experiments.gate1_bvsa_allocation import calibrate_length_budget, length_budget
from experiments.gate1_bvsa_selectors import Selector, prefix_budget


@dataclass(frozen=True)
class LengthSelector(Selector):
    effective_skip: float = .5
    floor: int = 2
    extrapolate_after: int | None = None
    nominal_skip: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.name == "exact_mass_2b":
            raise ValueError("The 2B arm remains a uniform adversarial control")
        length_budget(0, self.effective_skip, self.floor)

    def quota(self, budget, optional):
        if self.extrapolate_after is not None and optional > self.extrapolate_after:
            return prefix_budget(optional + 1, 1, self.nominal_skip, min_optional=self.floor)
        return length_budget(optional, self.effective_skip, self.floor)


def fit_length_selector(selector, optional_histogram, target_skip, *, tolerance=.005, floors=(2, 3)):
    """Fit the specified floors against counts with a deterministic tie-break."""
    candidates = []
    for floor in floors:
        effective_skip, pooled_skip = calibrate_length_budget(optional_histogram, target_skip, floor)
        candidates.append(dict(
            floor=floor, effective_skip=effective_skip, physical_skip=pooled_skip,
            absolute_gap=abs(pooled_skip - target_skip),
        ))
    chosen = min(candidates, key=lambda fit: (fit["absolute_gap"], fit["floor"]))
    arms = dict(status="matched" if chosen["absolute_gap"] <= tolerance else "infeasible",
                target_skip=target_skip, tolerance=tolerance, candidates=candidates, chosen=chosen)
    if arms["status"] == "infeasible":
        return None, arms
    return LengthSelector(selector.name, selector.alpha, chosen["effective_skip"], chosen["floor"]), arms
