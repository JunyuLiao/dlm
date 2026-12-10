"""Bind the frozen coarse quota and refresh policy to DiffusionGemma GLOBAL."""
from __future__ import annotations

import math
from functools import lru_cache

from experiments.gate1_bvsa_allocation import RefreshClock, layer_budgets, length_budget, phase_budget


GLOBAL = (5, 11, 17, 23, 29)


class PagedPolicy:
    def __init__(self, spec):
        self.allocation = spec["allocation"]
        self.refresh = spec.get("refresh", "refresh_r4")
        self.delta = spec.get("delta")
        self.length = spec.get("length")
        self.anchor = spec.get("anchor")
        params = spec.get("phase_or_layer", {})
        self.layer1 = params.get("layer1", False) and self.allocation != "alloc_head_p_tight"
        self.phase = {key: params[key] for key in ("early", "late", "threshold") if key in params}
        calibrated = params.get("layer_errors")
        if calibrated:
            # Average the frozen LLaDA depth quartets into the five
            # consecutive GLOBAL layers. This uses no transfer labels.
            self.layer_errors = tuple(
                sum(calibrated[start:start + 4]) / 4 for start in range(0, 20, 4)
            )
        else:
            self.layer_errors = ()
        self.observe_sampler = self.refresh == "refresh_progress" or self.allocation == "alloc_step"

    @lru_cache(maxsize=512)
    def layer_quotas(self, baseline, optional):
        if self.layer1:
            bounds = (min(baseline, 1), min(optional, max(3, 2 * baseline - 1)))
            return layer_budgets(self.layer_errors, baseline, optional, bounds=bounds)
        return layer_budgets(self.layer_errors, baseline, optional)

    def for_layer(self, runtime, layer, baseline, optional, call):
        # The native sampler's accepted-token mask is the analogue of
        # LLaDA unmask progress. DiffusionGemma can re-noise accepted positions.
        coordinate = runtime.canvas, call
        live = runtime.current_end - runtime.current_start
        if runtime.bvsa_clock_coordinate != coordinate:
            if call == 0:
                runtime.bvsa_unmasked = 0
                runtime.bvsa_clock = RefreshClock(self.refresh, self.delta)
            runtime.bvsa_clock_coordinate = coordinate
            runtime.bvsa_should_refresh = runtime.bvsa_clock.refresh(call, runtime.bvsa_unmasked, live)
        if self.length:
            limit = self.length.get("extrapolate_after", optional)
            if optional <= limit:
                baseline = length_budget(optional, self.length["effective_skip"], self.length["floor"])
        if self.allocation == "alloc_step":
            baseline = phase_budget(optional, baseline, runtime.bvsa_unmasked, live, **self.phase)
        elif self.allocation == "alloc_layer" or self.layer1:
            baseline = self.layer_quotas(baseline, optional)[GLOBAL.index(layer)]
        return min(baseline, optional), runtime.bvsa_should_refresh

    def expected_refresh(self, calls):
        if self.allocation == "alloc_step" or self.refresh == "refresh_progress":
            return None
        if self.refresh == "refresh_oneshot":
            return 5 * len(calls)
        return 5 * sum(math.ceil(n / 4) for n in calls)
