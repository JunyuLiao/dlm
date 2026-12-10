"""Reconcile HumanEval physical work using sanitized tile counts only."""
from __future__ import annotations

from collections import Counter

from experiments.gate1_bvsa_allocation import phase_budget
from experiments.gate1_bvsa_selectors import prefix_budget


def canvases(items):
    """Retrieve the evaluated tile geometry without consulting score fields."""
    visits = Counter()
    for item in items.values():
        for row in item[3]["canvases"]:
            tiles = row["tiles"]
            units, remainder = divmod(row["eligible_tiles"], tiles)
            if remainder:
                raise ValueError("A canvas contains a fractional head-layer unit")
            visits[tiles - 1] += units
    return visits


def match_ratio(histogram, target, current, *, phase_tiers=None, calibration=()):
    """Choose the nearest attainable integer quota curve on frozen counts."""
    early_counts = Counter()
    calibration_counts = Counter()
    params = phase_tiers or {}
    if phase_tiers is not None:
        for row in calibration:
            n, visits = row["optional"], row["visits"]
            early = (row["unmasked"] < 32 * params.get("threshold", .5)
                     if "unmasked" in row else row["early"])
            calibration_counts[n] += visits
            if early:
                early_counts[n] += visits
    mean_early = sum(early_counts.values()) / max(1, sum(calibration_counts.values()))
    all_tiles = sum((n + 1) * weight for n, weight in histogram.items())

    def physical_skip(ratio):
        kept = 0.
        for n, weight in histogram.items():
            base = prefix_budget(n + 1, 1, ratio)
            if phase_tiers is not None:
                fraction = early_counts[n] / calibration_counts[n] if calibration_counts[n] else mean_early
                first = phase_budget(n, base, 0, 32, **params)
                second = phase_budget(n, base, 32, 32, **params)
                base = fraction * first + (1 - fraction) * second
            kept += (base + 1) * weight
        return 1 - kept / all_tiles

    # An integer quota curve changes only at one of these ratio boundaries.
    edges = sorted({0., 1., *(1 - k / (n + 1) for n in histogram for k in range(1, n + 1))})
    ratios = [current, *((left + right) / 2 for left, right in zip(edges, edges[1:]))]
    alternatives = (
        (abs(expected - target), abs(candidate - current), candidate, expected)
        for candidate in ratios if candidate != current
        for expected in (physical_skip(candidate),)
        if any(prefix_budget(n + 1, 1, candidate) != prefix_budget(n + 1, 1, current) for n in histogram)
    )
    gap, _, ratio, expected = min(alternatives, default=(abs(physical_skip(current) - target), 0.,
                                                         current, physical_skip(current)))
    return dict(budget_skip=ratio, expected_skip=expected, target=target, absolute_gap=gap)
