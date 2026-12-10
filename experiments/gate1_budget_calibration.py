"""Fit integer physical quotas using disjoint native count traces."""
from __future__ import annotations

from collections import Counter
from itertools import product

from experiments.gate1_bvsa_allocation import calibrate_length_budget, length_budget, phase_budget
from experiments.gate1_bvsa_selectors import prefix_budget


def fit_uniform(trace, target, inherited):
    # Counts from one matched selector are used for all four allocation axes.
    histogram = Counter()
    for row in trace:
        histogram[row["optional"]] += row["visits"]
    eligible = sum((n + 1) * count for n, count in histogram.items())

    def achieved(parameter):
        kept = sum((prefix_budget(n + 1, 1, parameter) + 1) * count for n, count in histogram.items())
        return 1 - kept / eligible

    if abs(achieved(inherited) - target) <= .005:
        return inherited, achieved(inherited)
    lo, hi = 0.0, .999999
    for _ in range(48):
        mid = (lo + hi) / 2
        if achieved(mid) < target:
            lo = mid
        else:
            hi = mid
    return min(((x, achieved(x)) for x in (lo, hi)), key=lambda fit: abs(fit[1] - target))


def fit_step(trace, baseline_parameter, target, *, extended_early_tiers=False, calibrate_threshold=False):
    eligible = sum((r["optional"] + 1) * r["visits"] for r in trace)
    choices = []
    early_rates = (1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 2.0)
    if extended_early_tiers:
        early_rates += (2.25, 2.5, 2.75, 3.0, 3.5, 4.0)
    late_rates = (0.0, .125, .25, .375, .5, .625, .75, .875, 1.0)
    thresholds = range(8, 25) if calibrate_threshold else (16,)
    for early, late, boundary in product(early_rates, late_rates, thresholds):
        kept = 0
        split = False
        for row in trace:
            n = row["optional"]
            baseline = prefix_budget(n + 1, 1, baseline_parameter)
            first = phase_budget(n, baseline, 0, 32, early=early, late=late)
            second = phase_budget(n, baseline, 32, 32, early=early, late=late)
            early_visit = row["unmasked"] < boundary if calibrate_threshold else row["early"]
            kept += ((first if early_visit else second) + 1) * row["visits"]
            split |= first != second
        skip = 1 - kept / eligible
        if split:
            choices.append((abs(skip - target), abs(boundary - 16), abs(early - 1.5) + abs(late - .5),
                            early, late, boundary, skip))
    _, _, _, early, late, boundary, skip = min(choices)
    tiers = dict(early=early, late=late)
    if boundary != 16:
        tiers["threshold"] = boundary / 32
    return tiers, skip


def fit_length(trace, benchmark, target):
    histogram = Counter()
    for row in trace:
        histogram[row["optional"]] += row["visits"]
    if benchmark == "humaneval" and target == .5:
        floor, parameter = 2, .78125
    elif benchmark == "ruler4k" and target == .95:
        floor, parameter = 2, .9920634920634921
    elif benchmark == "ruler4k":
        floor, parameter = 1, 1.0
    else:
        floor = 1
        parameter, _ = calibrate_length_budget(histogram, target, floor)
    eligible = sum((n + 1) * count for n, count in histogram.items())
    kept = sum((length_budget(n, parameter, floor) + 1) * count for n, count in histogram.items())
    return dict(effective_skip=parameter, floor=floor), 1 - kept / eligible
