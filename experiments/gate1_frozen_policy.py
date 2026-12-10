"""Freeze one selector and policy and resolve its sparsity operating points."""
from __future__ import annotations

from copy import deepcopy


POLICY_FIELDS = ("selector", "alpha", "allocation", "anchor", "refresh", "delta")


def freeze_policy(selected):
    if len(selected) != 4:
        raise ValueError("Expected one candidate for each of the four Gate 1 settings")
    shared = [{key: arm.get(key) for key in POLICY_FIELDS} for arm in selected]
    if any(record != shared[0] for record in shared):
        raise ValueError("The selected policy differs across settings")
    policy = shared[0]
    policy["refresh"] = policy["refresh"] or "refresh_r4"
    points = {}
    for arm in selected:
        target = str(round(arm["target"] * 100))
        point = points[target] = {field: deepcopy(arm[field]) for field in (
            "budget_skip", "length", "phase_or_layer",
        ) if field in arm}
        if policy["allocation"] == "alloc_head_vdir" and "length" in point:
            point["length"].update(extrapolate_after=32 if int(target) <= 70 else 128,
                                   nominal_skip=int(target) / 100)
    if set(points) != {"50", "70", "95", "97"}:
        raise ValueError("The four calibrated operating points are incomplete")
    return dict(
        method="BVSA-FullD", policy=policy, operating_points=points,
        binding="Operating point depends on requested skip and native prefix length. Off-grid targets use the "
                "nearest calibrated floor, phase tiers and layer weights with the requested budget ratio. "
                "Use the requested ratio beyond the calibrated prefix range.",
        graphwalks_fixed_budget="Fixed B replaces the length-law quota for the candidate and its controls. "
                                "Allocation may redistribute that pooled quota.",
        phase_signal={"llada": "unmasked canvas fraction", "diffusiongemma": "accepted canvas fraction"},
        layer_transfer=("Uniform DiffusionGemma GLOBAL layer quotas without target-model calibration"
                        if policy["allocation"] == "alloc_head_p_tight"
                        else "Four consecutive LLaDA depth weights averaged for each target GLOBAL layer"),
        per_task_retuning=False,
    )


def operating_point(method, target):
    points = method["operating_points"]
    label = str(round(100 * target))
    if label in points:
        return dict(method["policy"], **deepcopy(points[label]))
    point = min(points, key=lambda value: abs(float(value) / 100 - target))
    bound = dict(method["policy"], **deepcopy(points[point]))
    bound["budget_skip"] = target
    if "length" in bound:
        bound["length"]["effective_skip"] = target
        if "nominal_skip" in bound["length"]:
            bound["length"]["nominal_skip"] = target
    return bound
