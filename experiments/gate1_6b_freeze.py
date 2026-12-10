"""Gate 1.6B Wave-JTC freeze helpers.

Two score-blind utilities:

* ``drift_overshoot`` measures, on a held call, what first-order query drift
  would add to a static Jensen tail. It mirrors the fused merge's exact BOS-0
  fold and compares both estimates with the exact omitted-partition
  normalizer from grouped QK discovery.
* ``predict_full_skip`` maps a skip measured on a HumanEval subset to the
  eligible-weighted full-panel skip. It interpolates per-task tile counts
  between two archived full-panel anchors with one weight fitted on the
  subset. It reads tile counts only, never pass@1.
"""
import math

import numpy as np
import torch

QUANTILES = (0.5, 0.9, 0.99)
METRICS = (
    "abs_drift_logit", "merge_weight_shift", "effective_merge_weight_shift",
    "static_logz_error", "drift_logz_error", "static_weight_error", "drift_weight_error",
    "exact_tail_weight", "drift_worse",
)


def bos_fold(z, bos, bos_omitted):
    """Fold the exact BOS logit into a tail log-normalizer, as the fused merge does."""
    return torch.where(bos_omitted, torch.logaddexp(z, bos), z)


def unit_rows(per_unit, heads, rows):
    """Expand a [head × Q128 block] vector to [head, row]."""
    return per_unit.view(heads, -1).repeat_interleave(128, 1)[:, :rows]


def exact_omitted_log_z(log_mass, keep, heads, rows):
    """Exact log normalizer of every omitted tile, per [head, row].

    ``log_mass`` is [head × Q128 block, KV64 tile, 128] FP32 from exact
    discovery, ``keep`` the [head × Q128 block, KV64 tile] support map.
    """
    masked = log_mass.masked_fill(keep[:, :, None], -math.inf)
    return masked.logsumexp(1).view(heads, -1)[:, :rows]


def drift_overshoot(q, anchor, centroid, log_z, kept_lse, bos, bos_omitted, exact_log_z, scale):
    """Per-row diagnostics for one held call.

    q, anchor and centroid are [head, row, dim]. The rest are [head, row].
    ``log_z`` is the static tail normalizer from the refresh call, which
    excludes BOS. ``exact_log_z`` covers every omitted token, including BOS
    when tile 0 is omitted, so it is compared with the folded estimates.
    Returns ``{metric: (values, valid)}``.
    """
    drift = scale * ((q.float() - anchor.float()) * centroid.float()).sum(-1)
    z0 = log_z.float()
    zd = z0 + drift
    kz = kept_lse.float()
    tail = torch.isfinite(z0)
    folded = tail | bos_omitted
    z0f, zdf = bos_fold(z0, bos.float(), bos_omitted), bos_fold(zd, bos.float(), bos_omitted)
    exact = exact_log_z.float()
    checked = folded & torch.isfinite(exact)
    weight = lambda z: torch.sigmoid(z - kz)
    static_error, drift_error = (z0f - exact).abs(), (zdf - exact).abs()
    return dict(
        abs_drift_logit=(drift.abs(), tail),
        merge_weight_shift=((weight(zd) - weight(z0)).abs(), tail),
        effective_merge_weight_shift=((weight(zdf) - weight(z0f)).abs(), folded),
        static_logz_error=(static_error, checked),
        drift_logz_error=(drift_error, checked),
        static_weight_error=((weight(z0f) - weight(exact)).abs(), checked),
        drift_weight_error=((weight(zdf) - weight(exact)).abs(), checked),
        exact_tail_weight=(weight(exact), checked),
        drift_worse=((drift_error > static_error).float(), checked),
    )


def describe(values):
    """Distribution summary for one 1-D sample."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return dict(rows=0, mean=None, median=None, p90=None, p99=None, max=None)
    q = np.quantile(values, QUANTILES)
    return dict(rows=int(values.size), mean=float(values.mean()), median=float(q[0]),
                p90=float(q[1]), p99=float(q[2]), max=float(values.max()))


def _counts(anchor, ids):
    kept = np.array([anchor[i][0] for i in ids], dtype=np.float64)
    eligible = np.array([anchor[i][1] for i in ids], dtype=np.float64)
    return kept, eligible


def interpolated_skip(anchor_a, anchor_b, ids, lam):
    """Eligible-weighted skip after interpolating per-task counts with weight ``lam``."""
    ka, ea = _counts(anchor_a, ids)
    kb, eb = _counts(anchor_b, ids)
    return 1 - ((1 - lam) * ka + lam * kb).sum() / ((1 - lam) * ea + lam * eb).sum()


def predict_full_skip(anchor_a, anchor_b, subset, panel, measured, *, bounds=(-1., 2.)):
    """Fit one interpolation weight on ``subset`` and predict skip on ``panel``.

    Anchors map task id to ``(kept_tiles, eligible_tiles)`` from complete
    full-panel cells at two epsilons; anchor B must skip more on the subset.
    Weights outside [0, 1] extrapolate linearly. Returns ``(skip, lam)``.
    """
    low, high = bounds
    f = lambda lam: interpolated_skip(anchor_a, anchor_b, subset, lam) - measured
    if not f(low) < 0 < f(high):
        raise ValueError("Measured subset skip lies outside the extrapolation bounds")
    for _ in range(80):
        middle = (low + high) / 2
        low, high = (middle, high) if f(middle) < 0 else (low, middle)
    lam = (low + high) / 2
    return interpolated_skip(anchor_a, anchor_b, panel, lam), lam


def next_epsilon(points, target):
    """Piecewise-linear inverse of ``points = [(epsilon, predicted skip)]`` at ``target``."""
    points = sorted(points)
    for (e0, s0), (e1, s1) in zip(points, points[1:]):
        if min(s0, s1) <= target <= max(s0, s1) and s0 != s1:
            return e0 + (target - s0) * (e1 - e0) / (s1 - s0)
    (e0, s0), (e1, s1) = points[:2] if target < points[0][1] else points[-2:]
    return e0 + (target - s0) * (e1 - e0) / (s1 - s0)
