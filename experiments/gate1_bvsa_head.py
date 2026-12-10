"""Device-resident exact pooled head budgets for Gate 1."""
from __future__ import annotations

import torch

from experiments.gate1_bvsa_allocation import head_budgets, quota_bounds


def head_mask(selector, log_mass, mandatory, baseline, *, norms=None, bounds=None, audit=False):
    """Apply calibrated head quotas to mass or value-norm selector rankings."""
    if selector.name not in ("exact_mass_b", "val_norm_mass"):
        raise ValueError("This head allocator requires the mass or value-norm selector")
    heads, tiles, _ = log_mass.shape
    optional = mandatory.start
    if mandatory.stop != tiles or not 0 <= baseline <= optional:
        raise ValueError("Expected fixed native prefix geometry")
    keep = torch.zeros((heads, tiles), device=log_mass.device, dtype=torch.bool)
    keep[:, mandatory.start:] = True
    if baseline:
        log_total = log_mass.logsumexp(dim=1, keepdim=True)
        safe_total = log_total.masked_fill(log_total == -torch.inf, 0)
        mass = (log_mass - safe_total).exp().amax(-1)[:, :optional]
        rank_score = mass
        if selector.name == "val_norm_mass":
            if norms is None or norms.shape != (heads, tiles):
                raise ValueError("Expected precomputed centroid norms")
            rank_score = mass * norms[:, :optional]
        order = rank_score.argsort(descending=True, stable=True, dim=1)
        # The normalized value-norm score establishes its own rank marginal.
        # Use the same order for allocation and selection so a tied quota
        # corresponds to a realizable contiguous rank prefix.
        quotas = head_budgets(rank_score.gather(1, order), baseline, bounds=bounds)
        counts = torch.arange(optional, device=log_mass.device)[None] < quotas[:, None]
        keep.scatter_(1, order, counts)
        if audit:
            floor, cap = quota_bounds(baseline, optional) if bounds is None else bounds
            torch._assert_async(((quotas >= floor) & (quotas <= cap)).all(), "Head quota outside bounds")
            torch._assert_async((keep[:, :optional].sum(1) == quotas).all(), "Head keep count changed")
    if audit:
        torch._assert_async(keep[:, optional:].all(), "Missing mandatory canvas tile")
        torch._assert_async(keep.sum() == heads * (baseline + len(mandatory)), "Wrong pooled quota")
    return keep
