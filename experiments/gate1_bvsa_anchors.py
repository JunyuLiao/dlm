"""Optional structural anchors paid from the selector's existing quota."""
from __future__ import annotations

import torch

ANCHORS = (
    "anchor_sink0_uncond", "anchor_prev_even", "anchor_cond_gated",
    "anchor_prev_even_cond", "anchor_sink0_cond",
)


def anchor_indices(rule, log_mass, optional, budget, block_start):
    """Return one optional anchor per head, or -1 for an unforced head."""
    heads = log_mass.shape[0]
    device = log_mass.device
    none = torch.full((heads,), -1, device=device, dtype=torch.long)
    if rule is None or optional == 0 or budget == 0:
        return none
    if rule not in ANCHORS:
        raise ValueError("Unknown anchor rule")
    if rule == "anchor_sink0_uncond":
        return torch.zeros_like(none)
    minimum = 8 if rule == "anchor_cond_gated" else 4 if rule.endswith("_cond") else 1
    if optional < minimum or budget < 2:
        return none
    even = block_start % 64 == 0
    previous = torch.full_like(none, optional - 1) if even else none
    if rule in ("anchor_prev_even", "anchor_prev_even_cond"):
        return previous
    probability = (log_mass[:, 0] - log_mass.logsumexp(1)).exp().amax(-1)
    fallback = previous if rule == "anchor_cond_gated" else none
    # Both anchors can fire. Give the high-mass sink the one permitted slot.
    return torch.where(probability >= .15, 0, fallback)


def force_anchor(indices, quotas, forced, tiles):
    """Replace the last retained dynamic tile when the picked anchor is absent."""
    rank = torch.arange(indices.shape[1], device=indices.device)[None]
    selected = rank < quotas[:, None]
    missing = (forced >= 0) & ~((indices == forced[:, None]) & selected).any(1)
    indices = torch.where(missing[:, None] & (rank == quotas[:, None] - 1), forced[:, None], indices)
    # A forced index can also appear below the selected rank cutoff.
    retained = torch.zeros((indices.shape[0], tiles), device=indices.device, dtype=torch.int32)
    return retained.scatter_add_(1, indices, selected.int()) != 0
