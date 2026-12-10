"""Gate 1 fixed-budget selectors for native Q128 x KV64 keep maps."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

TILE = 64
QUERY_TILE = 128
LOTO = ("bvsa_loto_2b", "bvsa_loto_2b_selfref")
SHORTLIST = ("bvsa_shortlist_2b", "bvsa_shortlist_2b_selfref")
SELECTORS = ("exact_mass_b", "exact_mass_2b", "val_norm_mass", *SHORTLIST, *LOTO)


@dataclass(frozen=True)
class Selector:
    name: str
    alpha: float = 0.0

    def __post_init__(self):
        if self.name not in SELECTORS:
            raise ValueError(f"Unknown Gate 1 selector {self.name}")
        if self.alpha not in (0.0, 0.3, 0.5) or (self.alpha and self.name not in SHORTLIST):
            raise ValueError("Invalid mass-core fraction")

    def quota(self, budget, optional):
        return min(optional, budget * (2 if self.name == "exact_mass_2b" else 1))

    def select(self, log_mass, mandatory, budget, *, norms=None, omission=None, audit=False):
        """Select from [head * query tile, key tile, live row] log masses.

        `omission(indices, log_total)` evaluates just the supplied boundary
        tiles. Map selection and consumer compaction are independent.
        """
        units, tiles, _ = log_mass.shape
        if not 0 <= mandatory.start < mandatory.stop <= tiles:
            raise ValueError("Invalid mandatory tile interval")
        optional = tiles - len(mandatory)
        if not 0 <= budget <= optional:
            raise ValueError("Invalid optional tile budget")
        quota = self.quota(budget, optional)
        device = log_mass.device
        keep = torch.zeros((units, tiles), device=device, dtype=torch.bool)
        keep[:, mandatory.start:mandatory.stop] = True
        if quota == optional:
            keep.fill_(True)
        elif quota:
            log_total = torch.logsumexp(log_mass, dim=1)
            # Padded live rows in paged discovery have all -inf log masses.
            log_total = torch.where(log_total == -torch.inf, 0, log_total)
            scores = (log_mass - log_total[:, None]).amax(dim=-1)
            if self.name == "val_norm_mass":
                if norms is None or norms.shape != (units, tiles):
                    raise ValueError("Expected cached centroid norms per unit and tile")
                scores = scores.exp() * norms
            # An actual optional tile can have zero score, including for a
            # zero value centroid. Keep its rank above masked mandatory tiles.
            scores.clamp_(min=torch.finfo(scores.dtype).min)
            scores[:, mandatory.start:mandatory.stop] = -torch.inf
            if self.name in (*SHORTLIST, *LOTO):
                if omission is None:
                    raise ValueError("Shortlist selection requires an omission scorer")
                core = math.floor(self.alpha * quota)
                shortlist = scores.topk(min(2 * quota, optional), dim=1).indices
                boundary = shortlist[:, core:].contiguous()
                impact = omission(boundary, log_total.contiguous())
                if audit:
                    torch._assert_async(torch.isfinite(impact).all(), "Nonfinite omission score")
                complement = boundary.gather(1, impact.topk(quota - core, dim=1).indices)
                indices = torch.cat((shortlist[:, :core], complement), dim=1)
            else:
                indices = scores.topk(quota, dim=1).indices
            keep.scatter_(1, indices, True)
        if audit:
            torch._assert_async(keep[:, mandatory.start:mandatory.stop].all(), "Missing mandatory tile")
            torch._assert_async((keep.sum(dim=1) == quota + len(mandatory)).all(), "Wrong per-unit quota")
            torch._assert_async(keep.sum() == units * (quota + len(mandatory)), "Wrong pooled quota")
            bad = (log_mass == torch.inf) | log_mass.isnan()
            torch._assert_async(~bad.any(), "Nonfinite tile log mass")
        return keep


def prefix_budget(tiles, mandatory, skip, *, min_optional=1):
    if not 0 <= skip < 1 or not 0 <= mandatory <= tiles:
        raise ValueError("Invalid physical skip target or tile geometry")
    raw = math.ceil(tiles * (1 - skip) - 1e-9) - mandatory
    return min(tiles - mandatory, max(min_optional, raw))


def centroid_norms(values):
    """Norm of the mean BF16 value per complete, committed KV64 tile."""
    length, heads, dim = values.shape
    if length % TILE:
        raise ValueError("Centroid caching requires complete committed tiles")
    centroids = values.reshape(length // TILE, TILE, heads, dim).mean(dim=1, dtype=torch.float32)
    return centroids.to(values.dtype).float().norm(dim=-1).T.contiguous()


def pack_norms(norms, query_heads, query_rows, tiles):
    """Broadcast cached KV-head norms to the consumer's head/Q-block order."""
    kv_heads, prefix_tiles = norms.shape
    blocks = math.ceil(query_rows / QUERY_TILE)
    padded = torch.nn.functional.pad(norms, (0, tiles - prefix_tiles))
    return padded.repeat_interleave(query_heads // kv_heads * blocks, dim=0)


def relative_loto(log_p, conditional, reference):
    """Relative exact omission identity, with a stable complement in log space."""
    delta = (conditional.float() - reference.float()).norm(dim=-1)
    return (log_p.exp() * delta / (-log_p.expm1()).clamp_min(1e-6)
            / reference.float().norm(dim=-1).clamp_min(1e-6))


def shortlist_log_total(log_mass, candidates, mandatory):
    rows = log_mass.shape[-1]
    ids = candidates[..., None].expand(-1, -1, rows)
    small = torch.cat((log_mass.gather(1, ids), log_mass[:, mandatory.start:mandatory.stop]), dim=1)
    total = small.logsumexp(1)
    return total.masked_fill(total == -torch.inf, 0)


def torch_omission(q, k, v, reference, candidates, log_total, scale, *, relative=False):
    """Small Torch oracle for full-D BF16 conditional PV and FP32 scoring."""
    rows, heads, _ = q.shape
    qblocks = math.ceil(rows / QUERY_TILE)
    scores = []
    for unit, ids in enumerate(candidates):
        head, block = divmod(unit, qblocks)
        kv = head // (heads // k.shape[1])
        query = q[block * QUERY_TILE:(block + 1) * QUERY_TILE, head]
        ref = reference[block * QUERY_TILE:(block + 1) * QUERY_TILE, head]
        positions = ids[:, None] * TILE + torch.arange(TILE, device=q.device)
        valid = positions < k.shape[0]
        indices = positions.clamp_max(k.shape[0] - 1)
        logits = query.float() @ k[indices, kv].float().transpose(-2, -1) * scale
        logits.masked_fill_(~valid[:, None, :], -torch.inf)
        log_p = logits.logsumexp(-1) - log_total[unit, :len(query)]
        conditional = logits.softmax(dim=-1).to(v.dtype) @ v[indices, kv]
        if relative:
            scores.append(relative_loto(log_p, conditional, ref).amax(-1))
        else:
            scores.append((conditional.float() - ref.float()).norm(dim=-1).mul(log_p.exp()).amax(-1))
    return torch.stack(scores)
