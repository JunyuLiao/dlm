"""Reference math for the Gate 1.5 omitted-tail diagnostic.

The reference uses natural logarithms and FP32 arithmetic for BF16 inputs.
It is intended for synthetic checks and untimed state replay.
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Partition:
    log_z: torch.Tensor
    value: torch.Tensor


@dataclass(frozen=True)
class Tail:
    log_z: torch.Tensor
    value: torch.Tensor
    key: torch.Tensor

    def at(self, query, anchor, scale):
        return Partition(self.log_z + scale * ((query - anchor) * self.key).sum(-1), self.value)


def working(x):
    return x if x.dtype == torch.float64 else x.float()


def log_weights(logits):
    maximum = logits.amax(dim=-1, keepdim=True)
    center = maximum.masked_fill(maximum == -torch.inf, 0.)
    weights = (logits - center).exp()
    total = weights.sum(dim=-1, keepdim=True)
    log_z = (center + total.log()).squeeze(-1)
    return log_z, weights / total.masked_fill(total == 0, 1.)


def partition(logits, values, include):
    log_z, weights = log_weights(logits.masked_fill(~include, -torch.inf))
    return Partition(log_z, weights @ working(values))


def tail_summary(logits, keys, values, include):
    log_z, weights = log_weights(logits.masked_fill(~include, -torch.inf))
    return Tail(log_z, weights @ working(values), weights @ working(keys))


def merge(kept, tail):
    """Join disjoint partitions. An empty partition carries zero output."""
    log_z = torch.logaddexp(kept.log_z, tail.log_z)
    both_empty = log_z == -torch.inf
    difference = (tail.log_z - kept.log_z).masked_fill(both_empty, -torch.inf)
    fraction = difference.sigmoid()
    value = torch.lerp(working(kept.value), working(tail.value), fraction.unsqueeze(-1))
    return Partition(log_z, value), fraction


def bos_views(keys, values):
    """Alias logical token 0. No per-layer vector copy is needed."""
    return keys[..., :1, :], values[..., :1, :]


def bos_partition(query, key0, value0, scale, omitted):
    """A one-token partition in the omitted tail only where BOS was dropped."""
    logit = scale * (working(query) @ working(key0).transpose(-2, -1)).squeeze(-1)
    return Partition(logit.masked_fill(~omitted, -torch.inf), working(value0).expand_as(query))


def token_logits(query, keys, scale):
    return (working(query) @ working(keys).transpose(-2, -1)) * scale


def keep_tiles(score, mandatory, budget):
    """Select exactly B eligible optional tiles, with ascending-ID ties."""
    eligible = score.isfinite()
    optional = eligible & ~mandatory
    order = score.masked_fill(~optional, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    ranks = torch.arange(score.shape[-1], device=score.device)
    selected = ranks < optional.sum(-1, keepdim=True).clamp_max(budget)
    required = mandatory & eligible
    return required.clone().scatter_(-1, order, selected | required.gather(-1, order))


def tile_masks(length, mutable_start, tile_size=64, *, device=None):
    """Legal tokens and mandatory tiles for a fixed bidirectional GLOBAL row."""
    positions = torch.arange(-(-length // tile_size) * tile_size, device=device)
    positions = positions.view(-1, tile_size)
    valid = positions < length
    mandatory = ((positions >= mutable_start) & valid).any(-1)
    return valid, mandatory


def tile_summary(keys, values, valid):
    """Summarize [heads, tiles, tokens, dim] effective K/V over legal tokens."""
    valid = valid[..., None]
    count = valid.sum(-2).clamp_min(1)
    keys, values = working(keys), working(values)
    center = keys.masked_fill(~valid, 0.).sum(-2) / count
    value = values.masked_fill(~valid, 0.).sum(-2) / count
    radius = (keys - center.unsqueeze(-2)).norm(dim=-1).masked_fill(~valid.squeeze(-1), 0.).amax(-1)
    return center, value, radius


def hoeffding(query, anchor, scale, within_radius, center_radius, proxy_log_z, kept_log_z):
    """Real-arithmetic tail-normalizer certificate, with finite empty-tail limits."""
    query, anchor = working(query), working(anchor)
    a = abs(scale) * query.norm(dim=-1) * within_radius
    b = abs(scale) * (query - anchor).norm(dim=-1) * center_radius
    bound = (a.square() + b.square()) / 2
    odds = (proxy_log_z - kept_log_z).masked_fill(proxy_log_z == -torch.inf, -torch.inf)
    width = (odds + bound).sigmoid() - odds.sigmoid()
    return a, b, bound, width
