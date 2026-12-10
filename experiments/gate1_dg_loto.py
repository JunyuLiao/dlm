"""Relative LOTO over the live DiffusionGemma paged KV layout."""
from __future__ import annotations

import math

import torch

from experiments.gate1_bvsa_allocation import head_budgets, quota_bounds
from experiments.gate1_bvsa_anchors import anchor_indices, force_anchor
from experiments.gate1_bvsa_kernels import shortlist_omission
from experiments.gate1_bvsa_selectors import LOTO, shortlist_log_total


def select_paged_loto(runtime, selector, q, cache, metadata, scale, budget, mandatory, splits, *,
                      allocate_heads=False, anchor_rule=None):
    from experiments.diffusiongemma_longbench_20261117 import kernels

    length = runtime.length
    n, heads, dim = q.shape
    units = heads * math.ceil(n / 128)
    tiles = math.ceil(length / 64)
    optional = tiles - len(mandatory)
    quota = selector.quota(budget, optional)
    keep = torch.zeros((units, tiles), device=q.device, dtype=torch.bool)
    keep[:, mandatory.start:mandatory.stop] = True
    if quota in (0, optional):
        if quota == optional:
            keep.fill_(True)
        return keep
    table = metadata.block_table[0]
    buffers = runtime.workspace(q, rank=0, with_value=False, allocate_kv=False)["stats"]
    logs = kernels.statistics(q, cache, None, scale, rows=32, buffers=buffers,
                              page_table=table, length=length).lm
    totals = logs.logsumexp(1)
    totals = totals.masked_fill(totals == -torch.inf, 0)
    scores = (logs - totals[:, None]).amax(-1)
    scores[:, mandatory.start:mandatory.stop] = -torch.inf
    floor, cap = quota_bounds(quota, optional)
    width = cap if allocate_heads else min(2 * quota, optional)
    candidates = scores.topk(width, dim=-1).indices
    if selector.name == "bvsa_loto_2b_selfref":
        support = keep.clone().scatter_(1, candidates, True)
        layout = kernels.fa4_layout(cache, table, length, kernels.make_lists(support), n, heads)
        flags = torch.zeros(layout[2].numel() - 1, device=q.device, dtype=torch.int32)
        reference = kernels.consume_paged_fa4(q, cache, layout, length, scale,
                                               num_splits=splits, bidirectional_flags=flags)
        totals = shortlist_log_total(logs, candidates, mandatory)
        if runtime.audit:
            runtime.counts["shortlist_reference_layer_calls"] += 1
            runtime.counts["shortlist_reference_tiles"] += candidates.numel() + units * len(mandatory)
    else:
        from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

        alias = cache.transpose(1, 2)
        reference = _flash_attn_fwd(
            q, alias[..., :dim], alias[..., dim:], cu_seqlens_q=metadata.query_start_loc,
            seqused_k=metadata.seq_lens, max_seqlen_q=metadata.max_query_len,
            max_seqlen_k=metadata.max_seq_len, page_table=metadata.block_table,
            softmax_scale=scale, causal=True, dynamic_causal=metadata.causal,
            pack_gqa=True, num_splits=splits,
        )[0]
        if runtime.audit:
            runtime.counts["dense_reference_layer_calls"] += 1
    core = 0 if allocate_heads else int(selector.alpha * quota)
    boundary = candidates[:, core:].contiguous()
    impact = shortlist_omission(q, cache[..., :dim], cache[..., dim:], reference, boundary, logs,
                                totals.contiguous(), scale, page_table=table, length=length,
                                relative=selector.name in LOTO)
    if allocate_heads:
        ranked, order = impact.sort(descending=True, stable=True, dim=1)
        qblocks = units // heads
        grouped = ranked.reshape(heads, qblocks, -1)
        quotas = torch.stack([head_budgets(grouped[:, qb], quota) for qb in range(qblocks)], dim=1).flatten()
        indices = candidates.gather(1, order)
        if runtime.audit:
            torch._assert_async(((quotas >= floor) & (quotas <= cap)).all(), "Paged head quota outside its bounds")
    else:
        selected = impact.topk(quota - core, dim=1).indices
        indices = torch.cat((candidates[:, :core], boundary.gather(1, selected)), dim=1)
        quotas = torch.full((units,), quota, dtype=torch.long, device=q.device)
    if anchor_rule:
        if mandatory.start != optional:
            raise ValueError("Protected previous-canvas tile must precede terminal mandatory support")
        forced = anchor_indices(anchor_rule, logs, optional, quota, runtime.current_start)
        if allocate_heads:
            forced = forced.masked_fill(quotas < 2, -1)
        keep |= force_anchor(indices, quotas, forced, tiles)
    else:
        keep.scatter_(1, indices, torch.arange(indices.shape[1], device=q.device)[None] < quotas[:, None])
    if runtime.audit:
        torch._assert_async(torch.isfinite(impact).all(), "Nonfinite paged LOTO")
        torch._assert_async(keep[:, mandatory.start:mandatory.stop].all(), "Missing mandatory paged tile")
        torch._assert_async((keep.sum(1) == quotas + len(mandatory)).all(), "Wrong paged LOTO quota")
        torch._assert_async(keep.sum() == units * (quota + len(mandatory)), "Wrong pooled paged quota")
        runtime.counts["discovery_qk_pairs"] += heads * n * length
        runtime.counts["discovery_qk_passes"] += 1
        runtime.counts["shortlist_rerank_tiles"] += boundary.numel()
    return keep
