"""Apply the D-023 quota and ordinary omission score to paged GLOBAL attention."""
from __future__ import annotations

import math

import torch

from experiments.gate1_bvsa_allocation import head_budgets, tight_head_bounds
from experiments.gate1_bvsa_kernels import shortlist_omission
from experiments.gate1_bvsa_selectors import shortlist_log_total
from experiments.gate1_vdir import CommittedValueRMS, head_vdir_bounds, normalize_impact


def paged_vdir_map(runtime, selector, q, cache, metadata, layer, scale, budget, mandatory, splits, *,
                   probability_quotas=False):
    from experiments.diffusiongemma_longbench_20261117 import kernels

    length = runtime.length
    rows, heads, dim = q.shape
    tiles = math.ceil(length / 64)
    if mandatory.stop != tiles:
        raise ValueError("D-023 requires terminal mandatory canvas tiles")
    optional = mandatory.start
    blocks = math.ceil(rows / 128)
    units = heads * blocks
    keep = torch.zeros((units, tiles), dtype=torch.bool, device=q.device)
    keep[:, mandatory.start:] = True
    if budget == optional or budget == 0:
        return torch.ones_like(keep) if budget == optional else keep

    table = metadata.block_table[0]
    buffers = runtime.workspace(q, rank=0, with_value=False, allocate_kv=False)["stats"]
    logs = kernels.statistics(q, cache, None, scale, rows=32, buffers=buffers, page_table=table, length=length).lm
    totals = logs.logsumexp(1)
    totals = totals.masked_fill(totals == -torch.inf, 0)
    scores = (logs - totals[:, None]).amax(-1)
    scores[:, mandatory.start:] = -torch.inf
    bounds = tight_head_bounds(budget, optional) if probability_quotas else head_vdir_bounds(budget, optional)
    floor, width = bounds
    candidates = scores.topk(width, dim=-1).indices

    if selector.name == "bvsa_shortlist_2b_selfref":
        support = keep.clone().scatter_(1, candidates, True)
        layout = kernels.fa4_layout(cache, table, length, kernels.make_lists(support), rows, heads)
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

    values = cache[..., dim:]
    impact = shortlist_omission(q, cache[..., :dim], values, reference, candidates, logs,
                                totals.contiguous(), scale, page_table=table, length=length)
    ranked, ranked_ids = impact.sort(descending=True, stable=True, dim=1)
    if probability_quotas:
        ranked = scores.gather(1, candidates).exp()
    else:
        if not hasattr(runtime, "vdir_value_rms"):
            runtime.vdir_value_rms = CommittedValueRMS()
        rms = runtime.vdir_value_rms.get(layer, optional, values, table)
        ranked = normalize_impact(ranked, rms)
    marginals = ranked.reshape(heads, blocks, width)
    by_block = [head_budgets(marginals[:, b], budget, bounds=bounds) for b in range(blocks)]
    quotas = torch.stack(by_block, dim=1).flatten()

    ranks = torch.arange(width, device=q.device)[None, :]
    if selector.alpha:
        core = (quotas * 3) // 10
        ranked_ids = impact.masked_fill(ranks < core[:, None], torch.inf).argsort(dim=1, descending=True, stable=True)
    indices = candidates.gather(1, ranked_ids)
    keep.scatter_(1, indices, ranks < quotas[:, None])
    if runtime.audit:
        torch._assert_async(torch.isfinite(impact).all(), "Nonfinite ordinary paged omission")
        torch._assert_async(((quotas >= floor) & (quotas <= width)).all(), "Paged vdir head quota outside bounds")
        torch._assert_async(keep[:, mandatory.start:].all(), "Missing mandatory paged canvas")
        torch._assert_async((keep.sum(1) == quotas + len(mandatory)).all(), "Wrong paged vdir head quota")
        torch._assert_async((keep.sum(1).reshape(heads, blocks).sum(0) == heads * (budget + len(mandatory))).all(),
                            "Wrong paged vdir pooled quota")
        runtime.counts["discovery_qk_pairs"] += heads * rows * length
        runtime.counts["discovery_qk_passes"] += 1
        runtime.counts["shortlist_rerank_tiles"] += candidates.numel()
    return keep
