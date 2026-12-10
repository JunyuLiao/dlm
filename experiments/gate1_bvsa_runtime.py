"""Refresh the Gate 1 support without changing the native denoising sampler."""
from __future__ import annotations

import functools

import torch

from experiments.gate1_bvsa_kernels import shortlist_omission
from experiments.gate1_bvsa_selectors import (
    LOTO, TILE, centroid_norms, pack_norms, prefix_budget, shortlist_log_total,
)


class CommittedValueNorms:
    """Cache norms incrementally, reading only newly completed prefix tiles."""

    def __init__(self):
        self.cached = {}

    def clear(self):
        self.cached.clear()

    def get(self, layer, committed_tiles, values, page_table=None):
        norms = self.cached.get(layer)
        start = 0 if norms is None else norms.shape[1]
        if start > committed_tiles:
            raise ValueError("Committed prefix shrank inside a request")
        if start < committed_tiles:
            if page_table is None:
                new = values[start * TILE:committed_tiles * TILE]
            else:
                ps = values.shape[2]
                positions = torch.arange(start * TILE, committed_tiles * TILE, device=values.device)
                new = values[page_table[positions // ps].long(), :, positions % ps, :]
            update = centroid_norms(new)
            norms = update if norms is None else torch.cat((norms, update), dim=1)
            self.cached[layer] = norms
        return norms


class LladaSelection:
    def __init__(self, runtime, selector, skip, kernels, workspace, fa4):
        self.selector, self.skip, self.fa4 = selector, skip, fa4
        self.runtime = runtime
        self.kernels, self.workspace = kernels, workspace
        self.maps = {}
        self.norms = CommittedValueNorms()
        reset, block = runtime.reset, runtime.block

        def request():
            self.maps.clear()
            self.norms.clear()
            return reset()

        def canvas(start, end):
            self.maps.clear()
            return block(start, end)

        runtime.reset, runtime.block = request, canvas

    def refresh_map(self, q, k, v, layer, scale, *, event, audit):
        tiles = (k.shape[2] + TILE - 1) // TILE
        optional = tiles - 1
        budget = prefix_budget(tiles, 1, self.skip)
        quota = self.selector.quota(budget, optional)
        if self.selector.name in LOTO:
            return self.loto_map(q, k, v, scale, quota, event=event, audit=audit)
        if quota == optional:
            keep = torch.ones((q.shape[1], tiles), device=q.device, dtype=torch.bool)
            return keep, None, 0, 0
        stats = event("discovery_qk", self.kernels.summaries, q, k, None, scale, self.workspace)
        args = {}
        reference_calls, rerank_tiles = 0, 0
        if self.selector.name == "val_norm_mass":
            norms = event("committed_value_norms", self.norms.get, layer, optional, v[0].transpose(0, 1))
            args["norms"] = pack_norms(norms, q.shape[1], q.shape[2], tiles)
        elif self.selector.name == "bvsa_shortlist_2b":
            reference = event("dense_refresh_reference", self.fa4.dense_plain, q, k, v, scale)[0]
            token_major = [x[0].transpose(0, 1) for x in (q, k, v)]

            def omission(indices, totals):
                return shortlist_omission(*token_major, reference, indices, stats.log_mass, totals, scale)

            args["omission"] = omission
            reference_calls = 1
            rerank_tiles = q.shape[1] * (min(2 * quota, optional) - int(self.selector.alpha * quota))
        keep = event("selection", self.selector.select, stats.log_mass, range(optional, tiles), budget,
                     audit=audit, **args)
        return keep, stats.invalid.any((1, 2)) if audit else None, reference_calls, rerank_tiles

    def loto_map(self, q, k, v, scale, quota, *, event, audit):
        heads = q.shape[1]
        tiles = (k.shape[2] + TILE - 1) // TILE
        optional = tiles - 1
        mandatory = range(optional, tiles)
        selfref = self.selector.name == "bvsa_loto_2b_selfref"
        keep = torch.zeros((heads, tiles), device=q.device, dtype=torch.bool)
        keep[:, optional] = True
        diag = None
        if quota in (0, optional):
            if quota == optional:
                keep.fill_(True)
            self.record_anchor_counts(keep, keep, keep, audit)
            return keep, None, 0, 0
        stats = event("discovery_qk", self.kernels.summaries, q, k, None, scale, self.workspace)
        log_mass = stats.log_mass
        totals = log_mass.logsumexp(1)
        log_scores = (log_mass[:, :optional] - totals[:, None]).amax(-1)
        # The two controls ran mass top-k with the mandatory score set to -inf.
        # Keep this tie order for same-state reconstruction.
        score_columns = torch.nn.functional.pad(log_scores, (0, 1), value=-torch.inf)
        candidates = score_columns.topk(min(2 * quota, optional), dim=1).indices
        if selfref:
            support = keep.clone().scatter_(1, candidates, True)
            lists = event("shortlist_compaction", self.fa4.block_sparse_tensors, support[None, :, None])
            reference = event("shortlist_refresh_reference", self.fa4.sparse_lists, q, k, v, lists, scale)[0]
            totals = shortlist_log_total(log_mass, candidates, mandatory)
        else:
            reference = event("dense_refresh_reference", self.fa4.dense_plain, q, k, v, scale)[0]
        token_major = [x[0].transpose(0, 1) for x in (q, k, v)]
        with_controls = audit and not selfref
        result = event("selection", shortlist_omission, *token_major, reference, candidates, log_mass,
                       totals.contiguous(), scale, relative=True, with_ordinary=with_controls)
        impact, diag = result if with_controls else (result, None)
        keep.scatter_(1, candidates.gather(1, impact.topk(quota, dim=1).indices), True)
        if audit:
            torch._assert_async(torch.isfinite(impact).all(), "Nonfinite relative omission score")
            torch._assert_async(keep[:, optional].all(), "Missing mandatory canvas tile")
            torch._assert_async((keep.sum(1) == quota + 1).all(), "Wrong relative LOTO quota")
            if selfref:
                self.runtime.counts["shortlist_reference_layer_calls"] += 1
                self.runtime.counts["shortlist_reference_tiles"] += support.numel() // tiles * (candidates.shape[1] + 1)
        if with_controls:
            mass_ids = score_columns.topk(quota, dim=1).indices
            core_count = int(.3 * quota)
            value = candidates[:, core_count:].gather(
                1, diag[:, core_count:].topk(quota - core_count, dim=1).indices,
            )
            value_ids = torch.cat((candidates[:, :core_count], value), dim=1)
            mass = torch.zeros_like(keep).scatter_(1, mass_ids, True)
            shortlist = torch.zeros_like(keep).scatter_(1, value_ids, True)
            self.record_anchor_counts(keep, mass, shortlist, audit)
        return keep, stats.invalid.any((1, 2)) if audit else None, int(not selfref), candidates.numel()

    def record_anchor_counts(self, loto, mass, shortlist, audit):
        if not audit or self.selector.name != "bvsa_loto_2b" or loto.shape[1] < 2:
            return
        alignment = "even" if self.runtime.block_start % TILE == 0 else "odd"
        counts = self.runtime.counts
        # One tiny device read per refresh. It sits outside clean timing and
        # reuses the LOTO PV and reference for both counterfactual controls.
        totals = torch.stack((loto, mass, shortlist))[:, :, (0, -2)].sum(dim=1).tolist()
        counts[f"anchor_{alignment}_eligible"] += loto.shape[0]
        for name, (sink, previous) in zip(("loto", "mass", "shortlist_alpha3"), totals, strict=True):
            counts[f"anchor_{alignment}_{name}_tile0"] += sink
            counts[f"anchor_{alignment}_{name}_previous"] += previous

    def route(self, q, k, v, layer, scale, call, *, event, audit):
        if q.shape[2] != 32:
            raise ValueError("Expected the native 32-token canvas")
        refresh = call % 4 == 0
        if refresh:
            keep, invalid, refs, rerank = self.refresh_map(q, k, v, layer, scale, event=event, audit=audit)
            lists = event("support_compaction", self.fa4.block_sparse_tensors, keep[None, :, None])
            self.maps[layer] = dict(keep=keep, lists=lists, bad=invalid, held=0, mismatch=None,
                                    reference_calls=refs, rerank_tiles=rerank)
        entry = self.maps[layer]
        out = event("consumer_refresh" if refresh else "consumer_held",
                    self.fa4.sparse_lists, q, k, v, entry["lists"], scale)
        return out, refresh, entry


def paged_selection(runtime, selector, q, cache, metadata, layer, scale, budget, mandatory, splits):
    from experiments.diffusiongemma_longbench_20261117 import kernels

    heads = q.shape[1]
    tiles = (runtime.length + TILE - 1) // TILE
    optional = tiles - len(mandatory)
    units = heads * ((q.shape[0] + 127) // 128)
    quota = selector.quota(budget, optional)
    if quota == optional:
        return torch.ones((units, tiles), device=q.device, dtype=torch.bool)
    table = metadata.block_table[0]
    workspace = runtime.workspace(q, rank=0, with_value=False, allocate_kv=False)
    stats = kernels.statistics(q, cache, None, scale, rows=32, buffers=workspace["stats"],
                               page_table=table, length=runtime.length)
    kwargs = {}
    if selector.name == "val_norm_mass":
        if mandatory.stop != tiles:
            raise ValueError("Value-norm cache requires a terminal current-canvas interval")
        norms = runtime.bvsa_value_norms.get(layer, mandatory.start, cache[..., 512:], table)
        kwargs["norms"] = pack_norms(norms, heads, q.shape[0], tiles)
    elif selector.name == "bvsa_shortlist_2b":
        from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

        alias = cache.transpose(1, 2)
        reference = _flash_attn_fwd(
            q, alias[..., :512], alias[..., 512:], cu_seqlens_q=metadata.query_start_loc,
            seqused_k=metadata.seq_lens, max_seqlen_q=metadata.max_query_len,
            max_seqlen_k=metadata.max_seq_len, page_table=metadata.block_table,
            softmax_scale=scale, causal=True, dynamic_causal=metadata.causal,
            pack_gqa=True, num_splits=splits,
        )[0]
        score = functools.partial(
            shortlist_omission, q, cache[..., :512], cache[..., 512:], reference,
            log_mass=stats.lm, scale=scale, page_table=table, length=runtime.length,
        )
        kwargs["omission"] = lambda candidates, totals: score(candidates, log_total=totals)
        if runtime.audit:
            runtime.counts["dense_reference_layer_calls"] += 1
            runtime.counts["shortlist_rerank_tiles"] += (
                units * (min(2 * quota, optional) - int(selector.alpha * quota))
            )
    if runtime.audit:
        runtime.counts["discovery_qk_pairs"] += heads * q.shape[0] * runtime.length
        runtime.counts["discovery_qk_passes"] += 1
    return selector.select(stats.lm, mandatory, budget, audit=runtime.audit, **kwargs)
