"""Native LLaDA execution for coarse layer, phase and refresh arms."""
from __future__ import annotations

from functools import lru_cache
from contextlib import contextmanager
from collections import Counter

import torch

from experiments.gate1_bvsa_allocation import (
    RefreshClock, head_budgets, layer_budgets, nonzero_layer_bounds, phase_budget, quota_bounds, tight_head_bounds,
)
from experiments.gate1_bvsa_anchors import ANCHORS, anchor_indices, force_anchor
from experiments.gate1_bvsa_head import head_mask
from experiments.gate1_bvsa_kernels import shortlist_omission
from experiments.gate1_bvsa_runtime import LladaSelection
from experiments.gate1_bvsa_selectors import LOTO, SHORTLIST, pack_norms, prefix_budget, shortlist_log_total
from experiments.gate1_llada_progress import install_progress_observer
from experiments.gate1_vdir import CommittedValueRMS, head_vdir_bounds, normalize_impact


HEAD_ALLOCATIONS = ("alloc_head_calibrated", "alloc_head_vdir", "alloc_head_p_tight")


class CanvasPolicy:
    def __init__(self, allocation="uniform", refresh="refresh_r4", delta=None, *,
                 early=1.5, late=.5, threshold=.5, layer_errors=None, anchor=None, collect_counts=False,
                 length=None, layer1=False, value_tail=False):
        if allocation not in ("uniform", "alloc_length", "alloc_step", "alloc_layer", *HEAD_ALLOCATIONS):
            raise ValueError("Unknown LLaDA allocation")
        if (allocation == "alloc_layer" or layer1) and (layer_errors is None or len(layer_errors) != 20):
            raise ValueError("A calibrated tail error is required for each GLOBAL layer")
        self.allocation = allocation
        self.clock = RefreshClock(refresh, delta)
        self.early, self.late = early, late
        self.threshold = threshold
        self.layer_errors = tuple(layer_errors or ())
        if anchor is not None and anchor not in ANCHORS:
            raise ValueError("Unknown structural anchor policy")
        if allocation == "alloc_length" and length is None:
            raise ValueError("Length allocation requires a frozen length law")
        self.anchor, self.length = anchor, length
        self.collect_counts = collect_counts
        self.layer1, self.value_tail = layer1, value_tail
        self.phase_counts = Counter()
        self.tail_sum = Counter()
        self.tail_n = Counter()
        self.call = self.unmasked = self.canvas_tokens = None
        self.observed_refresh = False

    def bind(self, harness):
        return install_progress_observer(harness.model, self.observe)

    def observe(self, call, unmasked, canvas_tokens):
        self.call, self.unmasked, self.canvas_tokens = call, unmasked, canvas_tokens
        self.observed_refresh = self.clock.refresh(call, unmasked, canvas_tokens)

    def should_refresh(self, call, previous_budget, budget):
        if self.call != call:
            raise RuntimeError("Native progress and layer call diverged")
        return self.observed_refresh or previous_budget != budget

    @lru_cache(maxsize=256)
    def layer_quotas(self, tiles, baseline):
        if self.layer1:
            if self.allocation == "alloc_head_p_tight":
                bounds = nonzero_layer_bounds(baseline, tiles - 1)
            else:
                bounds = (min(baseline, 1), min(tiles - 1, max(3, 2 * baseline - 1)))
            return layer_budgets(self.layer_errors, baseline, tiles - 1, bounds=bounds)
        return layer_budgets(self.layer_errors, baseline, tiles - 1)

    def budget(self, tiles, baseline, layer):
        if self.length is not None:
            baseline = self.length.quota(baseline, tiles - 1)
        if self.allocation == "alloc_step":
            return phase_budget(tiles - 1, baseline, self.unmasked, self.canvas_tokens,
                                early=self.early, late=self.late, threshold=self.threshold)
        use_layer1 = self.layer1 and (self.allocation != "alloc_head_p_tight" or (tiles - 1 >= 5 and baseline > 0))
        if self.allocation == "alloc_layer" or use_layer1:
            return self.layer_quotas(tiles, baseline)[layer]
        return baseline

    def head_bounds(self, budget, optional):
        if self.allocation == "alloc_head_vdir":
            return head_vdir_bounds(budget, optional)
        if self.allocation == "alloc_head_p_tight":
            return tight_head_bounds(budget, optional)
        return quota_bounds(budget, optional)


class PolicySelection(LladaSelection):
    """Reuse the fixed selector refresh implementation with explicit quotas."""

    def __init__(self, runtime, selector, skip, kernels, workspace, fa4, policy=None):
        super().__init__(runtime, selector, skip, kernels, workspace, fa4)
        self.policy = policy
        self.value_rms = CommittedValueRMS()
        if policy.allocation == "alloc_head_vdir" or policy.value_tail:
            reset = runtime.reset

            def clear_rms():
                self.value_rms.clear()
                return reset()

            runtime.reset = clear_rms

    def calculate(self, q, k, v, layer, scale, budget, *, event, audit):
        tiles = (k.shape[2] + 63) // 64
        optional = tiles - 1
        quota = self.selector.quota(budget, optional)
        if quota == optional and not self.policy.collect_counts:
            return torch.ones((q.shape[1], tiles), device=q.device, dtype=torch.bool), None, 0, 0
        if quota == 0:
            keep = torch.zeros((q.shape[1], tiles), device=q.device, dtype=torch.bool)
            keep[:, optional:] = True
            return keep, None, 0, 0
        stats = event("discovery_qk", self.kernels.summaries, q, k, None, scale, self.workspace)
        if self.policy.collect_counts and not self.policy.value_tail:
            mass = (stats.log_mass - stats.log_mass.logsumexp(1, keepdim=True)).exp()
            ranks = mass[:, :optional].amax(-1).topk(quota, dim=1).indices
            tail = (1 - mass[:, optional:].sum(1) - mass.gather(1, ranks[:, :, None].expand(
                -1, -1, mass.shape[-1],
            )).sum(1)).clamp_min(0).mean()
            self.policy.tail_sum[layer] += float(tail)
            self.policy.tail_n[layer] += 1
        if self.selector.name in (*LOTO, *SHORTLIST):
            return self.direction_map(q, k, v, layer, scale, budget, quota, stats, event=event, audit=audit)
        args = {}
        reference_calls, rerank_tiles = 0, 0
        if self.selector.name == "val_norm_mass":
            norms = event("committed_value_norms", self.norms.get, layer, optional, v[0].transpose(0, 1))
            args["norms"] = pack_norms(norms, q.shape[1], q.shape[2], tiles)
        mandatory = range(optional, tiles)
        if self.policy.allocation in HEAD_ALLOCATIONS:
            bounds = self.policy.head_bounds(budget, optional)
            keep = event("selection", head_mask, self.selector, stats.log_mass, mandatory, budget,
                         audit=audit, bounds=bounds, **args)
        else:
            keep = event("selection", self.selector.select, stats.log_mass, mandatory, budget,
                         audit=audit, **args)
        return keep, stats.invalid.any((1, 2)) if audit else None, reference_calls, rerank_tiles

    def direction_map(self, q, k, v, layer, scale, budget, quota, stats, *, event, audit):
        logs = stats.log_mass
        heads, tiles, _ = logs.shape
        optional = tiles - 1
        mandatory = range(optional, tiles)
        totals = logs.logsumexp(1)
        score = (logs - totals[:, None]).amax(-1)
        score[:, optional:] = -torch.inf
        vdir = self.policy.allocation == "alloc_head_vdir"
        by_head = self.policy.allocation in HEAD_ALLOCATIONS
        bounds = self.policy.head_bounds(budget, optional)
        floor, cap = bounds
        width = cap if by_head else min(2 * quota, optional)
        candidates = score.topk(width, dim=1).indices
        forced = anchor_indices(self.policy.anchor, logs, optional, quota, self.runtime.block_start)
        ref_name = self.selector.name
        selfref = ref_name.endswith("_selfref")
        keep = torch.zeros((heads, tiles), device=q.device, dtype=torch.bool)
        keep[:, optional:] = True
        if selfref:
            support = keep.clone().scatter_(1, candidates, True)
            lists = event("shortlist_compaction", self.fa4.block_sparse_tensors, support[None, :, None])
            ref = event("shortlist_refresh_reference", self.fa4.sparse_lists, q, k, v, lists, scale)[0]
            totals = shortlist_log_total(logs, candidates, mandatory)
        else:
            ref = event("dense_refresh_reference", self.fa4.dense_plain, q, k, v, scale)[0]
        tokens = [x[0].transpose(0, 1) for x in (q, k, v)]
        impact = event("selection", shortlist_omission, *tokens, ref, candidates, logs,
                       totals.contiguous(), scale, relative=ref_name in LOTO)
        if vdir or self.policy.value_tail:
            rms = event("committed_value_rms", self.value_rms.get, layer, optional, tokens[2])
        if self.policy.value_tail:
            marginal = normalize_impact(impact, rms)
            tail = marginal.sort(descending=True, dim=1).values[:, quota:]
            self.policy.tail_sum[layer] += float(tail.sum(1).mean())
            self.policy.tail_n[layer] += 1
        if audit:
            torch._assert_async(torch.isfinite(impact).all(), "Nonfinite shortlist score")
        if by_head:
            ranked, order = impact.sort(descending=True, stable=True, dim=1)
            if vdir:
                ranked = normalize_impact(ranked, rms)
            elif ref_name not in LOTO:
                # The fallback retains its ordinary, dimensionful value score
                # for within-head selection. Use probability over the full
                # support for the cross-head competition.
                ranked = score.gather(1, candidates).exp()
            quotas = head_budgets(ranked, budget, bounds=bounds)
            if self.selector.alpha:
                core = (quotas * 3) // 10 if self.selector.alpha == .3 else quotas // 2
                mass_rank = torch.arange(width, device=q.device).expand(heads, -1)
                ranks = impact.masked_fill(mass_rank < core[:, None], torch.inf)
                order = ranks.argsort(descending=True, stable=True, dim=1)
            if audit:
                torch._assert_async(((quotas >= floor) & (quotas <= cap)).all(), "Wrong bounded head quota")
        else:
            core = int(self.selector.alpha * quota)
            core_ranks = torch.arange(core, device=q.device).expand(heads, -1)
            ranked = impact[:, core:].topk(quota - core, dim=1).indices + core
            order = torch.cat((core_ranks, ranked), dim=1)
            quotas = torch.full((heads,), quota, device=q.device, dtype=torch.long)
        indices = candidates.gather(1, order)
        rank = torch.arange(indices.shape[1], device=q.device)[None]
        selected = rank < quotas[:, None]
        if self.policy.anchor is not None:
            if by_head:
                forced = forced.masked_fill(quotas < 2, -1)
            keep |= force_anchor(indices, quotas, forced, tiles)
        else:
            keep.scatter_(1, indices, selected)
        if audit:
            torch._assert_async(keep[:, optional:].all(), "Missing mandatory canvas tile")
            torch._assert_async((keep.sum(1) == quotas + 1).all(), "Wrong per-head keep count")
            torch._assert_async(keep.sum() == heads * (quota + 1), "Wrong pooled keep count")
            torch._assert_async(((forced < 0) | keep.gather(1, forced.clamp_min(0)[:, None]).flatten()).all(),
                                "Forced anchor missing")
        return keep, stats.invalid.any((1, 2)) if audit else None, int(not selfref), candidates.numel()

    def route(self, q, k, v, layer, scale, call, *, event, audit):
        if self.policy is None:
            return super().route(q, k, v, layer, scale, call, event=event, audit=audit)
        if q.shape[2] != 32:
            raise ValueError("Expected the native 32-token canvas")
        tiles = (k.shape[2] + 63) // 64
        baseline = prefix_budget(tiles, 1, self.skip)
        budget = self.policy.budget(tiles, baseline, layer)
        if self.policy.collect_counts and layer == 0:
            self.policy.phase_counts[tiles - 1, self.policy.unmasked] += 1
        previous = self.maps.get(layer)
        refresh = self.policy.should_refresh(call, None if previous is None else previous["budget"], budget)
        if refresh:
            if (budget == baseline and self.policy.anchor is None and not self.policy.collect_counts
                    and self.policy.allocation not in HEAD_ALLOCATIONS
                    and self.selector.name != "bvsa_shortlist_2b_selfref"):
                keep, invalid, refs, rerank = self.refresh_map(q, k, v, layer, scale, event=event, audit=audit)
            else:
                keep, invalid, refs, rerank = self.calculate(
                    q, k, v, layer, scale, budget, event=event, audit=audit,
                )
            lists = event("support_compaction", self.fa4.block_sparse_tensors, keep[None, :, None])
            self.maps[layer] = dict(keep=keep, lists=lists, bad=invalid, held=0, mismatch=None, budget=budget,
                                    reference_calls=refs, rerank_tiles=rerank)
        entry = self.maps[layer]
        out = event("consumer_refresh" if refresh else "consumer_held",
                    self.fa4.sparse_lists, q, k, v, entry["lists"], scale)
        return out, refresh, entry


@contextmanager
def bind_policy(policy, *, benchmark):
    """Bind a policy to a dedicated worker and restore the shared entry points."""
    from experiments import gate0_llada_external_runner as ruler
    from experiments import gate1_bvsa_runtime as common

    class BoundSelection(PolicySelection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, policy=policy, **kwargs)

    def bind_load(cls):
        original = cls.load

        def load(harness, install=True):
            ready = original(harness, install=False)
            harness.source_changes["gate1_canvas_progress"] = policy.bind(harness)
            if install:
                harness.install()
            return ready

        cls.load = load
        return original

    source_class = original_load = original_build = None
    try:
        if benchmark == "ruler4k":
            from scripts.ruler import llada4k_runtime as rt

            original_build = rt.build

            def build(root, *, stage_kv=True):
                attention, worker, cti = rt.modules("llada22")
                original = bind_load(worker.ModelHarness)
                try:
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.set_num_threads(4)
                    harness = worker.ModelHarness(root, "llada22").load()
                    adapter = rt.Adapter(harness, attention, cti, rt.local("llada_value_online"),
                                         rt.load_kernels(), stage_kv=stage_kv)
                    return harness, adapter
                finally:
                    worker.ModelHarness.load = original

            rt.build = build
        else:
            from experiments.numerical_qk_reuse.multi_model_runtime import ModelHarness

            source_class = ModelHarness
            original_load = bind_load(source_class)
        ruler.LladaSelection = common.LladaSelection = BoundSelection
        yield
    finally:
        ruler.LladaSelection = common.LladaSelection = LladaSelection
        if original_build is not None:
            rt.build = original_build
        if source_class is not None:
            source_class.load = original_load
