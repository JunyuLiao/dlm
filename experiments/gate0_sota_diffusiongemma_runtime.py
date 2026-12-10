"""Native DiffusionGemma runtime adapter for the four Gate 0 external ports."""
from __future__ import annotations

import math
import os

import torch

from experiments.gate0_sota_selectors import EXTERNAL, SelectorState, config, receipt, select_torch, tile_probabilities
from experiments.gate1_bvsa_selectors import LOTO, prefix_budget
from experiments.diffusiongemma_longbench_20261117 import kernels
from experiments.diffusiongemma_longbench_20261117.runtime import GLOBAL, Runtime


class Gate0Runtime(Runtime):
    """Reuse the native gather and FA4 consumer while replacing only selection."""

    bvsa_selector = None
    bvsa_policy = None

    def reset(self, prompt_length):
        if self.bvsa_selector is not None:
            from experiments.gate1_bvsa_runtime import CommittedValueNorms

            self.bvsa_value_norms = CommittedValueNorms()
            if hasattr(self, "vdir_value_rms"):
                self.vdir_value_rms.clear()
            self.bvsa_unmasked = 0
            self.bvsa_clock = None
            self.bvsa_clock_coordinate = None
        return super().reset(prompt_length)

    def after_sampler(self, accepted, top, prob):
        if self.bvsa_policy is not None and self.phase == "denoise":
            from experiments.diffusiongemma_longbench_20261117.runtime import native

            if native.STATE.get("active"):
                live = self.current_end - self.current_start
                self.bvsa_unmasked = int(accepted.reshape(-1)[:live].sum())
            return
        return super().after_sampler(accepted, top, prob)

    def attention(self, impl, layer, q, key, value, cache, metadata, output, *args, **kwargs):
        name = self.arm.removeprefix("gate0_")
        bvsa = self.bvsa_selector if self.arm.startswith("gate1_") else None
        if name not in EXTERNAL and bvsa is None:
            return super().attention(impl, layer, q, key, value, cache, metadata, output, *args, **kwargs)
        index = int(layer.layer_name.split("layers.", 1)[1].split(".", 1)[0])
        if self.phase != "denoise" or index not in GLOBAL:
            return super().attention(impl, layer, q, key, value, cache, metadata, output, *args, **kwargs)
        assert impl.head_size == 512 and impl.num_heads == 16 and impl.num_kv_heads == 2 and impl.scale == 1.0
        n = metadata.num_actual_tokens
        length = self.length
        qb, jt, units = math.ceil(n / 128), math.ceil(length / 64), 16 * math.ceil(n / 128)
        table = metadata.block_table[0]
        signature = (index, length, n, self.current_start, self.current_end)
        call_idx = self.call - 1
        previous = self.maps.get(signature)
        state = SelectorState(call_idx, None if previous is None else previous["keep"])
        mandatory = range(self.current_start // 64, math.ceil(self.current_end / 64))
        # Use the exact optional tile budget requested by the frozen cell. The
        # caller has already converted its target to an integer budget.
        target_skip = os.environ.get("GATE0_TARGET_SKIP")
        if target_skip is None:
            budget = int(self.mass_optional_budget)
        elif bvsa is not None:
            budget = prefix_budget(jt, len(mandatory), float(target_skip))
        else:
            optional_tiles = max(0, jt - (self.current_end + 63) // 64 + self.current_start // 64)
            budget = 0 if optional_tiles == 0 else max(
                1, round((1.0 - float(target_skip)) * optional_tiles)
            )
        if bvsa is None:
            selector = config(name, budget, block_size=256)
            refresh = selector.refresh(state)
            dense_seed = call_idx < selector.seed_calls
        else:
            budget = min(budget, jt - len(mandatory))
            refresh = call_idx % 4 == 0
            dense_seed = False
            if self.bvsa_policy:
                budget, refresh = self.bvsa_policy.for_layer(self, index, budget, jt - len(mandatory), call_idx)
                refresh |= previous is None or previous["optional_budget"] != budget
        if refresh:
            indices = torch.arange(jt, device=q.device)
            mapping = (indices >= mandatory.start) & (indices < mandatory.stop)
            splits = self.consumer_splits(impl, q, metadata) if self.consumer_splits else 1
            if dense_seed:
                keep = torch.ones((units, jt), device=q.device, dtype=torch.bool)
            elif bvsa is not None:
                if self.bvsa_policy and self.bvsa_policy.allocation in ("alloc_head_vdir", "alloc_head_p_tight"):
                    from experiments.gate1_dg_vdir import paged_vdir_map

                    keep = paged_vdir_map(self, bvsa, q[:n], cache, metadata, index, impl.scale,
                                          budget, mandatory, splits,
                                          probability_quotas=self.bvsa_policy.allocation == "alloc_head_p_tight")
                elif bvsa.name in LOTO or (self.bvsa_policy and bvsa.name == "bvsa_shortlist_2b"):
                    from experiments.gate1_dg_loto import select_paged_loto

                    policy = self.bvsa_policy
                    keep = select_paged_loto(
                        self, bvsa, q[:n], cache, metadata, impl.scale, budget, mandatory, splits,
                        allocate_heads=policy is not None and policy.allocation == "alloc_head_calibrated",
                        anchor_rule=policy.anchor if policy else None,
                    )
                else:
                    from experiments.gate1_bvsa_runtime import paged_selection

                    keep = paged_selection(self, bvsa, q[:n], cache, metadata, index, impl.scale,
                                           budget, mandatory, splits)
            else:
                workspace = self.workspace(q, rank=0, with_value=False, allocate_kv=False)
                stats = kernels.statistics(q[:n], cache, None, impl.scale, rows=32,
                                           buffers=workspace["stats"], page_table=table, length=length)
                scores = stats.maximum if name == "step_dllm" else tile_probabilities(stats.lm)
                keep = select_torch(name, scores, mandatory, optional_budget=budget,
                                    state=state, block_size=256)
                if self.audit:
                    torch._assert_async((keep | ~mapping[None, :]).all(), "missing mandatory support")
                    expected = units * (len(mandatory) + min(budget, jt - len(mandatory)))
                    torch._assert_async(keep.sum() == expected, "external selector quota mismatch")
                    self.counts["discovery_qk_pairs"] += 16 * n * length
                    self.counts["discovery_qk_passes"] += 1
                    if self.snapshot is not None:
                        k, v = kernels.gather(cache, table, length, 512)
                        self.snapshot(self, q[:n], k, v, index, impl.scale)
            entry = dict(keep=keep, layer=index, length=length, nquery=n,
                         current_start=self.current_start, current_end=self.current_end,
                         canvas=self.canvas, first=0, history=0, held=0, mandatory=mapping, optional_budget=budget,
                         lists=kernels.make_lists(keep))
            entry["fa4_layout"] = kernels.fa4_layout(cache, table, length, entry["lists"], n, 16)
            entry["num_splits"] = splits
            self.maps[signature] = entry
            if self.audit:
                self.counts["refresh_layer_calls"] += 1
                self.entries.append(entry)
            if previous is not None:
                previous.pop("fa4_layout")
                previous.pop("lists")
        else:
            entry = self.maps[signature]
            if self.audit:
                self.counts["held_layer_calls"] += 1
        if self.audit:
            entry["first" if refresh and self.call == 1 else "history" if refresh else "held"] += 1
            self.counts["consumer_paged_calls"] += 1
            self.counts["consumer_fa4_launches"] += 1 if entry["fa4_layout"][3] else 2
            self.counts["dense_seed_layer_calls"] += int(dense_seed)
        flags = None
        if self.consumer_splits:
            packed_units = entry["fa4_layout"][2].numel() - 1
            flag_key = (q.device, packed_units)
            if flag_key not in self.denoising_flags:
                self.denoising_flags[flag_key] = torch.zeros(packed_units, device=q.device, dtype=torch.int32)
            flags = self.denoising_flags[flag_key]
        result = kernels.consume_paged_fa4(q[:n], cache, entry["fa4_layout"], length, impl.scale,
                                           num_splits=entry["num_splits"], bidirectional_flags=flags)
        output[:n].copy_(result)
        return output
