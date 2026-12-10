"""Clean native LLaDA2.2-mini runner for the four Gate 0 external ports."""
from __future__ import annotations

import argparse
import json
import math
import types
from pathlib import Path

from experiments.gate0_sota_selectors import EXTERNAL, SelectorState, config, receipt, select_torch, tile_probabilities
from experiments.gate1_bvsa_runtime import LladaSelection
from experiments.gate1_bvsa_selectors import Selector


def install_bvsa(adapter, selector, target_skip):
    from dataclasses import asdict

    runtime = adapter.rt
    original = adapter.route
    finish = adapter.finish
    route = LladaSelection(runtime, selector, target_skip, adapter.kernels, adapter.workspace,
                           adapter.base.v27_fa4)

    def selected(self, q, k, v, layer, scale, *, offset=0, block_size=0):
        if runtime.phase != "denoise":
            return original(q, k, v, layer, scale, offset=offset, block_size=block_size)
        nq, nk, heads = q.shape[2], k.shape[2], q.shape[1]
        if nk != runtime.block_end or offset // 64 != (offset + nq - 1) // 64:
            raise ValueError("Unexpected native LLaDA canvas geometry")
        out, refresh, entry = route.route(q, k, v, layer, scale, runtime.call_in_block - 1,
                                          event=self.event, audit=self.audit)
        if self.audit:
            self.phases["eligible_tiles"] += entry["keep"].numel()
            self.phases["eligible_pairs"] += heads * nq * nk
            self.phases["denoise_layer_calls"] += 1
            if refresh:
                self.entries.append(entry)
                if entry["bad"] is not None:
                    self.phases["selection_layer_calls"] += 1
                    self.phases["discovery_qk_pairs"] += heads * nq * nk
                self.phases["dense_reference_layer_calls"] += entry["reference_calls"]
                self.phases["shortlist_rerank_tiles"] += entry["rerank_tiles"]
            else:
                entry["held"] += 1
        return out

    adapter.route = types.MethodType(selected, adapter)
    if selector.name.startswith("bvsa_loto_2b"):
        def audited_finish():
            counts, calls = finish()
            if adapter.audit:
                counts.update({k: v for k, v in runtime.counts.items()
                               if k.startswith(("anchor_", "shortlist_reference_"))})
            return counts, calls

        adapter.finish = audited_finish
    return dict(asdict(selector), target_skip=target_skip, min_optional=1, refresh=4,
                consumer="v27_fa4.sparse_lists",
                refresh_reference="shortlist FA4" if selector.name.endswith("selfref") else "dense FA4")


def install_external(adapter, name: str, target_skip: float):
    import torch

    if isinstance(name, Selector):
        return install_bvsa(adapter, name, target_skip)

    original = adapter.route
    runtime = adapter.rt
    adapter.external_selector = name
    adapter.external_target_skip = target_skip

    def route(self, q, k, v, layer, scale, *, offset=0, block_size=0):
        if runtime.phase != "denoise":
            return original(q, k, v, layer, scale, offset=offset, block_size=block_size)
        nq, nk = q.shape[2], k.shape[2]
        tiles = (nk + 63) // 64
        if nq != 32 or runtime.block_start // 64 != (runtime.block_end - 1) // 64:
            return original(q, k, v, layer, scale, offset=offset, block_size=block_size)
        if adapter.audit:
            adapter.phases["eligible_tiles"] += 16 * ((nq + 127) // 128) * tiles
            adapter.phases["eligible_pairs"] += 16 * nq * nk
            adapter.phases["denoise_layer_calls"] += 1
        key = (layer, nq, nk)
        call_idx = runtime.call_in_block - 1
        previous = runtime.maps.get(key)
        state = SelectorState(call_idx, None if previous is None else previous["keep"])
        selector_budget = max(0, math.ceil(tiles * (1.0 - target_skip) - 1e-9) - 1)
        selector = config(name, selector_budget, block_size=32)
        refresh = selector.refresh(state)
        if refresh:
            mandatory = [tiles - 1]
            dense_seed = call_idx < selector.seed_calls
            if dense_seed:
                keep = torch.ones((16, tiles), device=q.device, dtype=torch.bool)
            else:
                maximum = name == "step_dllm"
                stat = self.event("discovery_qk", self.kernels.summaries, q, k, None,
                                  scale, self.workspace, maximum=maximum)
                scores = stat.maxima if maximum else tile_probabilities(stat.log_mass)
                keep = self.event("selection", select_torch, name, scores, mandatory,
                                  optional_budget=selector_budget, state=state, block_size=32)
                if self.audit:
                    self.phases["selection_layer_calls"] += 1
                    self.phases["discovery_qk_pairs"] += 16 * nq * nk
                    torch._assert_async(keep[:, -1].all(), "missing mandatory support")
                    torch._assert_async(keep.sum() == 16 * (selector_budget + 1),
                                        "external selector quota mismatch")
            lists = self.event("support_compaction", self.base.v27_fa4.block_sparse_tensors, keep[None, :, None])
            entry = {"keep": keep, "bad": None if dense_seed else stat.invalid.any((1, 2)),
                     "held": 0, "lists": lists, "mismatch": None}
            runtime.maps[key] = entry
            if adapter.audit:
                adapter.entries.append(entry)
        else:
            entry = runtime.maps[key]
            if adapter.audit:
                entry["held"] += 1
        if self.audit:
            self.phases["dense_seed_layer_calls"] += int(call_idx < selector.seed_calls)
        return self.event("consumer_refresh" if refresh else "consumer_held",
                          self.base.v27_fa4.sparse_lists, q, k, v, entry["lists"], scale)

    adapter.route = types.MethodType(route, adapter)
    return {"selector": name, "target_skip": target_skip, **receipt(name, 0, block_size=32)}


def run(lease: Path, output: Path, name: str, target_skip: float, limit: int, split: str):
    from scripts.ruler import llada4k as base
    from scripts.ruler import llada4k_runtime as rt
    from scripts.llada_value_compile_gate import Gate

    base.LEASE = lease
    rt.LEASE = lease if hasattr(rt, "LEASE") else lease
    base.env()
    output.mkdir(parents=True, exist_ok=False)
    data = output / "inputs"
    base.prepare(data)
    private_root = output / "private"
    private_root.mkdir(mode=0o700)
    (private_root / "models").symlink_to(rt.MODEL.parent, target_is_directory=True)
    h, adapter = rt.build(output, stage_kv=True)
    install_external(adapter, name, target_skip)
    rows = base.inputs(data, split)[:limit]
    private = private_root
    predictions = []
    with Gate() as gate:
        for index, row in enumerate(rows):
            adapter.arm = name
            audit, clean, raw = base.audit_pair(h, adapter, row, gate, warmup=index == 0)
            base.replay(audit, clean)
            (output / "audit.jsonl").open("a").write(json.dumps(audit) + "\n")
            (output / "clean.jsonl").open("a").write(json.dumps(clean) + "\n")
            with (private / "generations.jsonl").open("a") as stream:
                stream.write(json.dumps(raw) + "\n")
            predictions.append(raw)
    (output / "selector_receipt.json").write_text(json.dumps({"status": "complete", "selector": name,
        "paper_alias": "mage" if name == "sparse_d" else name,
        "split": split, "target_skip": target_skip, "requests": len(rows),
        "plugin": receipt(name, 0, block_size=32)}, indent=2) + "\n")
    (private / "predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in predictions))
    if len(rows) == len(base.inputs(data, split)):
        import subprocess
        subprocess.run(["python", "-m", "scripts.ruler.global70.cohort", "score", "--split", split,
                        "--predictions", str(private / "predictions.jsonl"), "--output", str(output / "score.json")], check=True)
    else:
        (output / "score.json").write_text(json.dumps({
            "status": "stratified_slice_only", "requests": len(rows),
            "required_for_official_macro_score": len(base.inputs(data, split))
        }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lease", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selector", choices=("sparse_d", "mage", "mage_sparse_s0", "risa_plan", "step_dllm"), required=True)
    parser.add_argument("--target-skip", type=float, required=True)
    parser.add_argument("--limit", type=int, default=13)
    parser.add_argument("--split", choices=("development", "calibration", "final"), default="development")
    args = parser.parse_args()
    run(args.lease.resolve(), args.output.resolve(), args.selector, args.target_skip, args.limit, args.split)
