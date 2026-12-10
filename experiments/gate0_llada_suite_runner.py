"""Gate 0 LLaDA2.2-mini HumanEval external-selector runner."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import torch

from experiments.gate0_sota_selectors import (
    STEP_DLLM, SelectorState, config, receipt, select_torch, tile_probabilities,
)
from experiments.gate1_bvsa_selectors import Selector


ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "results/multi_model_value_20261030/attempt001/private/models/llada22"
DATA_ROOT = ROOT / "results/multi_model_value_20261030/attempt001/private/data/llada22"
SELECTORS = ("sparse_d", "mage_sparse_s0", "risa_plan", *STEP_DLLM)


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prefix_budget(tiles: int, target_skip: float) -> tuple[int, bool]:
    if tiles == 1:
        return 0, False
    raw_budget = math.ceil(tiles * (1.0 - target_skip) - 1e-9) - 1
    return max(1, raw_budget), raw_budget < 1


def install(harness, name: str, target_skip: float):
    from experiments.llada22_ruler4k_20261120 import kernels
    from experiments.numerical_qk_reuse import v27_fa4, v31_value_kernels

    workspace = kernels.Workspace()
    if isinstance(name, Selector):
        return install_bvsa(harness, name, target_skip, kernels, workspace, v27_fa4)
    use_maxima = name in STEP_DLLM
    runtime = harness.runtime
    original = runtime.attention
    runtime.external_selector = name
    runtime.external_target_skip = target_skip
    runtime.external_audit = True
    runtime.external_canvases = {}
    maps = runtime.maps
    if use_maxima:
        # Step-dLLM retains the anchor's tile coordinates through token edits.
        # The native attention adapter still invalidates its own maps.
        maps = {}
        original_block = runtime.block

        def block(start, end):
            maps.clear()
            original_block(start, end)

        runtime.block = block

    def route(q, k, v, layer, scale, *, offset=0, block_size=0):
        if runtime.phase != "denoise":
            return original(q, k, v, layer, scale, offset=offset, block_size=block_size)
        nq, nk, heads = q.shape[2], k.shape[2], q.shape[1]
        tiles = (nk + 63) // 64
        if nq != 32 or offset // 64 != (offset + nq - 1) // 64:
            return original(q, k, v, layer, scale, offset=offset, block_size=block_size)
        key = (layer, nq, nk)
        call_idx = runtime.call_in_block - 1
        previous = maps.get(key)
        state = SelectorState(call_idx, None if previous is None else previous["keep"])
        optional_budget, floor_active = prefix_budget(tiles, target_skip)
        selector = config(name, optional_budget, block_size=32)
        refresh = selector.refresh(state)
        if use_maxima and refresh and call_idx % selector.refresh_period:
            raise RuntimeError("Step-dLLM anchor map missing within a canvas")
        dense_anchor = selector.dense_anchor(state)
        dense_seed = call_idx < selector.seed_calls
        if refresh:
            mandatory = [tiles - 1]
            if dense_seed:
                keep = torch.ones((heads, tiles), device=q.device, dtype=torch.bool)
            elif use_maxima:
                stats = kernels.summaries(q, k, None, scale, workspace, maximum=True)
                keep = select_torch(name, stats.maxima, mandatory, optional_budget=optional_budget,
                                    state=state, block_size=32)
            else:
                sketch = torch.zeros((1, k.shape[1], nk, 32), device=q.device, dtype=torch.float32)
                nu = torch.ones((k.shape[1],), device=q.device, dtype=torch.float32)
                stats = v31_value_kernels.statistics_cuda(q, k, sketch, nu, scale, tiles)
                keep = select_torch(name, tile_probabilities(stats.log_mass), mandatory, optional_budget=optional_budget,
                                    state=state, block_size=32)
            if runtime.external_audit and not dense_seed:
                runtime.counts["selection_layer_calls"] += 1
                runtime.counts["discovery_qk_pairs"] += heads * nq * nk
            lists = v27_fa4.block_sparse_tensors(keep[None, :, None])
            maps[key] = {"keep": keep, "lists": lists,
                         "kept": int(keep.sum().item()) if runtime.external_audit else None}
        elif runtime.external_audit:
            runtime.counts["held_layer_calls"] += 1
        entry = maps[key]
        if runtime.external_audit:
            eligible = heads * tiles
            kept = eligible if dense_anchor else entry["kept"]
            counts = {
                "eligible_tiles": eligible, "kept_tiles": kept,
                "prefix_eligible_tiles": eligible - heads, "prefix_kept_tiles": kept - heads,
                "floor_layer_calls": int(floor_active),
                "floor_sparse_layer_calls": int(floor_active and not (dense_anchor or dense_seed)),
                "dense_anchor_layer_calls": int(dense_anchor), "dense_seed_layer_calls": int(dense_seed),
                "denoise_layer_calls": 1,
            }
            if entry["kept"] != heads * (tiles if dense_seed else optional_budget + 1):
                raise RuntimeError("External selector did not meet its tile budget")
            runtime.counts.update(counts)
            index = runtime.counts["canvases"]
            canvas = runtime.external_canvases.setdefault(index, Counter(canvas_index=index, tiles=tiles))
            if canvas["tiles"] != tiles:
                raise RuntimeError("Variable tile extent within a canvas")
            canvas.update(counts)
            canvas["N"] = runtime.call_in_block
        if dense_anchor:
            return v27_fa4.dense_plain(q, k, v, scale)
        return v27_fa4.sparse_lists(q, k, v, entry["lists"], scale)

    runtime.attention = route
    return original


def install_bvsa(harness, selector, target_skip, kernels, workspace, fa4):
    from experiments.gate1_bvsa_runtime import LladaSelection

    runtime = harness.runtime
    original = runtime.attention
    selection = LladaSelection(runtime, selector, target_skip, kernels, workspace, fa4)
    runtime.external_audit = True
    runtime.external_canvases = {}

    def event(unused, fn, *args, **kwargs):
        return fn(*args, **kwargs)

    def route(q, k, v, layer, scale, *, offset=0, block_size=0):
        if runtime.phase != "denoise":
            return original(q, k, v, layer, scale, offset=offset, block_size=block_size)
        nq, nk = q.shape[2], k.shape[2]
        if offset // 64 != (offset + nq - 1) // 64 or nk != runtime.block_end:
            raise ValueError("Unexpected native LLaDA canvas geometry")
        out, refresh, entry = selection.route(q, k, v, layer, scale, runtime.call_in_block - 1,
                                              event=event, audit=runtime.external_audit)
        if runtime.external_audit:
            heads, tiles = entry["keep"].shape
            _, floor_active = prefix_budget(tiles, target_skip)
            if refresh:
                entry["kept"] = int(entry["keep"].sum())
                if entry["bad"] is not None:
                    torch._assert_async(~entry["bad"].any(), "Nonfinite native selector statistics")
            counts = dict(
                eligible_tiles=heads * tiles, kept_tiles=entry["kept"],
                prefix_eligible_tiles=heads * (tiles - 1), prefix_kept_tiles=entry["kept"] - heads,
                floor_layer_calls=int(floor_active),
                floor_sparse_layer_calls=int(floor_active and entry["kept"] < heads * tiles),
                denoise_layer_calls=1, refresh_layer_calls=int(refresh), held_layer_calls=int(not refresh),
                discovery_qk_pairs=heads * nq * nk if refresh and entry["bad"] is not None else 0,
                dense_reference_layer_calls=entry["reference_calls"] if refresh else 0,
                shortlist_rerank_tiles=entry["rerank_tiles"] if refresh else 0,
            )
            runtime.counts.update(counts)
            index = runtime.counts["canvases"]
            canvas = runtime.external_canvases.setdefault(index, Counter(canvas_index=index, tiles=tiles))
            if canvas["tiles"] != tiles:
                raise RuntimeError("Variable tile extent within a canvas")
            canvas.update(counts)
            canvas["N"] = runtime.call_in_block
        return out

    runtime.attention = route
    return original


def setup(root: Path):
    (root / "private/models").mkdir(parents=True, exist_ok=True, mode=0o700)
    (root / "private/data/llada22").mkdir(parents=True, exist_ok=True, mode=0o700)
    for target, link in ((MODEL_ROOT, root / "private/models/llada22"),
                         (DATA_ROOT / "humaneval.json", root / "private/data/llada22/humaneval.json")):
        if not link.exists():
            link.symlink_to(target, target_is_directory=target.is_dir())


def score_humaneval(text, problem):
    from scripts import v27_humaneval as official
    from scripts.dg_fresh_score import code_quality
    from scripts.multi_model_score import final_text

    code, extraction = official.extract_code("<channel|>" + final_text(text), problem["entry_point"])
    passed, test_result = official.run_test(official.program_for(problem, code)) if code else (False, extraction)
    quality = code_quality(code, problem["entry_point"])
    return dict(passed=bool(passed), extraction=extraction, test_result=test_result,
                stub=quality["stub_only"] or quality["docstring_only"])


def timed_replay(harness, prompt):
    from scripts.llada_value_compile_gate import Gate

    with Gate() as gate:
        for discarded in range(2):
            before = gate.snapshot()
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = harness.generate(prompt, 1024, 42)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            after = gate.snapshot()
            if before == after:
                return result, seconds, {name: after[name] - before[name] for name in after}, discarded
    raise RuntimeError("Repeated compilation or CUDA graph capture in timed replay")


def run(root: Path, selector: str, target_skip: float, output_suffix="", *, limit: int = 164,
        timing_stride: int = 1, bvsa: Selector | None = None):
    from experiments.numerical_qk_reuse.multi_model_runtime import ModelHarness
    from scripts import v27_humaneval as official

    if not 1 <= limit <= 164 or not 0 <= target_skip < 1 or timing_stride < 1:
        raise ValueError("Expected 1–164 requests, 0 <= target_skip < 1 and a positive timing stride")
    official.sandbox_preflight()
    setup(root)
    output = root / f"{selector}_{int(target_skip * 100):02d}{output_suffix}"
    output.mkdir(parents=True, exist_ok=False)
    data = json.loads((root / "private/data/llada22/humaneval.json").read_text())
    if len(data) != 164 or len({row["id"] for row in data}) != 164:
        raise ValueError("Expected the complete 164-task HumanEval manifest")
    harness = ModelHarness(root, "llada22").load()
    install(harness, bvsa if bvsa is not None else selector, target_skip)
    public = []
    private = output / "private"
    private.mkdir(mode=0o700)
    harness.runtime.external_audit = False
    harness.generate(data[0]["prompt"], 1024, 42)
    torch.cuda.synchronize()
    for index, row in enumerate(data[:limit]):
        harness.runtime.external_audit = True
        harness.runtime.external_canvases.clear()
        torch.cuda.synchronize()
        audit_start = time.perf_counter()
        result = harness.generate(row["prompt"], 1024, 42)
        torch.cuda.synchronize()
        audit_seconds = time.perf_counter() - audit_start
        canvases = list(harness.runtime.external_canvases.values())
        if (len(canvases) != result["counts"]["canvases"] or
                sum(c["N"] for c in canvases) != result["counts"]["denoising_forwards"] or
                any(sum(c[field] for c in canvases) != result["counts"][field]
                    for field in ("eligible_tiles", "kept_tiles"))):
            raise RuntimeError("Per-canvas trajectory accounting does not cover the request")
        if selector in STEP_DLLM:
            expected_anchors = sum(math.ceil(c["N"] / 4) * 20 for c in canvases)
            if (result["counts"]["selection_layer_calls"] != expected_anchors or
                    result["counts"]["dense_anchor_layer_calls"] !=
                    (expected_anchors if selector == "step_dllm_dense_anchor" else 0)):
                raise RuntimeError("Step-dLLM execution did not follow the four-call anchor schedule")
        audit = dict(id=row["id"], arm=selector, seed=42, T=len(result["tokens"]),
                     output_sha256=digest(result["tokens"]), eos=result["finished"],
                     counts=result["counts"], canvases=canvases, prompt_tiles=math.ceil(result["prompt_tokens"] / 64),
                     instrumented_seconds=audit_seconds)
        if index % timing_stride == 0:
            harness.runtime.external_audit = False
            clean, seconds, timers, discarded = timed_replay(harness, row["prompt"])
            if digest(clean["tokens"]) != audit["output_sha256"] or any(
                clean["counts"].get(field) != audit["counts"].get(field)
                for field in ("denoising_forwards", "canvases", "structural_edit_events")
            ):
                raise RuntimeError(f"native replay mismatch for {row['id']}")
            audit.update(timed_compile_capture=timers, discarded_compiling_replays=discarded,
                         clean_W_seconds=seconds)
        public.append(dict(audit, **score_humaneval(result["text"], row["gold"]),
                           prompt_sha256=hashlib.sha256(row["prompt"].encode()).hexdigest()))
        (private / f"{index:03d}.json").write_text(json.dumps(dict(id=row["id"], text=result["text"], tokens=result["tokens"])) + "\n")
        with (output / "records.jsonl").open("a") as stream:
            stream.write(json.dumps(public[-1]) + "\n")
    timings = [row["clean_W_seconds"] for row in public if "clean_W_seconds" in row]
    summary = dict(status="complete" if limit == 164 else "smoke", selector=selector, target_skip=target_skip, requests=len(public),
                   selector_contract=receipt(selector, 0) if bvsa is None else {
                       "selector": bvsa.name, "alpha": bvsa.alpha, "min_optional": 1,
                       "refresh": 4, "consumer": "v27_fa4.sparse_lists",
                   },
                   pass_at_1=sum(row["passed"] for row in public),
                   extraction_counts=dict(Counter(row["extraction"] for row in public)),
                   test_result_counts=dict(Counter(row["test_result"] for row in public)),
                   stub_failures=sum(row["stub"] and not row["passed"] for row in public),
                   floor_layer_calls=sum(row["counts"]["floor_layer_calls"] for row in public),
                   floor_sparse_layer_calls=sum(row["counts"]["floor_sparse_layer_calls"] for row in public),
                   N=sum(row["counts"]["denoising_forwards"] for row in public),
                   C=sum(row["counts"]["canvases"] for row in public), T=sum(row["T"] for row in public),
                   physical_skip=1-sum(row["counts"]["kept_tiles"] for row in public)/sum(row["counts"]["eligible_tiles"] for row in public),
                   eos_rate=sum(row["eos"] for row in public)/len(public),
                   mean_clean_W=statistics.mean(timings), timed_requests=len(timings),
                   timing_stride=timing_stride)
    summary["N_per_C"] = summary["N"] / summary["C"]
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    marker = "final_complete.json" if limit == 164 else "smoke_complete.json"
    (output / marker).write_text(json.dumps({
        "status": summary["status"], "requests": len(public),
        "summary_sha256": hashlib.sha256((output / "summary.json").read_bytes()).hexdigest(),
        "records_sha256": hashlib.sha256((output / "records.jsonl").read_bytes()).hexdigest(),
    }) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("selector", choices=SELECTORS)
    parser.add_argument("target_skip", type=float)
    parser.add_argument("--output-suffix", default="")
    parser.add_argument("--limit", type=int, default=164)
    parser.add_argument("--timing-stride", type=int, default=1)
    args = parser.parse_args()
    run(args.root.resolve(), args.selector, args.target_skip, args.output_suffix,
        limit=args.limit, timing_stride=args.timing_stride)
