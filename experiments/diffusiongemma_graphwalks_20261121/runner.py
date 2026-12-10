"""Run one immutable GraphWalks shard on the pinned native DiffusionGemma path."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

from .prepare import CONTEXT, LOOKAHEAD_RESERVE, MAX_OUTPUT, digest, json_bytes, save
from .native_splits import native_global_splits

ARMS = {
    "dense_full_fix51994": "dense_full_native_fix51994",
    "dense_piecewise": "dense_piecewise_native",
    "allkept_paged_fa4": "allkept_global_sparse_consumer",
    "mass_prefix_r4": "mass_prefix_k8192_r4",
    "blasst_cti_r4": "blasst_cti_r4",
    "v2_cti_r4": "v2_cti_r4",
    "cgate_v2_cti_r4": "v2_cti_cgate_r4",
}


class DisabledStore:
    def append(self, unused):
        pass


def request_seed(question, seed=42):
    context = os.environ.get("GATE0_SEED_CONTEXT", "GraphWalks")
    digest = hashlib.sha256(f"{seed}|{context}|{question}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % (2**31)


def replay_key(record):
    counts = record["counts"]
    return (
        record["id"], record["output_sha256"], record["T"], record["finish_reason"],
        record["canvas_calls"], counts["N"], counts["C"], counts["committed_canvases"],
    )


class Worker:
    def __init__(self, reservation, arm, parameter, budget, optimization=None):
        from scripts.gpu_reservation import control, environment

        client_environment = environment(reservation)
        os.environ.update(client_environment, VLLM_USE_V2_MODEL_RUNNER="1",
                          VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_WORKER_MULTIPROC_METHOD="fork",
                          HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        import torch
        from vllm.utils import jit_monitor
        from experiments.diffusiongemma_longbench_20261117 import native, runtime, timing_observer

        self.arm = arm
        self.native = native
        self.timing = timing_observer
        choices = optimization or {}
        self.rt = runtime.Runtime(ARMS[arm], parameter, mass_optional_budget=budget,
                                  consumer_splits=native_global_splits,
                                  page_native_refresh=choices.get("page_native_refresh", False),
                                  cache_gate_weights=choices.get("cache_gate_weights", False))
        self.capture_count = 0
        self.jit_count = 0
        native_capture = torch.cuda.CUDAGraph.capture_begin
        native_jit_event = jit_monitor._handle_jit_event

        def begin_capture(graph, *args, **kwargs):
            self.capture_count += 1
            return native_capture(graph, *args, **kwargs)

        def jit_event(**kwargs):
            self.jit_count += 1
            return native_jit_event(**kwargs)

        torch.cuda.CUDAGraph.capture_begin = begin_capture
        jit_monitor._handle_jit_event = jit_event
        self.receipt = runtime.install(self.rt, observe_sampler=arm == "cgate_v2_cti_r4")
        self.receipt["timing"] = timing_observer.install(self.rt, native.STATE)
        self.model = native.build("FULL" if arm == "dense_full_fix51994" else "PIECEWISE")
        lease = json.loads((reservation / "lease.json").read_text())
        clients = control(f"get_client_list {lease['mps_server_pid']}", os.environ)
        if {int(pid) for pid in clients.split()} != {lease["keeper_pid"], os.getpid()}:
            raise RuntimeError("Unexpected MPS client")
        self.receipt.update(gpu_uuid=lease["gpu_uuid"], graph_captures_after_build=self.capture_count,
                            global_layers=list(runtime.GLOBAL), local_dense=True,
                            sparse_kv_reduction="native_global_splits_dynamic_bidirectional",
                            page_native_refresh=self.rt.page_native_refresh,
                            cache_gate_weights=self.rt.cache_gate_weights)

    def request(self, row, tokens, clean, collect_spans=True):
        import numpy as np
        import torch
        from torch._dynamo.utils import counters
        from vllm import SamplingParams

        seed = request_seed(row["id"], int(row.get("seed", 42)))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        params = SamplingParams(max_tokens=MAX_OUTPUT, temperature=1.0, skip_special_tokens=False)
        rt = self.rt
        rt.audit = not clean
        rt.reset(len(tokens))
        rt.timing_spans = []
        self.native.STATE.update(active=True, calls=DisabledStore())
        initial = (self.capture_count, self.jit_count, sum(counters["stats"].values()),
                   torch.cuda.memory_stats()["num_alloc_retries"])
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            result = self.model.generate([{"prompt_token_ids": tokens}], params, use_tqdm=False)[0].outputs[0]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        finally:
            self.native.STATE["active"] = False
        end = (self.capture_count, self.jit_count, sum(counters["stats"].values()),
               torch.cuda.memory_stats()["num_alloc_retries"])
        output = list(result.token_ids)
        metrics = rt.finish()
        if not clean and collect_spans:
            metrics.update(self.timing.finish(rt))
            from scripts.dg_longbench_component_accounting import work_model
            metrics["component_work_model"] = work_model(ARMS[self.arm], rt.geometry, metrics["counts"])
        calls = rt.canvas_calls + ([rt.call] if rt.call else [])
        counts = metrics["counts"]
        if not calls or not all(1 <= n <= 48 for n in calls) or sum(calls) != counts["N"] or len(calls) != counts["C"]:
            raise ValueError("Invalid native trajectory accounting")
        if not clean:
            if counts["local_kept"] != counts["local_eligible"]:
                raise ValueError("Unexpected LOCAL sparsity")
            if not self.arm.startswith("dense_"):
                refreshes = 5 * sum((n + 3) // 4 for n in calls)
                if (counts["consumer_paged_calls"] != 5 * counts["N"]
                        or counts["refresh_layer_calls"] != refreshes
                        or counts.get("mass_quota_violations", 0)):
                    raise ValueError("Unexpected support dispatch or mass quota")
        if result.finish_reason not in ("stop", "length") or len(output) > MAX_OUTPUT:
            raise ValueError("Unexpected native finish")
        return {
            "id": row["id"], "arm": self.arm, "bin": row["bin"], "problem_type": row["problem_type"],
            "input_sha256": row["input_sha256"], "output_sha256": digest(json_bytes(output)), "rng_seed": seed,
            "T": len(output), "finish_reason": result.finish_reason, "canvas_calls": calls,
            "clean_W_seconds": elapsed if clean else None,
            "instrumented_W_seconds": elapsed if not clean else None,
            "captures_inside": end[0] - initial[0], "compiles_inside": end[1] - initial[1],
            "dynamo_stat_delta": end[2] - initial[2], "allocation_retries": end[3] - initial[3],
            **metrics,
        }, output


def assert_clean(record):
    if any(record[key] for key in ("captures_inside", "compiles_inside", "dynamo_stat_delta", "allocation_retries")):
        raise ValueError("Clean request captured, compiled or retried allocation")


def request_phase(worker, row, tokens, phase, progress):
    clean = phase in ("warmup", "clean")
    start = time.monotonic()

    def event(kind, **fields):
        with progress.open("a") as stream:
            stream.write(json.dumps(dict(id=row["id"], phase=phase, event=kind,
                                         unix_seconds=time.time(), elapsed_seconds=time.monotonic() - start,
                                         **fields)) + "\n")

    event("start")
    rt = worker.rt
    previous = rt.before
    if not clean:
        def before(phase_name, length, query_start, nquery):
            new_canvas = phase_name == "denoise" and rt.phase != "denoise"
            previous(phase_name, length, query_start, nquery)
            if new_canvas and (rt.canvas == 1 or rt.canvas % 8 == 0):
                event("canvas", canvas=rt.canvas)
        rt.before = before
    try:
        result = worker.request(row, tokens, clean=clean)
    except Exception as exc:
        event("error", exception=type(exc).__name__)
        raise
    finally:
        if not clean:
            rt.before = previous
    event("end")
    return result


def verify_sources(config):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != config["source_commit"]:
        raise ValueError("Runner source does not match the protocol")
    for file, expected in config["source_hashes"].items():
        if digest(Path(file).read_bytes()) != expected:
            raise ValueError(f"Source drift in {file}")


def run(config_path, out):
    config = json.loads(config_path.read_text())
    verify_sources(config)
    base = Path(config["prepared"])
    manifest = base / "private" / (config["split"] + ".json")
    rows = json.loads(manifest.read_text())
    if digest(json_bytes(rows)) != config["manifest_sha256"]:
        raise ValueError("Frozen manifest mismatch")
    selected = {row["id"]: row for row in rows}
    os.umask(0o077)
    (out / "private").mkdir(parents=True, exist_ok=False)
    save(out / "config_binding.json", {"sha256": digest(config_path.read_bytes()), "expected_requests": len(config["ids"])})
    worker = Worker(Path(config["reservation"]), config["arm"], config.get("parameter", 0.0),
                    config.get("budget", 128), config.get("optimization"))
    save(out / "runtime_receipt.json", worker.receipt)
    for question in config["ids"]:
        row = selected[question]
        tokens = json.loads((base / "private" / (question + ".json")).read_text())
        if digest(json_bytes(tokens)) != row["input_sha256"] or len(tokens) + MAX_OUTPUT + LOOKAHEAD_RESERVE > CONTEXT:
            raise ValueError("Input changed or exceeds context")
        progress = out / "progress.jsonl"
        audit, output = request_phase(worker, row, tokens, "audit", progress)
        if audit["allocation_retries"]:
            raise ValueError("Audit request retried allocation")
        save(out / "private" / (question + ".json"), output)
        save(out / (question + "_audit.json"), audit)
        if config.get("clean"):
            support_replay, _ = request_phase(worker, row, tokens, "support_replay", progress)
            if (replay_key(support_replay) != replay_key(audit)
                    or support_replay["support_sequence_sha256"] != audit["support_sequence_sha256"]
                    or support_replay["counts"] != audit["counts"]):
                raise ValueError("Audit support replay changed")
            warm, _ = request_phase(worker, row, tokens, "warmup", progress)
            clean, _ = request_phase(worker, row, tokens, "clean", progress)
            assert_clean(clean)
            if replay_key(audit) != replay_key(warm) or replay_key(audit) != replay_key(clean):
                raise ValueError("Audit and clean native trajectories differ")
            save(out / (question + "_clean.json"), clean)
    files = sorted(path for path in out.glob("*.json") if path.is_file())
    save(out / "final_complete.json", {"status": "complete", "requests": len(config["ids"]),
                                      "files": {p.name: digest(p.read_bytes()) for p in files}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.config, args.out)
