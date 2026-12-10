"""Run a frozen Gate 1A native LLaDA cell, using the Gate 0 runners."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from experiments.gate1_bvsa_selectors import SELECTORS, Selector


def write(path, record):
    with path.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_ruler(output, lease, selector, target, label, smoke):
    from experiments.gate0_llada_external_runner import install_external
    from scripts.llada_value_compile_gate import Gate
    from scripts.ruler import llada4k as base
    from scripts.ruler.global70.cohort import score

    base.LEASE = lease
    base.env()
    base.prepare(output / "inputs")
    split = "development" if smoke else "final"
    rows = base.inputs(output / "inputs", split)
    rows = rows[:1] if smoke else rows
    if len(rows) != (1 if smoke else 130):
        raise ValueError("Unexpected RULER cohort size")
    harness, adapter = base.worker(output)
    plugin = install_external(adapter, selector, target)
    adapter.arm = label
    private = output / "private"
    predictions = private / "predictions.jsonl"
    with Gate() as gate, predictions.open("x") as raw_stream, (output / "audit.jsonl").open("x") as audit_stream, (
        output / "clean.jsonl"
    ).open("x") as clean_stream:
        for index, row in enumerate(rows):
            audited, timed, raw = base.audit_pair(harness, adapter, row, gate, warmup=index == 0)
            counts = audited["counts"]
            refreshes = sum((n + 3) // 4 for n in audited["block_calls"]) * 20
            if counts["refresh_layer_calls"] != refreshes:
                raise RuntimeError("Native selector did not follow the frozen four-call schedule")
            raw_stream.write(json.dumps(raw) + "\n")
            audit_stream.write(json.dumps(audited) + "\n")
            clean_stream.write(json.dumps(timed) + "\n")
            for stream in (raw_stream, audit_stream, clean_stream):
                stream.flush()
    if not smoke:
        score(split, predictions, output / "score.json")
    files = [output / n for n in ("audit.jsonl", "clean.jsonl")]
    if not smoke:
        files.append(output / "score.json")
    write(output / ("smoke_complete.json" if smoke else "final_complete.json"), dict(
        status="smoke" if smoke else "complete", requests=len(rows), split=split, plugin=plugin,
        input_identity_sha256=sha(output / "inputs/receipt.json"),
        files={p.name: sha(p) for p in files}, predictions_sha256=sha(predictions),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lease", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, choices=("ruler4k", "humaneval"))
    parser.add_argument("--selector", required=True, choices=SELECTORS)
    parser.add_argument("--alpha", type=float, default=0)
    parser.add_argument("--target", required=True, type=float)
    parser.add_argument("--budget-skip", type=float)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    targets = {"ruler4k": (.95, .97), "humaneval": (.50, .70)}
    if args.target not in targets[args.benchmark]:
        parser.error("Target is outside Study 1A")
    selector = Selector(args.selector, args.alpha)
    budget_skip = args.target if args.budget_skip is None else args.budget_skip
    label = selector.name
    if label == "bvsa_shortlist_2b":
        label += f"_alpha{int(selector.alpha * 10)}"
    os.umask(0o077)
    output, lease = args.output.resolve(), args.lease.resolve()
    output.mkdir(parents=True, exist_ok=False)
    from scripts.gpu_reservation import environment

    os.environ.update(environment(lease), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    private = output / "private"
    private.mkdir(mode=0o700)
    for name, leaf in (("HF_MODULES_CACHE", "hf_modules"), ("TRITON_CACHE_DIR", "triton"),
                       ("CUDA_CACHE_PATH", "cuda"), ("TORCHINDUCTOR_CACHE_DIR", "inductor")):
        os.environ[name] = str(lease / "private" / leaf)
    source = Path(__file__).resolve().parents[1]
    files = [
        "experiments/gate1_study1a.py", "experiments/gate1_bvsa_selectors.py",
        "experiments/gate1_bvsa_runtime.py", "experiments/gate1_bvsa_kernels.py",
        "experiments/gate0_llada_external_runner.py", "experiments/gate0_llada_suite_runner.py",
        "scripts/ruler/llada4k.py", "scripts/ruler/llada4k_runtime.py",
        "scripts/ruler/global70/cohort.py", "scripts/v27_humaneval.py",
    ]
    write(output / "protocol.json", dict(
        selector=asdict(selector), target_skip=args.target, budget_skip=budget_skip,
        benchmark=args.benchmark, smoke=args.smoke,
        refresh_period=4, min_optional=1, seed=42,
        refresh_reference="shortlist plus mandatory, sparse_lists FA4"
        if selector.name.endswith("selfref") else "dense_plain FA4",
        source_sha256={name: sha(source / name) for name in files},
        lease_sha256=sha(lease / "lease.json"),
    ))
    if args.benchmark == "ruler4k":
        run_ruler(output, lease, selector, budget_skip, label, args.smoke)
    else:
        from experiments.gate0_llada_suite_runner import run

        run(output, label, budget_skip, limit=1 if args.smoke else 164, bvsa=selector)


if __name__ == "__main__":
    main()
