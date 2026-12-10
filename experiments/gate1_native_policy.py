"""Run matched LLaDA Gate 1 allocation and refresh cells."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from experiments.gate0_llada_external_runner import install_external
from experiments.gate0_llada_suite_runner import install, run, setup
from experiments.gate1_bvsa_length import LengthSelector
from experiments.gate1_bvsa_selectors import Selector
from experiments.gate1_llada_budget_runtime import CanvasPolicy, bind_policy
from experiments.gate1_study1a import sha, write
from scripts.gpu_reservation import environment


def execute_ruler(out, spec, lease, selector, policy):
    from scripts.llada_value_compile_gate import Gate
    from scripts.ruler import llada4k as native
    from scripts.ruler.global70.cohort import score

    native.LEASE = lease
    native.env()
    native.prepare(out / "inputs")
    calibration = spec.get("calibration", False)
    smoke = spec.get("smoke", False)
    split = "calibration" if calibration else "development" if smoke else "final"
    rows = native.inputs(out / "inputs", split)
    if smoke:
        rows = rows[:1]
    assert len(rows) == (26 if calibration else 1 if smoke else 130)
    harness, adapter = native.worker(out)
    install_external(adapter, selector, spec["budget_skip"])
    adapter.arm = spec["label"]
    if calibration:
        for row in rows:
            native.request(harness, adapter, row, "quality")
        return calibration_receipt(out, policy, len(rows))
    raw_path = out / "private/predictions.jsonl"
    with Gate() as gate, raw_path.open("x") as raw, (out / "audit.jsonl").open("x") as audit, (
        out / "clean.jsonl"
    ).open("x") as clean:
        for i, row in enumerate(rows):
            a, c, r = native.audit_pair(harness, adapter, row, gate, warmup=i == 0)
            counts = a["counts"]
            assert counts["refresh_layer_calls"] + counts["held_layer_calls"] == 20 * counts["denoising_forwards"]
            for stream, value in ((raw, r), (audit, a), (clean, c)):
                stream.write(json.dumps(value) + "\n")
                stream.flush()
    files = ("audit.jsonl", "clean.jsonl")
    if not smoke:
        score(split, raw_path, out / "score.json")
        files = (*files, "score.json")
    write(out / ("smoke_complete.json" if smoke else "final_complete.json"), dict(
        status="smoke" if smoke else "complete", requests=len(rows), split=split,
        predictions_sha256=sha(raw_path), files={name: sha(out / name) for name in files},
    ))


def calibration_receipt(out, policy, requests):
    assert all(policy.tail_n[layer] for layer in range(20))
    write(out / "calibration_complete.json", dict(
        status="complete", requests=requests, official_scoring=False,
        phase_counts=[dict(optional=tiles, early=unmasked < 16, unmasked=unmasked, visits=n)
                      for (tiles, unmasked), n in sorted(policy.phase_counts.items())],
        tail_errors=[policy.tail_sum[layer] / policy.tail_n[layer] for layer in range(20)],
        tail_observations=[policy.tail_n[layer] for layer in range(20)],
    ))


def calibrate_code(out, spec, selector, policy):
    from experiments.numerical_qk_reuse.multi_model_runtime import ModelHarness

    path = Path(spec["calibration_input"])
    if sha(path) != spec["calibration_input_sha256"]:
        raise ValueError("Code calibration inputs changed")
    rows = json.loads(path.read_text())
    assert len({r["id"] for r in rows}) == len(rows) == 26
    setup(out)
    harness = ModelHarness(out, "llada22").load()
    install(harness, selector, spec["budget_skip"])
    for row in rows:
        harness.runtime.external_canvases.clear()
        harness.generate(row["prompt"], row["budget"], row["seed"])
    calibration_receipt(out, policy, len(rows))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("spec", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--lease", type=Path, required=True)
    args = cli.parse_args()
    spec = json.loads(args.spec.read_text())
    out, lease = args.output.resolve(), args.lease.resolve()
    if spec["lease_sha256"] != sha(lease / "lease.json"):
        raise ValueError("Lease differs from frozen policy")
    for name, checksum in spec["source_sha256"].items():
        if sha(Path(name)) != checksum:
            raise ValueError(f"Frozen source differs: {name}")
    os.umask(0o077)
    (out / "private").mkdir(parents=True, exist_ok=False)
    os.environ.update(environment(lease), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    for name, leaf in (("HF_MODULES_CACHE", "hf_modules"), ("TRITON_CACHE_DIR", "triton"),
                       ("CUDA_CACHE_PATH", "cuda"), ("TORCHINDUCTOR_CACHE_DIR", "inductor")):
        os.environ[name] = str(lease / "private" / leaf)
    selector = Selector(spec["selector"], spec["alpha"])
    params = spec.get("length")
    length = LengthSelector(selector.name, selector.alpha, **params) if params else None
    policy = CanvasPolicy(
        spec["allocation"], spec.get("refresh", "refresh_r4"), spec.get("delta"),
        **spec.get("phase_or_layer", {}), anchor=spec.get("anchor"),
        collect_counts=spec.get("calibration", False), length=length,
    )
    write(out / "policy_binding.json", dict(spec_sha256=sha(args.spec), policy=spec))
    with bind_policy(policy, benchmark=spec["benchmark"]):
        if spec["benchmark"] == "ruler4k":
            execute_ruler(out, spec, lease, selector, policy)
        elif spec.get("calibration"):
            calibrate_code(out, spec, selector, policy)
        else:
            run(out, spec["label"], spec["budget_skip"], bvsa=selector,
                limit=1 if spec.get("smoke") else 164)


if __name__ == "__main__":
    main()
