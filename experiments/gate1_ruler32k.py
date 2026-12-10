"""Execute an immutable exposed RULER32K Study 1D cell with bounded KV staging."""
from __future__ import annotations

import argparse
import functools
import json
import os
from pathlib import Path
import runpy
from collections import defaultdict
from statistics import mean

from experiments.gate0_llada_external_runner import install_external
from experiments.gate1_bvsa_length import LengthSelector
from experiments.gate1_bvsa_selectors import Selector
from experiments.gate1_llada_budget_runtime import CanvasPolicy, bind_policy
from experiments.gate1_study1a import sha, write
from scripts.gpu_reservation import environment
from scripts.ruler.global70.cohort import METRICS, RULER, scorer_identity
from scripts.v31_official import ruler_postprocess, ruler_sample_score


def run(config_path, out):
    from scripts.llada_value_compile_gate import Gate
    from scripts.ruler import llada4k as native
    from scripts.ruler import llada4k_runtime as rt

    config = json.loads(config_path.read_text())
    stage = out.parents[1]
    plan = stage / "ruler32k_capacity_receipt.json"
    if sha(plan) != config["capacity_sha256"]:
        raise ValueError("The exposed RULER32K cohort binding changed")
    proof = json.loads(plan.read_text())
    rendered = stage / "private/ruler32k_rendered.json"
    if sha(rendered) != proof["rendered_sha256"]:
        raise ValueError("The exposed rendered input changed")
    rows = json.loads(rendered.read_text())
    assert len({r["id"] for r in rows}) == len(rows) == 26
    for file, checksum in config["source_sha256"].items():
        assert sha(Path(file)) == checksum
    for row in rows:
        ids = row["ids"]
        assert len(ids) + row["budget"] + 32 <= proof["kv_staging_capacity"]
        row["input_sha256"] = native.digest(json.dumps(ids).encode())
    native.LEASE = Path(config["lease"])
    if sha(native.LEASE / "lease.json") != config["lease_sha256"]:
        raise ValueError("Reservation identity changed")
    environment(native.LEASE)
    (out / "private").mkdir(parents=True, exist_ok=False, mode=0o700)
    arm = config["selector"]
    if arm == "allkept_fa4":
        harness, adapter = native.worker(out, stage_kv=False)
        adapter.arm = rt.ALL
    else:
        selector = Selector(arm, config.get("alpha", 0))
        length_args = config.get("length")
        length = LengthSelector(arm, selector.alpha, **length_args) if length_args else None
        policy = CanvasPolicy(
            config["allocation"], config["refresh"], config.get("delta"),
            **config.get("phase_or_layer", {}), length=length, anchor=config.get("anchor"),
        )
        with bind_policy(policy, benchmark="ruler4k"):
            harness, adapter = native.worker(out, stage_kv=False)
            install_external(adapter, selector, config["budget_skip"])
        adapter.arm = config["label"]
    adapter.pool = rt.local("llada_value_kv_pool").install(harness, capacity=proof["kv_staging_capacity"])
    write(out / "binding.json", dict(
        config_sha256=sha(config_path), staging_tokens=proof["kv_staging_capacity"],
        staged_kv_bytes=proof["staged_kv_bytes"], requests=len(rows), scorer=scorer_identity(),
    ))
    orig = harness.generate
    groups = defaultdict(list)
    metrics = runpy.run_path(str(RULER / METRICS))["TASKS"]
    audits_for_score, clean_times = [], []
    with Gate() as gate, (out / "audit.jsonl").open("x") as audits, (
        out / "clean.jsonl"
    ).open("x") as clean, (out / "private/predictions.jsonl").open("x") as raw:
        for i, row in enumerate(rows):
            harness.generate = functools.partial(orig, answer_prefix=row["answer_prefix"])
            a, c, r = native.audit_pair(harness, adapter, row, gate, warmup=i == 0)
            metric = metrics[row["task_base"]]["metric_fn"]
            prediction = ruler_postprocess(r["prediction"])
            a["score"] = ruler_sample_score(metric, prediction, row["outputs"])
            groups[row["task"]].append((metric, prediction, row["outputs"]))
            audits_for_score.append(a)
            clean_times.append(c["seconds"])
            for stream, record in ((audits, a), (clean, c), (raw, r)):
                stream.write(json.dumps(record) + "\n")
                stream.flush()
    assert len(groups) == 13 and all(len(group) == 2 for group in groups.values())
    scores = {}
    for task, group in groups.items():
        functions, predictions, gold = zip(*group)
        scores[task] = functions[0](predictions, gold)
    counts = [r["counts"] for r in audits_for_score]
    n = sum(row["denoising_forwards"] for row in counts)
    c = sum(row["canvases"] for row in counts)
    eligible = sum(row["eligible_tiles"] for row in counts)
    kept = sum(row["kept_tiles"] for row in counts)
    write(out / "score.json", dict(
        requests=26, equal_task_score=mean(scores.values()), scores=scores, N=n, C=c, N_per_C=n / c,
        T=sum(row["T"] for row in audits_for_score), clean_mean_W_seconds=mean(clean_times),
        physical_skip_pct=100 * (1 - kept / eligible), timed_capture_or_compile=0,
        eligible_tiles=eligible, kept_tiles=kept,
    ))
    leaves = ("binding.json", "audit.jsonl", "clean.jsonl", "score.json", "private/predictions.jsonl")
    write(out / "final_complete.json", dict(
        status="complete", requests=26, hashes={Path(name).name: sha(out / name) for name in leaves},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.config.resolve(), args.output.resolve())
