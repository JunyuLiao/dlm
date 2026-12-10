"""Prepare the frozen 4K cohort or independently score one complete split.

Run from repository root. Only official aggregate scores and hashes are public.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
from statistics import mean
import subprocess

ARCHIVE = Path("/media/volume/new-dllm/dlm-migrated-20260921/dlm/results/diffusion_gemma_ruler4k_value_direction_s70_v19")
STUDY = Path("results/diffusiongemma_ruler4k130_global70_20261120")
RULER = Path("reference/RULER")
METRICS = Path("scripts/eval/synthetic/constants.py")
RULER_PIN = "c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a"
SPLITS = {
    "final": (10, "c0d87ef6f81e07d04e13b34ab723a8680ac4965e650ed298c6bb0f839ef7cbfb"),
    "calibration": (2, "b17225706ea86acb5727c592bd7959c22542cd2bb6b8c4827d40cb20109d7138"),
    "development": (1, "91a5be09bcca281f79a50fb355901fedeb14ab5a57abcb0f5cbc514a32487783"),
}


def digest(data):
    return sha256(data).hexdigest()


def cohort(split):
    n, expected = SPLITS[split]
    data = (ARCHIVE / f"{split}_manifest.json").read_bytes()
    if digest(data) != expected:
        raise ValueError(f"{split} manifest identity mismatch")
    rows = json.loads(data)
    counts = Counter(r["task"] for r in rows)
    if len(counts) != 13 or set(counts.values()) != {n}:
        raise ValueError(f"Unbalanced {split} manifest")
    return rows


def write(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, sort_keys=True, indent=2)
        stream.write("\n")


def scorer_identity():
    revision = subprocess.check_output(["git", "-C", RULER, "rev-parse", "HEAD"], text=True).strip()
    official = subprocess.check_output(["git", "-C", RULER, "show", f"{RULER_PIN}:{METRICS}"])
    if revision != RULER_PIN or (RULER / METRICS).read_bytes() != official:
        raise ValueError("Official scorer identity mismatch")
    return {"revision": revision, "metrics_sha256": digest(official)}


def prepare(output):
    scorer = scorer_identity()
    splits = {split: cohort(split) for split in SPLITS}
    all_rows = sum(splits.values(), [])
    for field in ("id", "source_id", "prompt_hash"):
        if len({r[field] for r in all_rows}) != len(all_rows):
            raise ValueError(f"Unexpected overlap in {field}")
    output.mkdir(parents=True, exist_ok=False)
    os.umask(0o077)
    private = output / "private"
    private.mkdir()
    summary = {}
    for split, rows in splits.items():
        index = []
        folder = private / split
        folder.mkdir()
        for i, r in enumerate(rows):
            tokens = r["prompt_tokens"]
            if (r["seed"] != 42 or r["split"] != split or
                    len(tokens) != r["prompt_token_count"] or
                    digest(r["prompt"].encode()) != r["prompt_hash"]):
                raise ValueError(f"Invalid {split} row {i}")
            path = folder / f"row{i:03}.json"
            write(path, {"prompt_token_ids": tokens})
            index.append(dict(id=r["id"], task=r["task"], row_idx=i,
                              input_sha256=digest(path.read_bytes()), input_file=str(path.resolve()),
                              seed=42, max_tokens=r["generation_budget"]))
        manifest = private / f"{split}.json"
        write(manifest, index)
        summary[split] = dict(rows=len(rows), per_task=Counter(r["task"] for r in rows),
                              archive_sha256=SPLITS[split][1], runner_index_sha256=digest(manifest.read_bytes()),
                              official_output_budgets=sorted({r["generation_budget"] for r in rows}))
    write(output / "cohort_receipt.json", dict(scorer=scorer, splits=summary, split_overlap=0, seed=42))


def score(split, predictions, output):
    identity = scorer_identity()
    metrics = runpy.run_path(str(RULER / METRICS))["TASKS"]
    rows = {r["id"]: r for r in cohort(split)}
    seen = set()
    by_task = defaultdict(list)
    for line in predictions.read_text().splitlines():
        item = json.loads(line)
        key = item["id"]
        if key in seen or key not in rows or not isinstance(item["prediction"], str):
            raise ValueError("Unexpected prediction ID, type or duplicate")
        seen.add(key)
        r = rows[key]
        prediction = re.sub(r"[\x00-\x1f]", "\n", item["prediction"].strip()).strip()
        by_task[r["task"]].append((r["task_base"], prediction, r["outputs"]))
    if seen != set(rows):
        raise ValueError("Incomplete prediction coverage")
    per_task, historical = {}, {}
    for task, values in by_task.items():
        bases, predictions_for_task, references = zip(*values)
        if len(set(bases)) != 1:
            raise ValueError(f"Mixed metrics for {task}")
        metric = metrics[bases[0]]["metric_fn"]
        per_task[task] = metric(predictions_for_task, references)
        historical[task] = mean(metric([p], [r]) for p,r in zip(predictions_for_task, references))
    write(output, dict(n=len(seen), score_out_of_100=mean(per_task.values()), per_task=per_task,
                       historical_singleton_rounded_macro=mean(historical.values()),
                       scorer=identity, prediction_file_sha256=digest(predictions.read_bytes())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_cmd = commands.add_parser("prepare")
    prepare_cmd.add_argument("--output", type=Path, default=STUDY / "inputs/attempt001")
    score_cmd = commands.add_parser("score")
    score_cmd.add_argument("--split", choices=SPLITS, required=True)
    score_cmd.add_argument("--predictions", type=Path, required=True)
    score_cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output)
    else:
        score(args.split, args.predictions, args.output)
