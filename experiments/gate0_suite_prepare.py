"""Prepare private DiffusionGemma suite manifests and Gate 0 run configs."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "results/current_tile_multimodel_20261103/attempt001/private/pools/diffusiongemma"
BASE = ROOT / "results/gate0_baseline_defect_20261123/gate0b_sota/attempt004"
LEASE = ROOT / "results/gate0_baseline_defect_20261123/reservation/attempt006"
BUILD = ROOT / "results/gate0_baseline_defect_20261123/cache/fa4_local_fix"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(suite: str, target_skip: float, seeds=(42,), suffix="") -> Path:
    track = "diffusiongemma_humaneval" if suite == "humaneval" else "diffusiongemma_aime26"
    root = BASE / track
    inputs = root / "private" / ("inputs" + suffix)
    inputs.mkdir(parents=True, exist_ok=True, mode=0o700)
    source = json.loads((POOL / suite / f"{suite}_generation_manifest.json").read_text())
    rows = []
    for index, item in enumerate(source):
        for seed in seeds:
            run_id = f"{suite}-{index:03d}-s{seed}"
            tokens = item["prompt_tokens"]
            (inputs / f"{run_id}.json").write_text(json.dumps(tokens) + "\n")
            rows.append({
                "id": run_id,
                "source_id": item["id"],
                "bin": suite,
                "problem_type": suite,
                "seed": seed,
                "input_sha256": hashlib.sha256(json.dumps(tokens, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                "source_input_sha256": hashlib.sha256(json.dumps(tokens, sort_keys=True).encode()).hexdigest(),
                "prompt_tokens": len(tokens),
            })
    prepared = root / ("prepared" + suffix)
    private = prepared / "private"
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    for row in rows:
        source_path = inputs / f"{row['id']}.json"
        (private / f"{row['id']}.json").write_bytes(source_path.read_bytes())
    (private / "final.json").write_text(json.dumps(rows, indent=2) + "\n")
    sources = {
        "experiments/gate0_diffusiongemma_runner.py": digest(ROOT / "experiments/gate0_diffusiongemma_runner.py"),
        "experiments/gate0_sota_diffusiongemma_runtime.py": digest(ROOT / "experiments/gate0_sota_diffusiongemma_runtime.py"),
        "experiments/gate0_sota_selectors.py": digest(ROOT / "experiments/gate0_sota_selectors.py"),
        "experiments/diffusiongemma_graphwalks_20261121/runner.py": digest(ROOT / "experiments/diffusiongemma_graphwalks_20261121/runner.py"),
        "experiments/diffusiongemma_longbench_20261117/native.py": digest(ROOT / "experiments/diffusiongemma_longbench_20261117/native.py"),
        "experiments/diffusiongemma_longbench_20261117/runtime.py": digest(ROOT / "experiments/diffusiongemma_longbench_20261117/runtime.py"),
    }
    config = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_hashes": sources,
        "prepared": str(prepared),
        "split": "final",
        "suite": suite,
        "target_skip": target_skip,
        "arm": "dense_sota_{selector}",
        "budget": 1,
        "reservation": str(LEASE),
        "build_dir": str(BUILD),
        "ids": [row["id"] for row in rows],
        "seeds": list(seeds),
        "manifest_sha256": hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
    }
    for selector in ("sparse_d", "mage", "risa_plan", "step_dllm"):
        leaf = root / f"{selector}_{int(target_skip * 100):02d}{suffix}"
        leaf.mkdir(parents=True, exist_ok=True)
        spec = dict(config, arm=f"dense_sota_{selector}")
        (leaf / "config.json").write_text(json.dumps(spec, indent=2) + "\n")
    return root


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=("humaneval", "aime26"))
    parser.add_argument("target_skip", type=float)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    print(prepare(args.suite, args.target_skip, tuple(args.seeds), args.suffix))
