"""Create a bounded, honest Gate 1.5 closeout when execution cannot reach CUDA."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gate1_5_tail_diag_20261202"
REPORT = OUT / "final_report/attempt001"
PREFLIGHT = OUT / "preflight/attempt001"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(name, header, row):
    with (REPORT / name).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerow(row)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PREFLIGHT / "pytest_receipt.json", REPORT / "pytest_receipt.json")
    reason = "GPU execution blocked: pinned Torch reports zero CUDA devices and nvidia-smi cannot communicate with the driver"
    write_csv("filter1_estimator_metrics.csv", ["status", "reason"], ["not_run", reason])
    write_csv("filter1_screener_metrics.csv", ["status", "reason"], ["not_run", reason])
    write_csv("filter1_causal_flips.csv", ["status", "reason"], ["not_run", reason])
    write_csv("filter1_trajectory_dev.csv", ["status", "reason"], ["not_run", reason])
    write_csv("filter2_r4_operator.csv", ["status", "reason"], ["not_run", reason])
    release = {
        "status": "not_acquired",
        "reservation_root": str(OUT / "reservation/attempt001"),
        "gpu_uuid": "GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee",
        "compute_mode": "unverified",
        "memory_mib": "unverified",
        "compute_clients": "unverified",
        "ecc_errors": "unverified",
        "reason": reason,
        "nvidia_smi": "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.",
        "note": "No reservation was acquired, so no release action was possible or necessary.",
    }
    (REPORT / "gpu_release_verification.json").write_text(json.dumps(release, indent=2) + "\n")
    summary = f"""# Gate 1.5 tail compensation diagnostic

Status: **blocked before GPU execution** on 2026-12-02 UTC.

Stage 0 CPU verification passed 12 tests covering exact softmax merging, empty and all-kept limits, BOS token-0 alias splitting, query-drift convexity, and synthetic Hoeffding bounds. The pinned overlay imported vLLM 0.30.0 and Torch 2.13.0+cu130, but its CUDA probe returned `available=False, count=0`. `nvidia-smi -L` failed with `NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.`

The FA4 source audit confirms that the forward API accepts `softmax_scale`, returns an FP32 `lse`, and keeps an `lse_log2` tensor in the backward path. Numeric ln-versus-log2 and scale-absorption parity remain **unverified** because no CUDA kernel ran.

Filter 1 and Filter 2 were not started. No exposed prompts, graphs, model states, raw completions, Gate 2 reserves, or GPU reservation were touched. The five machine-readable diagnostic tables contain `not_run` rows and no fabricated measurements. The GPU release receipt records `not_acquired`, so it does not claim a release verification that could not be performed.

The pivot cannot be advanced or rejected from this attempt. Resume from Stage 0 FA4 numeric parity after restoring CUDA visibility, then acquire the prescribed reservation before any Filter 1 work.
"""
    (REPORT / "summary.md").write_text(summary)
    complete = {
        "status": "blocked_infrastructure",
        "study": "gate1_5_tail_diag_20261202",
        "attempt": "attempt001",
        "stage0": "cpu_complete",
        "filter1": "not_started",
        "filter2": "not_started",
        "gpu_release": "not_acquired",
    }
    (REPORT / "final_complete.json").write_text(json.dumps(complete, indent=2) + "\n")
    public = sorted(p for p in REPORT.iterdir() if p.name != "receipt.json")
    receipt = {
        "status": "blocked_infrastructure",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "branch": subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(),
        "source_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(),
        "public_files": {p.name: sha(p) for p in public},
        "source_files": {
            "experiments/gate1_5_tail_comp.py": sha(ROOT / "experiments/gate1_5_tail_comp.py"),
            "tests/test_gate1_5_tail_comp.py": sha(ROOT / "tests/test_gate1_5_tail_comp.py"),
            "scripts/gate1_5_stage0.py": sha(ROOT / "scripts/gate1_5_stage0.py"),
        },
        "privacy": {"prompts": 0, "gold_answers": 0, "token_ids": 0, "raw_completions": 0},
    }
    (REPORT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
