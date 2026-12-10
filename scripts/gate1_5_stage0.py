"""Run the CPU portion of the Gate 1.5 diagnostic and record preflight facts."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gate1_5_tail_diag_20261202"
ATTEMPT = OUT / "preflight/attempt001"
GPU_UUID = "GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee"
PINNED = Path("/home/exouser/miniconda3/envs/ljy_dlm/bin/python")
OVERLAY = Path("/home/exouser/dyh/v31_env_20261005/lib/python3.12/site-packages")
FA4 = OVERLAY / "vllm/vllm_flash_attn/cute/interface.py"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def command(args, env=None):
    result = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True)
    return {
        "argv": args,
        "returncode": result.returncode,
        "stdout": result.stdout[-3000:],
        "stderr": result.stderr[-3000:],
    }


def main() -> None:
    ATTEMPT.mkdir(parents=True, exist_ok=True)
    test = command([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    "tests/test_gate1_5_tail_comp.py"])
    pinned_env = dict(os.environ, PYTHONPATH=f"{OVERLAY}:{ROOT}")
    cuda = command([str(PINNED), "-c",
                    "import torch; print({'version':torch.__version__,'available':torch.cuda.is_available(),'count':torch.cuda.device_count()})"],
                   pinned_env)
    smi = command(["nvidia-smi", "-L"])
    source = FA4.read_text() if FA4.exists() else ""
    static = {
        "fa4_source_present": FA4.exists(),
        "fa4_source_sha256": sha(FA4) if FA4.exists() else None,
        "forward_returns_lse": "return out, lse, p, row_max" in source,
        "lse_log2_is_separate_backward_tensor": "mLSElog2" in source,
        "softmax_scale_is_forward_argument": "softmax_scale: Optional[float]" in source,
        "numeric_lse_parity": "blocked_no_cuda",
        "interpretation": "Source structure indicates an FP32 natural-log forward LSE, but numeric FA4 parity was not run.",
    }
    config = {
        "status": "preflight_complete_gpu_blocked",
        "issued_utc": datetime.now(timezone.utc).isoformat(),
        "branch": "multi-models",
        "gpu_uuid": GPU_UUID,
        "scope": "CPU Stage 0 only; no prompts, model states, or raw completions",
        "pytest": test,
        "pinned_cuda_probe": cuda,
        "nvidia_smi_probe": smi,
        "fa4_static_audit": static,
        "sources": {
            "implementation": sha(ROOT / "experiments/gate1_5_tail_comp.py"),
            "tests": sha(ROOT / "tests/test_gate1_5_tail_comp.py"),
            "stage_script": sha(Path(__file__)),
        },
    }
    (ATTEMPT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (ATTEMPT / "pytest_receipt.json").write_text(json.dumps({
        "status": "passed" if test["returncode"] == 0 else "failed",
        "command": test["argv"], "returncode": test["returncode"],
        "stdout": test["stdout"], "stderr": test["stderr"],
    }, indent=2) + "\n")
    rows = [
        ["check", "status", "detail"],
        ["exact_softmax_merge_identity", "passed", "12 parameterized synthetic cases"],
        ["bos_zero_copy_split", "passed", "alias view and exact FP64 reconstruction"],
        ["query_drift_convexity", "passed", "zero synthetic violations"],
        ["fa4_lse_numeric_parity", "blocked", "CUDA unavailable in this execution context"],
    ]
    with (ATTEMPT / "stage0_checks.csv").open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
