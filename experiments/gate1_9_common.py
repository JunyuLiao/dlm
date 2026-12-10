"""Gate 1.9 shared paths, lease clock and file helpers (sub-linear discovery + residual-mass allocation).

All Gate 1.9 outputs live under ``results/gate1_9_sublinear_rmass_20261206``.
Workers stop at the strict 11.5 GPU-hour cutoff measured from the persistent
lease start, or as soon as ``release_requested.json`` exists.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate1_9_sublinear_rmass_20261206"
LEASE = STUDY / "reservation/attempt001"
PRIVATE_CACHE = STUDY / "private_cache"
WORKER_CUTOFF_HOURS = 11.5
G18 = REPO / "results/gate1_8_commit_sync_fast_20261205"
G18_DISC_CONFIG = G18 / "stage1_kernels_latency/attempt001/disc_config.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, exist_ok=False):
    path = Path(path)
    mode = "w" if exist_ok else "x"
    with path.open(mode) as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def lease_hours():
    started = datetime.fromisoformat(read(LEASE / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=WORKER_CUTOFF_HOURS):
    if lease_hours() >= min(stop_hours, WORKER_CUTOFF_HOURS) or (LEASE / "release_requested.json").exists():
        raise TimeoutError("Gate 1.9 worker cutoff reached")


def bind_caches(prefix=""):
    """Private Triton/CUDA/inductor caches under the study (never the shared defaults)."""
    for name, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                       ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules"),
                       ("VLLM_CACHE_ROOT", "vllm")):
        os.environ[name] = str(PRIVATE_CACHE / (prefix + leaf))


def private_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    return path
