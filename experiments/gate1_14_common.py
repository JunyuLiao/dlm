"""Gate 1.14 shared paths, frozen-source assertions, lease clock and file helpers (D-047).

Gate 1.14 commits the verified Gate 0-1.13 work locally (Stage 0), onboards a third, dense block-diffusion model
(primary ``JetLM/SDAR-8B-Chat-b32``, automatic fallback ``Dream-org/DreamReasoner-8B``; Stages 1-2), verifies the
frozen ``R1-Geo + fast_lse`` arm ``geo:2:disc=fast`` on it with zero parameter changes (Stage 3), and measures a
36-layer CUDA-graphed batched decode engine (Stage 4). All outputs live under
``results/gate1_14_model3_sdar_onboard_20261209/``.

The frozen kernels ``experiments/gate1_11_kernels.py`` (sha256 ``e4fdf1e8...``) and ``experiments/gate1_13_kernels.py``
(sha256 ``146f1750...``) and every Gate 1.5B-1.13 module are imported read-only; ``assert_frozen()`` checks both
hashes and runs in every stage. ``configure()`` re-points the module globals of ``experiments.gate1_11_common`` at
this study (as Gates 1.11B-1.13 did) so every reused helper follows the Gate 1.14 lease clock. Workers stop at the
strict 4.5 GPU-hour cutoff from the lease start (or once ``release_requested.json`` exists); the lease is released
and verified before 5.0 GPU-hours.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate1_14_model3_sdar_onboard_20261209"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
MODELS = PRIVATE / "models"
SDAR_DIR = MODELS / "sdar_8b_chat_b32"
DREAM_DIR = MODELS / "dream_reasoner_8b"
WORKER_CUTOFF_HOURS = 4.5
HARD_CAP_HOURS = 5.0
# stage0_git_commit/attempt001 and final_report/attempt001 hold the earlier blocked Stage 0 closeout (2026-12-09
# 00:46Z, another session); this run's Stage 0 receipt and final report are attempt002 (attempt001/overwritten_files.json)
S0 = STUDY / "stage0_git_commit/attempt002"
S1 = STUDY / "stage1_model_pin/attempt001"
S2 = STUDY / "stage2_dense_sanity/attempt001"
S3 = STUDY / "stage3_method_verify/attempt001"
S4 = STUDY / "stage4_sdar_e2e/attempt001"
FINAL = STUDY / "final_report/attempt002"
QUEUE = STUDY / "queue"
G113 = REPO / "results/gate1_13_principled_alloc_fast_lse_20261208"
FAST_LSE_ADOPTION = G113 / "stage1_kernels/attempt001/fast_lse_adoption.json"

FROZEN = {
    "experiments/gate1_11_kernels.py": "e4fdf1e8e2c10324f4066791a68ccf9e01fb495ac0ff12f1ff768e30b5f2e668",
    "experiments/gate1_13_kernels.py": "146f175093389c1414be5d37347a3ed98a8ebd98521fac789813fea28a52593c",
}
FROZEN_ARM = "geo:2:disc=fast"
SDAR_REPO = "JetLM/SDAR-8B-Chat-b32"
SDAR_REVISION = "76fd4333a0c7e14a92e9873f05c295fd6954991a"
DREAM_REPO = "Dream-org/DreamReasoner-8B"

# Exposed development cohorts only. Gate 2 reserves (unseen RULER 4K/32K/128K, LongBench-v2, AIME26,
# GraphWalks 45K n=31 / 90K n=26) are never opened by any Gate 1.14 module.
PANELS = {("ruler32k", 90): 26, ("ruler32k", 95): 26, ("ruler4k", 97): 130, ("humaneval", 50): 164}
DENSE_PANELS = {"ruler32k": 26, "ruler4k": 130, "humaneval": 164}
SEALED_MARKERS = ("unseen", "longbench", "aime26", "aime_26", "graphwalks90k", "gw90k", "confirm")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def assert_frozen():
    """Both frozen kernels are byte-identical to their D-047 hashes; returns ``{path: sha256}``."""
    got = {rel: sha(REPO / rel) for rel in FROZEN}
    bad = {rel: h for rel, h in got.items() if h != FROZEN[rel]}
    if bad:
        raise AssertionError(f"frozen kernel hash mismatch: {bad}")
    return got


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, exist_ok=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if exist_ok else "x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def lease_hours(lease=None):
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=WORKER_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, WORKER_CUTOFF_HOURS) or (lease / "release_requested.json").exists():
        raise TimeoutError("Gate 1.14 worker cutoff reached")


def bind_caches():
    """Private Triton / CUDA / inductor / HF-modules caches under the study (purged after release)."""
    for name, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                       ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules"),
                       ("VLLM_CACHE_ROOT", "vllm")):
        os.environ[name] = str(PRIVATE_CACHE / leaf)


def private_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    return path


def configure(study=None):
    """Re-point ``experiments.gate1_11_common`` at Gate 1.14 (or ``study`` for CPU tests) and install the adopted
    Gate 1.13 fast-lse launch table. Returns the re-pointed module."""
    from experiments import gate1_11_common as c
    assert_frozen()
    root = Path(study) if study is not None else STUDY
    lease = root / "reservation/attempt001"
    c.STUDY, c.LEASE, c.FIRST_LEASE = root, lease, lease
    c.PRIVATE_CACHE = root / "private_cache"
    c.WORKER_CUTOFF_HOURS, c.HARD_CAP_HOURS = WORKER_CUTOFF_HOURS, HARD_CAP_HOURS
    c.FINAL = root / "final_report/attempt002"
    c.gate114 = True
    from experiments import gate1_13_kernels as k13
    k13.install_adoption(FAST_LSE_ADOPTION)
    return c


def sealed_guard(*names):
    """Refuse any path / panel name that looks like a sealed Gate 2 reserve."""
    for name in names:
        low = str(name).lower()
        if any(m in low for m in SEALED_MARKERS):
            raise SystemExit(f"Gate 1.14 refuses sealed Gate 2 material: {name}")
