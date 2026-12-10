"""Gate 1.8 Stage 4: release the H100 lease and verify a clean GPU.

``python -m experiments.gate1_8_release`` (host execution, after the queue is stopped) runs the
Gate 1.7 release verifier (``gate1_7_release.main``, read-only) bound to the Gate 1.8 reservation:
request release, wait for ``released.json``, then require compute mode Default, 0 MiB, 0 compute
clients, 0 ECC errors and fewer than 6.5 GPU-hours; writes
``final_report/attempt001/gpu_release_verification.json``.
"""
from pathlib import Path

from experiments import gate1_7_release as release

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate1_8_commit_sync_fast_20261205"

if __name__ == "__main__":
    release.STUDY = STUDY
    release.LEASE_ROOT = STUDY / "reservation/attempt001"
    release.OUT = STUDY / "final_report/attempt001/gpu_release_verification.json"
    release.HARD_CAP_HOURS = 6.5
    release.WORKER_CUTOFF_HOURS = 6.0
    release.main()
