"""Gate 1.9 Stage 4: release the H100 lease and verify a clean GPU.

``python -m experiments.gate1_9_release`` (host execution, after the queue is stopped) runs the Gate 1.7
release verifier (``gate1_7_release.main``, read-only) bound to the Gate 1.9 reservation: request release,
wait for ``released.json``, then require compute mode Default, 0 MiB, 0 compute clients, 0 ECC errors and
fewer than 12.0 GPU-hours; writes ``final_report/attempt001/gpu_release_verification.json``.
"""
from experiments import gate1_7_release as release
from experiments import gate1_9_common as c

if __name__ == "__main__":
    release.STUDY = c.STUDY
    release.LEASE_ROOT = c.LEASE
    release.OUT = c.STUDY / "final_report/attempt001/gpu_release_verification.json"
    release.HARD_CAP_HOURS = 12.0
    release.WORKER_CUTOFF_HOURS = c.WORKER_CUTOFF_HOURS
    release.main()
