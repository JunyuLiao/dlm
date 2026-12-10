"""Gate 1.11 Stage 4: release the H100 lease and verify a clean GPU.

``python -m experiments.gate1_11_release`` (host execution, after the queue is stopped gracefully) runs the
Gate 1.7 release verifier (``gate1_7_release.main``, read-only) bound to the Gate 1.11 reservation: it refuses
while a queue job is running, requests release, waits for ``released.json`` and the advisory lock, then requires
compute mode Default, 0 MiB used, 0 compute clients and 0 ECC errors, and GPU hours (lease start -> release)
below the 5.5 h hard cap. Writes ``final_report/attempt001/gpu_release_verification.json``.
"""
from experiments import gate1_7_release as release
from experiments import gate1_11_common as c

if __name__ == "__main__":
    out = c.FINAL
    out.mkdir(parents=True, exist_ok=True)
    release.STUDY = c.STUDY
    release.LEASE_ROOT = c.LEASE
    release.OUT = out / "gpu_release_verification.json"
    release.HARD_CAP_HOURS = c.HARD_CAP_HOURS
    release.WORKER_CUTOFF_HOURS = c.WORKER_CUTOFF_HOURS
    release.main()
