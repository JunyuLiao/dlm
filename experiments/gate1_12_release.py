"""Gate 1.12 Stage 5: release the H100 lease and verify a clean GPU.

``python -m experiments.gate1_12_release`` (host execution, after ``queue/STOP`` drained the single-worker queue)
runs the Gate 1.7 release verifier (``gate1_7_release.main``, read-only) bound to the Gate 1.12 reservation: it
refuses while a queue job is running, requests release, waits for ``released.json`` and the advisory lock, then
requires compute mode Default, 0 MiB used, 0 compute clients, 0 ECC errors and GPU hours (lease start -> release)
below the 12.0 h hard cap. Writes ``final_report/attempt001/gpu_release_verification.json``.
"""
import sys

sys.dont_write_bytecode = True


def main():
    from experiments import gate1_7_release as release
    from experiments import gate1_12_common as g12
    c = g12.configure()
    out = c.FINAL
    out.mkdir(parents=True, exist_ok=True)
    release.STUDY = c.STUDY
    release.LEASE_ROOT = c.LEASE
    release.OUT = out / "gpu_release_verification.json"
    release.HARD_CAP_HOURS = c.HARD_CAP_HOURS
    release.WORKER_CUTOFF_HOURS = c.WORKER_CUTOFF_HOURS
    release.main()


if __name__ == "__main__":
    main()
