"""Gate 1.14 Stage 5: release the H100 lease and verify a clean GPU.

``python -m experiments.gate1_14_release`` (host execution, after ``queue/STOP`` drained the single-worker queue)
runs the Gate 1.7 release verifier (``gate1_7_release.main``, read-only) bound to the Gate 1.14 reservation: it
refuses while a queue job is running, requests release, waits for ``released.json`` and the advisory lock, then
requires compute mode Default, 0 MiB used, 0 compute clients, 0 ECC errors and GPU hours (lease start -> release)
below the 5.0 h hard cap. Writes ``final_report/attempt002/gpu_release_verification.json`` (first written to attempt001 at
22:52:56Z and moved, unchanged, with this run's other final files).
"""
import sys

sys.dont_write_bytecode = True


def main():
    from experiments import gate1_7_release as release
    from experiments import gate1_14_common as g
    g.assert_frozen()
    final = g.FINAL   # attempt002; attempt001 = the earlier blocked closeout (attempt001/overwritten_files.json)
    final.mkdir(parents=True, exist_ok=True)
    release.STUDY = g.STUDY
    release.LEASE_ROOT = g.LEASE
    release.OUT = final / "gpu_release_verification.json"
    release.HARD_CAP_HOURS = g.HARD_CAP_HOURS
    release.WORKER_CUTOFF_HOURS = g.WORKER_CUTOFF_HOURS
    release.main()


if __name__ == "__main__":
    main()
