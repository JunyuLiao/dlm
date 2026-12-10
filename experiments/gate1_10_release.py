"""Gate 1.10 Stage 4: release the H100 lease and verify a clean GPU.

``python -m experiments.gate1_10_release`` (host execution, after the queue is stopped) runs the Gate 1.7
release verifier (``gate1_7_release.main``, read-only) bound to the live Gate 1.10 reservation (attempt002):
request release, wait for ``released.json``, then require compute mode Default, 0 MiB, 0 compute clients and 0
ECC errors. The verifier's hours count only attempt002; the GPU-hour total here runs from the attempt001 lease
start (the MPS-teardown incident, ``reservation/attempt001_incident.json``, kept the clock running) to the
attempt002 release and must be below 5.5. Writes ``final_report/attempt001/gpu_release_verification.json``.
"""
from datetime import datetime
import json

from experiments import gate1_7_release as release
from experiments import gate1_10_common as c


def parse(t):
    return datetime.fromisoformat(t.replace("Z", "+00:00"))


if __name__ == "__main__":
    out = c.STUDY / "final_report/attempt001"
    out.mkdir(parents=True, exist_ok=True)
    release.STUDY = c.STUDY
    release.LEASE_ROOT = c.LEASE
    release.OUT = out / "gpu_release_verification_attempt002_raw.json"
    release.HARD_CAP_HOURS = c.HARD_CAP_HOURS
    release.WORKER_CUTOFF_HOURS = c.WORKER_CUTOFF_HOURS
    release.main()
    raw = json.loads(release.OUT.read_text())
    first = json.loads((c.FIRST_LEASE / "lease.json").read_text())
    incident = json.loads((c.STUDY / "reservation/attempt001_incident.json").read_text())
    total = (parse(raw["released_utc"]) - parse(first["started_utc"])).total_seconds() / 3600
    result = dict(raw, gpu_hours_attempt002=raw["gpu_hours"], gpu_hours=total,
                  gpu_hours_basis="attempt001 lease start -> attempt002 release (both leases, gap included)",
                  first_lease_started_utc=first["started_utc"], attempt001_incident=incident,
                  hard_cap_hours=c.HARD_CAP_HOURS, hard_cap_met=total < c.HARD_CAP_HOURS,
                  status="verified" if raw["status"] == "verified" and total < c.HARD_CAP_HOURS else "FAILED")
    c.write(out / "gpu_release_verification.json", result)
    print(result["status"], round(total, 4), "GPU-h")
