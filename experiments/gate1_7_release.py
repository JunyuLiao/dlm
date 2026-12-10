"""Gate 1.7 Stage 4: release the H100 lease and verify a clean GPU.

``python -m experiments.gate1_7_release`` (host execution, after the queue is stopped):
requests release of the Gate 1.7 reservation, waits for the holder's ``released.json``,
then checks compute mode Default, 0 MiB used, 0 compute clients and 0 ECC errors, and
writes ``final_report/attempt001/gpu_release_verification.json``.
"""
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
from pathlib import Path
import subprocess
import time

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate1_7_dllm_native_alg_20261205"
LEASE_ROOT = STUDY / "reservation/attempt001"
OUT = STUDY / "final_report/attempt001/gpu_release_verification.json"
HARD_CAP_HOURS = 13.5
WORKER_CUTOFF_HOURS = 13.0


def smi(*args):
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, check=True, timeout=60).stdout


def main():
    queue = STUDY / "queue"
    running = list((queue / "running").glob("*.sh"))
    if running:
        raise SystemExit(f"Queue job still running: {[p.name for p in running]}")
    lease = json.loads((LEASE_ROOT / "lease.json").read_text())
    gpu = lease["gpu_uuid"]
    if lease["status"] == "held" and not (LEASE_ROOT / "release_requested.json").exists():
        subprocess.run([str(Path("/home/exouser/miniconda3/envs/ljy_dlm/bin/python")), str(REPO / "scripts/gpu_reservation.py"),
                        "release", str(LEASE_ROOT)], check=True, timeout=60)
    deadline = time.monotonic() + 180
    while True:
        lease = json.loads((LEASE_ROOT / "lease.json").read_text())
        if (LEASE_ROOT / "released.json").exists() and lease["status"] == "released":
            break
        if (LEASE_ROOT / "release_waiting.json").exists():
            print("holder waiting:", (LEASE_ROOT / "release_waiting.json").read_text())
        if time.monotonic() > deadline:
            raise SystemExit("Reservation holder did not publish released.json")
        time.sleep(2)
    released = json.loads((LEASE_ROOT / "released.json").read_text())
    lock_path = lease.get("advisory_lock")
    if lock_path:
        with open(lock_path, "r+") as lock:
            end = time.monotonic() + 60
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() > end:
                        raise SystemExit("GPU advisory lock still held after release")
                    time.sleep(.2)
            fcntl.flock(lock, fcntl.LOCK_UN)
    row = smi("-i", gpu, "--query-gpu=compute_mode,memory.used,ecc.errors.corrected.volatile.total,"
              "ecc.errors.uncorrected.volatile.total,ecc.errors.corrected.aggregate.total,"
              "ecc.errors.uncorrected.aggregate.total", "--format=csv,noheader,nounits")
    mode, memory, cv, uv, ca, ua = [v.strip() for v in next(csv.reader(io.StringIO(row)))]
    apps = [line.strip() for line in smi("-i", gpu, "--query-compute-apps=pid,process_name,used_memory",
                                         "--format=csv,noheader").splitlines() if line.strip()]
    started = datetime.fromisoformat(lease["started_utc"].replace("Z", "+00:00"))
    done = datetime.fromisoformat(released["utc"])
    hours = (done - started).total_seconds() / 3600
    ecc = dict(corrected_volatile=int(cv), uncorrected_volatile=int(uv), corrected_aggregate=int(ca), uncorrected_aggregate=int(ua))
    clean = mode == "Default" and int(memory) == 0 and not apps and not any(ecc.values())
    result = dict(status="verified" if clean and hours < HARD_CAP_HOURS else "FAILED", gpu_uuid=gpu,
                  compute_mode=mode, memory_mib=int(memory), compute_clients=apps, ecc=ecc,
                  lease_started_utc=lease["started_utc"], released_utc=released["utc"],
                  restored_compute_mode=released.get("restored_compute_mode"), gpu_hours=hours,
                  hard_cap_hours=HARD_CAP_HOURS, hard_cap_met=hours < HARD_CAP_HOURS, worker_cutoff_hours=WORKER_CUTOFF_HOURS,
                  lease_sha256=hashlib.sha256((LEASE_ROOT / "lease.json").read_bytes()).hexdigest(),
                  released_sha256=hashlib.sha256((LEASE_ROOT / "released.json").read_bytes()).hexdigest(),
                  verified_utc=datetime.now(timezone.utc).isoformat())
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))
    if result["status"] != "verified":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
