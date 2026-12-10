"""Handle the audited Step 2 decision and bind the remaining Gate 1 stages."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.gate1_freeze_matrix import verified_audit
from experiments.gate1_policy_matrix import read
from experiments.gate1_study1a import sha, write
from scripts.gpu_reservation import environment, start_ticks


def wait_for(watched, pid, owner):
    while not watched.exists():
        try:
            if start_ticks(pid) != owner:
                raise RuntimeError("Continuation coordinator changed identity")
        except FileNotFoundError:
            if not watched.exists():
                raise RuntimeError("Continuation stopped before the required receipt") from None
        time.sleep(20)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("campaign", type=Path)
    cli.add_argument("coordinator", type=int)
    args = cli.parse_args()
    campaign = args.campaign.resolve()
    step2 = campaign / "study1b_budgets/attempt002"
    step3 = campaign / "study1c_refresh/attempt001"
    step4 = campaign / "study1d_freeze/attempt001"
    final = campaign / "final_report/attempt001"
    lease = campaign / "reservation/attempt001"
    owner = start_ticks(args.coordinator)
    wait_for(step2 / "audit_receipt.json", args.coordinator, owner)
    proof = verified_audit(step2)
    decision = read(step2 / "decision.json")
    if decision["status"] == "escalate_1b":
        subprocess.run([sys.executable, "-B", "-m", "experiments.gate1_pause_report", str(campaign)], check=True)
        return
    assert decision["status"] == "advance_1c"
    wait_for(step3 / "audit_receipt.json", args.coordinator, owner)
    refresh_proof = verified_audit(step3)
    assert read(step3 / "decision.json")["status"] == "advance_1d"
    client = dict(os.environ, **environment(lease))
    client.pop("CUDA_VISIBLE_DEVICES", None)
    lease_start = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    reserved = (datetime.now(timezone.utc) - lease_start).total_seconds() / 3600
    if reserved + 9 >= 45:
        write(final / "time_escalation.json", dict(
            status="escalate_time", reserved_hours=reserved, estimated_remaining_gpu_hours=9,
            study1b_audit_sha256=proof, study1c_audit_sha256=refresh_proof,
        ))
        return
    write(step4 / "start_receipt.json", dict(
        status="ready", study1b_audit_sha256=proof, study1c_audit_sha256=refresh_proof,
        source_sha256=sha(Path(__file__)), lease_sha256=sha(lease / "lease.json"),
    ))
    subprocess.run([sys.executable, "-B", "-m", "experiments.gate1_freeze_matrix", str(campaign)],
                   env=client, check=True)
    subprocess.run([sys.executable, "-B", "-m", "experiments.gate1_publish", str(campaign)],
                   check=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
