"""Advance the Gate 1 continuation only after the previous gate is audited."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import time

from experiments.gate1_policy_matrix import (
    Matrix, read, run_budget_matrix, run_refresh_matrix, selector_config, write_matrix,
)
from experiments.gate1_study1a import sha, write
from scripts.gpu_reservation import start_ticks


def wait_for_audit(receipt, pid):
    if receipt.is_file():
        return
    owner = start_ticks(pid)
    while not receipt.is_file():
        try:
            if start_ticks(pid) != owner:
                raise RuntimeError("The LOTO audit watcher changed identity")
        except FileNotFoundError:
            if not receipt.is_file():
                raise RuntimeError("The LOTO audit watcher exited without a complete audit") from None
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("audit_watcher_pid", type=int)
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    stage1 = campaign / "study1a_value/attempt002"
    stage2 = campaign / "study1b_budgets/attempt002"
    lease = campaign / "reservation/attempt001"
    receipt_path = stage1 / "audit_receipt.json"
    protocol_path = args.protocol or stage2 / "continuation_protocol.json"
    frozen = read(protocol_path)
    for name, checksum in frozen["source_sha256"].items():
        if sha(Path(name)) != checksum:
            raise ValueError(f"Source drift: {name}")
    if sha(lease / "lease.json") != frozen["lease_sha256"]:
        raise ValueError("Continuation lease changed")
    wait_for_audit(receipt_path, args.audit_watcher_pid)
    receipt = read(receipt_path)
    assert receipt["status"] == "complete" and receipt["new_cells"] == 6
    for name, checksum in receipt["files"].items():
        assert sha(stage1 / name) == checksum
    winner = read(stage1 / "value_selection.json")["winner"]
    matrix = Matrix(stage2, lease, frozen)
    original_started = datetime.fromisoformat(matrix.reservation["started_utc"])
    active_hours = (datetime.now(timezone.utc) - original_started).total_seconds() / 3600
    if active_hours + frozen["remaining_gpu_hours_upper"] >= frozen["escalation_gpu_hours"]:
        write(stage2 / "time_escalation.json", dict(
            status="escalate_time", reserved_hours=active_hours,
            remainder_hours_upper=frozen["remaining_gpu_hours_upper"],
            escalation_hours=frozen["escalation_gpu_hours"],
        ))
        return
    inputs = campaign / "study1b_budgets/attempt001"
    start_name = f"start_receipt_{protocol_path.stem.split('_')[-1]}.json" if frozen.get("superseded_sources") else "start_receipt.json"
    write(stage2 / start_name, dict(
        selector=winner, step1_audit_sha256=sha(receipt_path), protocol_sha256=sha(protocol_path),
    ))
    for benchmark, target, budget in (("ruler4k", .97, .9805), ("humaneval", .5, .5)):
        matrix.execute(stage2 / "qualification", dict(
            **selector_config(winner), benchmark=benchmark, target=target, budget_skip=budget,
            allocation="alloc_head_calibrated", label="native_head_smoke", smoke=True,
        ))
    results, pairs, decision = run_budget_matrix(matrix, winner, inputs)
    write_matrix(stage2, results, pairs, decision)
    print(f"Study 1B gate {decision['status']}", flush=True)
    if decision["status"] == "escalate_1b":
        return
    stage3 = campaign / "study1c_refresh/attempt001"
    _, refresh = run_refresh_matrix(matrix, decision, results, stage3)
    print(f"Study 1C winner {refresh['winning_clock']}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
