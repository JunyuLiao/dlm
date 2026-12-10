"""Verify and publish the D-023 checkpoint with SHA-256 provenance."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from experiments.gate1_freeze_matrix import verified_audit
from experiments.gate1_policy_matrix import read
from experiments.gate1_study1a import sha, write


def report(stage, campaign):
    audit_sha = verified_audit(stage)
    decision = read(stage / "decision.json")
    protocol_path = next(p for p in stage.glob("protocol*.json") if sha(p) == decision["protocol_sha256"])
    protocol = read(protocol_path)
    proof = read(stage / "audit_receipt.json")
    with (stage / "matrix.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == proof["cells"]
    text = [
        "# D-023 convergence checkpoint", "",
        f"Decision `{decision['status']}`. The selected arm is `{decision['winner']}`.", "",
        "| Benchmark | Nominal skip | Arm | Official score | Physical skip | N/C | Clean W |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        assert row["timed_capture_or_compile"] == "0"
        score = float(row["official_score_pct"])
        value = f"{score:.2f}" if row["benchmark"] == "ruler4k" else f"{round(score * 164 / 100)}/164"
        text.append(f"| {row['benchmark']} | {float(row['target']):.0%} | `{row['label']}` | {value} | "
                    f"{float(row['physical_skip_pct']):.4f}% | {float(row['N_per_C']):.3f} | "
                    f"{float(row['clean_mean_W_seconds']):.3f} s |")
    text.extend(("", "| D-023 go-forward bar | Result |", "| --- | --- |"))
    for key, wording in (
        ("humaneval_50_bar", "HumanEval >128/164 within 0.5 pp of 50% skip and N/C <= 1.05x all-kept"),
        ("ruler_95_bar", "RULER4K >=78.5 at matched 95% skip and N/C <= 3.86"),
        ("ruler_97_bar", "RULER4K >=58.0 within 0.5 pp of 96.6% skip"),
    ):
        text.append(f"| {wording} | {'Pass' if decision[key] else 'Fail'} |")
    text.extend(("", f"The shortlist-reference quality margin {'passed' if decision['selfref_within_margin'] else 'failed'}.",
                 "All recorded clean replays had zero graph captures and compiles.", "",
                 "[Matrix](matrix.csv) | [Paired contrasts](paired_comparisons.json) | [Decision](decision.json)", ""))
    if decision["status"] == "escalate_1b_v2":
        text.extend(("Study 1C and the cross-model freeze have not started. The persistent H100 lease remains held.", ""))
    out = stage / "convergence_report.md"
    with out.open("x") as stream:
        stream.write("\n".join(text))
    write(stage / "convergence_report_receipt.json", dict(
        status=decision["status"], cells=len(rows), report_sha256=sha(out), audit_sha256=audit_sha,
        protocol_sha256=sha(protocol_path), pytest=protocol["pytest"],
        lease_sha256=sha(campaign / "reservation/attempt001/lease.json"),
    ))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("campaign", type=Path)
    args = cli.parse_args()
    report(args.campaign / "study1b_budgets/attempt003", args.campaign)
