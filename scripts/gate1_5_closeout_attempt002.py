"""Assemble the Gate 1.5 attempt002 report without publishing private states."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/gate1_5_tail_diag_20261202"
REPORT = BASE / "final_report/attempt002"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(name, rows):
    keys = sorted({key for row in rows for key in row})
    with (REPORT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    for name in ("filter1_estimator_metrics.csv", "filter1_screener_metrics.csv",
                 "filter1_causal_flips.csv", "filter1_trajectory_dev.csv"):
        write_csv(name, [{"status": "not_run",
                          "reason": "Exact exposed Gate 1 state tensors for the prescribed 10 RULER4K prompts and 3 GW-45K graphs were not present in the sealed workspace. No substitute cohorts were used."}])
    rows = []
    source_rows = [
        BASE / "filter2_operator_r4/attempt002/control_bench/bvsa_microbench.csv",
        BASE / "filter2_operator_r4/attempt002/gw45k_controls_retry001/gw45k_control_operator.csv",
    ]
    for source in source_rows:
        with source.open() as stream:
            rows.extend(csv.DictReader(stream))
    rows.append({"status": "not_run", "arm": "tail_compensation_estimators",
                 "reason": "Filter 1 survivor was not established because the prescribed exposed state cohort was unavailable."})
    write_csv("filter2_r4_operator.csv", rows)

    pytest = subprocess.run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                             "tests/test_gate1_5_tail_comp.py"], cwd=ROOT, capture_output=True, text=True)
    (REPORT / "pytest_receipt.json").write_text(json.dumps({
        "status": "passed" if pytest.returncode == 0 else "failed",
        "returncode": pytest.returncode, "stdout": pytest.stdout, "stderr": pytest.stderr,
    }, indent=2) + "\n")
    parity = BASE / "preflight/attempt002/replay010/fa4_lse_parity.csv"
    shutil.copyfile(parity, REPORT / "stage0_fa4_lse_parity.csv")
    release_path = REPORT / "gpu_release_verification.json"
    release = json.loads(release_path.read_text()) if release_path.exists() else {
        "status": "pending_release", "reservation": str(BASE / "reservation/attempt002")
    }
    (REPORT / "summary.md").write_text(f"""# Gate 1.5 tail compensation diagnostic

Attempt002 used the host H100 and the prescribed private MPS reservation. Stage 0 GPU parity passed for both model geometries. Forward FA4 LSE matched the FP32 natural-log reference with maximum absolute error `1.91e-6`; the independent scale probe confirmed that `softmax_scale` is absorbed. Timed captures and timed compiles were zero.

Filter 1 was not run. The workspace contained no exact saved-state tensors for the mandated 10 exposed LLaDA RULER4K-97% prompts and 3 exposed DiffusionGemma GW-45K-B64 graphs. AIME, HumanEval, RULER128K, and synthetic states were deliberately excluded rather than relabeled as the required cohorts. No causal or trajectory claim is made.

Filter 2 measured fresh operator controls. At native GW-45K shape, dense FA4 was `1839.272 us` for L=46080. Exact Mass @ B64 was `4376.506 us` per four-call r4 cycle and Exact Mass @ 2B was `5959.084 us`. At L=131072, dense FA4 was `5212.449 us`, Exact Mass @ B102 was `9749.915 us`, and Exact Mass @ 2B was `12323.925 us`. These are controls only. No tail estimator was timed because Filter 1 did not nominate a survivor.

The diagnostic therefore answers the FA4 convention question and refresh-control economics, while leaving the tail-compensation hypothesis unresolved. Filter 1 must resume only after the exact exposed state binding is available.

GPU release record status is `{release.get('status')}`.
""")
    # final_complete carries the receipt hash, so it is intentionally outside
    # the receipt's file-hash map to avoid a self-referential digest.
    public = sorted(p for p in REPORT.iterdir() if p.name not in ("receipt.json", "final_complete.json"))
    receipt = {
        "status": "complete_with_filter1_unrun",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "branch": subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(),
        "source_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(),
        "public_files": {p.name: sha(p) for p in public},
        "source_files": {name: sha(ROOT / name) for name in (
            "experiments/gate1_5_tail_comp.py", "tests/test_gate1_5_tail_comp.py",
            "scripts/gate1_5_fa4_parity.py", "scripts/gate1_5_gw_operator_controls.py")},
        "privacy": {"prompts": 0, "gold_answers": 0, "token_ids": 0, "raw_completions": 0},
    }
    (REPORT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (REPORT / "final_complete.json").write_text(json.dumps({
        "status": "complete_with_filter1_unrun" if release.get("status") == "released" else "pending_gpu_release",
        "study": "gate1_5_tail_diag_20261202", "attempt": "attempt002",
        "stage0": "complete", "filter1": "not_run_exact_cohort_unavailable",
        "filter2": "controls_complete_tail_unrun", "gpu_release": release.get("status"),
        "receipt_sha256": sha(REPORT / "receipt.json"),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
