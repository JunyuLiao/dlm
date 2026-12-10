"""Execute the D-024 unified allocator study and its conditional continuation."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.gate1_convergence import Convergence, POINTS, spec_for
from experiments.gate1_freeze_matrix import verified_audit
from experiments.gate1_policy_matrix import GATE0_MATRIX, GPUTimeLimit, Matrix, read, run_refresh_matrix, write_matrix
from experiments.gate1_study1a import sha, write
from scripts.gpu_reservation import control


STAGE = "study1b_budgets/attempt004"
DENSE_REF, SELF_REF = "bvsa_unified", "bvsa_unified_selfref"
R95, R97, HE50, HE70 = ("ruler4k", .95), ("ruler4k", .97), ("humaneval", .5), ("humaneval", .7)


def calibration_marker(campaign):
    prior = campaign / "study1b_budgets/attempt003"
    cell = prior / "calibration/cells/ruler4k_s95_calibration_value_tail"
    marker = cell / "calibration_complete.json"
    proof = read(marker)
    assert sha(marker) == read(cell / "cell_receipt.json")["marker_sha256"]
    assert proof["status"] == "complete" and proof["requests"] == 26 and not proof["official_scoring"]
    return marker


def unified_spec(key, label, tail_errors):
    selector = "bvsa_shortlist_2b_selfref" if label == SELF_REF else "bvsa_shortlist_2b"
    spec = spec_for(key, label, selector=selector, phase=dict(layer1=True, layer_errors=tail_errors))
    spec["allocation"] = "alloc_head_p_tight"
    spec["length"].update(extrapolate_after=32 if key[1] <= .70 else 128, nominal_skip=key[1])
    if key == HE70:
        # Count-only work binding from the sealed D-023 HE70 match.
        spec["length"]["effective_skip"] = .9166666666666667
    return spec


def selfref_microbench(matrix, out):
    matrix.check_gpu_time()
    clients = control(f"get_client_list {matrix.reservation['mps_server_pid']}", matrix.client)
    assert set(map(int, clients.split())) == {matrix.reservation["keeper_pid"]}
    start = time.monotonic()
    with (matrix.root / "private/selfref_microbench.log").open("x") as log:
        subprocess.run(
            [sys.executable, "-B", "-m", "scripts.gate1_selfref_microbench", str(out)],
            env=matrix.client, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    write(out / "elapsed.json", dict(elapsed_seconds=time.monotonic() - start))
    proof = read(out / "microbench_receipt.json")
    assert proof["rows"] == 1 and proof["csv_sha256"] == sha(out / "bvsa_microbench.csv")
    with (out / "bvsa_microbench.csv").open() as stream:
        row, = csv.DictReader(stream)
    return dict(proof, r4_amortizes=row["r4_amortizes"] == "True", selfref_r4_us=float(row["selfref_r4_us"]),
                mass_2b_r4_us=float(row["mass_2b_r4_us"]))


def run(campaign, protocol_path):
    lease = campaign / "reservation/attempt001"
    stage = campaign / STAGE
    protocol = read(protocol_path)
    assert protocol["decision"] == "D-024"
    assert sha(lease / "lease.json") == protocol["lease_sha256"]
    assert sha(GATE0_MATRIX) == protocol["gate0_matrix_sha256"]
    assert all(sha(Path(p)) == h for p, h in protocol["source_sha256"].items())
    assert verified_audit(stage.with_name("attempt003")) == protocol["prior_audit_sha256"]
    assert sha(stage / "private/pytest_h100.log") == protocol["pytest"]["log_sha256"]
    marker = calibration_marker(campaign)
    assert sha(marker) == protocol["value_tail_calibration_sha256"]
    tail_errors = read(marker)["tail_errors"]
    with GATE0_MATRIX.open() as stream:
        he_ref, = (float(row["N_per_C"]) for row in csv.DictReader(stream)
                   if row["track"] == "B2" and row["arm"] == "allkept_fa4")

    matrix = Matrix(stage, lease, protocol)
    trial = Convergence(matrix)
    for key in (R95, R97, HE50, HE70):
        trial.cell(key, DENSE_REF, unified_spec(key, DENSE_REF, tail_errors))
    for key in (R95, R97):
        _, items = trial.cell(key, SELF_REF, unified_spec(key, SELF_REF, tail_errors))
        assert all(item[3]["counts"].get("dense_reference_layer_calls", 0) == 0 for item in items.values())
        trial.contrast(key, SELF_REF, DENSE_REF)

    # The D-024 six-cell design qualifies the reference substitution on retrieval.
    # HumanEval's independent work/score bar is evaluated on the measured dense-ref cell.
    dense_bars = trial.bar(DENSE_REF, he_ref)
    trial.results[HE50, SELF_REF] = trial.results[HE50, DENSE_REF]
    self_bars = trial.bar(SELF_REF, he_ref)
    del trial.results[HE50, SELF_REF]
    within_margin = all(trial.pairs[key, SELF_REF]["official_delta_pp"] >= -1.5
                        and abs(trial.pairs[key, SELF_REF]["physical_skip_gap_pp"]) <= .5
                        for key in (R95, R97))
    adopt = within_margin and all(self_bars.values())
    winner = SELF_REF if adopt else DENSE_REF
    bars = self_bars if adopt else dense_bars
    advance = all(bars.values())
    specs = [unified_spec(key, winner, tail_errors) for key in POINTS]
    decision = dict(
        status="advance_1c" if advance else "escalate_step_a",
        convergence_attempt=stage.name, winner=winner, selector=specs[0]["selector"],
        selected_specs=specs, dense_reference_bars=dense_bars, shortlist_reference_bars=self_bars,
        selfref_within_margin=within_margin, selfref_adopted=adopt, **bars,
        humaneval_bar_reference=DENSE_REF, allkept_humaneval_N_per_C=he_ref,
        protocol_sha256=sha(protocol_path),
    )
    if within_margin:
        decision["selfref_microbench"] = selfref_microbench(matrix, campaign / "microbench/attempt002")
    write_matrix(stage, trial.results, trial.pairs, decision)
    print(f"D-024 Step A {decision['status']}: {bars}; shortlist reference adopted={adopt}", flush=True)
    if advance:
        fallbacks = {HE50: DENSE_REF} if adopt else None
        run_refresh_matrix(matrix, decision, trial.results, campaign / "study1c_refresh/attempt001",
                           exclude=(HE70,), baseline_fallbacks=fallbacks)
        subprocess.run([sys.executable, "-B", "-m", "experiments.gate1_freeze_matrix", str(campaign)], check=True)
        subprocess.run([sys.executable, "-B", "-m", "experiments.gate1_publish", str(campaign)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("protocol", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        run(args.campaign.resolve(), args.protocol.resolve())
    except GPUTimeLimit as exc:
        write(args.campaign / STAGE / "time_escalation.json", dict(status="escalate_time", detail=str(exc)))
        raise SystemExit(str(exc))
