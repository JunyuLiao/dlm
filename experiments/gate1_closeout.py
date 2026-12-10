"""Continue D-025 from its single sealed HumanEval work-match cell."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.gate1_freeze_matrix import verified_audit
from experiments.gate1_policy_matrix import GPUTimeLimit, Matrix, read, run_refresh_matrix
from experiments.gate1_study1a import sha, write
from scripts.gpu_reservation import control, start_ticks


def rescore(matrix, parent, spec):
    key = f"{spec['benchmark']}_s{round(spec['target'] * 100)}_{spec['label']}"
    config = parent / "protocols" / f"{key}.json"
    out = parent / "cells" / key
    proof = read(out / "cell_receipt.json")
    binding = read(out / "policy_binding.json")
    assert sha(config) == proof["protocol_sha256"] == binding["spec_sha256"]
    policy = read(config)
    assert policy == binding["policy"] and policy["lease_sha256"] == matrix.lease_hash
    assert all(policy[k] == v for k, v in spec.items())
    return matrix.score(out, policy)


def microbench(matrix, campaign):
    matrix.check_gpu_time()
    server = matrix.reservation["mps_server_pid"]
    assert set(map(int, control(f"get_client_list {server}", matrix.client).split())) == {matrix.reservation["keeper_pid"]}
    out = campaign / "microbench/attempt002"
    start = time.monotonic()
    with (matrix.root / "private/selfref_microbench.log").open("x") as log:
        subprocess.run([sys.executable, "-B", "-m", "scripts.gate1_selfref_microbench", str(out)],
                       env=matrix.client, stdout=log, stderr=subprocess.STDOUT, check=True)
    write(out / "elapsed.json", dict(elapsed_seconds=time.monotonic() - start))
    proof = read(out / "microbench_receipt.json")
    assert proof["status"] == "complete" and proof["rows"] == 8
    assert proof["csv_sha256"] == sha(out / "bvsa_microbench.csv")
    assert proof["replay_compiles"] == proof["replay_captures"] == 0
    print("Verified eight shortlist-reference operator geometries", flush=True)


def run(campaign):
    previous = campaign / "study1b_budgets/attempt004"
    stage = previous.with_name("attempt005")
    lease = campaign / "reservation/attempt001"
    protocol = read(stage / "protocol.json")
    assert verified_audit(previous) == protocol["prior_audit_sha256"]
    proof = verified_audit(stage)
    advance = read(stage / "decision.json")
    if advance["status"] == "escalate_humaneval_collapse":
        print("D-025 pause: HumanEval work-match score below 124/164", flush=True)
        return
    assert advance["status"] == "advance_1c" and sha(lease / "lease.json") == protocol["lease_sha256"]
    specs = read(previous / "decision.json")["selected_specs"]
    winner = "bvsa_unified"
    score_matrix = Matrix(stage, lease, dict(protocol, accepted_prior_sources=[protocol["source_sha256"]]))
    base_scores, chosen = {}, []
    for spec in specs:
        key = spec["benchmark"], spec["target"]
        score = rescore(score_matrix, previous, spec)
        origin = previous
        if key == ("humaneval", .5):
            fit = protocol["workmatch_spec"]
            rerun = rescore(score_matrix, stage, fit)
            if abs(rerun[0]["physical_skip_pct"] - 50) < abs(score[0]["physical_skip_pct"] - 50):
                spec, score, origin = fit, rerun, stage
        chosen.append(dict(spec, baseline_attempt=origin.name))
        base_scores[key, winner] = score

    paths = {**protocol["source_sha256"]}
    # Cross-model audit is bound separately by Study 1D. All LLaDA execution
    # sources are still identical to the single work-match cell.
    paths.pop("experiments/gate1_diffusiongemma_cell.py")
    for path in ("scripts/gate1_selfref_microbench.py", __file__):
        paths[str(Path(path).resolve().relative_to(Path.cwd()))] = sha(Path(path))
    assert all(sha(Path(p)) == digest for p, digest in paths.items())
    continuation = dict(status="frozen", decision="D-025", source_sha256=paths,
                        previous_stage_audit_sha256=protocol["prior_audit_sha256"],
                        workmatch_audit_sha256=proof, selected_baselines=chosen)
    write(stage / "continuation_binding.json", continuation)
    matrix = Matrix(stage, lease, {**protocol, **continuation})
    microbench(matrix, campaign)
    inputs = dict(winner=winner, selected_specs=chosen, convergence_attempt=stage.name)
    run_refresh_matrix(matrix, inputs, base_scores, campaign / "study1c_refresh/attempt001",
                       exclude=(("humaneval", .7),))
    subprocess.run([sys.executable, "-B", "-m", "experiments.gate1_freeze_matrix", str(campaign)], check=True)
    subprocess.run([sys.executable, "-B", "-m", "experiments.gate1_publish", str(campaign)], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("campaign", type=Path)
    cli.add_argument("--wait-for-pid", type=int)
    args = cli.parse_args()
    os.umask(0o077)
    if args.wait_for_pid:
        stage = args.campaign / "study1b_budgets/attempt005"
        owner = start_ticks(args.wait_for_pid)
        while not (stage / "audit_receipt.json").exists():
            if start_ticks(args.wait_for_pid) != owner:
                raise RuntimeError("The HumanEval coordinator changed identity")
            time.sleep(10)
    try:
        run(args.campaign.resolve())
    except GPUTimeLimit as error:
        write(args.campaign / "study1b_budgets/attempt005/time_escalation.json",
              dict(status="escalate_time", detail=str(error)))
        raise SystemExit(str(error))
