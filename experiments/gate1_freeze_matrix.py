"""Freeze Stage 1C's winning policy and run its exposed cross-model cells."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from experiments.gate1_diffusiongemma_cell import HE_GOLD
from experiments.gate1_frozen_policy import freeze_policy, operating_point
from experiments.gate1_policy_matrix import Matrix, read
from experiments.gate1_study1a import sha, write
from scripts.gpu_reservation import control


def verified_audit(root):
    receipt = root / "audit_receipt.json"
    proof = read(receipt)
    if proof["status"] != "complete" or any(sha(root / name) != h for name, h in proof["files"].items()):
        raise ValueError(f"Stage audit changed at {root.name}")
    return sha(receipt)


def execute(matrix, spec, prefix, label, module):
    config = matrix.root / "protocols" / f"{label}.json"
    leaf = matrix.root / prefix / label
    config.parent.mkdir(parents=True, exist_ok=True)
    log = matrix.root / "private" / f"{label}.log"
    log.parent.mkdir(exist_ok=True)
    if config.exists():
        marker = leaf / "final_complete.json"
        if read(config) != spec:
            raise ValueError(f"Existing cell has a different protocol: {label}")
        receipt = read(leaf / "cell_receipt.json")
        assert receipt["marker_sha256"] == sha(marker) and receipt["protocol_sha256"] == sha(config)
        assert read(marker)["status"] == "complete"
        print(f"Verified existing {label}", flush=True)
        return leaf
    matrix.check_gpu_time()
    write(config, spec)
    server = matrix.reservation["mps_server_pid"]
    clients = control(f"get_client_list {server}", matrix.client)
    if {int(x) for x in clients.split()} != {matrix.reservation["keeper_pid"]}:
        raise RuntimeError("Another H100 compute worker is active")
    start = time.monotonic()
    print(f"Starting {label}", flush=True)
    with log.open("x") as stream:
        subprocess.run([sys.executable, "-B", "-m", module, str(config), str(leaf)],
                       env=matrix.client, stdout=stream, stderr=subprocess.STDOUT, check=True)
    marker = leaf / "final_complete.json"
    if read(marker)["status"] != "complete":
        raise RuntimeError(f"Incomplete cell {label}")
    write(leaf / "cell_receipt.json", dict(marker=marker.name, marker_sha256=sha(marker),
                                          protocol_sha256=sha(config), elapsed_seconds=time.monotonic() - start))
    print(f"Completed {label}", flush=True)
    return leaf


def llada(matrix, method, freeze_sha, selection):
    results, pairs = {}, {}
    # D-024 calls for one new 4K/70 cell. The Gate 0 mass control is already
    # independently scored on the same 130 items, and is imported below.
    config = dict(operating_point(method, .7), benchmark="ruler4k", target=.7, label="bvsa_fulld",
                  frozen_method_sha256=freeze_sha)
    out = matrix.execute(matrix.root, config)
    results["ruler4k/70/bvsa_fulld"], _ = matrix.score(out, config)
    campaign = matrix.root.parents[1]
    from experiments.gate1_freeze_audit import locate_candidate

    reused = {}
    for spec in selection["selected_specs"]:
        bench, target = spec["benchmark"], spec["target"]
        prior = locate_candidate(campaign, selection, selection["selected_specs"], bench, target)
        config = prior.parent.parent / "protocols" / f"{prior.name}.json"
        expected = operating_point(method, target)
        if config.is_file() and (prior / "cell_receipt.json").is_file():
            proof = read(prior / "cell_receipt.json")
            binding = read(prior / "policy_binding.json")
            actual = read(config)
            if sha(config) == proof["protocol_sha256"] == binding["spec_sha256"] and actual == binding["policy"] and all(
                actual.get(field) == value for field, value in expected.items()
            ):
                marker = prior / proof["marker"]
                assert sha(marker) == proof["marker_sha256"]
                label = f"{bench}/{round(target * 100)}"
                reused[label] = dict(cell=str(prior.relative_to(campaign)), protocol_sha256=sha(config),
                                     completion_marker_sha256=sha(marker),
                                     cell_receipt_sha256=sha(prior / "cell_receipt.json"))
                continue
        bound = dict(expected, benchmark=bench, target=target, label="bvsa_fulld", frozen_method_sha256=freeze_sha)
        out = matrix.execute(matrix.root, bound)
        row, _ = matrix.score(out, bound)
        results[f"{bench}/{round(target * 100)}/bvsa_fulld"] = row
    reuse_file = matrix.root / "llada_reuse_receipt.json"
    if reuse_file.exists():
        assert read(reuse_file) == reused
    else:
        write(reuse_file, reused)
    capacity = matrix.root / "ruler32k_capacity_receipt.json"
    base = dict(source_sha256=matrix.sources, lease=str(matrix.lease), lease_sha256=matrix.lease_hash,
                capacity_sha256=sha(capacity), frozen_method_sha256=freeze_sha)
    allkept = None
    for target in (.9, .95, .97):
        items = {}
        for name in ("allkept_fa4", "exact_mass_b", "exact_mass_2b", "bvsa_fulld"):
            if name == "allkept_fa4" and allkept is not None:
                record, data = allkept
                record = dict(record, target=target, reused_identical_allkept=True)
                results[f"ruler32k/{target:.0%}/{name}"] = record
                items[name] = record, data
                continue
            params = operating_point(method, target) if name == "bvsa_fulld" else {
                "selector": name, "alpha": 0., "allocation": "uniform", "refresh": "refresh_r4",
                "budget_skip": 0. if name == "allkept_fa4" else target,
            }
            label = f"ruler32k_s{round(target * 100)}_{name}"
            out = execute(matrix, dict(base, **params, label=label), "ruler32k", label,
                          "experiments.gate1_ruler32k")
            complete = read(out / "final_complete.json")
            assert complete["requests"] == 26
            assert all(sha(out / ("private" if path == "predictions.jsonl" else "") / path) == h
                       for path, h in complete["hashes"].items())
            record = read(out / "score.json")
            record.update(label=name, benchmark="ruler32k", target=target,
                          official_score_pct=record["equal_task_score"],
                          marker_sha256=sha(out / "final_complete.json"),
                          path=str(out.relative_to(matrix.root)))
            audits = matrix.audit.read_rows(out / "audit.jsonl")
            times = matrix.audit.read_rows(out / "clean.jsonl")
            assert audits.keys() == times.keys() and len(audits) == 26
            data = {
                key: (row["task"], row["score"], row["input_sha256"], row, times[key]["seconds"])
                for key, row in audits.items()
            }
            results[f"ruler32k/{target:.0%}/{name}"] = record
            items[name] = record, data
            if name == "allkept_fa4":
                allkept = record, data
        for name in ("allkept_fa4", "exact_mass_b", "exact_mass_2b"):
            pair = matrix.contrast(items["bvsa_fulld"], items[name])
            if name == "allkept_fa4":
                candidate, reference = items["bvsa_fulld"][1], items[name][1]
                pair["new_early_eos_failures"] = sum(
                    bool(a[3]["eos"] and a[3]["counts"]["canvases"] < reference[key][3]["counts"]["canvases"]
                         and not a[1] and reference[key][1]) for key, a in candidate.items()
                )
            pairs[f"ruler32k/{target:.0%}/{name}"] = pair
    return results, pairs


def diffusiongemma(matrix, method, freeze_sha):
    dg_receipt = read(matrix.root / "diffusiongemma_input_receipt.json")
    results, pairs = {}, {}
    configs = (("graphwalks45k_exposed", 64), ("graphwalks45k_exposed", 256),
               ("humaneval", .5), ("humaneval", .7))
    shared = {}
    archived_parity = {}
    for cohort, point in configs:
        root = matrix.root / "private" / cohort
        manifest = read(root / "private/evaluation.json")
        binding = dg_receipt["bindings"][cohort]
        assert len(manifest) == binding["requests"]
        target = point if cohort == "humaneval" else .95 if point == 64 else .70
        policy = operating_point(method, target)
        if cohort != "humaneval":
            policy.pop("length", None)
        slug = f"s{round(100 * point)}" if cohort == "humaneval" else f"b{point}"
        specs = [
            ("bvsa_fulld", "gate1_" + policy["selector"]),
            ("exact_mass_2b", "gate1_exact_mass_2b"),
            ("allkept_fa4", "allkept_paged_fa4"),
            ("dense_full", "dense_full_fix51994"),
        ]
        if cohort == "graphwalks45k_exposed":
            specs.insert(1, ("exact_mass_b", "gate1_exact_mass_b"))
        panel = {}
        for name, arm in specs:
            key = f"{cohort}/{slug}/{name}"
            if (cohort, name) in shared:
                row, panel[name] = shared[cohort, name]
                results[key] = dict(row, reused_identical_dense_or_allkept=True)
                continue
            config = dict(
                arm=arm, source_commit=matrix.frozen["source_commit"], source_hashes=matrix.sources,
                prepared=str(root), split="evaluation", ids=[row["id"] for row in manifest],
                manifest_sha256=binding["manifest_sha256"], reservation=str(matrix.lease),
                lease_sha256=matrix.lease_hash, clean=True, frozen_method_sha256=freeze_sha,
                budget=int(point) if cohort != "humaneval" and name not in ("dense_full", "allkept_fa4") else 1,
            )
            if name == "bvsa_fulld":
                config.update(selector_policy=policy, alpha=policy["alpha"])
            if cohort == "humaneval":
                config.update(suite="humaneval", gold_sha256=sha(HE_GOLD))
                if name not in ("dense_full", "allkept_fa4"):
                    config["target_skip"] = point
            else:
                config["official_grader_sha256"] = binding["official_grader_sha256"]
                config["graphwalks_gold_sha256"] = binding["gold_sha256"]
            label = f"dg_{cohort}_{slug}_{name}"
            out = execute(matrix, config, "diffusiongemma", label, "experiments.gate1_diffusiongemma_cell")
            results[key] = dict(
                **read(out / "verified_cell.json"), path=str(out.relative_to(matrix.root)),
            )
            score_rows = read(out / "official_scores.json")["rows"]
            panel[name] = {
                r["id"]: (
                    float(r["correct"] if cohort == "humaneval" else r["f1"]) * 100,
                    read(out / f"{r['id']}_audit.json"), read(out / f"{r['id']}_clean.json"),
                ) for r in score_rows
            }
            if name in ("dense_full", "allkept_fa4"):
                shared[cohort, name] = results[key], panel[name]
            if cohort == "graphwalks45k_exposed" and name in ("exact_mass_b", "exact_mass_2b"):
                budget = point * (2 if name == "exact_mass_2b" else 1)
                archived_parity[str(budget)] = graphwalks_mass_parity(panel[name], budget)
        for name in panel.keys() - {"bvsa_fulld"}:
            pairs[f"{cohort}/{slug}/{name}"] = paired_paged(panel["bvsa_fulld"], panel[name])
    proof = matrix.root / "graphwalks_mass_parity.json"
    parity = dict(scope="Only the bound 15 exposed graphs", budgets=archived_parity)
    if proof.exists():
        assert read(proof) == parity
    else:
        write(proof, parity)
    return results, pairs, sha(proof)


def graphwalks_mass_parity(panel, budget):
    """Compare archived support and output hashes on exactly the exposed IDs."""
    archive = Path("results/diffusiongemma_graphwalks_global_20261121/attempt003/development")
    leaf = archive / f"mass_prefix_r4_b{budget:03d}"
    seal = leaf / "stage_complete.json"
    historical = read(seal)
    comparisons = dict(exposed_requests=len(panel), archive_matches=0, input_and_seed_parity=0,
                       quota_parity=0, support_parity=0, output_parity=0)
    for question, (_, audit, _) in panel.items():
        filename = f"attempt001/{question}_audit.json"
        if filename not in historical["files"]:
            continue
        path = leaf / filename
        assert sha(path) == historical["files"][filename]
        old = read(path)
        comparisons["archive_matches"] += 1
        if (old["input_sha256"], old["rng_seed"]) != (audit["input_sha256"], audit["rng_seed"]):
            continue
        comparisons["input_and_seed_parity"] += 1
        comparisons["quota_parity"] += all(old["counts"][key] == audit["counts"][key]
                                           for key in ("global_kept", "global_eligible"))
        comparisons["support_parity"] += old["support_sequence_sha256"] == audit["support_sequence_sha256"]
        comparisons["output_parity"] += old["output_sha256"] == audit["output_sha256"]
    return dict(comparisons, archive_sha256=sha(seal),
                reused_as_clean_timing=False)


def paired_paged(candidate, baseline):
    assert candidate.keys() == baseline.keys()
    values = []
    early_eos = 0
    for name in sorted(candidate):
        score, a, c = candidate[name]
        base, a0, c0 = baseline[name]
        assert a["input_sha256"] == a0["input_sha256"] and a["rng_seed"] == a0["rng_seed"]
        n, canvases = (a["counts"][k] for k in ("N", "C"))
        n0, canvases0 = (a0["counts"][k] for k in ("N", "C"))
        early_eos += (a["finish_reason"] in ("stop", "eos") and canvases < canvases0
                      and score == 0 and base > 0)
        values.append((score - base, n, canvases, n0, canvases0, c["clean_W_seconds"],
                       c0["clean_W_seconds"], a["T"] - a0["T"]))
    data = np.asarray(values)
    n_items = len(data)
    select = np.random.default_rng(42).integers(n_items, size=(10000, n_items))
    score, n, c, n0, c0, w, w0, tokens = data[select].sum(1).T
    vals = data.sum(0)
    ci = lambda x: np.quantile(x, [.025, .975]).tolist()
    return dict(
        draws=10000, requests=n_items, score_delta_pp=vals[0] / n_items, score_ci95_pp=ci(score / n_items),
        N_per_C_ratio=(vals[1] / vals[2]) / (vals[3] / vals[4]),
        N_per_C_ratio_ci95=ci((n / c) / (n0 / c0)), clean_W_ratio=vals[5] / vals[6],
        clean_W_ratio_ci95=ci(w / w0), mean_T_delta_ci95=ci(tokens / n_items),
        new_early_eos_failures=early_eos,
    )


def run(campaign):
    root = campaign / "study1d_freeze/attempt001"
    refresh = campaign / "study1c_refresh/attempt001"
    output = campaign / "final_report/attempt001"
    selected = read(refresh / "decision.json")
    before = campaign / "study1b_budgets" / selected.get("convergence_attempt", "attempt003")
    prior = {name: verified_audit(path) for name, path in (("1b", before), ("1c", refresh))}
    if before.name == "attempt005":
        continuation = before / "continuation_binding.json"
        binding = read(continuation)
        assert binding["workmatch_audit_sha256"] == prior["1b"]
        assert binding["previous_stage_audit_sha256"] == verified_audit(before.with_name("attempt004"))
        prior["baseline_selection"] = sha(continuation)
        prior["d024"] = binding["previous_stage_audit_sha256"]
    assert read(before / "decision.json")["status"] == "advance_1c"
    assert selected["status"] == "advance_1d"
    method = freeze_policy(selected["selected_specs"])
    lease = campaign / "reservation/attempt001"
    source = Path.cwd()
    files = [
        *Path("experiments").glob("gate1_*.py"),
        Path("experiments/gate0_llada_external_runner.py"),
        Path("experiments/gate0_llada_suite_runner.py"),
        Path("experiments/gate0_diffusiongemma_runner.py"),
        Path("experiments/gate0_sota_diffusiongemma_runtime.py"),
        Path("experiments/diffusiongemma_graphwalks_20261121/runner.py"),
        Path("experiments/diffusiongemma_graphwalks_20261121/native_splits.py"),
        Path("experiments/diffusiongemma_graphwalks_20261121/rescore.py"),
        Path("experiments/diffusiongemma_longbench_20261117/kernels.py"),
        Path("experiments/diffusiongemma_longbench_20261117/runtime.py"),
        Path("scripts/ruler/llada4k.py"),
        Path("scripts/ruler/llada4k_runtime.py"),
        Path("scripts/v31_official.py"),
    ]
    provenance = dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=source).strip(),
        source_sha256={str(file): sha(file) for file in sorted(files)}, prior_audit_sha256=prior,
        lease_sha256=sha(lease / "lease.json"),
    )
    spec_path = output / "frozen_method_spec.json"
    frozen = dict(**method, **provenance)
    if spec_path.exists():
        assert read(spec_path) == frozen
    else:
        write(spec_path, frozen)
    stage_protocol = read(before / "protocol.json") if before.name in ("attempt004", "attempt005") else {}
    matrix = Matrix(root, lease, {**provenance, "gpu_time_budget": stage_protocol.get("gpu_time_budget"),
                                  "accepted_prior_sources": [provenance["source_sha256"]]})
    freeze_sha = sha(spec_path)
    llada_rows, pairs = llada(matrix, method, freeze_sha, selected)
    dg_rows, dg_pairs, graphwalks_parity = diffusiongemma(matrix, method, freeze_sha)
    from experiments.gate1_freeze_audit import paired_controls, paired_exact_mass

    paired_evidence, controls, control_rows = paired_controls(campaign)
    reused_rows, reused_pairs = paired_exact_mass(matrix, campaign)
    matrix.check_gpu_time()
    write(root / "evaluation_complete.json", dict(
        status="complete", frozen_method_sha256=freeze_sha, llada={**control_rows, **llada_rows, **reused_rows},
        diffusiongemma=dg_rows, imported_llada=paired_evidence,
        graphwalks_mass_parity_sha256=graphwalks_parity,
        llada_reuse_sha256=sha(root / "llada_reuse_receipt.json"),
        paired_comparisons={**pairs, **dg_pairs, **controls, **reused_pairs},
        coverage_notes=[
            "The sealed Gate 0 cells provide RULER4K 70% controls. No qualified Exact Mass @ 2B "
            "70% control was available for reuse under D-025's one new cell limit.",
            "GraphWalks historical Exact Mass runs are accuracy-only. Clean timing controls use the "
            "same exposed 15 prompts and native FA4 fixes as the frozen candidate.",
        ],
    ))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("campaign", type=Path)
    os.umask(0o077)
    run(cli.parse_args().campaign.resolve())
