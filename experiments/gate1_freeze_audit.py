"""Pair the frozen LLaDA method with the verified Gate 0 and 0.5 controls."""
from __future__ import annotations

import csv
import runpy
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments import gate0_attempt004_report as gate0
from experiments.gate1_policy_matrix import GATE0_MATRIX, read
from experiments.gate1_study1a import sha
from scripts.ruler.global70.cohort import METRICS, RULER, cohort


def paired(candidate, baseline, *, ruler):
    first, other = ({(x["id"], x["seed"]): x for x in rows} for rows in (candidate, baseline))
    if first.keys() != other.keys():
        raise ValueError("Frozen paired cohort does not match the control")
    groups = defaultdict(list)
    counts = [0, 0, 0, 0]
    new_early_eos_failures = 0
    qualified_timing = True
    for key in sorted(first):
        a, b = first[key], other[key]
        if ruler:
            assert (a["input_sha256"], a["budget"], a["task"]) == (b["input_sha256"], b["budget"], b["task"])
        else:
            assert a["prompt_sha256"] == b["prompt_sha256"]
            assert a.get("cap", a.get("generation_cap", 1024)) == b.get("cap", b.get("generation_cap", 1024))
        n, c = gate0.call_canvas(a)
        n0, c0 = gate0.call_canvas(b)
        new_early_eos_failures += bool(a.get("eos", a.get("stop")) and c < c0
                                       and not a["correct"] and b["correct"])
        wa = a.get("clean_W", a.get("clean_W_seconds"))
        wb = b.get("clean_W", b.get("clean_W_seconds"))
        qualified_timing &= wa is not None and wb is not None and b.get("clean_capture") == 0
        counts = [x + y for x, y in zip(counts, (n, c, n0, c0), strict=True)]
        groups[a["task"] if ruler else "humaneval"].append((
            a["correct"], b["correct"], n, c, n0, c0, a["T"], b["T"], wa or 0., wb or 0.,
        ))
    rng = np.random.default_rng(42)
    total = np.zeros((10000, 8))
    quality = np.zeros((10000, 2))
    for group in groups.values():
        samples = np.asarray(group)[rng.integers(len(group), size=(10000, len(group)))]
        values = samples[:, :, :2].mean(1)
        quality += (values.round(2) if ruler else values * 100) / len(groups)
        total += samples[:, :, 2:].sum(1)
    n, c, n0, c0, t, t0, w, w0 = total.T
    n_obs, c_obs, n_ref, c_ref = counts
    ci = lambda v: np.quantile(v, [.025, .975]).tolist()
    return dict(
        requests=len(first), draws=10000, task_stratified=ruler,
        score_ci95_pp=ci(quality[:, 0] - quality[:, 1]),
        N_per_C_ratio=(n_obs / c_obs) / (n_ref / c_ref),
        N_per_C_ratio_ci95=ci((n / c) / (n0 / c0)),
        mean_T_delta_ci95=ci((t - t0) / len(first)),
        new_early_eos_failures=new_early_eos_failures,
        clean_W_ratio_ci95=ci(w / w0) if qualified_timing else None,
    )


def locate_candidate(campaign, decision, specs, bench, target):
    frozen_cell = campaign / "study1d_freeze/attempt001/cells" / f"{bench}_s{round(target * 100)}_bvsa_fulld"
    if (frozen_cell / "cell_receipt.json").is_file():
        return frozen_cell
    policy = next(s for s in specs if s["benchmark"] == bench and s["target"] == target)
    name = policy["label"]
    attempt = decision.get("convergence_attempt", "attempt003")
    stage = (f"study1b_budgets/{policy.get('baseline_attempt', attempt)}"
             if policy.get("refresh", "refresh_r4") == "refresh_r4" else "study1c_refresh/attempt001")
    subdir = policy.get("work_match_path", "") if decision["winning_clock"] == "refresh_r4" else ""
    return campaign / stage / subdir / "cells" / f"{bench}_s{round(target * 100)}_{name}"


def candidate_ruler(leaf, data, metrics):
    marker = read(leaf / "final_complete.json")
    assert marker["status"] == "complete" and marker["requests"] == 130
    assert all(sha(leaf / name) == expected for name, expected in marker["files"].items())
    assert sha(leaf / "private/predictions.jsonl") == marker["predictions_sha256"]
    score = read(leaf / "score.json")
    audit = gate0.read_lines(leaf / "audit.jsonl")
    clean = gate0.read_lines(leaf / "clean.jsonl")
    raw = gate0.read_lines(leaf / "private/predictions.jsonl")
    return gate0.ruler_cell(audit, clean, raw, data, metrics, score["score_out_of_100"])


def candidate_he(leaf):
    receipt = read(leaf / "cell_receipt.json")
    marker = leaf / receipt["marker"]
    proof = read(marker)
    file = marker.parent / "records.jsonl"
    assert sha(marker) == receipt["marker_sha256"] and sha(file) == proof["records_sha256"]
    assert proof["status"] == "complete" and proof["requests"] == 164
    return [dict(row, correct=bool(row["passed"]), cap=1024) for row in gate0.read_lines(file)]


def comparison_row(source, benchmark, target, label):
    fields = {"official_score_pct": "official_score", "physical_skip_pct": "global_skip_percent",
              "N": "N", "C": "C", "N_per_C": "N_per_C", "T": "T",
              "clean_mean_W_seconds": "mean_clean_W_s", "requests": "requests"}
    metrics = {field: float(source[key]) if source.get(key) else None for field, key in fields.items()}
    reference_target = source["target_skip_percent"]
    return dict(benchmark=benchmark, target=target, label=label, evidence="sealed_gate0",
                reference_target_skip_pct=float(reference_target) if reference_target else None, **metrics)


def paired_exact_mass(matrix, campaign):
    """Reverify Stage 1A Exact Mass at B and 2B on each carried operating point."""
    prior = campaign / "study1a_value/attempt001"
    receipt = read(prior / "audit/audit_receipt.json")
    protocol = prior / "matrix_protocol.json"
    assert receipt["status"] == "complete" and receipt["cells"] == 24
    assert sha(protocol) == receipt["matrix_protocol_sha256"]
    frozen_cells = {(s["benchmark"], s["target"], s["label"]): s for s in read(protocol)["cells"]}
    decision = read(campaign / "study1c_refresh/attempt001/decision.json")
    pairs, rows = {}, {}
    for spec in decision["selected_specs"]:
        benchmark, target = spec["benchmark"], spec["target"]
        leaf = locate_candidate(campaign, decision, decision["selected_specs"], benchmark, target)
        proof = read(leaf / "cell_receipt.json")
        actual = leaf / proof["marker"]
        assert sha(actual) == proof["marker_sha256"]
        verify = matrix.audit.verify_ruler if benchmark == "ruler4k" else matrix.audit.verify_humaneval
        args = (matrix.data[benchmark], matrix.metrics, matrix.tokenizer) if benchmark == "ruler4k" else (
            matrix.data[benchmark], matrix.tokenizer,
        )
        score, items = verify(actual.parent, read(actual), *args)
        row = matrix.audit.summarize(spec, score, items, proof["elapsed_seconds"])
        head = f"{benchmark}/{round(target * 100)}"
        rows[f"{head}/bvsa_fulld"] = dict(row, completion_marker_sha256=sha(actual))
        for name in ("exact_mass_b", "exact_mass_2b"):
            control = prior / "cells" / benchmark / f"s{round(target * 100)}" / name
            cell_receipt = read(control / "cell_receipt.json")
            marker = control / cell_receipt["marker"]
            assert sha(marker) == cell_receipt["sha256"] == receipt["cell_markers"][str(marker.relative_to(prior))]
            control_score, control_items = verify(marker.parent, read(marker), *args)
            control_spec = frozen_cells[benchmark, target, name]
            control_row = matrix.audit.summarize(control_spec, control_score, control_items,
                                                 cell_receipt["elapsed_seconds"])
            rows[f"{head}/{name}"] = dict(control_row, completion_marker_sha256=sha(marker))
            pairs[f"{head}/{name}"] = matrix.contrast((row, items), (control_row, control_items))
    return rows, pairs


def paired_controls(campaign):
    refresh = read(campaign / "study1c_refresh/attempt001/decision.json")
    specs = refresh["selected_specs"]
    data = {r["id"]: r for r in cohort("final")}
    metrics = runpy.run_path(str(RULER / METRICS))["TASKS"]
    old0 = GATE0_MATRIX.parent
    receipt = read(old0 / "receipt.json")
    assert sha(GATE0_MATRIX) == receipt["files"]["baseline_matrix.csv"]
    with GATE0_MATRIX.open() as handle:
        matrix = list(csv.DictReader(handle))
    summary, pairs, controls = {}, {}, {}
    historical = defaultdict(list)
    for target, label, _, _, rows, value in gate0.ruler_controls(data, metrics):
        if label in ("allkept_fa4", "mass", "blasst_cti", "v2_cti", "cumulative_d128"):
            historical[target].append((label, rows, value))
    for target, label, _, _, rows, value in gate0.ruler_external(data, metrics):
        historical[target].append((label, rows, value))
    for target in (.7, .95, .97):
        leaf = locate_candidate(campaign, refresh, specs, "ruler4k", target)
        candidate, score = candidate_ruler(leaf, data, metrics)
        target_pct = round(100 * target)
        label = f"ruler4k/{target_pct}"
        marker = leaf / "final_complete.json"
        summary[label] = dict(score=score, requests=len(candidate), marker_sha256=sha(marker))
        for name, rows, value in historical[0] + historical[target_pct]:
            comparison = paired(candidate, rows, ruler=True)
            control = next(x for x in matrix if x["track"] == "B1" and x["arm"] == name
                           and x["target_skip_percent"] == str(0 if name == "allkept_fa4" else target_pct))
            pairs[f"{label}/{name}"] = dict(
                **comparison, official_delta_pp=score - value, control_score_pct=value,
                control_physical_skip_pct=float(control["global_skip_percent"]),
            )
            controls[f"{label}/{name}"] = comparison_row(control, "ruler4k", target, name)
    he_refs = {label: (rows, path) for label, _, path, rows in gate0.llada_he_controls()}
    he_skip = {row["arm"]: float(row["global_skip_percent"]) for row in matrix if row["track"] == "B2"
               and row["arm"] in he_refs}
    verified_inputs = receipt["sealed_input_sha256"]
    gate05 = Path("results/gate0_5_sota_validation_20261127")
    repaired = gate05 / "v2_llada22_he/attempt001"
    for target in (.5, .7):
        leaf = locate_candidate(campaign, refresh, specs, "humaneval", target)
        candidate = candidate_he(leaf)
        target_pct = round(target * 100)
        label = f"humaneval/{target_pct}"
        score = 100 * sum(row["correct"] for row in candidate) / len(candidate)
        summary[label] = dict(score=score, requests=len(candidate), cell_receipt_sha256=sha(leaf / "cell_receipt.json"))
        for name, (rows, path) in he_refs.items():
            assert sha(path) == verified_inputs[str(path)]
            control_score = 100 * sum(row["correct"] for row in rows) / len(rows)
            pairs[f"{label}/{name}"] = dict(
                **paired(candidate, rows, ruler=False), official_delta_pp=score - control_score,
                control_score_pct=control_score, control_physical_skip_pct=he_skip.get(name),
            )
            control = next(row for row in matrix if row["track"] == "B2" and row["arm"] == name)
            controls[f"{label}/{name}"] = comparison_row(control, "humaneval", target, name)
        for name in ("mage_sparse_s0", "sparse_d", "step_dllm", "step_dllm_dense_anchor"):
            cell = repaired / f"{name}_{target_pct}_strict_schedule"
            path = cell / "records.jsonl"
            proof = read(cell / "official_rescore_receipt.json")
            assert proof["records_sha256"] == sha(path)
            assert proof["completion_marker_sha256"] == sha(cell / "final_complete.json")
            rows = [dict(row, correct=bool(row["passed"]), cap=1024) for row in gate0.read_lines(path)]
            assert len(rows) == proof["requests"] == 164 and sum(row["correct"] for row in rows) == proof["correct"]
            control_score = 100 * proof["correct"] / 164
            pairs[f"{label}/{name}"] = dict(
                **paired(candidate, rows, ruler=False), official_delta_pp=score - control_score,
                control_score_pct=control_score,
            )
            n, c = map(sum, zip(*(gate0.call_canvas(row) for row in rows)))
            controls[f"{label}/{name}"] = dict(
                benchmark="humaneval", target=target, label=name, evidence="sealed_gate0_5",
                requests=164, official_score_pct=control_score, N=n, C=c, N_per_C=n/c,
                T=sum(row["T"] for row in rows), control_marker_sha256=proof["completion_marker_sha256"],
            )
    return summary, pairs, controls
