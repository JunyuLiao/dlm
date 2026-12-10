"""Calibrate and execute the repaired native Gate 1 policy matrix."""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import runpy
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from tokenizers import Tokenizer

from experiments.gate0_llada_suite_runner import DATA_ROOT, MODEL_ROOT
from experiments.gate1_budget_calibration import fit_length, fit_step, fit_uniform
from experiments.gate1_study1a import sha, write
from experiments.gate1_work_matching import canvases, match_ratio
from scripts.gpu_reservation import control, environment
from scripts.ruler.global70.cohort import METRICS, RULER, cohort, scorer_identity


SETTINGS = (("ruler4k", .95, .95892), ("ruler4k", .97, .9805),
            ("humaneval", .5, .5), ("humaneval", .7, .7))
AXES = ("alloc_length", "alloc_step", "alloc_layer", "alloc_head_calibrated")
ANCHOR_CELLS = {
    ("ruler4k", .95): ("anchor_sink0_uncond", "anchor_prev_even", "anchor_cond_gated"),
    ("humaneval", .5): ("anchor_prev_even_cond", "anchor_sink0_cond"),
}
GATE0_MATRIX = Path("results/gate0_baseline_defect_20261123/final_report/attempt004/baseline_matrix.csv")
QK_CONTROLS = ("mass", "blasst_cti", "sparse_d", "mage_sparse_s0", "risa_plan", "step_dllm")


class GPUTimeLimit(RuntimeError):
    pass


def read(path):
    return json.loads(path.read_text())


def selector_config(winner):
    arm, _, alpha = winner.partition("_alpha")
    return dict(selector=arm, alpha=int(alpha) / 10 if alpha else 0.)


class Matrix:
    def __init__(self, root, lease, frozen):
        self.root, self.lease, self.frozen = root, lease, frozen
        self.client = dict(os.environ, **environment(lease))
        self.client.pop("CUDA_VISIBLE_DEVICES", None)
        self.reservation = read(lease / "lease.json")
        self.lease_hash = sha(lease / "lease.json")
        self.sources = frozen["source_sha256"]
        self.resume_sources = frozen.get("accepted_prior_sources", (frozen["superseded_sources"],)
                                         if "superseded_sources" in frozen else ())
        self.audit = None
        self.data = None

    def execute(self, parent, spec):
        key = f"{spec['benchmark']}_s{round(100 * spec['target'])}_{spec['label']}"
        config = parent / "protocols" / f"{key}.json"
        out = parent / "cells" / key
        config.parent.mkdir(parents=True, exist_ok=True)
        spec.update(lease_sha256=self.lease_hash, source_sha256=self.sources)
        marker_name = "smoke_complete.json" if spec.get("smoke") else "final_complete.json"
        if spec.get("calibration"):
            marker_name = "calibration_complete.json"
        if config.exists() and self.resume_sources:
            return self.reuse_cell(config, out, spec, marker_name)
        self.check_gpu_time()
        write(config, spec)
        clients = control(f"get_client_list {self.reservation['mps_server_pid']}", self.client)
        assert {int(x) for x in clients.split()} == {self.reservation["keeper_pid"]}
        start = time.monotonic()
        print(f"Starting {key}", flush=True)
        (parent / "private").mkdir(exist_ok=True)
        with (parent / "private" / f"{key}.log").open("x") as stream:
            subprocess.run([sys.executable, "-B", "-m", "experiments.gate1_native_policy",
                            str(config), str(out), "--lease", str(self.lease)],
                           env=self.client, stdout=stream, stderr=subprocess.STDOUT, check=True)
        files = (*out.glob(marker_name), *out.glob(f"*/{marker_name}"))
        if len(files) != 1:
            raise RuntimeError(f"Expected one sealed completion marker at {key}")
        write(out / "cell_receipt.json", dict(
            marker=str(files[0].relative_to(out)), marker_sha256=sha(files[0]),
            protocol_sha256=sha(config), elapsed_seconds=time.monotonic() - start,
        ))
        print(f"Completed {key}", flush=True)
        return out

    def check_gpu_time(self):
        budget = self.frozen.get("gpu_time_budget")
        if budget is None:
            return
        campaign = self.root.parents[1]
        hours = budget["previous_hours"]
        for relative in budget["stages"]:
            stage = campaign / relative
            hours += sum(read(p)["elapsed_seconds"] for p in stage.rglob("cell_receipt.json")) / 3600
            microbench = stage / "elapsed.json"
            if microbench.is_file():
                hours += read(microbench)["elapsed_seconds"] / 3600
        if hours >= budget["limit_hours"]:
            raise GPUTimeLimit(f"Measured campaign worker time reached {hours:.2f} GPU-hours")

    def reuse_cell(self, config, out, spec, marker_name):
        prior = read(config)
        prior_specs = [dict(spec, source_sha256=hashes) for hashes in self.resume_sources]
        if prior not in (spec, *prior_specs):
            raise ValueError(f"The existing cell has a different specification: {out.name}")
        binding = read(out / "policy_binding.json")
        if binding["spec_sha256"] != sha(config) or binding["policy"] != prior:
            raise ValueError(f"The existing cell has a different binding: {out.name}")
        matches = (*out.glob(marker_name), *out.glob(f"*/{marker_name}"))
        if len(matches) != 1:
            raise RuntimeError(f"The existing cell lacks a completion marker: {out.name}")
        marker, = matches
        status, requests = ("smoke", 1) if spec.get("smoke") else (
            "complete", 26 if spec.get("calibration") else 130 if spec["benchmark"] == "ruler4k" else 164,
        )
        data = read(marker)
        if data["status"] != status or data["requests"] != requests:
            raise ValueError(f"The existing cell failed its completion check: {out.name}")
        receipt = out / "cell_receipt.json"
        expected = dict(marker=str(marker.relative_to(out)), marker_sha256=sha(marker), protocol_sha256=sha(config))
        if receipt.exists():
            current = read(receipt)
            if any(current[k] != v for k, v in expected.items()):
                raise ValueError(f"The existing receipt changed: {out.name}")
        else:
            write(receipt, dict(**expected, elapsed_seconds=marker.stat().st_mtime - config.stat().st_mtime,
                                elapsed_source="protocol-to-marker timestamps", coordinator_resume=True))
        print(f"Verified existing {out.name}", flush=True)
        return out

    def score(self, leaf, spec):
        if self.audit is None:
            previous = self.root.parents[1] / "study1a_value/attempt001"
            prior = previous / "audit_matrix.py"
            previous_receipt = read(previous / "audit/audit_receipt.json")
            assert sha(prior) == previous_receipt["audit_source_sha256"]
            assert scorer_identity() == previous_receipt["scorer"]
            assert sha(DATA_ROOT / "humaneval.json") == previous_receipt["humaneval_manifest_sha256"]
            loader = importlib.util.spec_from_file_location("gate1_sealed_auditor", prior)
            self.audit = importlib.util.module_from_spec(loader)
            loader.loader.exec_module(self.audit)
            self.tokenizer = Tokenizer.from_file(str(MODEL_ROOT / "tokenizer.json"))
            self.metrics = runpy.run_path(str(RULER / METRICS))["TASKS"]
            self.data = {"ruler4k": {r["id"]: r for r in cohort("final")},
                         "humaneval": {r["id"]: r for r in read(DATA_ROOT / "humaneval.json")}}
        receipt = read(leaf / "cell_receipt.json")
        marker_path = leaf / receipt["marker"]
        assert sha(marker_path) == receipt["marker_sha256"]
        marker = read(marker_path)
        assert marker["status"] == "complete"
        bench = spec["benchmark"]
        if bench == "ruler4k":
            assert all(sha(leaf / name) == value for name, value in marker["files"].items())
            score, items = self.audit.verify_ruler(leaf, marker, self.data[bench], self.metrics, self.tokenizer)
        else:
            leaf = marker_path.parent
            assert sha(leaf / "records.jsonl") == marker["records_sha256"]
            assert sha(leaf / "summary.json") == marker["summary_sha256"]
            score, items = self.audit.verify_humaneval(leaf, marker, self.data[bench], self.tokenizer)
        cell = {k: spec[k] for k in ("benchmark", "target", "label", "selector", "alpha", "budget_skip")}
        cell.update(allocation=spec["allocation"], anchor=spec.get("anchor"),
                    refresh=spec.get("refresh", "refresh_r4"), delta=spec.get("delta"))
        row = self.audit.summarize(cell, score, items, receipt["elapsed_seconds"])
        if bench == "humaneval":
            canvases = [canvas for item in items.values() for canvas in item[3]["canvases"]
                        if canvas["tiles"] <= 4]
            eligible = sum(canvas["eligible_tiles"] for canvas in canvases)
            kept = sum(canvas["kept_tiles"] for canvas in canvases)
            row["short_canvas_skip_pct"] = 100 * (1 - kept / eligible) if eligible else None
        audited = leaf / "verified_cell.json"
        proof = dict(summary=row, completion_marker_sha256=sha(marker_path))
        if self.resume_sources and audited.exists():
            if read(audited) != proof:
                raise ValueError(f"The existing official score changed: {leaf.name}")
        else:
            write(audited, proof)
        return row, items

    def contrast(self, cell, baseline):
        row, items = cell
        ref, ref_items = baseline
        pair = self.audit.pair(items, ref_items)
        comparison = dict(
            **pair, candidate=row["label"], reference=ref["label"], benchmark=row["benchmark"],
            target=row["target"], official_delta_pp=row["official_score_pct"] - ref["official_score_pct"],
            physical_skip_gap_pp=row["physical_skip_pct"] - ref["physical_skip_pct"],
            N_per_C_ratio=row["N_per_C"] / ref["N_per_C"],
            clean_W_ratio=row["clean_mean_W_seconds"] / ref["clean_mean_W_seconds"],
        )
        if row.get("short_canvas_skip_pct") is not None and ref.get("short_canvas_skip_pct") is not None:
            comparison["short_canvas_skip_gap_pp"] = row["short_canvas_skip_pct"] - ref["short_canvas_skip_pct"]
        return comparison


def materialize(matrix, base, name, *, selector=None, extra=None, parent=None):
    spec = dict(base, label=name, allocation=name if name in AXES else "uniform")
    if selector:
        spec.update(selector_config(selector))
    if extra:
        spec.update(extra)
    leaf = matrix.execute(parent or matrix.root, spec)
    return matrix.score(leaf, spec), spec


def keep_bar(contrast):
    return (
        abs(contrast["physical_skip_gap_pp"]) <= .5 and contrast["official_delta_pp"] >= 0
        and (contrast["official_delta_pp"] >= 1.5 or contrast["ci95_N_per_C_ratio"][1] < .97)
    )


def bench_skip_matches(row):
    return abs(row["physical_skip_pct"] - 100 * row["target"]) <= .5 + 1e-9


def retrieval_gate(results, label, source):
    checks = []
    for target in (.95, .97):
        candidate = results[("ruler4k", target), label][0]
        controls = {
            row["arm"]: row for row in source if row["track"] == "B1"
            and row["target_skip_percent"] == str(round(100 * target)) and row["arm"] in QK_CONTROLS
        }
        if set(controls) != set(QK_CONTROLS):
            raise ValueError("Incomplete sealed QK-only RULER matrix")
        for name, control in controls.items():
            gap = candidate["physical_skip_pct"] - float(control["global_skip_percent"])
            checks.append(dict(
                arm=name, target=target, skip_gap_pp=gap,
                equal_skip=abs(gap) <= .5,
                candidate_skip_pct=candidate["physical_skip_pct"],
                official_delta_pp=candidate["official_score_pct"] - float(control["official_score"]),
            ))
    passed = (
        all(bench_skip_matches(results[("ruler4k", target), label][0]) for target in (.95, .97))
        and all(row["official_delta_pp"] > 0 for row in checks if row["equal_skip"])
        and all(any(row["target"] == target and row["equal_skip"] for row in checks)
                for target in (.95, .97))
    )
    return passed, checks


def match_humaneval50(matrix, results, pairs, specs):
    key = "humaneval", .5
    case = matrix.root / "work_matching" / "humaneval50"
    case.mkdir(parents=True, exist_ok=True)
    current = {label: data for (setting, label), data in results.items() if setting == key}
    calibration = read(matrix.root / "calibration/cells/humaneval_s50_coarse_calibration/calibration_complete.json")
    matches = {}
    for label, original in current.items():
        row = original[0]
        ref = results[key, "uniform"][0]["physical_skip_pct"]
        target = .5 if label == "uniform" or abs(ref - 50.) > .5 else ref / 100
        if abs(row["physical_skip_pct"] - 100 * target) <= .5 or label == "alloc_length":
            continue
        former = specs[key, label]
        tiers = former.get("phase_or_layer") if former["allocation"] == "alloc_step" else None
        fit = match_ratio(canvases(original[1]), target, former["budget_skip"], phase_tiers=tiers,
                          calibration=calibration["phase_counts"])
        if fit["budget_skip"] == former["budget_skip"]:
            matches[label] = dict(fit=fit, original=row, selected_retry=False)
            continue
        spec = dict(former, budget_skip=fit["budget_skip"], work_match_path=str(case.relative_to(matrix.root)))
        leaf = matrix.execute(case, spec)
        audited = matrix.score(leaf, spec)
        gap = lambda item: abs(item[0]["physical_skip_pct"] - 100 * target)
        use_retry = gap(audited) < gap(original)
        matches[label] = dict(fit=fit, original=row, retry=audited[0], selected_retry=use_retry,
                              receipt_sha256=sha(leaf / "cell_receipt.json"))
        if use_retry:
            results[key, label], specs[key, label] = audited, spec
    write(case / "matching_receipt.json", dict(status="complete", match_only="physical work", cells=matches))
    for label in current:
        if label != "uniform":
            pairs[key, label] = matrix.contrast(results[key, label], results[key, "uniform"])


def run_budget_matrix(matrix, winner, calibration_root):
    calibration_data = calibration_root / "private/code_calibration.json"
    base_configs, policies = {}, {}
    all_results, pairs, specs = {}, {}, {}
    frozen = selector_config(winner)
    for benchmark, target, budget in SETTINGS:
        key = benchmark, target
        base = dict(**frozen, benchmark=benchmark, target=target, budget_skip=budget)
        dry = dict(base, label="coarse_calibration", allocation="uniform", calibration=True)
        if benchmark == "humaneval":
            dry.update(calibration_input=str(calibration_data.relative_to(Path.cwd())),
                       calibration_input_sha256=sha(calibration_data))
        cal_leaf = matrix.execute(matrix.root / "calibration", dry)
        cal = read(cal_leaf / "calibration_complete.json")
        trace = cal["phase_counts"]
        parameter, uniform_skip = fit_uniform(trace, target, budget)
        length, length_skip = fit_length(trace, benchmark, target)
        tiers, phase_skip = fit_step(trace, parameter, target)
        if abs(phase_skip - uniform_skip) > .005:
            tiers, phase_skip = fit_step(trace, parameter, uniform_skip, extended_early_tiers=True)
        phase_receipt = cal_leaf / "calibration_complete.json"
        if abs(phase_skip - uniform_skip) > .005:
            detailed = matrix.execute(matrix.root / "calibration", dict(dry, label="phase_calibration"))
            phase_receipt = detailed / "calibration_complete.json"
            phase_trace = read(phase_receipt)["phase_counts"]
            tiers, phase_skip = fit_step(phase_trace, parameter, uniform_skip,
                                         extended_early_tiers=True, calibrate_threshold=True)
        fit_marker = cal_leaf / ("count_matched_fits.json" if matrix.resume_sources else "fits.json")
        new_fit = dict(
            uniform=dict(budget_skip=parameter, physical_skip=uniform_skip),
            step=dict(**tiers, physical_skip=phase_skip),
            length=dict(**length, physical_skip=length_skip),
            tail_errors=cal["tail_errors"], input_receipt_sha256=sha(cal_leaf / "calibration_complete.json"),
            phase_input_receipt_sha256=sha(phase_receipt),
        )
        if matrix.resume_sources and fit_marker.exists():
            if read(fit_marker) != new_fit:
                raise ValueError(f"Existing calibration fit changed: {cal_leaf.name}")
        else:
            write(fit_marker, new_fit)
        base["budget_skip"] = parameter
        base_configs[key] = base
        policies[key] = dict(
            alloc_length={"length": length}, alloc_step={"phase_or_layer": tiers},
            alloc_layer={"phase_or_layer": {"layer_errors": cal["tail_errors"]}},
            alloc_head_calibrated={},
        )
    for key, base in base_configs.items():
        reference, spec = materialize(matrix, base, "uniform")
        all_results[key, "uniform"], specs[key, "uniform"] = reference, spec
        for axis, options in policies[key].items():
            result, spec = materialize(matrix, base, axis, extra=options)
            all_results[key, axis], specs[key, axis] = result, spec
            pairs[key, axis] = matrix.contrast(result, reference)
        for name in ANCHOR_CELLS.get(key, ()):
            result, spec = materialize(matrix, base, name, extra={"anchor": name}, parent=matrix.root / "anchors")
            all_results[key, name], specs[key, name] = result, spec
            pairs[key, name] = matrix.contrast(result, reference)
    if matrix.frozen.get("humaneval50_physical_rematch"):
        match_humaneval50(matrix, all_results, pairs, specs)
    surviving = []
    for axis in AXES:
        comparisons = [pairs[(bench, target), axis] for bench, target, _ in SETTINGS]
        cta_cost_compensated = axis != "alloc_head_calibrated" or all(
            pair["clean_W_ratio"] <= 1 for pair in comparisons
        )
        if (any(keep_bar(x) for x in comparisons)
                and all(abs(x["physical_skip_gap_pp"]) <= .5 and x["official_delta_pp"] >= -1.5
                        for x in comparisons) and cta_cost_compensated):
            surviving.append(axis)
    he = ("humaneval", .5)
    def balanced_score(name):
        rows = [all_results[(bench, target), name][0] for bench, target, _ in SETTINGS]
        return sum(bench_skip_matches(row) for row in rows), mean(r["official_score_pct"] for r in rows)

    winning = max(surviving, key=balanced_score, default="uniform")
    anchors = [name for key, name in pairs if name.startswith("anchor_")
               and name != "anchor_sink0_uncond" and keep_bar(pairs[key, name])
               and pairs[key, name].get("short_canvas_skip_gap_pp", 0.) >= -.5]
    anchor = max(anchors, key=lambda name: max(
        c["official_delta_pp"] for (key, label), c in pairs.items() if label == name
    ), default=None)
    complement = None
    if winning == "alloc_length":
        complement = next((axis for axis in ("alloc_layer", "alloc_head_calibrated") if axis in surviving), None)
    elif winning in ("alloc_layer", "alloc_head_calibrated") and "alloc_length" in surviving:
        complement = "alloc_length"
    if winning != "uniform":
        for key, base in base_configs.items():
            if key == ("humaneval", .7):
                continue
            result, spec = materialize(matrix, base, f"mass_on_{winning}", selector="exact_mass_b",
                                       extra={"allocation": winning, **policies[key][winning],
                                              "budget_skip": specs[key, winning]["budget_skip"]})
            all_results[key, spec["label"]] = result
            pairs[key, spec["label"]] = matrix.contrast(all_results[key, winning], result)
    final_label = winning
    if complement or anchor:
        name = "combined"
        for key, base in base_configs.items():
            options = dict(policies[key].get(winning, {}), allocation=winning,
                           budget_skip=specs[key, winning]["budget_skip"])
            if complement:
                options.update(policies[key][complement])
                if winning == "alloc_length":
                    options["allocation"] = complement
            result, spec = materialize(matrix, base, name, extra=dict(options, anchor=anchor))
            all_results[key, name], specs[key, name] = result, spec
            pairs[key, name] = matrix.contrast(result, all_results[key, winning])
        if (all(abs(pairs[(bench, target), name]["physical_skip_gap_pp"]) <= .5
                and pairs[(bench, target), name]["official_delta_pp"] >= -1.5 for bench, target, _ in SETTINGS)
                and all(pairs[(bench, target), name].get("short_canvas_skip_gap_pp", 0.) >= -.5
                        for bench, target, _ in SETTINGS)
                and (spec["allocation"] != "alloc_head_calibrated" or all(
                    all_results[(bench, target), name][0]["clean_mean_W_seconds"]
                    <= all_results[(bench, target), "uniform"][0]["clean_mean_W_seconds"]
                    for bench, target, _ in SETTINGS))
                and any(keep_bar(pairs[(bench, target), name]) for bench, target, _ in SETTINGS)):
            final_label = name
    if sha(GATE0_MATRIX) != matrix.frozen["gate0_qk_matrix_sha256"]:
        raise ValueError("Sealed QK reference matrix changed")
    with GATE0_MATRIX.open() as handle:
        external = list(csv.DictReader(handle))
    rankings = {}
    candidates = [final_label, *[axis for axis in surviving if axis != final_label]]
    for name in candidates:
        row = all_results[he, name][0]
        he_pass = bench_skip_matches(row) and row["official_score_pct"] > 100 * 128 / 164
        ruler_pass, qk = retrieval_gate(all_results, name, external)
        rankings[name] = dict(humaneval_50_bar=he_pass, ruler_joint_bar=ruler_pass, qk_comparisons=qk)
    final_label = next(
        (name for name in candidates if rankings[name]["humaneval_50_bar"] and rankings[name]["ruler_joint_bar"]),
        final_label,
    )
    code_pass = rankings[final_label]["humaneval_50_bar"]
    ruler_pass = rankings[final_label]["ruler_joint_bar"]
    status = "advance_1c" if code_pass and ruler_pass else "escalate_1b"
    selected = [specs[(bench, target), final_label] for bench, target, _ in SETTINGS]
    return all_results, pairs, dict(status=status, winner=final_label, selector=winner,
                                    axes_kept=surviving, anchor_candidates=anchors,
                                    selected_specs=selected, humaneval_50_bar=code_pass,
                                    ruler_joint_bar=ruler_pass, exit_comparisons=rankings)


def write_matrix(root, results, pairs, decision):
    rows = [row for row, _ in results.values()]
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (root / "matrix.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write(root / "paired_comparisons.json", {f"{a}/{b}/{c}": v for ((a, b), c), v in pairs.items()})
    write(root / "decision.json", decision)
    write(root / "audit_receipt.json", dict(
        status="complete", cells=len(rows), files={name: sha(root / name)
        for name in ("matrix.csv", "paired_comparisons.json", "decision.json")},
    ))


def run_refresh_matrix(matrix, step2, budget_results, root, *, exclude=(), baseline_fallbacks=None):
    """Vary only reuse timing and keep equal/lower realized refresh counts."""
    root.mkdir(parents=True, exist_ok=False)
    winner = step2["winner"]
    results, contrasts, bindings = {}, {}, {}
    labels = {"refresh_oneshot": ("refresh_oneshot", None),
              "refresh_progress_025": ("refresh_progress", .25),
              "refresh_progress_035": ("refresh_progress", .35)}
    for base in step2["selected_specs"]:
        key = base["benchmark"], base["target"]
        if key in exclude:
            continue
        fallback = (baseline_fallbacks or {}).get(key)
        baseline = budget_results[key, fallback or winner]
        results[key, "refresh_r4"] = baseline
        for label, (policy, delta) in labels.items():
            spec = dict(base, label=label, refresh=policy, delta=delta)
            leaf = matrix.execute(root, spec)
            result = matrix.score(leaf, spec)
            results[key, label] = result
            bindings[key, label] = spec
            contrast = matrix.contrast(result, baseline)
            row, ref = result[0], baseline[0]
            contrast["refresh_per_canvas_ratio"] = (
                (row["layer_refreshes"] / row["C"]) / (ref["layer_refreshes"] / ref["C"])
            )
            if fallback is not None:
                contrast["same_selector_clock_comparison"] = False
            contrasts[key, label] = contrast
    survivors = []
    for label in ("refresh_progress_025", "refresh_progress_035"):
        tests = [v for (key, name), v in contrasts.items() if name == label]
        if (all(t.get("same_selector_clock_comparison", True) and t["refresh_per_canvas_ratio"] <= 1
                and abs(t["physical_skip_gap_pp"]) <= .5
                and t["official_delta_pp"] >= 0 for t in tests)
                and any(keep_bar(t) or t["refresh_per_canvas_ratio"] < .97 for t in tests)):
            survivors.append(label)
    clock = max(survivors, key=lambda label: mean(
        row["official_delta_pp"] for (key, name), row in contrasts.items() if name == label
    ), default="refresh_r4")
    selected = []
    for spec in step2["selected_specs"]:
        key = (spec["benchmark"], spec["target"])
        if clock == "refresh_r4":
            selected.append(spec)
        elif (key, clock) in bindings:
            selected.append(bindings[key, clock])
        else:
            selected.append(dict(spec, label=clock, refresh="refresh_progress", delta=labels[clock][1]))
    decision = dict(status="advance_1d", winning_clock=clock, selected_specs=selected,
                    convergence_attempt=step2.get("convergence_attempt", "attempt003"))
    write_matrix(root, results, contrasts, decision)
    return results, decision
