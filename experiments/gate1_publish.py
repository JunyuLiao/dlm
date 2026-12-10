"""Verify full Gate 1 coverage and publish the Go/No-Go closeout."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import os
import subprocess
import sys

from experiments.gate1_policy_matrix import read
from experiments.gate1_study1a import sha, write


PRIVATE_FIELDS = {"prompt", "gold", "text", "tokens", "token_ids", "input_ids",
                  "prediction", "program", "entry_point", "raw_completion"}


def verified(root):
    proof = read(root / "audit_receipt.json")
    if proof["status"] != "complete":
        raise ValueError(f"Unsealed audit {root.name}")
    for field, digest in proof["files"].items():
        if sha(root / field) != digest:
            raise ValueError(f"Changed sealed evidence {field}")
    with (root / "matrix.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    return rows, read(root / "paired_comparisons.json")


def original_value_rows(stage):
    directory = stage.with_name("attempt001") / "audit"
    proof = read(directory / "audit_receipt.json")
    assert proof["status"] == "complete" and proof["cells"] == 24
    file = directory / "matrix.csv"
    assert sha(file) == proof["matrix_sha256"]
    with file.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 24
    return rows


def table(lines, rows):
    lines.extend((
        "| Setting | Arm | Official score | Physical skip | N | N/C | T | Parse failures | Clean W |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ))
    for row in rows:
        setting = row.get("cell") or f"{row['benchmark']} {float(row['target']):.0%}"
        parse = row.get("parse_failures")
        lines.append(f"| {setting} | `{row['label']}` | {float(row['official_score_pct']):.2f} | "
                     f"{float(row['physical_skip_pct']):.2f}% | {row['N']} | {float(row['N_per_C']):.3f} | "
                     f"{row['T']} | {parse if parse not in (None, '') else '—'} | "
                     f"{float(row['clean_mean_W_seconds']):.3f} s |")
    lines.append("")


def privacy_check(obj):
    if isinstance(obj, dict):
        if PRIVATE_FIELDS.intersection(obj):
            raise ValueError("Unredacted publication fields")
        for item in obj.values():
            privacy_check(item)
    elif isinstance(obj, list):
        for item in obj:
            privacy_check(item)


def scorecard(data, microbench, method):
    pairs = data["paired_comparisons"]
    llada = data["llada"]
    r4 = {target: llada[f"ruler4k/{target}/bvsa_fulld"] for target in (95, 97)}
    references = ("blasst_cti", "sparse_d", "mage_sparse_s0", "risa_plan", "step_dllm")

    def beats_qk(target):
        key = f"ruler4k/{target}"
        matches = [pairs[f"{key}/{name}"] for name in references
                   if abs(float(r4[target]["physical_skip_pct"]) - pairs[f"{key}/{name}"]["control_physical_skip_pct"]) <= .2]
        return len(matches) == len(references) and all(v["official_delta_pp"] >= 5 for v in matches)

    long_97 = [v for k, v in pairs.items() if k == "ruler32k/97%/exact_mass_b"]
    retrieval = (
        all(beats_qk(t) for t in (95, 97))
        and pairs["ruler4k/97/exact_mass_b"]["official_delta_pp"] >= 10
        and len(long_97) == 1 and long_97[0]["official_delta_pp"] >= 10
    )
    he50 = llada["humaneval/50/bvsa_fulld"]
    blasst = pairs["humaneval/50/blasst_cti"]
    code = (abs(he50["physical_skip_pct"] - 50) <= .5 and abs(
        he50["physical_skip_pct"] - blasst["control_physical_skip_pct"]) <= .5
        and blasst["official_delta_pp"] > 0)
    native = [pairs[f"ruler4k/{target}/allkept_fa4"] for target in (70, 95, 97)]
    native += [pairs[f"humaneval/{target}/allkept_fa4"] for target in (50, 70)]
    native += [pairs[f"ruler32k/{target}%/allkept_fa4"] for target in (90, 95, 97)]
    dg_settings = (
        "graphwalks45k_exposed/b64", "graphwalks45k_exposed/b256", "humaneval/s50", "humaneval/s70",
    )
    cross = [pairs[f"{key}/dense_full"] for key in dg_settings]
    head = method["policy"]["allocation"] in ("alloc_head_calibrated", "alloc_head_p_tight")
    selector = method["policy"]["selector"]
    periods = 4 if method["policy"]["refresh"] == "refresh_r4" else None
    margins = []
    for row in microbench:
        if row.get("dense_ref_r4_us") and periods == 4 and selector == "bvsa_shortlist_2b":
            margins.append(float(row["mass_2b_r4_us"]) - float(row["dense_ref_r4_us"]))
            continue
        saved = float(row["two_b_to_b_saved_us"])
        skew = float(row["bounded_head_penalty_us"]) if head else 0.
        refresh = {"exact_mass_b": 0., "val_norm_mass": float(row["val_norm_mass_us"])}.get(selector)
        if refresh is None:
            reference = "sparse_uniform_2b_us" if selector.endswith("_selfref") else "dense_fa4_us"
            refresh = float(row["bvsa_shortlist_2b_us"]) + float(row[reference])
        margins.append(None if periods is None else periods * (saved - skew) - refresh)
    two_b = {name: v for name, v in pairs.items() if name.endswith("/exact_mass_2b")}
    overhead_ok = all(margin is not None and margin >= 0 for margin in margins)
    adversarial = len(two_b) == 12 and overhead_ok and all(
        v.get("official_delta_pp", v.get("score_delta_pp")) >= -1e-10
        and v.get("clean_W_ratio") is not None and v["clean_W_ratio"] <= 1
        for v in two_b.values())
    return {
        "retrieval_dominance": retrieval,
        "humaneval_blasst_bar": code,
        "native_trajectory": all(r["N_per_C_ratio"] <= 1.03 and r["new_early_eos_failures"] == 0
                                 for r in native + cross),
        "adversarial_mass_2b": adversarial,
        "diffusiongemma_transfer": (
            all(row["score_delta_pp"] >= -1e-10 and row["N_per_C_ratio"] <= 1.03 for row in cross)
            and all(data["diffusiongemma"][f"humaneval/{slug}/bvsa_fulld"]["official_score_pct"] >= 100 * 158 / 164
                    for slug in ("s50", "s70"))
        ),
    }


def merged_microbench(campaign, path):
    root = campaign / "microbench/attempt002"
    original_summary = root / "preflight_summary.csv"
    if not original_summary.exists():
        preflight = read(path.parent / "launch_receipt.json")
        expect = preflight["artifact_sha256"][str(path.relative_to(campaign))]
        assert sha(path) == expect
        with original_summary.open("xb") as stream:
            stream.write(path.read_bytes())
    with original_summary.open() as stream:
        original = list(csv.DictReader(stream))
    proof = read(root / "microbench_receipt.json")
    comparison = root / "bvsa_microbench.csv"
    assert proof["status"] == "complete" and proof["csv_sha256"] == sha(comparison)
    assert proof["replay_captures"] == proof["replay_compiles"] == 0
    with comparison.open() as stream:
        reference = {(r["model"], r["length"]): r for r in csv.DictReader(stream)}
    assert len(reference) == len(original) == proof["rows"] == 8
    rows = []
    for row in original:
        measured = dict(reference[row["model"], row["length"]])
        for field in ("model", "length", "head_dim"):
            assert measured.pop(field) == row[field]
        rows.append(dict(row, **measured))
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    return rows


def publish(campaign):
    out = campaign / "final_report/attempt001"
    stage1 = campaign / "study1a_value/attempt002"
    stage3 = campaign / "study1c_refresh/attempt001"
    refresh_decision = read(stage3 / "decision.json")
    stage2 = campaign / "study1b_budgets" / refresh_decision.get("convergence_attempt", "attempt003")
    retired_anchors = verified(stage2.with_name("attempt002"))[1]
    stage4 = campaign / "study1d_freeze/attempt001"
    method = out / "frozen_method_spec.json"
    completion = stage4 / "evaluation_complete.json"
    end = read(completion)
    assert end["status"] == "complete" and end["frozen_method_sha256"] == sha(method)
    budget = read(stage2 / "protocol.json")["gpu_time_budget"]
    observed_hours = budget["previous_hours"]
    for stage in budget["stages"]:
        directory = campaign / stage
        observed_hours += sum(read(p)["elapsed_seconds"] for p in directory.rglob("cell_receipt.json")) / 3600
        elapsed = directory / "elapsed.json"
        if elapsed.is_file():
            observed_hours += read(elapsed)["elapsed_seconds"] / 3600
    stages = [(name, *verified(path)) for name, path in (("1a", stage1), ("1b", stage2), ("1c", stage3))]
    decision = read(stage2 / "decision.json")
    clock = refresh_decision["winning_clock"]
    microbench = merged_microbench(campaign, out / "microbench_summary.csv")
    verdict = scorecard(end, microbench, read(method))
    original_value = original_value_rows(stage1)
    revised_value = [row for row in stages[0][1] if row["label"].startswith("bvsa_loto_2b")]
    assert len(revised_value) == 6
    matrix = [dict(stage="1a", attempt=attempt, **row) for attempt, rows in (
        ("attempt001", original_value), ("attempt002", revised_value),
    ) for row in rows]
    matrix.extend(dict(stage=name, **row) for name, rows, _ in stages[1:] for row in rows)
    for historical in ("attempt002", "attempt003", "attempt004"):
        if historical == stage2.name:
            continue
        former = stage2.with_name(historical)
        rows, _ = verified(former)
        matrix.extend(dict(stage="1b", attempt=historical, **row) for row in rows)
    frozen_rows = [dict(stage="1d", cell=key, **{k: v for k, v in row.items() if not isinstance(v, dict)})
                   for cohort in ("llada", "diffusiongemma") for key, row in end[cohort].items()]
    matrix.extend(frozen_rows)
    comparisons = {name: pairs for name, _, pairs in stages}
    for historical in ("attempt002", "attempt003", "attempt004"):
        if historical != stage2.name:
            comparisons[f"1b/{historical}"] = verified(stage2.with_name(historical))[1]
    comparisons["1d"] = end["paired_comparisons"]
    for obj in (matrix, comparisons, read(method), end["imported_llada"]):
        privacy_check(obj)
    fields = sorted(set().union(*(row.keys() for row in matrix)))
    with (out / "gate1_matrix.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(matrix)
    write(out / "paired_comparisons.json", comparisons)
    lines = [
        "# Gate 1 closeout", "", f"**{'Go' if all(verdict.values()) else 'No-Go'}**", "",
        f"Gate 1 recorded {observed_hours:.2f} GPU worker-hours.", "",
        "## 1. H100 Pre-Flight", "",
        "The sealed 64-row operator panel measures dense and held sparse FA4, rerank overhead,",
        "and head-count skew at matched work. [Microbench summary](microbench_summary.csv)", "",
        "| Model | Context | Dense FA4 | B | 2B | Value-norm overhead | Shortlist overhead | Bounded head | Unbounded head |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in microbench:
        times = (row[key] for key in (
            "dense_fa4_us", "sparse_uniform_b_us", "sparse_uniform_2b_us", "val_norm_mass_us",
            "bvsa_shortlist_2b_us", "sparse_bounded_head_us", "sparse_unbounded_head_us",
        ))
        lines.append(f"| {row['model']} | {int(row['length']) // 1024}K | " + " | ".join(f"{x} µs" for x in times) + " |")
    lines.extend(("", "### Shortlist-reference systems ablation", "",
                  "| Model | Context | Dense-reference r4 | Shortlist-reference r4 | Exact Mass @ 2B r4 |",
                  "| --- | ---: | ---: | ---: | ---: |"))
    for row in microbench:
        lines.append(f"| {row['model']} | {int(row['length']) // 1024}K | {row['dense_ref_r4_us']} µs | "
                     f"{row['selfref_r4_us']} µs | {row['mass_2b_r4_us']} µs |")
    lines.extend(("", "Each cycle comprises one refresh and three held calls. Graph replay recorded zero captures or "
                  "compiles. The shortlist reference stays a systems ablation after its 2.09 pp RULER95 loss.",
                  "[Replay receipt](../../microbench/attempt002/microbench_receipt.json)"))
    lines.extend(("",
        "## 2. Study 1A value integration", "",
        "Retire relative LOTO. Retain ordinary shortlist reranking at α=0.3 with optional self-reference.",
        "[Value comparison and selector decision](../../study1a_value/attempt002/value_selection.json)", "",
    ))
    table(lines, original_value + revised_value)
    lines.extend((
        "## 3. Study 1B coarse budgets", "",
        "D-025 locked dense-reference `bvsa_unified` with a length law, nonzero long-prefix layer quotas "
        "and tightly bounded probability-based head quotas.",
        f"[Full physical-work matrix](../../study1b_budgets/{stage2.name}/matrix.csv)", "",
    ))
    table(lines, verified(stage2.with_name("attempt004"))[0] + stages[1][1])
    baseline = next(spec for spec in refresh_decision["selected_specs"] if spec["target"] == .5)
    lines.extend((f"The work-match cell scored {decision['correct']}/164 at "
                  f"{decision['physical_skip_pct']:.2f}% skip and {decision['N_per_C_ratio_allkept']:.3f}× "
                  f"all-kept N/C. The carried effective skip was {baseline['length']['effective_skip']:.6f}.", ""))
    if not decision["advance_target_met"]:
        lines.extend(("The work-match result missed the 126/164 advance target. D-025's explicit "
                      "pause boundary was below 124/164, so the frozen evaluation proceeded.", ""))
    historical_budget, historical_pairs = verified(stage2.with_name("attempt002"))
    axes = {"alloc_length", "alloc_step", "alloc_layer", "alloc_head_calibrated"}
    lines.extend((
        "| Setting | Single axis | Physical skip | Work gap vs. uniform | Score delta | N/C ratio |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ))
    for row in historical_budget:
        name = row["label"]
        if name not in axes:
            continue
        key = f"{row['benchmark']}/{float(row['target'])}/{name}"
        comparison = historical_pairs[key]
        lines.append(f"| {row['benchmark']} {float(row['target']):.0%} | `{name}` | "
                     f"{float(row['physical_skip_pct']):.2f}% | {comparison['physical_skip_gap_pp']:+.2f} pp | "
                     f"{comparison['official_delta_pp']:+.2f} pp | {comparison['N_per_C_ratio']:.3f}× |")
    lines.extend((
        "",
        "The single-axis study selected no standalone axis. D-024 uses length, safe layer allocation and "
        "tight head bounds together. The operator panel measures the held-call cost of uneven work across heads.",
        "",
    ))
    lines.extend((
        "### Attention-Sink & Previous-Canvas Anchor Verdict", "",
    ))
    anchors = {name: row for name, row in retired_anchors.items() if row["candidate"].startswith("anchor_")}
    assert len(anchors) == 5
    for row in anchors.values():
        lines.append(f"- `{row['candidate']}` {row['official_delta_pp']:+.2f} pp score, "
                     f"{row['physical_skip_gap_pp']:+.2f} pp skip gap, and {row['N_per_C_ratio']:.3f}× N/C.")
    lines.extend((
        "", "[Same-state retention](../../study1a_value/attempt002/anchor_retention_diag.json) · "
        "[Paired counterfactuals](../../study1b_budgets/attempt002/paired_comparisons.json)", "",
        "Drop explicit Tile 0 and even-boundary previous-canvas forcing. Each intervention reduced the "
        "observed score, and the relative LOTO variant increased Tile 0 retention while degrading retrieval.", "",
        "## 4. Study 1C refresh timing", "", f"The selected clock is `{clock}`.",
        "[Refresh comparison](../../study1c_refresh/attempt001/matrix.csv)", "",
    ))
    table(lines, stages[2][1])
    lines.extend((
        "## 5. Study 1D frozen verification", "",
        "[Frozen specification](frozen_method_spec.json) · [Matrix](gate1_matrix.csv) · "
        "[Paired comparisons](paired_comparisons.json) · [Gate 3 readiness](gate3_readiness.md)", "",
    ))
    table(lines, [row for row in frozen_rows if row["cell"].endswith("/bvsa_fulld")])
    lines.extend((
        "| Setting | Reference | Candidate − reference | Paired 95% CI | N/C ratio |",
        "| --- | --- | ---: | ---: | ---: |",
    ))
    for key, pair in sorted(end["paired_comparisons"].items()):
        setting, control = key.rsplit("/", 1)
        delta = pair.get("official_delta_pp", pair.get("score_delta_pp"))
        interval = pair.get("score_ci95_pp", pair.get("ci95_pp"))
        if delta is not None and interval is not None:
            lines.append(f"| {setting} | `{control}` | {delta:+.2f} pp | "
                         f"[{interval[0]:+.2f}, {interval[1]:+.2f}] pp | {pair['N_per_C_ratio']:.3f}× |")
    lines.append("")
    lines.extend(end.get("coverage_notes", ()))
    lines.append("")
    lines.extend((
        "An early-EOS failure is a paired regression in which the candidate ends at least one canvas earlier, "
        "scores zero, and the dense or all-kept control scores above zero.", "",
        "| Go/No-Go criterion | Outcome |", "| --- | --- |",
    ))
    descriptions = (
        "RULER high-sparsity dominance", "HumanEval beats BLASST-CTI at matched skip",
        "N/C ≤ 1.03× all-kept or native dense and zero early-EOS failures", "Exact Mass @ 2B accuracy and measured overhead",
        "DiffusionGemma transfer with no per-task retuning",
    )
    for name, passed in zip(descriptions, verdict.values(), strict=True):
        lines.append(f"| {name} | {'Pass' if passed else 'Fail'} |")
    pairs = end["paired_comparisons"]
    retrieval_pair = pairs["ruler4k/95/blasst_cti"]
    code_pair = pairs["humaneval/50/blasst_cti"]
    r97 = pairs["ruler4k/97/allkept_fa4"]
    cycles_faster = sum(float(row["dense_ref_r4_us"]) <= float(row["mass_2b_r4_us"]) for row in microbench)
    lines.extend((
        "",
        f"At RULER4K 95%, the frozen candidate scored {retrieval_pair['official_delta_pp']:+.2f} pp "
        "against BLASST-CTI. At HumanEval 50%, its score delta against BLASST-CTI was "
        f"{code_pair['official_delta_pp']:+.2f} pp. RULER4K 97% used {r97['N_per_C_ratio']:.3f}× "
        f"all-kept calls per canvas. Dense-reference r4 matched or beat Exact Mass @ 2B latency in "
        f"{cycles_faster}/{len(microbench)} operator geometries.",
    ))
    lines.extend(("", "D-025 authorized the frozen verification. The scorecard applies "
                  "the Gate 1 handoff criteria to those frozen measurements."))
    with (out / "summary.md").open("x") as stream:
        stream.write("\n".join(lines) + "\n")
    before = Path("results/gate0_5_sota_validation_20261127/final_report/attempt001/verify_release.py")
    lease = campaign / "reservation/attempt001"
    subprocess.run([sys.executable, "-B", str(before), str(lease), str(out)], check=True)
    assert read(out / "gpu_release_verification.json")["status"] == "verified"
    artifacts = ("summary.md", "gate1_matrix.csv", "paired_comparisons.json", "microbench_summary.csv",
                 "frozen_method_spec.json", "gate3_readiness.md", "gpu_release_verification.json")
    write(out / "receipt.json", dict(
        status="complete", files={name: sha(out / name) for name in artifacts},
        evaluation_sha256=sha(completion), publications_privacy_violations=0,
        cumulative_gate1_worker_hours=observed_hours,
        pytest_receipt_sha256=sha(stage1 / "pytest_receipt.json"),
        convergence_protocol_sha256=sha(stage2 / "protocol.json"),
        convergence_pytest=read(stage2 / "protocol.json")["pytest"],
        reference_microbench_sha256=sha(campaign / "microbench/attempt002/microbench_receipt.json"),
        preflight_microbench_summary_sha256=sha(campaign / "microbench/attempt002/preflight_summary.csv"),
        graphwalks_mass_parity_sha256=end["graphwalks_mass_parity_sha256"],
        llada_reuse_sha256=end["llada_reuse_sha256"],
        humaneval50_paired_audit_sha256=sha(stage2 / "workmatch_paired_audit.json"),
        source_sha256=read(method)["source_sha256"],
        input_bindings_sha256={
            name: sha(stage4 / name) for name in ("diffusiongemma_input_receipt.json",
                                                  "ruler32k_capacity_receipt.json")
        },
        release_tool_sha256=sha(before),
    ))
    write(out / "final_complete.json", dict(
        status="complete", receipt_sha256=sha(out / "receipt.json"),
        decision="go" if all(verdict.values()) else "no_go", criteria=verdict,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    publish(parser.parse_args().campaign.resolve())
