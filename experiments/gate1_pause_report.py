"""Publish the audited evidence when Gate 1 hits a protocol escalation."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from experiments.gate1_study1a import sha, write


def verified_artifacts(root):
    receipt = root / "audit_receipt.json"
    proof = json.loads(receipt.read_text())
    if proof["status"] != "complete":
        raise ValueError(f"Incomplete audit at {root.name}")
    for name, digest in proof["files"].items():
        if sha(root / name) != digest:
            raise ValueError(f"Bound artifact changed: {root.name}/{name}")
    with (root / "matrix.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    return rows, json.loads((root / "paired_comparisons.json").read_text()), sha(receipt)


def table(lines, rows):
    lines.extend((
        "| Setting | Arm | Score | Physical skip | N | C | N/C | T | Clean W |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ))
    for row in rows:
        label = f"{row['benchmark']} {float(row['target']):.0%}"
        lines.append(
            f"| {label} | `{row['label']}` | {float(row['official_score_pct']):.2f} | "
            f"{float(row['physical_skip_pct']):.2f}% | {row['N']} | {row['C']} | "
            f"{float(row['N_per_C']):.3f} | {row['T']} | {float(row['clean_mean_W_seconds']):.3f} s |"
        )
    lines.append("")


def report(campaign):
    stage1 = campaign / "study1a_value/attempt002"
    stage2 = campaign / "study1b_budgets/attempt002"
    out = campaign / "final_report/attempt001"
    first, first_pairs, first_hash = verified_artifacts(stage1)
    second, second_pairs, second_hash = verified_artifacts(stage2)
    decision = json.loads((stage2 / "decision.json").read_text())
    if decision["status"] != "escalate_1b":
        raise ValueError("The recorded decision does not call for a Study 1B pause")
    selected = decision["winner"]
    picked = [row for row in second if row["label"] == selected]
    if len(picked) != 4:
        raise ValueError("Incomplete candidate evidence")
    first = [row for row in first if row["selector"].startswith("bvsa_loto_2b")]
    anchor_rows = [row for row in second if row.get("anchor") and row["label"].startswith("anchor_")]
    if len(first) != 6 or len(anchor_rows) != 5:
        raise ValueError("Incomplete LOTO or anchor evidence")
    qk = decision["exit_comparisons"][selected]["qk_comparisons"]
    anchors_observed = json.loads((stage1 / "anchor_retention_diag.json").read_text())["panels"]
    matching = stage2 / "work_matching/humaneval50/matching_receipt.json"
    lines = [
        "# Gate 1 pause at the Study 1B checkpoint", "",
        "D-021 calls for supervisor review when the repaired candidate misses a locked accuracy bar.",
        f"HumanEval at 50% matched skip {'cleared the bar' if decision['humaneval_50_bar'] else 'did not clear the bar'}.",
        f"RULER4K at 95% and 97% {'cleared the matched QK-only bar' if decision['ruler_joint_bar'] else 'did not clear the matched QK-only bar'}.",
        "", "## 1. H100 Pre-Flight", "",
        "The 64 sealed operator timings include the dense and held sparse consumers, selector overhead",
        "and equal-budget head skew. The dense-reference rerank did not amortize within four calls.",
        "[Microbench summary](microbench_summary.csv) · [Gate 3 readiness](gate3_readiness.md)", "",
        "## 2. Study 1A relative LOTO", "",
    ]
    table(lines, first)
    lines.extend((
        f"The continuation bound `{decision['selector']}` for Study 1B.",
        "[Selector decision](../../study1a_value/attempt002/value_selection.json) · "
        "[Paired LOTO comparisons](../../study1a_value/attempt002/paired_comparisons.json)",
        "", "## 3. Study 1B coarse budgets", "",
    ))
    table(lines, picked)
    if matching.is_file():
        attempts = json.loads(matching.read_text())["cells"]
        lines.extend((
            "HumanEval work-matching retries were fitted on sanitized tile counts. The physical skip "
            "distance alone selected which run to carry into the gate. The prescribed length law was held fixed.",
            "[Before and after work-matching attempts](../../study1b_budgets/attempt002/work_matching/humaneval50/matching_receipt.json)",
            "",
        ))
        for label, result in attempts.items():
            if "retry" in result:
                before, after = (result[arm]["physical_skip_pct"] for arm in ("original", "retry"))
                lines.append(f"- `{label}` realized {before:.2f}% before the retry and {after:.2f}% after it.")
        lines.append("")
    lines.extend((
        "| RULER4K target | QK control | Score delta | Physical skip gap | Within 0.5 pp |",
        "| --- | --- | ---: | ---: | --- |",
    ))
    for control in qk:
        lines.append(f"| {control['target']:.0%} | `{control['arm']}` | {control['official_delta_pp']:+.2f} pp | "
                     f"{control['skip_gap_pp']:+.2f} pp | {'Yes' if control['equal_skip'] else 'No'} |")
    lines.append("")
    lines.extend((
        "[Full matrix](../../study1b_budgets/attempt002/matrix.csv) · "
        "[Work and accuracy comparisons](../../study1b_budgets/attempt002/decision.json)",
        "",
        "The pre-flight D=128, 4K microbenchmark measured 6.797 µs for uniform B and 8.828 µs for bounded "
        "head allocation at the same tile count. Its B=3 calibration does not cover the optional-zero "
        "floor used at B≤2. The allocator decision uses the native clean W in each cell to check compensation.",
        "", "### Attention-Sink & Previous-Canvas Anchor Verdict", "",
    ))
    table(lines, anchor_rows)
    anchor_tests = {name: v for name, v in second_pairs.items() if v["candidate"].startswith("anchor_")}
    for name in sorted(anchor_tests):
        result = anchor_tests[name]
        lines.append(
            f"- `{result['candidate']}` changed score by {result['official_delta_pp']:+.2f} pp "
            f"at {result['physical_skip_gap_pp']:+.2f} pp skip gap and "
            f"{result['N_per_C_ratio']:.3f}× N/C relative to the uniform selector. "
            f"The paired 95% score interval was [{result['ci95_pp'][0]:+.2f}, {result['ci95_pp'][1]:+.2f}] pp."
        )
    frozen_anchors = {spec.get("anchor") for spec in decision["selected_specs"]} - {None}
    anchor_verdict = "The selected configuration retains " + ", ".join(f"`{name}`" for name in sorted(frozen_anchors)) if frozen_anchors else (
        "The selected configuration drops both anchor protections."
    )
    lines.extend(("", anchor_verdict))
    lines.extend((
        "", "Retention below is measured at the same dense-reference LOTO refresh states. "
        "For both controls the audit recomputes supports on those states.", "",
        "| Setting | Alignment | Tile 0 Exact Mass @ B | Tile 0 ordinary shortlist | Tile 0 LOTO | "
        "Previous Exact Mass @ B | Previous ordinary shortlist | Previous LOTO |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ))
    for setting, panels in anchors_observed.items():
        for alignment, panel in panels.items():
            values = [panel["retention"][method][tile]["rate"] for tile in ("tile0", "previous")
                      for method in ("mass", "shortlist_alpha3", "loto")]
            lines.append(f"| {setting} | {alignment} | " + " | ".join(f"{rate:.2%}" for rate in values) + " |")
    lines.extend((
        "", "LOTO’s higher Tile 0 retention coincided with lower official scores than the ordinary shortlist "
        "on both RULER4K targets and both HumanEval targets. The forced-anchor contrasts above test the "
        "practical impact of protection on the selected ordinary shortlist.",
    ))
    lines.extend((
        "",
        "[Anchor retention](../../study1a_value/attempt002/anchor_retention_diag.json) · "
        "[Paired anchor comparisons](../../study1b_budgets/attempt002/paired_comparisons.json)",
        "", "## 4. Study 1C refresh timing", "",
        "The accuracy gate paused the campaign before the refresh sweep.",
        "", "## 5. Study 1D freeze and Go/No-Go scorecard", "",
        "| Criterion | Status at pause |", "| --- | --- |",
        f"| RULER retrieval dominance, including RULER32K | {'Passed the Study 1B RULER4K gate; cross-context verification pending' if decision['ruler_joint_bar'] else 'Failed the Study 1B RULER4K gate'} |",
        f"| HumanEval 50% score above 128/164 at matched skip | {'Passed on the Study 1B candidate' if decision['humaneval_50_bar'] else 'Failed the Study 1B bar'} |",
        "| N/C ≤ 1.03× dense and no early-EOS collapse | Pending all-cell verification |",
        "| Match Exact Mass @ 2B with B and amortize overhead | Pending frozen-candidate evidence |",
        "| DiffusionGemma transfer with no per-task retuning | Pending |",
        "",
        "The H100 lease remains held at the requested pause. The campaign has no frozen specification.",
    ))
    report_path = out / "study1b_pause.md"
    with report_path.open("x") as stream:
        stream.write("\n".join(lines) + "\n")
    readiness = {name: sha(out / name) for name in ("microbench_summary.csv", "gate3_readiness.md")}
    proof = dict(
        status="escalated_1b", report_sha256=sha(report_path),
        study1a_audit_sha256=first_hash, study1b_audit_sha256=second_hash,
        decision_sha256=sha(stage2 / "decision.json"), source_sha256=sha(Path(__file__)),
        audited_step1_contrasts=len(first_pairs), audited_step2_contrasts=len(second_pairs),
        readiness_sha256=readiness,
    )
    if matching.is_file():
        proof["work_match_sha256"] = sha(matching)
    privacy_forbidden = {"prompt", "gold", "text", "token_ids", "input_ids", "tokens", "raw_completion", "prediction"}
    for value in (first, second, first_pairs.values(), second_pairs.values()):
        if any(privacy_forbidden.intersection(row) for row in value):
            raise ValueError("Raw benchmark fields in the publication evidence")
    proof["published_raw_private_fields"] = 0
    write(out / "study1b_pause_receipt.json", proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    report(parser.parse_args().campaign.resolve())
