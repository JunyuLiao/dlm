"""Run the frozen D-023 convergence cells under the existing H100 lease."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from statistics import mean

from experiments.gate1_bvsa_allocation import calibrate_length_budget, length_budget
from experiments.gate1_freeze_matrix import verified_audit
from experiments.gate1_policy_matrix import GATE0_MATRIX, Matrix, read, run_refresh_matrix, write_matrix
from experiments.gate1_study1a import sha, write
from experiments.gate1_work_matching import canvases
from scripts.gpu_reservation import control


UNIFIED = "unified_length_head_vdir"
LAYER = "unified_length_layer1_head_vdir"
SELFREF = "unified_shortlist_selfref"
POINTS = {
    ("ruler4k", .95): (.95892, .9920634920634921, 2, 95.),
    ("ruler4k", .97): (.9805, 1., 1, 96.6),
    ("humaneval", .5): (.5624999999375015, .9, 2, 50.),
    ("humaneval", .7): (.9999989999999965, 1., 1, 62.91977227096454),
}


def spec_for(key, label, *, selector="bvsa_shortlist_2b", phase=None):
    benchmark, target = key
    old_skip, effective_skip, floor, _ = POINTS[key]
    spec = dict(benchmark=benchmark, target=target, budget_skip=old_skip, label=label,
                selector=selector, alpha=0. if selector == "exact_mass_b" else .3,
                allocation="alloc_length" if label == "alloc_length" else "alloc_head_vdir",
                length=dict(effective_skip=effective_skip, floor=floor), refresh="refresh_r4")
    if phase:
        spec["phase_or_layer"] = phase
    return spec


def count_fit(root):
    leaf = root / "cells/humaneval_s50_alloc_length"
    cell = read(leaf / "cell_receipt.json")
    marker = leaf / cell["marker"]
    assert sha(marker) == cell["marker_sha256"]
    records = marker.parent / "records.jsonl"
    assert sha(records) == read(marker)["records_sha256"]
    with records.open() as stream:
        rows = {i: (None, None, None, json.loads(line)) for i, line in enumerate(stream)}
    assert len(rows) == 164
    histogram = canvases(rows)
    total = sum((n + 1) * w for n, w in histogram.items())
    kept = sum((length_budget(n, .9, 2) + 1) * w for n, w in histogram.items())
    assert abs(1 - kept / total - .5) <= .005
    return dict(physical_skip_pct=100 * (1 - kept / total), input_sha256=sha(records),
                eligible_tiles=total, projected_kept_tiles=kept, optional_floor=2, effective_skip=.9)


class Convergence:
    def __init__(self, matrix):
        self.matrix = matrix
        self.results, self.pairs, self.specs = {}, {}, {}

    def cell(self, key, label, spec=None, *, rematch=False):
        spec = spec or spec_for(key, label)
        out = self.matrix.execute(self.matrix.root, spec)
        data = self.matrix.score(out, spec)
        if rematch and abs(data[0]["physical_skip_pct"] - POINTS[key][3]) > .5:
            counts = canvases(data[1])
            law = spec["length"]
            ratio, predicted = calibrate_length_budget(counts, .5, law["floor"])
            if abs(predicted - .5) <= .005 and ratio != law["effective_skip"]:
                retry = dict(spec, length=dict(law, effective_skip=ratio), work_match_path="work_matching")
                case = self.matrix.root / retry["work_match_path"]
                leaf = self.matrix.execute(case, retry)
                result = self.matrix.score(leaf, retry)
                choose = abs(result[0]["physical_skip_pct"] - 50) < abs(data[0]["physical_skip_pct"] - 50)
                receipt = leaf / "matching_receipt.json"
                matching = dict(expected_skip_pct=100 * predicted, original=data[0], retry=result[0],
                                selected_retry=choose)
                if receipt.exists():
                    assert read(receipt) == matching
                else:
                    write(receipt, matching)
                if choose:
                    data, spec = result, retry
        self.results[key, label], self.specs[key, label] = data, spec
        r = data[0]
        print(f"Verified {key} {label}: score={r['official_score_pct']:.4f}, "
              f"skip={r['physical_skip_pct']:.4f}, N/C={r['N_per_C']:.4f}", flush=True)
        return data

    def contrast(self, key, label, reference):
        comparison = self.matrix.contrast(self.results[key, label], self.results[key, reference])
        self.pairs[key, label] = comparison
        return comparison

    def bar(self, label, he_ref):
        def cell(benchmark, target):
            return self.results[(benchmark, target), label][0]

        he, r95, r97 = cell("humaneval", .5), cell("ruler4k", .95), cell("ruler4k", .97)
        matched_he = abs(he["physical_skip_pct"] - 50) <= .5
        return dict(
            humaneval_50_bar=matched_he and round(he["official_score_pct"] * 164 / 100) >= 129
            and he["N_per_C"] <= 1.05 * he_ref,
            ruler_95_bar=abs(r95["physical_skip_pct"] - 95) <= .5
            and r95["official_score_pct"] >= 78.5 and r95["N_per_C"] <= 3.86,
            ruler_97_bar=abs(r97["physical_skip_pct"] - 96.6) <= .5 and r97["official_score_pct"] >= 58.,
        )


def converge(campaign, protocol_path):
    previous = campaign / "study1b_budgets/attempt002"
    stage = campaign / "study1b_budgets/attempt003"
    lease = campaign / "reservation/attempt001"
    protocol = read(protocol_path)
    assert verified_audit(previous) == protocol["prior_audit_sha256"]
    assert sha(lease / "lease.json") == protocol["lease_sha256"]
    assert all(sha(Path(p)) == h for p, h in protocol["source_sha256"].items())
    assert sha(GATE0_MATRIX) == protocol["gate0_matrix_sha256"]
    fit = stage / "length_count_fit.json"
    if fit.exists():
        assert read(fit) == count_fit(previous)
    else:
        write(fit, count_fit(previous))
    with GATE0_MATRIX.open() as stream:
        he_ref, = (float(r["N_per_C"]) for r in csv.DictReader(stream) if r["track"] == "B2" and r["arm"] == "allkept_fa4")
    trial = Convergence(Matrix(stage, lease, protocol))
    code, r95, r97, code70 = ("humaneval", .5), ("ruler4k", .95), ("ruler4k", .97), ("humaneval", .7)
    trial.cell(code, "alloc_length", rematch=True)
    trial.cell(r95, UNIFIED)
    trial.cell(r97, UNIFIED)
    trial.cell(code, UNIFIED, rematch=True)
    trial.cell(code70, UNIFIED)
    dry = spec_for(r95, "calibration_value_tail")
    dry.update(calibration=True, phase_or_layer={"value_tail": True})
    cal = trial.matrix.execute(stage / "calibration", dry)
    proof = read(cal / "calibration_complete.json")
    phase = dict(layer1=True, layer_errors=proof["tail_errors"])
    trial.cell(r95, LAYER, spec_for(r95, LAYER, phase=phase))
    trial.contrast(r95, LAYER, UNIFIED)
    trial.contrast(code, UNIFIED, "alloc_length")
    chosen = UNIFIED
    bar = trial.bar(chosen, he_ref)
    if not bar["ruler_95_bar"] and bar["humaneval_50_bar"] and bar["ruler_97_bar"]:
        row = trial.results[r95, LAYER][0]
        if row["official_score_pct"] >= 78.5 and row["N_per_C"] <= 3.86 and abs(row["physical_skip_pct"] - 95) <= .5:
            for key in (r97, code, code70):
                trial.cell(key, LAYER, spec_for(key, LAYER, phase=phase), rematch=key == code)
            if all(trial.bar(LAYER, he_ref).values()):
                chosen = LAYER

    for key in (r95, r97):
        spec = dict(trial.specs[key, chosen], selector="bvsa_shortlist_2b_selfref", label=SELFREF)
        trial.cell(key, SELFREF, spec)
        trial.contrast(key, SELFREF, chosen)
    use_selfref = all(trial.pairs[key, SELFREF]["official_delta_pp"] >= -1.
                      and abs(trial.pairs[key, SELFREF]["physical_skip_gap_pp"]) <= .5 for key in (r95, r97))
    if use_selfref:
        matrix = trial.matrix
        clients = control(f"get_client_list {matrix.reservation['mps_server_pid']}", matrix.client)
        assert set(map(int, clients.split())) == {matrix.reservation["keeper_pid"]}
        subprocess.run([sys.executable, "-B", "-m", "scripts.gate1_selfref_microbench",
                        str(campaign / "microbench/attempt002")], env=matrix.client, check=True)
        for key in (code, code70):
            spec = dict(trial.specs[key, chosen], selector="bvsa_shortlist_2b_selfref", label=SELFREF)
            trial.cell(key, SELFREF, spec, rematch=key == code)
            trial.contrast(key, SELFREF, chosen)
        if all(trial.bar(SELFREF, he_ref).values()):
            chosen = SELFREF
    for key in (r95, r97, code):
        label = "mass_on_unified"
        spec = dict(trial.specs[key, chosen], selector="exact_mass_b", alpha=0., label=label)
        trial.cell(key, label, spec, rematch=key == code)
        trial.pairs[key, label] = trial.matrix.contrast(trial.results[key, chosen], trial.results[key, label])

    bar = trial.bar(chosen, he_ref)
    he_score = trial.results[code, chosen][0]["official_score_pct"]
    r95_scores = [trial.results[r95, name][0]["official_score_pct"] for name in (UNIFIED, LAYER, SELFREF)]
    status = "advance_1c" if all(bar.values()) else "escalate_1b_v2" if he_score <= 100 * 128 / 164 or max(r95_scores) < 77.5 else "pending_d023_bars"
    selected = [trial.specs[key, chosen] for key in POINTS]
    decision = dict(status=status, winner=chosen, selector=selected[0]["selector"],
                    selected_specs=selected, **bar, selfref_within_margin=use_selfref,
                    allkept_humaneval_N_per_C=he_ref, protocol_sha256=sha(protocol_path))
    write_matrix(stage, trial.results, trial.pairs, decision)
    print(f"D-023 decision {status}", flush=True)
    from experiments.gate1_convergence_report import report

    report(stage, campaign)
    if status == "advance_1c":
        refresh = campaign / "study1c_refresh/attempt001"
        run_refresh_matrix(trial.matrix, decision, trial.results, refresh)
        subprocess.run([sys.executable, "-B", "-m", "experiments.gate1_freeze_matrix", str(campaign)], check=True)
        subprocess.run([sys.executable, "-B", "-m", "experiments.gate1_publish", str(campaign)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("protocol", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    converge(args.campaign.resolve(), args.protocol.resolve())
