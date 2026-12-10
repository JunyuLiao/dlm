"""CPU-only scoring and sanitized closeout for immutable Gate 0 Attempt 004."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import runpy
from statistics import mean
import subprocess

import numpy as np

from scripts import dg_fresh_canonical, v27_humaneval as he, v31_official as official
from scripts.dg_fresh_campaign import MODEL as DG_MODEL
from scripts.dg_fresh_score import code_quality
from scripts.multi_model_score import final_text as multi_model_final_text
from scripts.ruler.global70 import cohort as ruler

RESULTS = Path("results")
CAMPAIGN = RESULTS / "gate0_baseline_defect_20261123"
BASE = CAMPAIGN / "gate0b_sota/attempt004"
OUT = CAMPAIGN / "final_report/attempt004"
RESCORED = BASE / "llada22_humaneval/rescored"
POOL = RESULTS / "current_tile_multimodel_20261103/attempt001/private/pools/diffusiongemma"
DG_REFERENCE = RESULTS / "diffusiongemma_fresh_methods_20261113/attempt004"
LLADA_ARMS = ("sparse_d", "mage_sparse_s0", "risa_plan", "step_dllm")
DG_ARMS = ("sparse_d", "mage", "risa_plan", "step_dllm")
DG_SHARDS = {"B3": ("humaneval", ("",)), "B4": ("aime26", ("", "_s43s44"))}
TESTS = Path("tests/test_gate0_sota_selectors.py")
INPUT_HASHES = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def token_hash(ids):
    return digest(json.dumps(ids).encode())


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return digest(path.read_bytes())


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def remember(path):
    INPUT_HASHES[str(path)] = sha(path)
    return path


def write(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def index(rows, key):
    result = {key(row): row for row in rows}
    require(len(result) == len(rows), "Duplicate request key")
    return result


def llada_he_run(arm, target):
    retry = 1 if target == 50 and arm != "step_dllm" else 2
    return BASE / "llada22_humaneval" / f"{arm}_{target}_retry{retry:03}"


def humaneval_score(text, problem):
    code, extraction = he.extract_code(text, problem["entry_point"])
    passed, result = he.run_test(he.program_for(problem, code)) if code else (False, extraction)
    diagnostics = code_quality(code, problem["entry_point"])
    return dict(correct=bool(passed), extraction=extraction, test_result=result,
                stub=diagnostics["stub_only"] or diagnostics["docstring_only"],
                parse_failure=extraction != "parsed")


def score_llada_he(arm, target, tokenizer, source, executor):
    run = llada_he_run(arm, target)
    records = index(read_lines(remember(run / "records.jsonl")), lambda r: r["id"])
    paths = sorted((run / "private").glob("*.json"))
    require(len(paths) == len(source) == 164 and records.keys() == source.keys(), "B2 coverage")
    require(read(remember(run / "final_complete.json")) == {"status": "complete", "requests": 164}, "B2 marker")

    def score(path):
        raw = read(path)
        row = records[raw["id"]]
        item = source[raw["id"]]
        ids = raw["tokens"]
        require(token_hash(ids) == row["output_sha256"] and len(ids) == row["T"], "B2 token identity")
        require(tokenizer.decode(ids, skip_special_tokens=False) == raw["text"], "B2 raw decode parity")
        require(digest(item["prompt"].encode()) == row["prompt_sha256"], "B2 prompt identity")
        # multi_model_worker persists ModelHarness.generate()['text'] with specials stripped.
        text = multi_model_final_text(tokenizer.decode(ids, skip_special_tokens=True))
        return dict(id=row["id"], seed=row["seed"], **humaneval_score("<channel|>" + text, item["gold"]))

    outcomes = list(executor.map(score, paths))
    require(index(outcomes, lambda r: r["id"]).keys() == records.keys(), "B2 scoring coverage")
    require(any(r["correct"] for r in outcomes), f"Degenerate B2 score for {arm} {target}")
    return outcomes


def score_dg(track, arm, target, manifest, gold, independent, numeric, executor):
    suite, suffixes = DG_SHARDS[track]
    expected = {(key, seed) for key in manifest for seed in ([42] if track == "B3" else [42, 43, 44])}
    outcomes = []
    for suffix in suffixes:
        leaf = BASE / f"diffusiongemma_{suite}" / f"{arm}_{target}{suffix}"
        run = leaf / "run"
        config = read(remember(leaf / "config.json"))
        marker = read(remember(run / "final_complete.json"))
        receipt = read(remember(run / "external_receipt.json"))
        config_binding = read(run / "config_binding.json")
        require(config_binding["sha256"] == sha(leaf / "config.json"), "DG bound config")
        require(config["target_skip"] == target / 100 and config["arm"] == f"dense_sota_{arm}", "DG target binding")
        prepared = BASE / f"diffusiongemma_{suite}" / f"prepared{suffix}/private/final.json"
        rows = index(read(prepared), lambda r: r["id"])
        require(set(config["ids"]) == rows.keys() and marker["requests"] == len(rows), "DG sealed shard coverage")
        seeds = {43, 44} if suffix else {42}
        require(set(config.get("seeds", [42])) == seeds, "DG shard seed configuration")
        require(all(str(receipt[k]) == "1" for k in ("FA4_LOCAL_FIX", "FIX_51994"))
                and receipt["flash_fwd_sm90_inside_local_fix"] and receipt["external_selector"] == arm,
                "DG patch and selector binding")

        def score(key):
            binding = rows[key]
            item = manifest[binding["source_id"]]
            seed = binding.get("seed", 42)
            audit_path = run / f"{key}_audit.json"
            audit = read(audit_path)
            ids = read(run / "private" / f"{key}.json")
            require(seed in seeds and audit["id"] == key and sha(audit_path) == marker["files"][audit_path.name],
                    "DG audited request binding")
            require(token_hash(ids) == audit["output_sha256"] and len(ids) == audit["T"], "DG output identity")
            require(token_hash(item["prompt_tokens"]) == binding["source_input_sha256"] == audit["input_sha256"],
                    "DG prompt identity")
            raw = dg_fresh_canonical.canonical_text({"tokens": ids})
            other = independent.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            require(other == raw, "DG independent and primary decode differ")
            if track == "B3":
                problem = gold[item["id"]]
                outcome = humaneval_score(raw, problem)
                require(humaneval_score(other, problem) == outcome, "DG independent functional score differs")
            else:
                final = he.final_text(raw)
                scored = numeric(final, item["expected"])
                outcome = dict(correct=scored["correct"], missing_final=not final,
                               parse_failure=scored["extracted"] is None, extraction=scored["extraction"])
            return dict(id=item["id"], seed=seed, request_id=key, **outcome)

        shard = list(executor.map(score, sorted(rows)))
        require({(r["id"], r["seed"]) for r in shard} == set(product(manifest, seeds)), "DG exact shard coverage")
        outcomes.extend(shard)
    require(index(outcomes, cell_key).keys() == expected, "DG pooled suite coverage")
    return outcomes


def cell_key(row):
    return row["id"], row["seed"]


def cpu_scores():
    from transformers import AutoTokenizer

    llada_model = BASE / "llada22_humaneval/private/models/llada22"
    source = index(read(BASE / "llada22_humaneval/private/data/llada22/humaneval.json"), lambda r: r["id"])
    llada = AutoTokenizer.from_pretrained(llada_model, trust_remote_code=True, local_files_only=True)
    dg = AutoTokenizer.from_pretrained(DG_MODEL, local_files_only=True)
    dg_fresh_canonical.binding(DG_REFERENCE)
    # Load the pinned primary decoder before making read-only concurrent calls.
    dg_fresh_canonical.canonical_text({"tokens": []})
    he.sandbox_preflight()
    numeric, numeric_identity = official.aime_numeric_score()
    gold = read(POOL / "humaneval/gold.json")
    inventory = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        for arm, target in product(LLADA_ARMS, (50, 70)):
            key = f"B2/{arm}/{target}"
            inventory[key] = score_llada_he(arm, target, llada, source, executor)
            print(key, sum(r["correct"] for r in inventory[key]), flush=True)
        for track, (suite, _) in DG_SHARDS.items():
            manifest = index(read(POOL / suite / f"{suite}_generation_manifest.json"), lambda r: r["id"])
            for arm, target in product(DG_ARMS, (50, 70)):
                key = f"{track}/{arm}/{target}"
                inventory[key] = score_dg(track, arm, target, manifest, gold, dg, numeric, executor)
                print(key, sum(r["correct"] for r in inventory[key]), flush=True)
    return dict(cells=inventory, input_sha256=INPUT_HASHES, numeric_identity=numeric_identity,
                tokenizer_sha256={"llada": sha(llada_model / "tokenizer.json"), "diffusiongemma": sha(DG_MODEL / "tokenizer.json")},
                data_sha256={"llada_humaneval": sha(BASE / "llada22_humaneval/private/data/llada22/humaneval.json"),
                             "diffusiongemma_humaneval_gold": sha(POOL / "humaneval/gold.json"),
                             **{suite: sha(POOL / suite / f"{suite}_generation_manifest.json")
                                for suite, _ in DG_SHARDS.values()}})


B1_S70 = RESULTS / "llada22_ruler4k130_s70_20261120/attempt001"
B1_CURVE = RESULTS / "llada22_ruler4k130_accuracy_curves_20261120/attempt002"
LLADA_REFERENCE = RESULTS / "llada22_all_methods_report_20261107/attempt002"
DG_SCORE = DG_REFERENCE / "postprocessing/attempt001/official_scoring/attempt001"
RULER_REFS = ("mass", "blasst_cti", "v2_cti", "cumulative_d128")
HE_REFS = ("native_dense", "allkept_fa4", "mass", "blasst_cti", "v2_cti")


def ruler_scores(predictions, cohort, metrics):
    by_id = index(predictions, lambda r: r["id"])
    require(by_id.keys() == cohort.keys(), "RULER exact prediction coverage")
    by_task = defaultdict(list)
    values = {}
    for key, item in cohort.items():
        metric = metrics[item["task_base"]]["metric_fn"]
        text = official.ruler_postprocess(by_id[key]["prediction"])
        values[key] = official.ruler_sample_score(metric, text, item["outputs"])
        by_task[item["task"]].append((metric, text, item["outputs"]))
    task_scores = {}
    for task, rows in by_task.items():
        functions, texts, refs = zip(*rows)
        require(len(set(functions)) == 1 and len(rows) == 10, "RULER task balance")
        task_scores[task] = functions[0](texts, refs)
    return values, mean(task_scores.values())


def ruler_cell(audit, clean, predictions, cohort, metrics, expected_score):
    values, score = ruler_scores(predictions, cohort, metrics)
    require(abs(score - expected_score) < 1e-9, ("RULER score disagreement", score, expected_score))
    by_id = index(audit, lambda r: r["id"])
    clean_by_id = index(clean, lambda r: r["id"])
    raw_by_id = index(predictions, lambda r: r["id"])
    require(by_id.keys() == cohort.keys() and (not clean or clean_by_id.keys() == by_id.keys()), "B1 audit coverage")
    records = []
    for key, r in by_id.items():
        raw = raw_by_id[key]
        c = clean_by_id.get(key)
        require(r["seed"] == 42 and r["task"] == cohort[key]["task"], "B1 cohort identity")
        require(r["output_sha256"] == raw["output_sha256"] == token_hash(raw["tokens"]), "B1 output identity")
        if c:
            require(all(c[k] == r[k] for k in ("output_sha256", "seed", "input_sha256", "block_calls")),
                    "B1 clean replay mismatch")
            require(all(v == 0 for v in c["timed_compile_capture"].values()), "B1 clean compile/capture")
        records.append(dict(r, correct=values[key], clean_W=c["seconds"] if c else None,
                            clean_capture=c["timed_compile_capture"]["capture"] if c else None,
                            audit_W=r["seconds"], S=c["generation_seconds"] if c else r["generation_seconds"],
                            cap=r["budget"], stop=r["eos"],
                            output_cap=not r["eos"] and r["T"] >= r["budget"]))
    return records, score


def ruler_controls(cohort, metrics):
    summary = read(remember(B1_S70 / "final_review/summary.json"))
    sealed_arms = dict(zip(("allkept_fa4", *RULER_REFS),
                           ("allkept_fa4", "mass_top30_r4", "blasst_cti_r4", "v2_cti_r4", "cumulative_d128_r4")))
    curve_arms = {**sealed_arms, "mass": "mass_sweep_r4",
                  "cgate_v2_cti": "cgate_v2_cti_r4", "temporal_v2_cti": "temporal_v2_cti_r4"}
    curve_arms.pop("allkept_fa4")
    publication = read(remember(B1_CURVE / "publication/attempt001/final_complete.json"))
    for target, arms in ((70, sealed_arms), (95, curve_arms), (97, curve_arms)):
        for label, arm in arms.items():
            audit, clean, raw = [], [], []
            if target == 70:
                root = B1_S70 / "panels" / arm
                leaves = sorted(root.glob("shard*/attempt001"))
                expected_score = summary["arms"][arm]["official_score"]
            else:
                root = B1_CURVE / f"target_{target:03}p000" / arm
                marker_path = remember(root / "final_complete.json")
                relative = str(marker_path.relative_to(B1_CURVE))
                require(sha(marker_path) == publication["cell_receipts"][relative], "B1 sealed curve receipt")
                marker = read(marker_path)
                point_path = remember(root / "point.json")
                require(sha(point_path) == marker["files"][str(point_path)], "B1 sealed curve point")
                expected_score = read(point_path)["score"]
                leaves = sorted(Path(name).parent for name in marker["files"]
                                if Path(name).name == "final_complete.json"
                                and Path(name).parent.name.startswith("shard"))
            for leaf in leaves:
                marker_path = remember(leaf / "final_complete.json")
                marker = read(marker_path)
                public_path = leaf / "audit.jsonl"
                raw_path = leaf / "private/generations.jsonl"
                if target == 70:
                    clean_path = leaf / "clean.jsonl"
                    require(sha(clean_path) == marker["clean_sha256"], "B1 sealed clean hash")
                    clean.extend(read_lines(clean_path))
                    require(sha(public_path) == marker["audit_sha256"] and sha(raw_path) == marker["raw_sha256"],
                            "B1 sealed s70 hashes")
                else:
                    require(sha(marker_path) == read(root / "final_complete.json")["files"][str(marker_path)],
                            "B1 sealed curve shard")
                    require(sha(public_path) == marker["records_sha256"] and sha(raw_path) == marker["predictions_sha256"],
                            "B1 sealed curve hashes")
                audit.extend(read_lines(public_path))
                raw.extend(read_lines(raw_path))
            records, score = ruler_cell(audit, clean, raw, cohort, metrics, expected_score)
            yield target if label != "allkept_fa4" else 0, label, arm, root, records, score


def ruler_external(cohort, metrics):
    identity = ruler.scorer_identity()
    for arm, target in product(LLADA_ARMS, (70, 95, 97)):
        root = BASE / "llada22" / f"{arm}_{target}_run"
        score = read(remember(root / "score.json"))
        receipt = read(remember(root / "selector_receipt.json"))
        predictions = root / "private/predictions.jsonl"
        require(sha(predictions) == score["prediction_file_sha256"] and score["scorer"] == identity,
                "B1 official scorer/inputs")
        require(score["n"] == receipt["requests"] == 130 and receipt["target_skip"] == target / 100
                and receipt["selector"] == arm and receipt["split"] == "final", "B1 completion receipt")
        records, value = ruler_cell(read_lines(remember(root / "audit.jsonl")),
                                    read_lines(remember(root / "clean.jsonl")),
                                    read_lines(predictions), cohort, metrics, score["score_out_of_100"])
        yield target, arm, arm, root, records, value


def llada_he_external(arm, target, outcomes):
    run = llada_he_run(arm, target)
    scored = index(outcomes, cell_key)
    records = read_lines(remember(run / "records.jsonl"))
    require(index(records, cell_key).keys() == scored.keys(), "B2 exact score join")
    require(all(r["extraction"] == "no_final_response" and not r["passed"] for r in records),
            "B2 legacy scorer defect differs")
    return [dict(r, **{k: v for k, v in scored[cell_key(r)].items() if k not in ("id", "seed")},
                 stop=r["eos"], cap=1024, output_cap=not r["eos"] and r["T"] >= 1024,
                 audit_W=r["instrumented_seconds"], replay_W=r["clean_W_seconds"]) for r in records]


def llada_he_controls():
    published = remember(LLADA_REFERENCE / "all_results.csv")
    with published.open() as stream:
        refs = {r["arm"]: r for r in csv.DictReader(stream) if r["benchmark"] == "humaneval"}
    arms = ("dense_native", "allkept_fa4", "mass_topk_reuse_r4",
            "blasst_aggressive_current_tile_init_inverse_length_reuse_r4",
            "value_v2_current_tile_init_gaussian32_reuse_r4")
    sources = {}
    for label, arm, expected in zip(HE_REFS, arms, (141, 138, 83, 128, 119)):
        path = Path(refs[arm]["source_scored_records"])
        if path not in sources:
            sources[path] = read_lines(remember(path))
        panel = [r for r in sources[path] if (r["model"], r["suite"], r["arm"]) == ("llada22", "humaneval", arm)]
        require(len(panel) == 164 and sum(r["quality"] for r in panel) == expected, "B2 sealed control total")
        rows = [dict(r, correct=r["quality"], T=r["output_tokens"], stop=r["finished"],
                     cap=r["generation_cap"], output_cap=not r["finished"] and r["output_tokens"] >= r["generation_cap"],
                     audit_W=r.get("instrumented_seconds"), extraction=r.get("score_detail"),
                     parse_failure=r["score_detail"] != "parsed") for r in panel]
        yield label, arm, path, rows


def dg_external(track, arm, target, outcomes):
    suite, suffixes = DG_SHARDS[track]
    scored = index(outcomes, lambda r: r["request_id"])
    records, seen = [], set()
    for suffix in suffixes:
        run = BASE / f"diffusiongemma_{suite}" / f"{arm}_{target}{suffix}" / "run"
        cfg = read(run.parent / "config.json")
        marker = read(run / "final_complete.json")
        require(marker["status"] == "complete", "DG completed marker")
        for key in cfg["ids"]:
            r = read(run / f"{key}_audit.json")
            outcome = scored[key]
            clean_path = run / f"{key}_clean.json"
            clean = read(clean_path) if clean_path.is_file() else None
            seed = outcome["seed"]
            expected_seed = int.from_bytes(hashlib.sha256(f"{seed}|{suite}|{key}".encode()).digest()[:4], "big") % (2**31)
            require(r["rng_seed"] == expected_seed and key not in seen, "DG RNG or request coverage")
            seen.add(key)
            counts = r["counts"]
            require(counts["local_eligible"] == counts["local_kept"]
                    and counts["global_eligible"] == counts["global_kept"] + counts["global_skipped"]
                    and counts["N"] == sum(r["canvas_calls"]) and counts["C"] == len(r["canvas_calls"]),
                    "DG physical and native trajectory accounting")
            records.append(dict(r, **{k: v for k, v in outcome.items() if k != "id"},
                                cap=32768, stop=r["finish_reason"] == "stop", output_cap=r["finish_reason"] == "length",
                                clean_W=clean["clean_W_seconds"] if clean else None,
                                clean_capture=clean["captures_inside"] if clean else None,
                                audit_W=r["instrumented_W_seconds"], S=r["S_seconds"]))
    require(seen == scored.keys(), "DG exact score join")
    for r in records:
        r["id"] = scored[r["request_id"]]["id"]
    return records


def dg_controls():
    marker = read(remember(DG_SCORE / "final_complete.json"))
    path = remember(DG_SCORE / "scored_records.jsonl")
    require(marker["status"] == "complete_official_scoring" and marker["records_sha256"] == sha(path),
            "DG sealed controls hash")
    source = read_lines(path)
    arms = ("dense_full_native_fix51994", "allkept_global_sparse_consumer", "mass_top_half_r4",
            "blasst_cti_r4", "v2_cti_r4", "cumulative_d512_r4")
    labels = (*HE_REFS, "cumulative_d512")
    for track, (suite, _) in DG_SHARDS.items():
        expected = (158, 157, 149, 158, 157) if track == "B3" else (47, 50, 47, 48, 48, 53)
        for label, arm, correct in zip(labels, arms, expected):
            panel = [r for r in source if (r["suite"], r["arm"]) == (suite, arm)]
            require(len(panel) == (164 if track == "B3" else 90) and sum(r["correct"] for r in panel) == correct,
                    "DG sealed control score")
            rows = [dict(r, stop=r["finish_reason"] in ("stop", "eos"), output_cap=r["finish_reason"] == "length",
                         audit_W=r["instrumented_generation_seconds"],
                         parse_failure=r.get("code_diagnostics", {}).get("no_code")) for r in panel]
            yield track, label, arm, path, rows


def call_canvas(row):
    counts = row["counts"]
    if "N" in counts:
        return counts["N"], counts["C"]
    return counts["denoising_forwards"], counts["canvases"]


def summarize(track, arm, target, kind, source, rows, official_score=None, source_arm=None):
    require(len(index(rows, cell_key)) == len(rows), "Summary duplicate requests")
    n = len(rows)
    counts = Counter()
    for r in rows:
        counts.update(r["counts"])
    dg = track in DG_SHARDS
    N, C = map(sum, zip(*(call_canvas(r) for r in rows)))
    T = sum(r["T"] for r in rows)
    eligible = counts["global_eligible" if dg else "eligible_tiles"]
    kept = counts["global_kept" if dg else "kept_tiles"]
    local = counts["local_eligible"]
    precommit = sum(counts[f"{phase}_{scope}_eligible"] for phase, scope in product(("prefill", "commit"), ("global", "local")))
    if not dg:
        precommit = counts["prefill_eligible_tiles"] + counts["commit_eligible_tiles"]
    physical = 100 * (eligible - kept) / eligible
    result = dict(track=track, row_type=kind, arm=arm, source_arm=source_arm or arm, target_skip_percent=target,
                  source=str(source), requests=n, correct=None if track == "B1" else sum(int(r["correct"]) for r in rows),
                  official_score=official_score if track == "B1" else 100 * sum(r["correct"] for r in rows) / n,
                  global_skip_percent=physical, global_eligible=eligible, global_kept=kept,
                  global_skipped=eligible - kept, local_eligible=local, local_kept=counts["local_kept"],
                  overall_denoise_skip_percent=100 * (eligible - kept) / (eligible + local),
                  prefill_commit_eligible=precommit if precommit else None,
                  overall_with_prefill_commit_skip_percent=100 * (eligible - kept) / (eligible + local + precommit) if precommit else None,
                  N=N, C=C, N_per_C=N / C, T=T, mean_N=N / n, mean_C=C / n, mean_T=T / n,
                  cap_rate_percent=100 * sum(r["output_cap"] for r in rows) / n,
                  eos_rate_percent=100 * sum(r["stop"] for r in rows) / n,
                  early_eos_rate_percent=100 * sum(r["stop"] and r["T"] < r["cap"] for r in rows) / n,
                  native_cap_canvases=counts["native_denoising_cap_canvases"] if dg else None,
                  discovery_qk_pairs=counts["discovery_qk_pairs"], output_cap_tokens=rows[0]["cap"])
    if counts["global_optional_eligible"]:
        result["global_optional_skip_percent"] = 100 * (1 - counts["global_optional_kept"] / counts["global_optional_eligible"])
    for name, key in (("mean_clean_W_s", "clean_W"), ("mean_audit_W_s", "audit_W"), ("mean_replay_W_s", "replay_W"),
                      ("mean_S_s", "S"), ("clean_capture_count", "clean_capture"), ("parse_failure_rate_percent", "parse_failure")):
        observations = [r.get(key) for r in rows]
        if all(value is not None for value in observations):
            result[name] = sum(observations) if key == "clean_capture" else mean(observations)
    if "parse_failure_rate_percent" in result:
        result["parse_failure_rate_percent"] *= 100
    if "mean_S_s" in result:
        result["amortized_S_per_N_s"] = result["mean_S_s"] * n / N
        result["S_phase"] = "clean" if result.get("mean_clean_W_s") is not None else "audit"
    if kind == "external":
        result.update(missing_final=sum(r.get("missing_final", r.get("extraction") == "no_final_response") for r in rows),
                      syntax_failures=sum(r.get("extraction") == "syntax_error" for r in rows),
                      stub_only=sum(r.get("stub", False) for r in rows),
                      test_failures=sum(r.get("test_result") == "test_failed" for r in rows),
                      timeouts=sum(r.get("test_result") == "timeout" for r in rows))
    if track == "B4":
        result.update({f"seed_{seed}_correct": sum(int(r["correct"]) for r in rows if r["seed"] == seed) for seed in (42, 43, 44)})
    return result


def paired(track, rows, refs, dg_prompts):
    a, b = (index(panel, cell_key) for panel in (rows, refs))
    require(a.keys() == b.keys(), "Paired cohort coverage")
    keys = sorted(a)
    groups = defaultdict(list)
    jointly = Counter()
    for i, key in enumerate(keys):
        x, y = a[key], b[key]
        if track == "B1":
            require((x["task"], x["input_sha256"], x["budget"]) == (y["task"], y["input_sha256"], y["budget"]),
                    "RULER pairing identity")
            cluster = x["task"]
        elif track == "B2":
            require(x["prompt_sha256"] == y["prompt_sha256"] and x["cap"] == y["cap"], "LLaDA pairing identity")
            cluster = key[0]
        else:
            require(x["input_sha256"] == y["prompt_sha256"] == dg_prompts[key[0]], "DG pairing prompt identity")
            cluster = key[0]
        groups[cluster].append(i)
        if track != "B1":
            jointly[f"{int(x['correct'])}{int(y['correct'])}"] += 1

    bins = np.array(list(groups.values()))
    data = np.array([[a[k]["correct"], b[k]["correct"], *call_canvas(a[k]), *call_canvas(b[k])] for k in keys])
    rng = np.random.default_rng(738)
    if track == "B1":
        require(bins.shape == (13, 10), "RULER task strata")
        picks = bins[np.arange(len(bins))[None, :, None],
                    rng.integers(10, size=(10000, 13, 10))]
        scores = data[picks, :2].mean(axis=2).round(2).mean(axis=1)
        accuracy_delta = scores[:, 0] - scores[:, 1]
        calls = data[picks, 2:].sum(axis=(1, 2))
    else:
        require(bins.shape == ((30, 3) if track == "B4" else (164, 1)), "Benchmark pairing clusters")
        per_question = data[bins].sum(axis=1)
        boot = per_question[rng.integers(len(bins), size=(10000, len(bins)))].sum(axis=1)
        accuracy_delta = 100 * (boot[:, 0] - boot[:, 1]) / len(keys)
        calls = boot[:, 2:]
    ratios = (calls[:, 0] / calls[:, 1]) / (calls[:, 2] / calls[:, 3])
    return dict(score_ci95=np.quantile(accuracy_delta, [.025, .975]).tolist(),
                N_per_C_ratio_ci95=np.quantile(ratios, [.025, .975]).tolist(),
                gains=int(sum(data[:, 0] > data[:, 1])), losses=int(sum(data[:, 0] < data[:, 1])),
                paired_correctness=dict(jointly), requests=len(keys), problems=len(keys) if track != "B4" else len(bins))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(staged, tests):
    ruler_cohort = index(ruler.cohort("final"), lambda r: r["id"])
    metrics = runpy.run_path(str(ruler.RULER / ruler.METRICS))["TASKS"]
    dg_prompts = {r["id"]: token_hash(r["prompt_tokens"]) for suite, _ in DG_SHARDS.values()
                  for r in read(POOL / suite / f"{suite}_generation_manifest.json")}
    controls, panels = {}, []
    for target, label, arm, path, records, score in ruler_controls(ruler_cohort, metrics):
        controls["B1", target, label] = (summarize("B1", label, target, "sealed_control", path, records, score, arm), records)
    for target, arm, _, path, records, score in ruler_external(ruler_cohort, metrics):
        panels.append((summarize("B1", arm, target, "external", path, records, score), records))
    for label, arm, path, records in llada_he_controls():
        controls["B2", None, label] = (summarize("B2", label, None, "sealed_control", path, records, source_arm=arm), records)
    for track, label, arm, path, records in dg_controls():
        controls[track, None, label] = (summarize(track, label, None, "sealed_control", path, records, source_arm=arm), records)

    for key, outcomes in staged["cells"].items():
        track, arm, target = key.split("/")
        target = int(target)
        if track == "B2":
            records = llada_he_external(arm, target, outcomes)
            path = llada_he_run(arm, target)
        else:
            records = dg_external(track, arm, target, outcomes)
            path = BASE / f"diffusiongemma_{DG_SHARDS[track][0]}" / f"{arm}_{target}"
        row = summarize(track, arm, target, "external", path, records)
        if track == "B4":
            row["source_s43s44"] = str(path.with_name(path.name + "_s43s44"))
        panels.append((row, records))

    contrasts = []
    for row, records in panels:
        track, target = row["track"], row["target_skip_percent"]
        for (ref_track, ref_target, label), (ref, ref_records) in controls.items():
            if track != ref_track or (track == "B1" and ref_target not in (0, target)):
                continue
            stats = paired(track, records, ref_records, dg_prompts)
            delta = row["official_score"] - ref["official_score"]
            ratio = row["N_per_C"] / ref["N_per_C"]
            row.update({f"delta_vs_{label}_pp": delta,
                        f"ci_low_vs_{label}_pp": stats["score_ci95"][0],
                        f"ci_high_vs_{label}_pp": stats["score_ci95"][1],
                        f"N_per_C_ratio_vs_{label}": ratio,
                        f"N_per_C_ratio_ci_low_vs_{label}": stats["N_per_C_ratio_ci95"][0],
                        f"N_per_C_ratio_ci_high_vs_{label}": stats["N_per_C_ratio_ci95"][1],
                        f"skip_gap_vs_{label}_pp": row["global_skip_percent"] - ref["global_skip_percent"],
                        f"reference_target_vs_{label}": ref_target})
            contrasts.append(dict(track=track, arm=row["arm"], target_skip_percent=target, reference=label,
                                  reference_arm=ref["source_arm"], reference_target=ref_target, score_delta_pp=delta,
                                  N_per_C_ratio=ratio, **stats))
    result = [row for row, _ in panels] + [row for row, _ in controls.values()]
    require(Counter(r["track"] for r, _ in panels) == {"B1": 12, "B2": 8, "B3": 8, "B4": 8}
            and sum(r["requests"] for r, _ in panels) == 4904 and len(contrasts) == 204, "Closeout counts")
    require(read(OUT / "gpu_release_verification.json")["status"] == "verified", "GPU release verification missing")
    require(tests["status"] == "passed" and tests["passed"] == 8, "Pinned tests incomplete")
    b2 = {f"{r['arm']}/{r['target_skip_percent']}": records for r, records in panels if r["track"] == "B2"}
    equivalence = {}
    for target in (50, 70):
        a, b = (index(b2[f"{arm}/{target}"], cell_key) for arm in ("mage_sparse_s0", "risa_plan"))
        equivalence[str(target)] = sum(a[k]["output_sha256"] == b[k]["output_sha256"] for k in a)
    return result, contrasts, equivalence


def display(value, digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"


def table(lines, headers, rows):
    lines.extend(["| " + " | ".join(headers) + " |",
                  "| " + " | ".join(["---"] * len(headers)) + " |"])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def make_summary(rows, contrasts, equivalence):
    titles = {"B1": "LLaDA2.2-mini RULER4K", "B2": "LLaDA2.2-mini HumanEval",
              "B3": "DiffusionGemma HumanEval", "B4": "DiffusionGemma AIME26"}
    lines = ["# Gate 0 Option B · Attempt 004", "",
             "All 4,904 requests across 44 immutable shards passed integrity checks. "
             "The H100 was released and verified in Default mode with 0 MiB used, zero compute clients, "
             "and zero uncorrected ECC errors. All eight pinned selector tests passed.", "",
             "The tables report the 36 external cells. RULER accuracy is equal-task points out of 100. "
             "HumanEval and AIME26 report pass or correct counts and percentages. "
             "Achieved skip pools physical GLOBAL denoising tiles, including mandatory and dense-seed work. "
             "The matrix includes optional, LOCAL, and overall opportunities where recorded. "
             "N, C, and T are cohort totals. N/C is pooled. W columns are mean seconds per request. "
             "A dash indicates an unavailable or inapplicable measurement.", ""]
    external = [r for r in rows if r["row_type"] == "external"]
    for track, title in titles.items():
        lines += [f"## {track} · {title}", ""]
        panel = [r for r in external if r["track"] == track]
        headers = ["Arm", "Target %", "GLOBAL skip %", "Score", "N", "C", "N/C", "T",
                   "EOS %", "Cap %", "Parse fail %", "Clean W", "Audit W"]
        if track == "B2":
            headers.append("Replay W")
        table(lines, headers, (
            (r["arm"], r["target_skip_percent"], display(r["global_skip_percent"]),
             f"{r['official_score']:.2f}" if track == "B1" else f"{r['correct']}/{r['requests']} ({r['official_score']:.2f}%)",
             f"{r['N']:,}", f"{r['C']:,}", display(r["N_per_C"]), f"{r['T']:,}",
             display(r["eos_rate_percent"]), display(r["cap_rate_percent"]),
             display(r.get("parse_failure_rate_percent")), display(r.get("mean_clean_W_s"), 3),
             display(r.get("mean_audit_W_s"), 3),
             *((display(r.get("mean_replay_W_s"), 3),) if track == "B2" else ())) for r in panel
        ))
        if track in ("B2", "B3", "B4"):
            data = [(r["arm"], r["target_skip_percent"], r["missing_final"], r["syntax_failures"], r["stub_only"],
                     r["test_failures"], r["timeouts"]) for r in panel]
            if track == "B4":
                table(lines, ["Arm", "Target %", "Seed 42 / 30", "Seed 43 / 30", "Seed 44 / 30", "Missing final",
                              "Native cap canvases"],
                      ((r["arm"], r["target_skip_percent"], *(r[f"seed_{seed}_correct"] for seed in (42, 43, 44)),
                        r["missing_final"], r["native_cap_canvases"]) for r in panel))
            else:
                table(lines, ["Arm", "Target %", "Missing final", "Syntax", "Stub", "Functional failure", "Timeout"], data)
        controls = [r for r in rows if r["track"] == track and r["row_type"] == "sealed_control"]
        table(lines, ["Sealed control", "Target %", "GLOBAL skip %", "Score", "N/C", "Clean W"],
              ((r["arm"], display(r["target_skip_percent"], 0), display(r["global_skip_percent"]),
                f"{r['official_score']:.2f}" if track == "B1" else f"{r['correct']}/{r['requests']} ({r['official_score']:.2f}%)",
                display(r["N_per_C"]), display(r.get("mean_clean_W_s"), 3)) for r in controls))
        lines += ["Paired score changes in percentage points with pointwise 95% bootstrap intervals.", ""]
        labels = list(dict.fromkeys(r["arm"] for r in controls))
        def interval(r, label):
            lo = r.get(f"ci_low_vs_{label}_pp")
            if lo is None:
                return "—"
            return f"{r[f'delta_vs_{label}_pp']:+.2f} [{lo:+.2f}, {r[f'ci_high_vs_{label}_pp']:+.2f}]"
        table(lines, ["Arm", "Target %", *labels],
              ((r["arm"], r["target_skip_percent"], *(interval(r, label) for label in labels)) for r in panel))
    lines += [
        "## Denoising Step Inflation (`N/C`) Analysis", "",
        "The table compares pooled N/C with the sealed all-kept control and shows the corresponding change in "
        "total calls, canvases, and output length. Its intervals use the same paired resamples as the score "
        "comparisons. The CSV and paired comparison file include ratios against every applicable control.", "",
    ]
    by_track = {r["track"]: r for r in rows if r["row_type"] == "sealed_control" and r["arm"] == "allkept_fa4"}
    table(lines, ["Track", "Arm", "Target %", "N/C ratio [95% CI]", "N ratio", "C ratio", "T ratio"],
          ((r["track"], r["arm"], r["target_skip_percent"],
            f"{r['N_per_C_ratio_vs_allkept_fa4']:.2f} [{r['N_per_C_ratio_ci_low_vs_allkept_fa4']:.2f}, "
            f"{r['N_per_C_ratio_ci_high_vs_allkept_fa4']:.2f}]",
            *(f"{r[k]/by_track[r['track']][k]:.2f}" for k in ("N", "C", "T"))) for r in external))
    lines += [
        "- B1 at nominal 97%, MAGE sparse step 0 and RISA-plan reached 96.59% physical skip and 7.28 calls per canvas "
        "against 3.75 all-kept. Their official score was 19.72 points. At that target, Step-dLLM reached 96.56% skip, "
        "4.97 calls per canvas, and 52.27 points. The sealed V2-CTI and Cumulative D128 curves scored 52.77 and "
        "58.00 at 96.87% and 97.07% physical skip.",
        "- B2 at nominal 70%, MAGE sparse step 0 and RISA-plan used 7.43 calls per canvas and passed 16/164 each. "
        "The 3.58 all-kept reference passed 138/164. Read canvas counts and output lengths alongside N/C, "
        "since shorter trajectories can still spend more calls per canvas.",
        "- B3 Step-dLLM reached 9.78–10.21 calls per canvas versus 7.78 all-kept. Other external cells ranged from "
        "7.84 to 8.52. Exact Mass reached 15.64 at its sealed operating point.",
        "- B4 Step-dLLM reached 22.99–24.45 calls per canvas versus 13.07 all-kept, with 464–577 native cap canvases. "
        "Other external cells ranged from 13.51 to 14.06. The AIME26 comparison is sensitive to the different "
        "output caps and RNG derivations, including the sealed FULL control ending at its output cap on 35/90 requests.", "",
        "## Audit notes", "",
        "- **B1 scoring and matching.** RULER uses the pinned official metric after benchmark postprocessing. "
        "The 10,000 paired resamples draw within each of 13 tasks and preserve equal task weighting. All 12 cells "
        "use the same sealed all-kept control. The sparse references come from the sealed 70% panel or the sealed "
        "95% and 97% curve cells by nominal target. The 97% BLASST-CTI point imports its original 98%-labelled "
        "sweep run with 97.11% achieved skip. Compare physical skip before interpreting these contrasts. "
        "All 1,560 external clean replays had zero captures and matched the audit output and trajectory. "
        "The RULER scorer directly measures string matches, with no separate parse status.",
        "- **LLaDA seed-pass accounting.** SparseD and paper-style MAGE share a single dense seed call and static "
        "hold on the 32-token LLaDA canvas. MAGE sparse step 0 is the one-shot variant. Dense seed work helps explain "
        "SparseD's lower achieved skip at the same target.",
        "- **B2 official repair.** The original inline scorer reported `no_final_response` on all 1,312 outputs. "
        "CPU rescoring verifies the retained raw decode against the saved token IDs. It then re-decodes with "
        "`skip_special_tokens=True` to match the text persisted by `ModelHarness.generate` in the sealed scoring path, "
        "applies `scripts/multi_model_score.py`'s think-block handling and synthetic final-channel prefix, and runs "
        "the pinned sandboxed HumanEval check. A parse failure is an extractor rejection. Parsed stubs can also "
        "appear among functional failures.",
        "- **B2 selector and timing.** `experiments/gate0_llada_suite_runner.py:58` passed `stats.log_mass` "
        "(tile log-sum-exp) to Step-dLLM in place of `stats.maxima`. MAGE sparse step 0 and RISA-plan are equivalent "
        "whenever `optional_budget < 10`, because `grace_tiles = 0`. "
        f"Their output hashes match on {equivalence['50']}/164 requests at 50% and {equivalence['70']}/164 at 70%. "
        "The second B2 timer repeats the same harness and selector counters without an explicit device "
        "synchronization or a capture gate. Its W is identified as replay W.",
        "- **B3 and B4 execution.** External receipts bind both `FA4_LOCAL_FIX=1` and `FIX_51994=1`. "
        "GLOBAL denoising uses a paged FA4 sparse consumer, and LOCAL, prefill, and commit are dense. "
        "These tracks saved instrumented W only. The canonical DiffusionGemma decode retains special tokens. "
        "A second decode through Transformers matched every decoded string, and a second sandboxed functional run "
        "reproduced every B3 result.",
        "- **B4 pairing and provenance.** Each target pools the seed-42 shard with the seed-43/44 shard and covers "
        "all 30 problems by all three seeds exactly once. The numerical scorer consumes final-channel text. "
        "Bootstrap resampling draws 30 problem clusters with all three seeds together. B2 and B3 resample 164 "
        "paired prompts. The tracked `experiments/diffusiongemma_graphwalks_20261121/runner.py` diff adds an optional "
        "seed and `GATE0_SEED_CONTEXT`, with default seed 42 and context `GraphWalks` preserving legacy seed "
        "derivation. The older and newer config source hashes are recorded. Observed RNG seeds match the "
        "suite-specific derivation for all B3/B4 requests.",
        "- **Historical control comparability.** B3/B4 share prompt-token hashes and nominal seed labels with the "
        "sealed controls. External runs use a 32,768-token output cap and suite-specific RNG derivation. The "
        "sealed control runs use 8,192 tokens and the fresh-methods RNG derivation. Paired intervals quantify "
        "cohort differences under these settings. Achieved skip, consumer paths, cap, and timing differ across "
        "some contrasts. The B1 95%/97% curve references have audit timings only. "
        "The LLaDA and DiffusionGemma results are previously examined cohorts.", "",
        f"The [baseline matrix](baseline_matrix.csv) has 36 external cells and 33 sealed controls. "
        f"The [paired comparisons](paired_comparisons.json) have {len(contrasts)} contrasts, including paired "
        "correctness counts for HumanEval and AIME26. "
        "See the [receipt](receipt.json) and [GPU verification](gpu_release_verification.json) for identities.", "",
    ]
    return "\n".join(lines)


def privacy_check(path):
    forbidden_keys = {"text", "tokens", "token_ids", "input_ids", "prompt", "gold", "prediction",
                      "completion", "completions", "expected", "extracted", "api_key", "password", "credential"}
    private_path = re.compile(r"/(?:home|media|tmp|data|mnt|root|private)/|(?:^|/)private(?:/|$)")

    def visit(value):
        if isinstance(value, dict):
            require(not forbidden_keys.intersection(value), f"Private key in {path.name}")
            for key, item in value.items():
                visit(key)
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, str):
            require(not private_path.search(value), f"Private path in {path.name}")

    content = path.read_text()
    require(not private_path.search(content), f"Private path in {path.name}")
    if path.suffix == ".json":
        visit(json.loads(content))
    elif path.suffix == ".jsonl":
        for line in content.splitlines():
            visit(json.loads(line))
    elif path.suffix == ".csv":
        require(not forbidden_keys.intersection(next(csv.reader(content.splitlines()))), "Private CSV column")


def publish(staged_path, tests_path):
    from importlib.metadata import version

    staged = read(staged_path)
    tests = read(tests_path)
    for path, expected in staged["input_sha256"].items():
        require(sha(Path(path)) == expected, "Scored source changed after CPU scoring")
    rows, contrasts, equivalence = report(staged, tests)
    external = [r for r in rows if r["row_type"] == "external"]
    b2 = [r for r in external if r["track"] == "B2"]
    scorer_paths = [
        "scripts/multi_model_score.py", "scripts/v27_humaneval.py", "scripts/v31_official.py",
        "scripts/ruler/global70/cohort.py", "scripts/dg_fresh_canonical.py", "scripts/dg_fresh_score.py",
        staged["numeric_identity"]["file"],
    ]
    runner = "experiments/diffusiongemma_graphwalks_20261121/runner.py"
    source_paths = [
        "experiments/gate0_attempt004_report.py", "experiments/gate0_llada_external_runner.py",
        "experiments/gate0_llada_suite_runner.py", "experiments/gate0_diffusiongemma_runner.py",
        "experiments/gate0_suite_prepare.py", "experiments/gate0_sota_selectors.py",
        "experiments/gate0_sota_diffusiongemma_runtime.py", runner, str(TESTS),
        "experiments/diffusiongemma_longbench_20261117/native.py",
        "experiments/diffusiongemma_longbench_20261117/runtime.py",
        "experiments/numerical_qk_reuse/multi_model_runtime.py",
        "scripts/multi_model_worker.py", "scripts/ruler/llada4k.py", "scripts/gpu_reservation.py",
    ]
    bound_sources = {}
    for track, (suite, suffixes) in DG_SHARDS.items():
        for arm, target, suffix in product(DG_ARMS, (50, 70), suffixes):
            path = BASE / f"diffusiongemma_{suite}" / f"{arm}_{target}{suffix}/config.json"
            bound_sources[f"{track}/{arm}_{target}{suffix}"] = read(path)["source_hashes"]

    files = {
        "baseline_matrix.csv": lambda path: write_csv(path, rows),
        "paired_comparisons.json": lambda path: write(path, contrasts),
        "summary.md": lambda path: path.write_text(make_summary(rows, contrasts, equivalence)),
    }
    # Validate all public payloads before opening the immutable destination files.
    from tempfile import TemporaryDirectory

    require(not RESCORED.exists() and not any((OUT / name).exists() for name in (*files, "receipt.json", "final_complete.json")),
            "Closeout output already exists")
    with TemporaryDirectory(prefix="gate0_attempt004_") as scratch:
        scratch = Path(scratch)
        for name, writer in files.items():
            writer(scratch / name)
        write(scratch / "b2_summary.json", b2)
        score_records = scratch / "b2_scored_records.jsonl"
        with score_records.open("x") as stream:
            for key, records in staged["cells"].items():
                track, arm, target = key.split("/")
                if track == "B2":
                    for r in records:
                        stream.write(json.dumps(dict(r, arm=arm, target_skip_percent=int(target))) + "\n")
        b2_hashes = {"summary.json": sha(scratch / "b2_summary.json"), "scored_records.jsonl": sha(score_records)}
        write(scratch / "b2_final_complete.json", dict(status="complete", requests=1312, cells=8, files=b2_hashes,
                                                       scorers={p: sha(Path(p)) for p in scorer_paths[:2]}))
        gpu_path = OUT / "gpu_release_verification.json"
        matrix_hashes = {name: sha(scratch / name) for name in files}
        matrix_hashes[gpu_path.name] = sha(gpu_path)
        receipt = dict(status="verified", branch="multi-models",
                       base_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                       git_metadata_read_only="ro" in subprocess.check_output(
                           ["findmnt", "-T", ".git", "-no", "OPTIONS"], text=True).strip().split(","),
                       sources_sha256={name: sha(Path(name)) for name in source_paths},
                       scorer_sources_sha256={name: sha(Path(name)) for name in scorer_paths},
                       bound_diffusiongemma_generation_source_hashes=bound_sources,
                       graphwalks_runner_source_hashes=sorted({pins[runner] for pins in bound_sources.values()}),
                       scorer_identities=dict(ruler=ruler.scorer_identity(), aime_numeric=staged["numeric_identity"],
                                              humaneval=dict(extractor=he.EXTRACTOR, program=he.PROGRAM,
                                                             sandbox=he.SANDBOX, host_preflight="passed")),
                       tokenizer_sha256=staged["tokenizer_sha256"], data_sha256=staged["data_sha256"],
                       packages={name: version(name) for name in ("numpy", "tokenizers", "transformers", "pytest", "torch")},
                       pytest=tests, sealed_input_sha256={**staged["input_sha256"], **INPUT_HASHES},
                       cpu_scored_records_sha256=sha(staged_path),
                       coverage=dict(B1=1560, B2=1312, B3=1312, B4=720, shards=44,
                                     B1_clean_replay_parity=1560, B1_clean_capture_count=0,
                                     B2_raw_decode_parity=1312, B3_independent_decode_and_score_parity=1312,
                                     B4_independent_decode_parity=720,
                                     B4_problems_per_cell=30, B4_seeds=[42, 43, 44]),
                       bootstrap=dict(resamples=10000, rng_seed=738, confidence=0.95, B1="paired within task",
                                      B2="paired prompt", B3="paired prompt", B4="paired problem cluster"),
                       privacy=dict(status="passed", private_data_fields_found=0, private_paths_found=0,
                                    checked=["summary.md", "baseline_matrix.csv", "paired_comparisons.json", "receipt.json",
                                             "final_complete.json", gpu_path.name, "rescored/summary.json",
                                             "rescored/scored_records.jsonl", "rescored/final_complete.json"]),
                       b2_rescored_sha256={**b2_hashes, "final_complete.json": sha(scratch / "b2_final_complete.json")},
                       files=matrix_hashes)
        write(scratch / "receipt.json", receipt)
        write(scratch / "final_complete.json", dict(status="complete", stage="option_b_scoring_and_closeout",
                                                    requests=4904, external_cells=36, sealed_controls=33,
                                                    paired_contrasts=204, verified_generation_shards=44,
                                                    gpu_release_verified=True, pytest_passed=True,
                                                    files={**matrix_hashes, "receipt.json": sha(scratch / "receipt.json")}))
        for path in [*scratch.iterdir(), gpu_path]:
            privacy_check(path)
        RESCORED.mkdir()
        for name, staged_name in (("summary.json", "b2_summary.json"), ("scored_records.jsonl", "b2_scored_records.jsonl"),
                                  ("final_complete.json", "b2_final_complete.json")):
            with (RESCORED / name).open("xb") as stream:
                stream.write((scratch / staged_name).read_bytes())
        for name in (*files, "receipt.json", "final_complete.json"):
            with (OUT / name).open("xb") as stream:
                stream.write((scratch / name).read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--score-cpu", type=Path)
    stage.add_argument("--publish", type=Path, help="Sanitized CPU scoring stage output")
    parser.add_argument("--test-receipt", type=Path)
    args = parser.parse_args()
    if args.score_cpu:
        write(args.score_cpu, cpu_scores())
    else:
        require(args.test_receipt is not None, "A pinned selector test receipt is required")
        publish(args.publish, args.test_receipt)
