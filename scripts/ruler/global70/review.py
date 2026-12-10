"""Independently verify a complete RULER panel and produce paired comparisons.

The default seven arms form the final panel. --reference-only handles Stage A.
Each scored request contributes one draw within its task; audit and clean
records must agree on the generated sequence and native trajectory.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
import re
import runpy

import numpy as np
from tokenizers import Tokenizer

from cohort import cohort, digest, scorer_identity, METRICS, RULER, write

FULL, PIECE, ALL, MASS = REFERENCE = ("dense_full_fix51994", "dense_piecewise", "allkept_fa4", "mass_keep30_global_r4")
BLASST, VALUE, CUMULATIVE = ADAPTIVE = ("blasst_cti_r4", "v2_cti_r4", "cumulative_d512_r4")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_records(root, arm, phase, name, expected):
    rows = {}
    sources = {}
    for marker in sorted((root / "panels" / arm / phase).glob("shard*/attempt*/final_complete.json")):
        path = marker.parent / name
        proof = json.loads(marker.read_bytes())
        require(proof.get("status") == "complete", f"completion status {marker}")
        contents = path.read_bytes()
        checksum = digest(contents)
        if name == "records.jsonl" and proof.get("records_sha256"):
            require(checksum == proof["records_sha256"], f"digest mismatch {path}")
        sources[str(path.relative_to(root))] = checksum
        for line in contents.splitlines():
            row = json.loads(line)
            key = row["id"]
            require(key not in rows and key in expected, f"unexpected/duplicate {arm} {key}")
            rows[key] = row
    require(rows.keys() == expected.keys(), f"incomplete {phase} {arm} {len(rows)}/{len(expected)}")
    return rows, sources


def stats(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p90": float(np.percentile(a, 90))}


def processed(prediction):
    return re.sub(r"[\x00-\x1f]", "\n", prediction.strip()).strip()


def item_credit(task_base, text, answers):
    matches = [answer.lower() in text.lower() for answer in answers]
    return 100 * (any(matches) if task_base == "qa" else mean(matches))


def review(root, out, reference_only):
    scorer = scorer_identity()
    binding = json.loads((root/"protocol.json").read_bytes())["runtime_identity"]
    tokenizer_file = (Path.home()/".cache/huggingface/hub/models--google--diffusiongemma-26B-A4B-it/snapshots"
                      /binding["model_revision"]/"tokenizer.json")
    require(digest(tokenizer_file.read_bytes()) == binding["model_files"]["tokenizer.json"]["sha256"], "tokenizer binding")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    metrics = runpy.run_path(str(RULER / METRICS))["TASKS"]
    ids = sorted(cohort("final"), key=lambda r: (r["task"], r["id"]))
    expected = {r["id"]: r for r in ids}
    arms = REFERENCE if reference_only else REFERENCE + ADAPTIVE
    by_arm, sums, hashes = {}, {}, {}
    for arm in arms:
        audit, ha = load_records(root, arm, "audit", "records.jsonl", expected)
        clean, hc = load_records(root, arm, "clean", "records.jsonl", expected)
        raw, hr = load_records(root, arm, "audit", "private/generations.jsonl", expected)
        hashes.update(ha | hc | hr)
        data = defaultdict(list)
        total, spans, span_calls, alloc = Counter(), Counter(), Counter(), defaultdict(Counter)
        task_rows = defaultdict(list)
        for entry in ids:
            key = entry["id"]
            a, c, g = audit[key], clean[key], raw[key]
            for field in ("T", "output_sha256", "finish_reason", "input_sha256"):
                require(a[field] == c[field], f"{arm} audit/clean {field} {key}")
            require(a["output_sha256"] == g["output_sha256"], f"{arm} prediction binding {key}")
            tokens = g["tokens"]
            require(len(tokens) == a["T"] and digest(json.dumps(tokens).encode()) == a["output_sha256"], "token binding")
            for r in (a, c):
                require(r["arm"] == arm and r["seed"] == 42, f"{arm} arm or seed identity {key}")
            require(0 <= a["T"] <= entry["generation_budget"], f"output cap {key}")
            require(c["captures_inside"] == c["compiles_inside"] == 0, f"timed capture/compile {key}")
            require(c["clean_seconds"] > 0, f"invalid clean time {key}")
            count = a["counts"]
            for k in ("C", "N", "committed_canvases"):
                require(count[k] == c["counts"][k], f"trajectory drift {k}")
            require(count["global_eligible"] >= count["global_kept"] >= count["global_mandatory"] > 0, "support counts")
            require(count["local_eligible"] == count["local_kept"], "LOCAL skips")
            if arm in (FULL, PIECE, ALL):
                require(count["global_eligible"] == count["global_kept"], "dense/all-kept skips")
            if arm == MASS:
                require(count.get("mass_quota_violations", 0) == 0, "mass budget")
            if arm not in (FULL, PIECE):
                refresh = sum(((int(n) + 3) // 4) * int(freq) for n, freq in a["canvas_call_histogram"].items())
                require(count["refresh_layer_calls"] == 5 * refresh, "refresh cadence")
                require(count.get("held_layer_calls", 0) == 5 * (count["N"] - refresh), "held cadence")
            decoded = tokenizer.decode(tokens, skip_special_tokens=False)
            independent = re.split(r"<turn\|>|<\|endoftext\|>|<eos>", decoded, maxsplit=1)[0]
            metric = metrics[entry["task_base"]]["metric_fn"]
            text = processed(independent)
            answers = entry["outputs"]
            s = item_credit(entry["task_base"], text, answers)
            require(s == item_credit(entry["task_base"], processed(g["prediction"]), answers),
                    f"{arm} token-decode scoring mismatch {key}")
            require(abs(metric([text],[answers]) - s) < .005001, "per-item official scoring mismatch")
            task_rows[entry["task"]].append((entry["task_base"],text,answers))
            for field,value in {"score": s, "W": c["clean_seconds"], "N": count["N"], "C": count["C"],
                                "T": a["T"], "N_per_C": count["N"]/count["C"], "S_audit": a["S_seconds"],
                                "sparsity": 1-count["global_kept"]/count["global_eligible"]}.items():
                data[field].append(value)
            data["output_cap"].append(int(a["finish_reason"] == "length"))
            total.update(count)
            spans.update(a.get("attention_cuda_seconds", {}))
            span_calls.update(a.get("attention_span_calls", {}))
            for name, values in a.get("allocation", {}).items():
                alloc[name].update(values)
        by_arm[arm] = {k: np.array(v) for k,v in data.items()}
        physical = total["global_eligible"]
        skips = physical - total["global_kept"]
        all_tiles = physical + total["local_eligible"] + sum(total[f"{p}_{s}_eligible"] for p in ("prefill","commit") for s in ("global","local"))
        per_task = {}
        for task, samples in task_rows.items():
            bases, texts, refs = zip(*samples)
            per_task[task] = metrics[bases[0]]["metric_fn"](texts,refs)
        sums[arm] = dict(official_score=mean(per_task.values()), per_task=per_task,
                         request_statistics={k:stats(v) for k,v in data.items()}, counts=total, allocation=alloc,
                         pooled_global_sparsity=skips/physical, pooled_overall_sparsity=skips/all_tiles,
                         overall_tile_opportunities=all_tiles, output_cap_requests=sum(data["output_cap"]),
                         pooled_calls_per_canvas=total["N"]/total["C"], amortized_audit_S_per_N=sum(data["S_audit"])/total["N"],
                         attention_audit_seconds=spans, attention_audit_calls=span_calls)
    # Same resampled paired IDs for every arm and metric; each task keeps 10 draws.
    rng = np.random.default_rng(42)
    ix = (rng.integers(0,10,size=(10000,13,10)) + (np.arange(13)*10)[None,:,None]).reshape(10000,130)
    pairs = {}
    for arm in arms:
        for ref in (FULL, ALL, MASS, BLASST):
            if ref not in by_arm or arm == ref:
                continue
            a,b = by_arm[arm],by_arm[ref]
            score = a["score"] - b["score"]
            w_ratio = a["W"][ix].mean(1) / b["W"][ix].mean(1)
            pairs[f"{arm} vs {ref}"] = dict(
                score_delta_pp=score.mean(), score_delta_ci95=np.percentile(score[ix].mean(1),[2.5,97.5]).tolist(),
                mean_W_ratio=a["W"].mean()/b["W"].mean(), mean_W_ratio_ci95=np.percentile(w_ratio,[2.5,97.5]).tolist(),
                mean_absolute_paired_sparsity_gap_pp=float(np.abs(a["sparsity"]-b["sparsity"]).mean()*100),
                score_gains=int((score>0).sum()),score_losses=int((score<0).sum()))
    out.mkdir(parents=True,exist_ok=False)
    write(out/"analysis.json",dict(arms=sums, pairs=pairs, sources=hashes, scorer=scorer, primary_requests=130*len(arms),
                                  uncertainty="10000 paired within-task bootstrap draws of unrounded item credits, seed42, unadjusted; official point scores round within each task"))
    table = ["| Arm | Score / 100 | GLOBAL skipped | N / request | N / canvas | T / request | Mean W (s) | p90 W (s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, item in sums.items():
        r = item["request_statistics"]
        table.append(f"| {arm} | {item['official_score']:.2f} | {item['pooled_global_sparsity']:.2%} | "
                     f"{r['N']['mean']:.2f} | {item['pooled_calls_per_canvas']:.2f} | {r['T']['mean']:.1f} | "
                     f"{r['W']['mean']:.4f} | {r['W']['p90']:.4f} |")
    table.extend(["", "Mean W is synchronized, warmed request wall time. Scores are official equal-task RULER points.",
                  "GLOBAL skipped is pooled across all denoising calls. N / canvas is the ratio of total calls to total canvases.",
                  "", "| Paired comparison | Score difference, pp [95% CI] | Mean W ratio [95% CI] | Mean absolute request sparsity gap, pp |",
                  "|---|---:|---:|---:|"])
    for key, p in pairs.items():
        slo, shi = p["score_delta_ci95"]
        wlo, whi = p["mean_W_ratio_ci95"]
        table.append(f"| {key} | {p['score_delta_pp']:+.2f} [{slo:+.2f}, {shi:+.2f}] | "
                     f"{p['mean_W_ratio']:.3f} [{wlo:.3f}, {whi:.3f}] | {p['mean_absolute_paired_sparsity_gap_pp']:.2f} |")
    (out/"table.md").write_text("\n".join(table)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("attempt",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--reference-only",action="store_true")
    args = p.parse_args()
    review(args.attempt,args.out,args.reference_only)
