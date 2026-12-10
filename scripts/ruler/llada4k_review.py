"""Score and verify one complete, protocol-bound LLaDA RULER panel."""
from collections import Counter, defaultdict
import json
from statistics import mean
import runpy

import numpy as np
from tokenizers import Tokenizer

from cohort import METRICS, RULER, cohort, digest, scorer_identity
from scripts.longbench_multimodel import read, rows, sha, write
from scripts.ruler import llada4k_runtime as rt
from scripts.ruler.global70.review import item_credit, processed, stats


def load_panel(root, arm, expected):
    records = {mode: {} for mode in ("audit", "clean", "raw")}
    sources = {}
    parameter = 0.
    if arm in rt.ADAPTIVE:
        selected = root / "calibration" / arm / "selected.json"
        mark = read(selected)
        assert sha(selected) == read(root / "threshold_barrier.json")[arm]
        assert mark["reference_sha256"] == sha(root / "reference_work.json")
        assert mark["accuracy_used"] is False
        for name in ("counts", "trials"):
            assert mark[f"{name}_sha256"] == sha(selected.with_name(f"{name}.jsonl"))
        parameter = mark["parameter"]
        sources[str(selected.relative_to(root))] = sha(selected)
    for shard in (1, 2):
        leaf = root / "panels" / arm / f"shard{shard:03}" / "attempt001"
        config = read(leaf / "config.json")
        proof = read(leaf / "final_complete.json")
        assert config == dict(arm=arm, shard=shard-1, parameter=parameter,
                              protocol_sha256=sha(root / "protocol.json"))
        assert proof["n"] == 65
        for mode, name in (("audit", "audit.jsonl"), ("clean", "clean.jsonl"),
                           ("raw", "private/generations.jsonl")):
            path = leaf / name
            checksum = sha(path)
            assert proof[f"{mode}_sha256"] == checksum
            sources[str(path.relative_to(root))] = checksum
            batch = rows(path)
            assert len(batch) == 65
            for r in batch:
                key = r["id"]
                assert key in expected and key not in records[mode]
                records[mode][key] = r
        sources[str((leaf / "final_complete.json").relative_to(root))] = sha(leaf / "final_complete.json")
    assert all(group.keys() == expected.keys() for group in records.values())
    return (records[k] for k in ("audit", "clean", "raw")), sources


def verify_row(arm, item, archive, audit, clean, raw, tokenizer, metrics):
    for name in ("T", "output_sha256", "eos", "block_calls"):
        assert audit[name] == clean[name], (arm, item["id"], name)
    for mode, r in (("audit", audit), ("clean", clean)):
        assert (r["mode"], r["arm"], r["task"], r["seed"]) == (mode, arm, item["task"], 42)
        assert r["input_sha256"] == item["input_sha256"]
        assert r["prompt_tokens"] == len(item["ids"])
        assert 0 <= r["T"] <= r["budget"] == archive["generation_budget"]
    assert clean["timed_compile_capture"] == dict(capture=0, cute=0, triton=0)
    assert clean["seconds"] >= clean["generation_seconds"] > 0
    assert audit["seconds"] >= audit["generation_seconds"] > 0
    count = audit["counts"]
    forwards = ("denoising_forwards", "prefill_model_forwards", "commit_model_forwards")
    for name in (*forwards, "canvases", "total_model_forwards", "structural_edit_events"):
        assert count[name] == clean["counts"][name]
    n = count["denoising_forwards"]
    c = count["canvases"]
    assert len(audit["block_calls"]) == c > 0
    assert sum(audit["block_calls"]) == n > 0
    assert sum(count[k] for k in forwards) == count["total_model_forwards"]
    assert count["denoise_layer_calls"] == n * 20
    eligible, kept = (count[k] for k in ("eligible_tiles", "kept_tiles"))
    assert eligible >= kept >= 16 * n * 20
    assert count["eligible_pairs"] - count["kept_pairs"] == (eligible-kept)*32*64
    if arm in (rt.DENSE, rt.FA4, rt.ALL):
        assert kept == eligible
    if arm not in (rt.DENSE, rt.FA4):
        assert count["refresh_layer_calls"] + count["held_layer_calls"] == n * 20
        for name in ("eligible_tiles", "kept_tiles"):
            assert count["refresh_"+name] + count["held_"+name] == count[name]
        assert count["fallback_head_units"] == 0
        # Each edit may cause an extra refresh. The per-canvas floor holds
        # even when these edits reset the reuse timer.
        assert count["refresh_layer_calls"] >= 20 * sum((i+3)//4 for i in audit["block_calls"])
    assert len(raw["tokens"]) == audit["T"]
    assert digest(json.dumps(raw["tokens"]).encode()) == audit["output_sha256"] == raw["output_sha256"]
    pred = processed(tokenizer.decode(raw["tokens"], skip_special_tokens=True))
    refs, kind = archive["outputs"], archive["task_base"]
    score = item_credit(kind, pred, refs)
    assert score == item_credit(kind, processed(raw["prediction"]), refs)
    assert abs(metrics[kind]["metric_fn"]([pred], [refs]) - score) < .005001
    values = dict(score=score, W=clean["seconds"], S=clean["generation_seconds"], N=n, C=c, N_per_C=n/c, T=audit["T"],
                  eos=int(audit["eos"]), output_cap=int(not audit["eos"] and audit["T"]==audit["budget"]),
                  sparsity=1-kept/eligible)
    return values, pred


def analyze_pairs(arms, items):
    rng = np.random.default_rng(42)
    idx = (rng.integers(0,10,size=(10000,13,10)) + 10*np.arange(13)[None,:,None]).reshape(10000,130)
    pairs = {}
    for arm in arms:
        for base in (rt.DENSE, rt.FA4, rt.ALL, rt.MASS, rt.BLASST):
            if arm == base or base not in items:
                continue
            a, b = items[arm], items[base]
            difference = a["score"]-b["score"]
            pairs[f"{arm} vs {base}"] = dict(
                score_delta_pp=float(difference.mean()),
                score_delta_ci95=np.percentile(difference[idx].mean(1), [2.5,97.5]).tolist(),
                score_gains=int((difference>0).sum()), score_losses=int((difference<0).sum()),
                mean_W_ratio=float(a["W"].mean()/b["W"].mean()),
                mean_W_ratio_ci95=np.percentile(a["W"][idx].mean(1)/b["W"][idx].mean(1), [2.5,97.5]).tolist(),
                paired_sparsity_absolute_gap_pp=float(np.abs(a["sparsity"]-b["sparsity"]).mean()*100))
    return pairs


def review(root, data, arms, out):
    binding = read(root / "protocol.json")
    scorer = scorer_identity()
    assert binding["environment"]["scorer"] == scorer
    assert sha(data / "receipt.json") == binding["input_receipt_sha256"]
    split = data / "private/final.json"
    assert sha(split) == read(data / "receipt.json")["splits"]["final"]["split_sha256"]
    tok_file = rt.MODEL / "tokenizer.json"
    assert sha(tok_file) == binding["environment"]["files"]["tokenizer.json"]["sha256"]
    tokenizer = Tokenizer.from_file(str(tok_file))
    metrics = runpy.run_path(str(RULER / METRICS))["TASKS"]
    archive = {r["id"]:r for r in cohort("final")}
    selected = sorted(read(split), key=lambda r:(r["task"],r["id"]))
    assert set(r["id"] for r in selected) == archive.keys()
    assert list(Counter(r["task"] for r in selected).values()) == [10]*13
    tables, all_items, manifests = {}, {}, {}
    for arm in arms:
        (audit,clean,raw), hashes = load_panel(root, arm, archive)
        manifests.update(hashes)
        tasks, items = defaultdict(list), defaultdict(list)
        counts, spans, calls = Counter(), Counter(), Counter()
        for row in selected:
            key = row["id"]
            source = archive[key]
            assert row["prompt_sha256"] == source["prompt_hash"]
            a, c, g = audit[key], clean[key], raw[key]
            values, prediction = verify_row(arm, row, source, a, c, g, tokenizer, metrics)
            for name, value in values.items():
                items[name].append(value)
            tasks[row["task"]].append((source["task_base"], prediction, source["outputs"]))
            counts.update(a["counts"])
            spans.update(a["attention_spans_seconds"])
            calls.update(a["attention_span_calls"])
        scores = {}
        for task, batch in tasks.items():
            kinds, predictions, refs = zip(*batch)
            assert len(set(kinds)) == 1
            scores[task] = metrics[kinds[0]]["metric_fn"](predictions, refs)
        eligible, kept = (counts[k] for k in ("eligible_tiles", "kept_tiles"))
        sparsity = 1-kept/eligible
        overall = eligible + counts["prefill_eligible_tiles"] + counts["commit_eligible_tiles"]
        table = dict(official_score=mean(scores.values()), task_scores=scores, counts=counts,
                     statistics={k:stats(v) for k,v in items.items()},
                     physical=dict(eligible_tiles=eligible, kept_tiles=kept, sparsity=sparsity),
                     overall_tile_opportunities=overall, overall_sparsity=(eligible-kept)/overall,
                     pooled_calls_per_canvas=counts["denoising_forwards"]/counts["canvases"],
                     amortized_S_per_N=sum(items["S"])/counts["denoising_forwards"],
                     valid_denoise_pairs_skipped=1-counts["kept_pairs"]/counts["eligible_pairs"],
                     audit_attention_seconds=spans, audit_attention_calls=calls,
                     output_cap_requests=sum(items["output_cap"]), eos_requests=sum(items["eos"]),
                     sparsity_within_requested_range=.65 <= sparsity <= .70)
        tables[arm] = table
        all_items[arm] = {k:np.asarray(v) for k,v in items.items()}
    pairs = analyze_pairs(arms, all_items)
    out.mkdir(parents=True, exist_ok=False)
    report = dict(arms=tables, pairs=pairs, sources=manifests, scorer=scorer, requests=130*len(arms),
                  protocol_sha256=sha(root / "protocol.json"),
                  uncertainty="10000 paired within-task bootstrap draws on unrounded item credit, seed42, unadjusted")
    write(out / "summary.json", report)
    write_table(out / "summary.md", tables, pairs)
    write(out / "final_complete.json", dict(status="complete", requests=report["requests"],
          summary_sha256=sha(out / "summary.json"), protocol_sha256=report["protocol_sha256"]))
    return tables


def write_table(path, tables, pairs):
    lines = ["# LLaDA2.2-mini RULER4K", "",
             "| Arm | RULER / 100 | Denoise skipped | Overall skipped | N / request | N / canvas | T / request | Mean W (s) | p90 W (s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, row in tables.items():
        s = row["statistics"]
        lines.append(f"| {arm} | {row['official_score']:.2f} | {row['physical']['sparsity']:.2%} | "
                     f"{row['overall_sparsity']:.2%} | {s['N']['mean']:.2f} | {row['pooled_calls_per_canvas']:.2f} | "
                     f"{s['T']['mean']:.1f} | {s['W']['mean']:.3f} | {s['W']['p90']:.3f} |")
    lines += ["", "W is warmed synchronized end-to-end latency. Scores are official equal-task RULER points.",
              "Overall tile opportunities include dense prefill and commit. N / canvas pools calls and canvases.",
              "", "| Paired comparison | Score change, pp [95% CI] | Score gains / losses | Mean W ratio [95% CI] |",
              "|---|---:|---:|---:|"]
    for key, p in pairs.items():
        sl, sh = p["score_delta_ci95"]
        wl, wh = p["mean_W_ratio_ci95"]
        lines.append(f"| {key} | {p['score_delta_pp']:+.2f} [{sl:+.2f}, {sh:+.2f}] | "
                     f"{p['score_gains']} / {p['score_losses']} | {p['mean_W_ratio']:.3f} [{wl:.3f}, {wh:.3f}] |")
    with path.open("x") as f:
        f.write("\n".join(lines)+"\n")
