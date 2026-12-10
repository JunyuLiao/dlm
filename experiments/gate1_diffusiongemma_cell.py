"""Execute and independently score a bound Gate 1 DiffusionGemma cell."""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from experiments.gate1_study1a import sha, write
from scripts.gpu_reservation import environment

CAMPAIGN = Path("results/gate1_bvsa_poc_20261128")
CARD = Path("results/diffusiongemma_graphwalks_global_20261121/source/attempt001/private/README.md")
HE_GOLD = Path(
    "results/current_tile_multimodel_20261103/attempt001/private/pools/diffusiongemma/humaneval/gold.json"
)


def read(path):
    return json.loads(path.read_text())


def verify_generation(cfg, config_path, out):
    from experiments.diffusiongemma_graphwalks_20261121.runner import assert_clean, replay_key
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes

    marker_path = out / "final_complete.json"
    marker = read(marker_path)
    if marker["status"] != "complete" or marker["requests"] != len(cfg["ids"]):
        raise ValueError("Incomplete generation")
    assert all(sha(out / name) == checksum for name, checksum in marker["files"].items())
    assert read(out / "config_binding.json")["sha256"] == sha(config_path)
    source = Path(cfg["prepared"]) / "private" / (cfg["split"] + ".json")
    manifest = read(source)
    assert digest(json_bytes(manifest)) == cfg["manifest_sha256"]
    expected = {row["id"]: row for row in manifest}
    audits, times = {}, {}
    for qid in cfg["ids"]:
        a = read(out / f"{qid}_audit.json")
        clean = read(out / f"{qid}_clean.json")
        assert_clean(clean)
        tokens = read(out / "private" / f"{qid}.json")
        assert replay_key(a) == replay_key(clean)
        assert len(tokens) == a["T"] and digest(json_bytes(tokens)) == a["output_sha256"]
        assert a["input_sha256"] == expected[qid]["input_sha256"]
        audits[qid] = a
        times[qid] = clean["clean_W_seconds"]
    return expected, audits, times


def humaneval_scores(cfg, out, expected):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    from experiments.diffusiongemma_graphwalks_20261121.prepare import MODEL
    from experiments.gate0_attempt004_report import humaneval_score
    from scripts.v27_humaneval import sandbox_preflight

    sandbox_preflight()
    assert sha(HE_GOLD) == cfg["gold_sha256"]
    gold = read(HE_GOLD)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    independent = Tokenizer.from_file(str(Path(MODEL) / "tokenizer.json"))

    def score(qid):
        tokens = read(out / "private" / f"{qid}.json")
        text = tok.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        assert text == independent.decode(tokens, skip_special_tokens=False)
        item = gold[expected[qid]["source_id"]]
        outcome = humaneval_score(text, item)
        return dict(id=qid, **outcome)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(score, cfg["ids"]))


def run(config, out):
    cfg = read(config)
    if not out.is_relative_to((CAMPAIGN / "study1d_freeze/attempt001").resolve()):
        raise ValueError("DiffusionGemma output is outside Study 1D")
    if not cfg["clean"]:
        raise ValueError("Gate 1 requires synchronized clean replay")
    lease = Path(cfg["reservation"])
    if sha(lease / "lease.json") != cfg["lease_sha256"]:
        raise ValueError("DiffusionGemma lease changed")
    if "graphwalks_gold_sha256" in cfg:
        gold = Path(cfg["prepared"]) / "private/gold.json"
        if sha(gold) != cfg["graphwalks_gold_sha256"]:
            raise ValueError("GraphWalks exposed gold binding changed")
    os.environ.update(environment(lease), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = out.parent / "private"
    cache.mkdir(mode=0o700, exist_ok=True)
    for name, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                       ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules")):
        os.environ[name] = str(cache / leaf)
    from experiments.gate0_diffusiongemma_runner import run as generate

    generate(config, out, cache / "fa4_local_fix")
    expected, audited, times = verify_generation(cfg, config, out)
    if cfg.get("suite") == "humaneval":
        scored = humaneval_scores(cfg, out, expected)
        values = {item["id"]: 100.0 * item["correct"] for item in scored}
        parse_failures = sum(row["parse_failure"] for row in scored)
        write(out / "official_scores.json", dict(status="independently_decoded", rows=scored))
    else:
        from experiments.diffusiongemma_graphwalks_20261121.rescore import rescore

        scores = out / "official_scores.json"
        rescore(config, out, CARD, scores)
        proof = read(scores)
        assert proof["grader_sha256"] == cfg["official_grader_sha256"]
        values = {item["id"]: 100.0 * item["f1"] for item in proof["rows"]}
        parse_failures = sum(not row["parsed"] for row in proof["rows"])
    assert values.keys() == audited.keys()
    counts = [row["counts"] for row in audited.values()]
    n = sum(row["N"] for row in counts)
    c = sum(row["C"] for row in counts)
    eligible = sum(row["global_eligible"] for row in counts)
    kept = sum(row["global_kept"] for row in counts)
    assert all(row["local_kept"] == row["local_eligible"] for row in counts)
    write(out / "verified_cell.json", dict(
        status="complete", label=cfg["arm"], benchmark=cfg.get("suite", "graphwalks45k_exposed"),
        requests=len(audited), official_score_pct=mean(values.values()), parse_failures=parse_failures,
        N=n, C=c, N_per_C=n / c, T=sum(row["T"] for row in audited.values()),
        global_eligible=eligible, global_kept=kept, physical_skip_pct=100 * (1 - kept / eligible),
        local_skip_pct=0., clean_mean_W_seconds=mean(times.values()), timed_capture_or_compile=0,
        dense_reference_layer_calls=sum(row.get("dense_reference_layer_calls", 0) for row in counts),
        shortlist_rerank_tiles=sum(row.get("shortlist_rerank_tiles", 0) for row in counts),
        layer_refreshes=sum(row.get("refresh_layer_calls", 0) for row in counts),
        completion_marker_sha256=sha(out / "final_complete.json"),
        official_scores_sha256=sha(out / "official_scores.json"),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.config.resolve(), args.output.resolve())
