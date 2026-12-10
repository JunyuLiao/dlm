"""Independently decode and rescore a sealed GraphWalks shard on CPU."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import re

from .evaluator import official_reference, final_response, score
from .prepare import CARD_SHA256, MODEL, digest, json_bytes, save

# The native generation configuration also supplies <|tool_response> as a stop.
CHANNEL_BOUNDARY = re.compile(r"<\|channel>|<channel\|>")


def reference_response(tokenizer, output, stop_ids):
    stop_spellings = [tokenizer.id_to_token(token) for token in stop_ids]
    cut_pattern = "|".join(map(re.escape, stop_spellings))
    text = tokenizer.decode(output, skip_special_tokens=False)
    text = re.split(cut_pattern, text, maxsplit=1)[0]
    channels = list(CHANNEL_BOUNDARY.finditer(text))
    if not channels or channels[-1][0] != "<channel|>":
        return ""
    return text[channels[-1].end():]


def rescore(config_path, leaf, card, output_path):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    config = json.loads(config_path.read_text())
    marker = json.loads((leaf / "final_complete.json").read_text())
    if marker["status"] != "complete" or marker["requests"] != len(config["ids"]):
        raise ValueError("Incomplete generation shard")
    for name, expected in marker["files"].items():
        if digest((leaf / name).read_bytes()) != expected:
            raise ValueError("Sealed generation receipt changed")
    binding = json.loads((leaf / "config_binding.json").read_text())
    if digest(config_path.read_bytes()) != binding["sha256"]:
        raise ValueError("Configuration binding mismatch")
    preparation = Path(config["prepared"])
    manifest = json.loads((preparation / "private" / (config["split"] + ".json")).read_text())
    if digest(json_bytes(manifest)) != config["manifest_sha256"]:
        raise ValueError("Preparation manifest changed")
    gold = json.loads((preparation / "private/gold.json").read_text())
    expected = {row["id"]: row for row in manifest}
    model_path = Path(MODEL)
    token_path = model_path / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(token_path))
    production = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    stop_ids = set(json.loads((model_path / "generation_config.json").read_text())["eos_token_id"])
    official_score, source_sha = official_reference(card, CARD_SHA256)
    scores = []
    for question in config["ids"]:
        record = json.loads((leaf / (question + "_audit.json")).read_text())
        tokens = json.loads((leaf / "private" / (question + ".json")).read_text())
        if (record["id"] != question or len(tokens) != record["T"]
                or expected[question]["input_sha256"] != record["input_sha256"]
                or digest(json_bytes(tokens)) != record["output_sha256"]):
            raise ValueError("Generation row, hash or length mismatch")
        independent = reference_response(tokenizer, tokens, stop_ids)
        primary = final_response(production, tokens, stop_ids)
        if independent != primary:
            raise ValueError("Independent final-channel text differs from primary decoding")
        result = official_score(independent, gold[question])
        recomputed = score(primary, gold[question])
        if ((result.precision, result.recall, result.parsed) != (recomputed.precision, recomputed.recall, recomputed.parsed)
                or not math.isclose(result.f1, recomputed.f1, rel_tol=1e-15, abs_tol=0.0)):
            raise ValueError("Independent and primary scores differ")
        scores.append({"id": question, "has_final": bool(independent), **asdict(result)})
    save(output_path, {"status": "independent_decoding_and_official_scores_agree", "rows": scores,
                       "grader_sha256": source_sha, "tokenizer_sha256": digest(token_path.read_bytes()),
                       "shard_sha256": digest((leaf / "final_complete.json").read_bytes())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "leaf", "card", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rescore(args.config, args.leaf, args.card, args.out)
