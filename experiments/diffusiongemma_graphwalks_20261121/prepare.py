"""Build a private input inventory from the pinned official GraphWalks parquet."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re

from .evaluator import DATASET_REVISION, PARQUET_SHA256, official_reference, verify_parity
from experiments.diffusiongemma_longbench_20261117.native import MODEL

CARD_SHA256 = "c217a1631115f8188a804b16e9fc5bb4f8cb4dde92a49bc47ea8de504d3d4ca9"
CONTEXT = 131072
MAX_OUTPUT = 32768
LOOKAHEAD_RESERVE = 512
BINS = {"45k": (40000, 56000), "90k": (76000, 98304)}
GRAPH_SECTION = re.compile(r"(?m)^The graph has the following edges:\n(.*?)\n\s*Operation:", re.S)
EDGE = re.compile(r"([0-9a-f]{10}) -> ([0-9a-f]{10})")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode()


def save(path, value):
    with path.open("xb") as stream:
        stream.write(json_bytes(value) + b"\n")


def graph_digest(prompt):
    sections = GRAPH_SECTION.findall(prompt)
    if len(sections) != 2:
        raise ValueError("Unknown source prompt structure")
    edges = [EDGE.fullmatch(line) for line in sections[-1].strip().splitlines()]
    if not edges or any(edge is None for edge in edges):
        raise ValueError("Invalid graph edge list")
    return digest(json_bytes(sorted(edge.groups() for edge in edges)))


def prepare(parquet, card, out, exposed_path=None):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    if digest(parquet.read_bytes()) != PARQUET_SHA256:
        raise ValueError("Pinned shorter parquet checksum mismatch")
    os.umask(0o077)
    private = out / "private"
    private.mkdir(parents=True, exist_ok=False)
    model = Path(MODEL)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    stop_ids = set(json.loads((model / "generation_config.json").read_text())["eos_token_id"])
    reference, grading_sha = official_reference(card, CARD_SHA256)
    parity = verify_parity(reference, tokenizer, stop_ids)
    exposure = json.loads(exposed_path.read_text()) if exposed_path else {}
    known_exposed = set(exposure.get("exposed_graphs", []))
    known_unexposed = set(exposure.get("unexposed_graphs", []))
    if known_exposed & known_unexposed:
        raise ValueError("Contradictory historical exposure mappings")
    rows = []
    candidates = defaultdict(list)
    exclusions = Counter()
    actual_lengths = defaultdict(list)
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=8):
        for source in batch.to_pylist():
            index = len(rows)
            prompt = source["prompt"]
            graph = graph_digest(prompt)
            row = {
                "source_row": index,
                "source_sha256": digest(json_bytes(source)),
                "prompt_sha256": digest(prompt.encode()),
                "graph_sha256": graph,
                "problem_type": source["problem_type"],
            }
            rows.append(row)
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            tokens = list(rendered["input_ids"])
            length = row["prompt_tokens"] = len(tokens)
            bin_name = next((name for name, (low, high) in BINS.items() if low <= length <= high), None)
            if bin_name is None:
                exclusions["outside_length_windows"] += 1
                continue
            if length + MAX_OUTPUT + LOOKAHEAD_RESERVE > CONTEXT:
                exclusions["insufficient_context"] += 1
                continue
            actual_lengths[bin_name, row["problem_type"]].append(length)
            row.update(
                bin=bin_name,
                id=f"gw-{index:03d}",
                input_sha256=digest(json_bytes(tokens)),
                exposure="exposed" if graph in known_exposed else "unexposed" if graph in known_unexposed else "unknown",
            )
            answer_nodes = source["answer_nodes"]
            if not all(isinstance(node, str) for node in answer_nodes):
                raise ValueError("Invalid answer node")
            candidates[bin_name, row["problem_type"]].append((row, tokens, answer_nodes))
    if len(rows) != 750 or len(candidates) != 4:
        raise ValueError("Unexpected source coverage")
    reserved = set()
    manifests = {split: [] for split in ("development", "calibration", "confirmation_reserve")}
    gold = {}
    for split in manifests:
        for stratum, pool in sorted(candidates.items()):
            ranked = sorted(
                pool,
                key=lambda item: (
                    item[0]["exposure"] != "exposed",
                    digest(f"42|{split}|{item[0]['graph_sha256']}|{item[0]['source_row']}".encode()),
                ),
            )
            picked = 0
            for row, tokens, nodes in ranked:
                graph = row["graph_sha256"]
                if graph in reserved or (split == "confirmation_reserve" and row["exposure"] != "unexposed"):
                    continue
                reserved.add(graph)
                manifests[split].append(row)
                save(private / f"{row['id']}.json", tokens)
                gold[row["id"]] = nodes
                picked += 1
                if split != "confirmation_reserve" and picked == 4:
                    break
            if split != "confirmation_reserve" and picked != 4:
                raise ValueError(f"Insufficient distinct graphs in {stratum}")
    for split, entries in manifests.items():
        save(private / f"{split}.json", entries)
    save(private / "inventory.json", rows)
    save(private / "gold.json", gold)
    graph_exposure = {row["graph_sha256"]: row["exposure"] for pool in candidates.values() for row, _, _ in pool}
    save(out / "receipt.json", {
        "dataset_revision": DATASET_REVISION,
        "parquet_sha256": PARQUET_SHA256,
        "dataset_card_sha256": CARD_SHA256,
        "grader_sha256": grading_sha,
        "official_parity_cases": parity,
        "tokenizer_sha256": digest((model / "tokenizer.json").read_bytes()),
        "chat_template_sha256": digest(tokenizer.chat_template.encode()),
        "source_rows": len(rows),
        "source_graphs": len({row["graph_sha256"] for row in rows}),
        "sampler_settings": {"seed_schedule_base": 42, "thinking": True, "context": CONTEXT,
                             "max_output": MAX_OUTPUT, "lookahead_reserve": LOOKAHEAD_RESERVE,
                             "canvas": 256, "max_denoising_calls": 48},
        "exclusions": exclusions,
        "eligible_strata": {"/".join(key): {"questions": len(lengths), "min_tokens": min(lengths),
                                         "max_tokens": max(lengths)}
                           for key, lengths in sorted(actual_lengths.items())},
        "eligible_graph_exposure": Counter(graph_exposure.values()),
        "exposure_mapping_sha256": digest(exposed_path.read_bytes()) if exposed_path else None,
        "splits": {split: {"questions": len(entries), "sha256": digest(json_bytes(entries)),
                           "exposure": Counter(row["exposure"] for row in entries)}
                   for split, entries in manifests.items()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("card", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--exposure", type=Path)
    args = parser.parse_args()
    prepare(args.parquet, args.card, args.out, args.exposure)
