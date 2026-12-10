"""Score saved DiffusionGemma outputs under the pinned OpenAI GraphWalks rule."""

import ast
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re

DATASET_REVISION = "be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7"
PARQUET_SHA256 = "54036036c91d8e04bb2a5fcd9e36f8e2a852cacece5dfc2b1ee40e3a6182b516"


@dataclass(frozen=True)
class Score:
    precision: float
    recall: float
    f1: float
    parsed: bool


def score(response, answer_nodes):
    line = response.rsplit("\n", 1)[-1]
    match = re.search(r"\[.*\]", line) if "Final Answer:" in line else None
    if match is None:
        return Score(0.0, 0.0, 0.0, False)
    predicted = {node for value in match[0].strip("[]").split(",") if (node := value.strip())}
    expected = set(answer_nodes)
    if not predicted and not expected:
        return Score(1.0, 1.0, 1.0, True)
    correct = len(expected & predicted)
    precision = correct / len(predicted) if predicted else 0.0
    recall = correct / len(expected) if expected else 0.0
    return Score(precision, recall, 2 * correct / (len(predicted) + len(expected)), True)


def final_response(tokenizer, output_ids, stop_ids):
    """Decode final-channel tokens with whitespace and special tokens intact."""
    close = tokenizer.convert_tokens_to_ids("<channel|>")
    opened = tokenizer.convert_tokens_to_ids("<|channel>")
    final_start = None
    final_end = len(output_ids)
    for offset, token in enumerate(output_ids):
        if token in stop_ids:
            final_end = offset
            break
        if token == opened:
            final_start = None
        if token == close:
            final_start = offset + 1
    if final_start is None:
        return ""
    return tokenizer.decode(
        output_ids[final_start:final_end],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def official_reference(readme, expected_sha256):
    """Compile the two Python blocks from the verified dataset card."""
    data = Path(readme).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Pinned dataset card checksum mismatch")
    section = data.decode().split("## Extraction and Grading", 1)[1].split("## OpenAI results", 1)[0]
    extractor, metrics = re.findall(r"```python\n(.*?)\n```", section, flags=re.S)
    definition = ast.parse(extractor).body[0]
    if not isinstance(definition, ast.FunctionDef) or definition.name != "get_list":
        raise ValueError("Unexpected official extractor")
    namespace = {"re": re}
    exec(compile(extractor, str(readme), "exec"), namespace)
    compiled = compile(metrics, str(readme), "exec")

    def evaluate(response, expected):
        fields = {
            "get_list": lambda text: namespace["get_list"](None, text),
            "response": response,
            "answer_nodes": expected,
        }
        exec(compiled, fields)
        return Score(fields["precision"], fields["recall"], fields["f1"], not fields["failed_to_parse"])

    return evaluate, hashlib.sha256((extractor + "\n" + metrics).encode()).hexdigest()


def verify_parity(reference, tokenizer, stop_ids):
    cases = [
        ("noise\nFinal Answer: [a, a, b]", ["a", "a", "c"]),
        ("Final Answer: [a", []),
        ("[a]", ["a"]),
        ("Final Answer: []", []),
        ("Final Answer: []", ["a"]),
        ("Final Answer: [a]", []),
        ("Final Answer: [b]", ["a"]),
        ("Final Answer: [a]\n", ["a"]),
        ("Final Answer: [a]", ["a", "b"]),
    ]
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    thought = encode("<|channel>thought\nFinal Answer: [a]")
    end = tokenizer.convert_tokens_to_ids("<channel|>")
    turn = tokenizer.convert_tokens_to_ids("<turn|>")
    for tail in ("Final Answer: [a]", "Final Answer: [a]\n"):
        text = final_response(tokenizer, thought + [end] + encode(tail) + [turn], stop_ids)
        if text != tail:
            raise AssertionError("Final-channel whitespace or EOS boundary changed")
        cases.append((text, ["a"]))
    unfinished = final_response(tokenizer, thought, stop_ids)
    if unfinished:
        raise AssertionError("Unfinished thinking reached the scorer")
    cases.append((unfinished, []))
    for response, expected in cases:
        actual = score(response, expected)
        official = reference(response, expected)
        if (actual.precision, actual.recall, actual.parsed) != (official.precision, official.recall, official.parsed):
            raise AssertionError("Official extraction, precision or recall mismatch")
        if not math.isclose(actual.f1, official.f1, rel_tol=1e-15, abs_tol=0):
            raise AssertionError("Official F1 mismatch")
    return len(cases)
