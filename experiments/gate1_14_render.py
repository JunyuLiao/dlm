"""Gate 1.14 Stage 2 prompt rendering for SDAR-8B-Chat-b32 (CPU; exposed development cohorts only).

Sources are the exact exposed-dev files the Gate 1.8-1.13 LLaDA workers read (identity-checked against their frozen
receipts); Gate 2 reserves are never opened:

* RULER 32K (n = 26, 13 tasks x 2): ``gate1_bvsa_poc_20261128/study1d_freeze/attempt001/private/ruler32k_rendered.json``
  (``rendered_sha256`` of ``ruler32k_capacity_receipt.json``); prompt text + RULER answer prefix, 128-token cap.
* RULER 4K (n = 130, 13 tasks x 10): the Gate 1 study 1A ``final`` split (``split_sha256`` of its receipt), gold from
  ``scripts.ruler.global70.cohort.cohort("final")``; per-row caps, no answer prefix (the inherited 4K rendering).
* HumanEval (n = 164): the Gate 1.8-1.13 chat-adapted complete-function prompts, 1024-token cap.

Prompts are re-tokenized with SDAR's official tokenizer and chat template (``gate1_14_sdar_runtime.encode``) into
mode-0700 ``private/rendered/<panel>.json``. ``stage2_dense_sanity/attempt001/prompt_length_audit.json`` carries
counts / min / max / mean only. RULER 32K prompts are never clipped: any request with ``prompt + 128 > 32768`` is
counted and disclosed (it runs at its exact positions, beyond the native window by the disclosed amount).
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
R32_DIR = REPO / "results/gate1_bvsa_poc_20261128/study1d_freeze/attempt001"
R4_DIR = REPO / "results/gate1_bvsa_poc_20261128/study1a_value/attempt001/cells/ruler4k/s97/exact_mass_b/inputs"
HE_FILE = REPO / "results/multi_model_value_20261030/attempt001/private/data/llada22/humaneval.json"
HE_CAP = 1024
NATIVE_WINDOW = 32768


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def load_sources():
    from experiments.gate1_14_common import read, sha
    rec = read(R32_DIR / "ruler32k_capacity_receipt.json")
    r32_path = R32_DIR / "private/ruler32k_rendered.json"
    assert sha(r32_path) == rec["rendered_sha256"], "RULER 32K exposed cohort identity mismatch"
    r32 = read(r32_path)
    r4_path = R4_DIR / "private/final.json"
    assert sha(r4_path) == read(R4_DIR / "receipt.json")["splits"]["final"]["split_sha256"], "RULER 4K identity"
    r4 = read(r4_path)
    from scripts.ruler.global70.cohort import cohort
    gold4 = {r["id"]: r for r in cohort("final")}
    he = read(HE_FILE)
    assert len(r32) == 26 and len(r4) == 130 and len(he) == 164
    ident = dict(ruler32k=dict(path=str(r32_path.relative_to(REPO)), sha256=rec["rendered_sha256"]),
                 ruler4k=dict(path=str(r4_path.relative_to(REPO)), sha256=sha(r4_path)),
                 humaneval=dict(path=str(HE_FILE.relative_to(REPO)), sha256=sha(HE_FILE)))
    return r32, r4, gold4, he, ident


def render(tokenizer):
    from experiments.gate1_14_sdar_runtime import encode
    r32, r4, gold4, he, ident = load_sources()
    out = {}
    out["ruler32k"] = [dict(id=r["id"], task=r["task"], task_base=r["task_base"], seed=r["seed"], budget=r["budget"],
                            ids=encode(tokenizer, r["prompt"], r["answer_prefix"]), outputs=r["outputs"])
                       for r in r32]
    rows4 = []
    for r in r4:
        g = gold4[r["id"]]
        rows4.append(dict(id=r["id"], task=r["task"], task_base=g["task_base"], seed=r["seed"], budget=r["budget"],
                          ids=encode(tokenizer, r["prompt"]), outputs=g["outputs"]))
    out["ruler4k"] = rows4
    out["humaneval"] = [dict(id=r["id"], task="humaneval", seed=42, budget=HE_CAP,
                             ids=encode(tokenizer, r["prompt"]), problem=r["gold"]) for r in he]
    return out, ident


def audit(rendered, ident, tokenizer_sha):
    panels = {}
    for name, rows in rendered.items():
        lens = [len(r["ids"]) for r in rows]
        caps = [r["budget"] for r in rows]
        totals = [a + b for a, b in zip(lens, caps)]
        over = [t for t in totals if t > NATIVE_WINDOW]
        panels[name] = dict(requests=len(rows), tasks=dict(Counter(r["task"] for r in rows)),
                            prompt_tokens_min=min(lens), prompt_tokens_max=max(lens),
                            prompt_tokens_mean=round(statistics.mean(lens), 1),
                            cap_tokens=sorted(set(caps)), prompt_plus_cap_max=max(totals),
                            beyond_native_window_32768=len(over),
                            beyond_native_window_max_excess=(max(over) - NATIVE_WINDOW) if over else 0,
                            source=ident[name])
    return dict(gate="1.14", stage="stage2_dense_sanity", model="JetLM/SDAR-8B-Chat-b32",
                tokenizer_files_sha256=tokenizer_sha, panels=panels,
                rule=("RULER 32K prompts are not clipped; any request with prompt + cap > 32768 is disclosed here and "
                      "runs at its exact positions"),
                gate2_reserves_opened=False)


def main():
    from experiments import gate1_14_common as g
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(g.SDAR_DIR))
    ap.add_argument("--audit", default=str(g.S2 / "prompt_length_audit.json"))
    args = ap.parse_args()
    g.assert_frozen()
    import os
    os.umask(0o077)
    from experiments.gate1_14_sdar_runtime import install_compat
    install_compat()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok_sha = {f: g.sha(Path(args.model) / f) for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json",
                                                        "merges.txt", "chat_template.jinja")}
    rendered, ident = render(tok)
    priv = g.private_dir(g.PRIVATE / "rendered")
    files = {}
    for name, rows in rendered.items():
        path = priv / f"{name}.json"
        data = json.dumps(rows).encode()
        path.write_bytes(data)
        path.chmod(0o600)
        files[name] = sha_bytes(data)
    rep = audit(rendered, ident, tok_sha)
    rep["rendered_private_sha256"] = files
    g.write(Path(args.audit), rep, exist_ok=True)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "source"} for k, v in rep["panels"].items()},
                     indent=1))


if __name__ == "__main__":
    main()
