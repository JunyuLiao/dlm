"""Gate 1.7 SHA-256 receipts for a stage directory and the Gate 1.7 source files.

``python -m experiments.gate1_7_receipts <stage_dir> [--extra key=value ...]``
writes ``<stage_dir>/receipt.json`` with SHA-256 of every artifact under the
directory (private files are hashed, never copied) and of every Gate 1.7
source and test file, plus a privacy scan of public text artifacts.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat

REPO = Path(__file__).resolve().parents[1]
SOURCES = sorted([*REPO.glob("experiments/gate1_7_*.py"), *REPO.glob("tests/test_gate1_7_*.py")])
TEXT = {".json", ".jsonl", ".md", ".csv", ".txt", ".log", ".py", ".sh"}
# Raw prompt/generation fields that must never appear in public artifacts.
FORBIDDEN = re.compile(r'"(prompt|text|gold|outputs|answer|completion|prediction|answer_prefix)"\s*:\s*["\[]'
                       r'|"(ids|tokens|input_ids|token_ids|output_ids)"\s*:\s*\[\s*\d')


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_private(path, root):
    return "private" in path.relative_to(root).parts


def privacy_scan(root):
    """Public text artifacts must not carry raw text fields; private dirs must be 0700."""
    findings, private_modes = [], {}
    for path in sorted(root.rglob("*")):
        if path.is_dir() and path.name == "private":
            private_modes[str(path.relative_to(root))] = oct(stat.S_IMODE(path.stat().st_mode))
        if not path.is_file() or is_private(path, root) or path.suffix not in TEXT:
            continue
        if path.name == "receipt.json":
            continue
        if path.stat().st_size > 64 << 20:
            continue
        text = path.read_text(errors="replace")
        hit = FORBIDDEN.search(text)
        if hit:
            findings.append(dict(file=str(path.relative_to(root)), field=hit.group(1) or hit.group(2)))
    bad_modes = {k: v for k, v in private_modes.items() if v != "0o700"}
    return dict(public_raw_text_findings=findings, private_dirs=private_modes, private_dirs_not_0700=bad_modes,
                passed=not findings and not bad_modes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--name", default="receipt.json")
    parser.add_argument("--extra", action="append", default=[], help="key=json-value")
    args = parser.parse_args()
    root = args.stage.resolve()
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != args.name and not path.name.endswith(".tmp"):
            files[str(path.relative_to(root))] = dict(sha256=sha(path), bytes=path.stat().st_size,
                                                      private=is_private(path, root))
    receipt = dict(stage=str(root.relative_to(REPO)), utc=datetime.now(timezone.utc).isoformat(),
                   artifact_count=len(files), artifacts=files,
                   source_sha256={str(p.relative_to(REPO)): sha(p) for p in SOURCES},
                   privacy=privacy_scan(root))
    for item in args.extra:
        key, value = item.split("=", 1)
        receipt[key] = json.loads(value)
    out = root / args.name
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, out)
    print(out, "artifacts", len(files), "privacy", receipt["privacy"]["passed"])


if __name__ == "__main__":
    main()
