"""Gate 1.11 SHA-256 receipts for a stage directory and the Gate 1.11 source files.

``python -m experiments.gate1_11_receipts <stage_dir> [--extra key=json ...]`` writes
``<stage_dir>/receipt.json`` (or ``--name``): SHA-256 of every artifact under the directory (private files are
hashed, never copied), of every Gate 1.11 source and test file, and the Gate 1.7 privacy scan
(``gate1_7_receipts.privacy_scan``, read-only): no raw prompt / generation / token fields in public text
artifacts and every ``private/`` directory mode 0700.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from experiments.gate1_7_receipts import is_private, privacy_scan, sha

REPO = Path(__file__).resolve().parents[1]
SOURCES = sorted([*REPO.glob("experiments/gate1_11_*.py"), *REPO.glob("tests/test_gate1_11_*.py")])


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
