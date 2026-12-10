"""Gate 1.13 SHA-256 receipts, the Stage 1 kernel-test receipt and the study-wide privacy scan.

``python -m experiments.gate1_13_receipts receipt <stage_dir> [--name receipt.json] [--extra key=json ...]``
    The Gate 1.11 receipt writer (``gate1_11_receipts.main``, read-only) with its source list extended to the
    Gate 1.13 modules and tests: SHA-256 of every artifact under the directory (private files hashed, never
    copied), of every Gate 1.11 / 1.13 source and test file, the Gate 1.7 privacy scan (no raw prompt / generation /
    token fields in public text artifacts, every ``private/`` directory mode 0700) and the asserted frozen Gate 1.11
    kernel hash.
``python -m experiments.gate1_13_receipts stage1``
    Parses ``stage1_kernels/attempt001/kernel_tests_junit.xml`` (Gate 1.13 kernel + policy tests on the H100),
    requires every collected test to pass with >= 100 CUDA tests incl. the zero-recompile / one-graph tests, and
    writes ``stage1_kernels/attempt001/receipt.json``.
``python -m experiments.gate1_13_receipts privacy``
    Study-wide Gate 1.7 privacy scan -> ``final_report/attempt001/privacy_scan.json`` (no exceptions: Gate 1.13
    public JSON uses no forbidden field names).
"""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True


def privacy(root):
    from experiments import gate1_7_receipts as r7
    base = r7.privacy_scan(Path(root).resolve())
    return dict(raw_gate1_7_passed=base["passed"], findings=base["public_raw_text_findings"],
                private_dirs_not_0700=base["private_dirs_not_0700"], passed=base["passed"],
                rule="field-name scan of gate1_7_receipts.privacy_scan (raw pass required; no reviewed exceptions)")


def receipt(stage, name="receipt.json", extra=()):
    from experiments import gate1_11_receipts as r
    from experiments import gate1_13_common as g13
    kernel = g13.assert_g111_kernel()
    extra_sources = sorted([*g13.REPO.glob("experiments/gate1_13_*.py"), *g13.REPO.glob("tests/test_gate1_13_*.py")])
    r.SOURCES = sorted(set(r.SOURCES) | set(extra_sources))
    argv = ["gate1_13_receipts", str(stage), "--name", name,
            "--extra", f"frozen_g111_kernel_sha256={json.dumps(kernel)}", "--extra", 'gate="1.13"']
    for item in extra:
        argv += ["--extra", item]
    saved, sys.argv = sys.argv, argv
    try:
        r.main()
    finally:
        sys.argv = saved


def stage1():
    from experiments import gate1_13_common as g13
    from experiments.gate1_13_report import kernel_tests
    rel = str(g13.S1.relative_to(g13.REPO))
    kt = kernel_tests(f"{rel}/kernel_tests_junit.xml", f"{rel}/kernel_tests.txt")
    print(json.dumps(kt, indent=1))
    receipt(g13.S1, extra=[f"kernel_tests={json.dumps(kt)}",
                           f'command={json.dumps("pytest -q tests/test_gate1_13_kernels.py tests/test_gate1_13_policy.py")}'])
    if not kt["passed"]:
        raise SystemExit("Stage 1 kernel tests FAILED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("receipt")
    p.add_argument("stage")
    p.add_argument("--name", default="receipt.json")
    p.add_argument("--extra", action="append", default=[])
    sub.add_parser("stage1")
    sub.add_parser("privacy")
    args = parser.parse_args()
    if args.cmd == "receipt":
        receipt(args.stage, args.name, args.extra)
    elif args.cmd == "privacy":
        from experiments import gate1_13_common as g13
        res = privacy(g13.STUDY)
        g13.FINAL.mkdir(parents=True, exist_ok=True)
        (g13.FINAL / "privacy_scan.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
        print(json.dumps({k: v for k, v in res.items() if k != "rule"}, indent=1))
    else:
        stage1()


if __name__ == "__main__":
    main()
