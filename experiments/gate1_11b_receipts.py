"""Gate 1.11B SHA-256 receipts and the Stage 0 kernel-hygiene receipt.

``python -m experiments.gate1_11b_receipts receipt <stage_dir> [--name receipt.json] [--extra key=json ...]``
    The Gate 1.11 receipt writer (``gate1_11_receipts.main``, read-only) with its source list extended to the
    Gate 1.11B wrappers and tests: SHA-256 of every artifact under the directory (private files hashed, never
    copied), of every Gate 1.11 / 1.11B source and test file, the Gate 1.7 privacy scan, and the asserted frozen
    kernel hash ``frozen_kernel_sha256``.
``python -m experiments.gate1_11b_receipts stage0``
    Parses ``stage0_kernel_hygiene/attempt001/kernel_tests_junit.xml`` (Gate 1.11 kernel + policy tests run on the
    frozen kernel), requires 94 / 94 passed including the zero-recompile / one-graph tests, re-asserts the kernel
    hash and writes ``stage0_kernel_hygiene/attempt001/receipt.json``.
"""
import argparse
import json
import sys

sys.dont_write_bytecode = True


def receipt(stage, name="receipt.json", extra=()):
    from experiments import gate1_11_receipts as r
    from experiments import gate1_11b_common as b
    kernel = b.assert_kernel()
    extra_sources = sorted([*b.REPO.glob("experiments/gate1_11b_*.py"), *b.REPO.glob("tests/test_gate1_11b_*.py")])
    r.SOURCES = sorted(set(r.SOURCES) | set(extra_sources))
    argv = ["gate1_11b_receipts", str(stage), "--name", name,
            "--extra", f"frozen_kernel_sha256={json.dumps(kernel)}", "--extra", 'gate="1.11B"']
    for item in extra:
        argv += ["--extra", item]
    saved, sys.argv = sys.argv, argv
    try:
        r.main()
    finally:
        sys.argv = saved


def stage0():
    from experiments import gate1_11b_common as b
    from experiments.gate1_11b_report import kernel_tests
    rel = str(b.S0.relative_to(b.REPO))
    kt = kernel_tests(f"{rel}/kernel_tests_junit.xml", f"{rel}/kernel_tests.txt")
    print(json.dumps(kt, indent=1))
    receipt(b.S0, extra=[f"kernel_tests={json.dumps(kt)}",
                         f'command={json.dumps("pytest -q tests/test_gate1_11_kernels.py tests/test_gate1_11_policy.py")}'])
    if not kt["passed"]:
        raise SystemExit("Stage 0 kernel hygiene FAILED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("receipt")
    p.add_argument("stage")
    p.add_argument("--name", default="receipt.json")
    p.add_argument("--extra", action="append", default=[])
    sub.add_parser("stage0")
    args = parser.parse_args()
    if args.cmd == "receipt":
        receipt(args.stage, args.name, args.extra)
    else:
        stage0()


if __name__ == "__main__":
    main()
