"""Gate 1.12 SHA-256 receipts and the Stage 1 kernel-test receipt.

``python -m experiments.gate1_12_receipts receipt <stage_dir> [--name receipt.json] [--extra key=json ...]``
    The Gate 1.11 receipt writer (``gate1_11_receipts.main``, read-only) with its source list extended to the
    Gate 1.12 modules and tests: SHA-256 of every artifact under the directory (private files hashed, never
    copied), of every Gate 1.11 / 1.12 source and test file, the Gate 1.7 privacy scan (no raw prompt / generation /
    token fields in public text artifacts, every ``private/`` directory mode 0700) and the asserted frozen Gate 1.11
    kernel hash.
``python -m experiments.gate1_12_receipts stage1``
    Parses ``stage1_kernels/attempt001/kernel_tests_junit.xml`` (Gate 1.12 kernel + policy tests on the H100),
    requires every collected test to pass with >= 80 CUDA tests incl. the zero-recompile / one-graph tests, and
    writes ``stage1_kernels/attempt001/receipt.json``.
"""
import argparse
import json
import sys

sys.dont_write_bytecode = True


# Reviewed false positives of the Gate 1.7 field-name privacy scan: study-relative file -> {JSON key path: (module
# constant, key)}. A finding in such a file is excepted only if EVERY forbidden-named key in it sits at a listed path
# and its value equals the pre-registered constant in ``gate1_12_stage0`` (rule descriptions, not prompts or output).
REVIEWED = {"stage0_forensic/attempt001/stage0_decision.json": {("fp8_rule", "text"): ("FP8_RULE", "text"),
                                                                ("l2_rule", "text"): ("L2_RULE", "text")}}
FORBIDDEN_KEYS = {"prompt", "text", "gold", "outputs", "answer", "completion", "prediction", "answer_prefix", "ids",
                  "tokens", "input_ids", "token_ids", "output_ids"}


def _paths(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield path + (k,), v
            yield from _paths(v, path + (k,))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _paths(v, path + (i,))


def reviewed_privacy(root):
    """The Gate 1.7 scan of ``root`` plus the mechanical REVIEWED exceptions; returns the reviewed result."""
    from pathlib import Path
    from experiments import gate1_7_receipts as r7
    from experiments import gate1_12_common as g12
    from experiments import gate1_12_stage0 as s0
    root = Path(root).resolve()
    base = r7.privacy_scan(root)
    study = g12.STUDY.resolve()
    residual, excepted = [], []
    for f in base["public_raw_text_findings"]:
        path = (root / f["file"]).resolve()
        rel = str(path.relative_to(study)) if path.is_relative_to(study) else None
        allowed = REVIEWED.get(rel)
        ok = False
        if allowed is not None:
            doc = json.loads(path.read_text())
            hits = {p: v for p, v in _paths(doc) if isinstance(p[-1], str) and p[-1] in FORBIDDEN_KEYS}
            ok = bool(hits) and all(p in allowed and v == getattr(s0, allowed[p][0])[allowed[p][1]]
                                    for p, v in hits.items())
        (excepted if ok else residual).append(dict(f, study_path=rel))
    return dict(raw_gate1_7_passed=base["passed"], excepted_reviewed=excepted, residual_findings=residual,
                private_dirs_not_0700=base["private_dirs_not_0700"],
                passed=not residual and not base["private_dirs_not_0700"],
                rule="field-name scan of gate1_7_receipts.privacy_scan; exceptions only via gate1_12_receipts.REVIEWED "
                     "(value must equal the pre-registered source constant)")


def receipt(stage, name="receipt.json", extra=()):
    from experiments import gate1_11_receipts as r
    from experiments import gate1_12_common as g12
    kernel = g12.assert_g111_kernel()
    extra_sources = sorted([*g12.REPO.glob("experiments/gate1_12_*.py"), *g12.REPO.glob("tests/test_gate1_12_*.py")])
    r.SOURCES = sorted(set(r.SOURCES) | set(extra_sources))
    argv = ["gate1_12_receipts", str(stage), "--name", name,
            "--extra", f"frozen_g111_kernel_sha256={json.dumps(kernel)}", "--extra", 'gate="1.12"']
    for item in extra:
        argv += ["--extra", item]
    saved, sys.argv = sys.argv, argv
    try:
        r.main()
    finally:
        sys.argv = saved
    from pathlib import Path
    out = Path(stage).resolve() / name
    doc = json.loads(out.read_text())
    doc["privacy_reviewed"] = reviewed_privacy(stage)
    out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")


def stage1():
    from experiments import gate1_12_common as g12
    from experiments.gate1_12_report import kernel_tests
    rel = str(g12.S1.relative_to(g12.REPO))
    kt = kernel_tests(f"{rel}/kernel_tests_junit.xml", f"{rel}/kernel_tests.txt")
    print(json.dumps(kt, indent=1))
    receipt(g12.S1, extra=[f"kernel_tests={json.dumps(kt)}",
                           f'command={json.dumps("pytest -q tests/test_gate1_12_kernels.py tests/test_gate1_12_policy.py")}'])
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
    p = sub.add_parser("privacy", help="study-wide reviewed privacy scan -> final_report/attempt001/privacy_scan.json")
    args = parser.parse_args()
    if args.cmd == "receipt":
        receipt(args.stage, args.name, args.extra)
    elif args.cmd == "privacy":
        from experiments import gate1_12_common as g12
        res = reviewed_privacy(g12.STUDY)
        g12.FINAL.mkdir(parents=True, exist_ok=True)
        (g12.FINAL / "privacy_scan.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
        print(json.dumps({k: v for k, v in res.items() if k != "rule"}, indent=1))
    else:
        stage1()


if __name__ == "__main__":
    main()
