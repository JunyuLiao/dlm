"""Gate 1.14 Stage 0: clean, privacy-scanned local Git commits of the verified Gate 0-1.13 work (no push).

``python -m experiments.gate1_14_stage0 select <1|2>``
    Print the pre-registered path set of Commit 1 (production code and tests, Gates 0-1.13) or Commit 2
    (governance specs, ledgers and the sanitized public Gate 0-1.13 reports), one path per line.
``python -m experiments.gate1_14_stage0 scan <label>``
    Zero-finding privacy scan of every *staged* file (``git diff --cached --name-only``) -> ``stage0_git_commit/
    attempt002/privacy_scan_<label>.json``; exits non-zero on any finding.
``python -m experiments.gate1_14_stage0 receipt <sha1> <sha2>``
    ``stage0_git_commit/attempt002/git_commit_receipt.json`` (commit SHAs, file counts, scan results, frozen
    kernel hashes, Global_Supervisor byte identity).
    (These ran on 2026-12-09 writing to attempt001; the files were moved unchanged to attempt002 because attempt001
    holds an earlier session's blocked closeout: see ``attempt001/overwritten_files.json``.)

Commit 2's report selection per study: every non-ignored file under ``final_report/`` plus the stage-level
receipts, frozen specs, decisions, plans and summaries that sit directly in ``<study>/<stage>/attemptNNN/``.
Per-request audit / policy / record JSONL, queue scripts and logs, worker snapshots, reservation leases, and every
``private`` / ``private_cache`` / ``cache`` path are never staged.
"""
import argparse
import fnmatch
import json
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]

# Raw prompt / generation / token fields (the Gate 1.7 rule) ...
FORBIDDEN_FIELDS = re.compile(r'"(prompt|text|gold|outputs|answer|completion|prediction|answer_prefix)"\s*:\s*["\[]'
                              r'|"(ids|tokens|input_ids|token_ids|output_ids)"\s*:\s*\[\s*\d')
# ... plus credentials and key material.
CREDENTIALS = re.compile(r"hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{32,}"
                         r"|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|xox[abpr]-[A-Za-z0-9-]{20,}")
BINARY_SUFFIX = {".pt", ".pth", ".npy", ".npz", ".safetensors", ".bin", ".pkl", ".pickle", ".parquet", ".arrow"}
PRIVATE_PARTS = {"private", "private_cache", "cache"}
MAX_BYTES = 8 << 20

C1_PATTERNS = ("experiments/gate0_*.py", "experiments/gate1_*.py",
               "experiments/diffusiongemma_graphwalks_20261121/runner.py",
               "scripts/gate0_*.py", "scripts/gate1_*.py",
               "tests/test_gate0_*.py", "tests/test_gate1_*.py", "tests/test_dg_longbench_top128.py",
               ".gitignore")
C1_EXCLUDE = ("experiments/gate1_14_*", "tests/test_gate1_14_*")
C2_FILES = ("HANDOFF.md", "docs/DECISIONS.md", "docs/RESULTS_LEDGER.md", "docs/LLADA_CGATE_RECALIBRATION_20261113.md")
C2_STUDIES = ("gate0_baseline_defect_20261123", "gate0_5_sota_validation_20261127", "gate1_bvsa_poc_20261128",
              "gate1_5_tail_diag_20261202", "gate1_5b_jdtc_val_20261203", "gate1_6_wave_jdtc_20261203",
              "gate1_6b_wave_jtc_freeze_20261204", "gate1_7_dllm_native_alg_20261205",
              "gate1_8_commit_sync_fast_20261205", "gate1_9_sublinear_rmass_20261206",
              "gate1_10_fp8_floored_r1_20261207", "gate1_11_finalize_fp8_allrow_20261207",
              "gate1_11b_verify_f1_lse_20261208", "gate1_12_l2mr_lossless_20261208",
              "gate1_13_principled_alloc_fast_lse_20261208", "wave_jtc_neutral_review_20261204")
STAGE_NAMES = ("receipt.json", "final_complete.json", "summary.md", "README.md", "go_no_go.json")
STAGE_GLOBS = ("frozen_*.json", "*spec*.json", "*protocol*.json", "*decision*.json", "*_plan.json", "*plan*.json",
               "*adoption*.json", "*verdict*.json", "*summary*.json", "*summary*.md")
SELECT_MAX_BYTES = 4 << 20                    # per-event diagnostic dumps above this stay local (listed in receipt)
STAGE_SKIP_DIRS = {"queue", "reservation", "logs", "worker"}


def git(*args, check=True):
    return subprocess.run(["git", *args], cwd=REPO, check=check, capture_output=True, text=True).stdout


def candidates():
    """Untracked (not ignored) plus modified tracked paths."""
    untracked = git("ls-files", "--others", "--exclude-standard").splitlines()
    modified = git("diff", "--name-only").splitlines()
    return sorted(set(untracked) | set(modified))


def _match(path, patterns):
    return any(fnmatch.fnmatchcase(path, p) for p in patterns)


def commit1(paths=None):
    paths = candidates() if paths is None else paths
    return [p for p in paths if _match(p, C1_PATTERNS) and not _match(p, C1_EXCLUDE) and "/" not in p.split("/", 1)[-1]
            or p == "experiments/diffusiongemma_graphwalks_20261121/runner.py"]


def report_file(path):
    """Commit 2 report selection for a path under ``results/<study>/``."""
    parts = path.split("/")
    if len(parts) < 3 or parts[0] != "results" or parts[1] not in C2_STUDIES:
        return False
    if PRIVATE_PARTS & set(parts) or Path(path).suffix in BINARY_SUFFIX or Path(path).suffix == ".log":
        return False
    if (REPO / path).is_file() and (REPO / path).stat().st_size > SELECT_MAX_BYTES:
        return False
    rest = parts[2:]
    if "final_report" in rest:
        return True
    if parts[1] == "wave_jtc_neutral_review_20261204":
        return True
    if len(rest) == 1:                        # study-level README / summary / spec
        return rest[0] in STAGE_NAMES or _match(rest[0], STAGE_GLOBS)
    if len(rest) == 3 and re.fullmatch(r"attempt\d{3}", rest[1]) and rest[0] not in STAGE_SKIP_DIRS:
        return rest[2] in STAGE_NAMES or _match(rest[2], STAGE_GLOBS)
    return False


def oversize_reports(paths=None):
    """Report files that would be selected but exceed ``SELECT_MAX_BYTES`` (kept local, listed in the receipt)."""
    paths = candidates() if paths is None else paths
    saved = globals()["SELECT_MAX_BYTES"]
    globals()["SELECT_MAX_BYTES"] = 1 << 62
    try:
        big = [p for p in paths if report_file(p) and (REPO / p).stat().st_size > saved]
    finally:
        globals()["SELECT_MAX_BYTES"] = saved
    return sorted(big)


def commit2(paths=None, *, with_conflicts=False):
    """Commit 2 paths. Report files that trip the raw field scanner are never staged (no reviewed exceptions):
    they stay local and are listed in the receipt (``with_conflicts=True`` returns ``(paths, conflicts)``)."""
    paths = candidates() if paths is None else paths
    out = [p for p in paths if p in C2_FILES or p.startswith("Global_Supervisor/") or report_file(p)]
    conflicts = sorted({f["file"] for f in scan_paths([p for p in out if p.startswith("results/")])})
    out = sorted(p for p in out if p not in conflicts)
    return (out, conflicts) if with_conflicts else out


def scan_paths(paths):
    findings = []
    for rel in paths:
        path = REPO / rel
        parts = set(Path(rel).parts)
        if PRIVATE_PARTS & parts:
            findings.append(dict(file=rel, rule="private_path"))
            continue
        if not path.exists():                 # staged deletion
            continue
        if path.is_symlink():
            findings.append(dict(file=rel, rule="symlink"))
            continue
        if path.suffix in BINARY_SUFFIX:
            findings.append(dict(file=rel, rule="binary_tensor_or_dataset"))
            continue
        size = path.stat().st_size
        if size > MAX_BYTES:
            findings.append(dict(file=rel, rule="oversize", bytes=size))
            continue
        data = path.read_bytes()
        if b"\x00" in data[:8192]:
            findings.append(dict(file=rel, rule="binary_content"))
            continue
        text = data.decode("utf-8", errors="replace")
        hit = FORBIDDEN_FIELDS.search(text)
        if hit:
            findings.append(dict(file=rel, rule="raw_text_or_token_field", field=hit.group(1) or hit.group(2)))
        hit = CREDENTIALS.search(text)
        if hit:
            findings.append(dict(file=rel, rule="credential_pattern"))
    return findings


def staged():
    return git("diff", "--cached", "--name-only").splitlines()


def gs_identity():
    """``Global_Supervisor/`` byte identity: every file's sha256 and whether the working tree differs from HEAD/index."""
    from experiments.gate1_14_common import sha
    files = sorted(p for p in (REPO / "Global_Supervisor").rglob("*") if p.is_file())
    return {str(p.relative_to(REPO)): sha(p) for p in files}


def main():
    from experiments import gate1_14_common as g
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("which", choices=("1", "2"))
    s = sub.add_parser("scan")
    s.add_argument("label")
    s = sub.add_parser("receipt")
    s.add_argument("sha1")
    s.add_argument("sha2")
    args = ap.parse_args()
    frozen = g.assert_frozen()
    if args.cmd == "select":
        print("\n".join(commit1() if args.which == "1" else commit2()))
        return
    g.S0.mkdir(parents=True, exist_ok=True)
    if args.cmd == "scan":
        paths = staged()
        findings = scan_paths(paths)
        stat = git("diff", "--cached", "--stat").splitlines()
        res = dict(label=args.label, staged_files=len(paths), findings=findings, passed=not findings,
                   rules=["gate1_7 raw-text/token field regex", "credential patterns", "no private/cache paths",
                          "no tensors/datasets/binaries", f"<= {MAX_BYTES} bytes", "no symlinks"],
                   diff_cached_stat_tail=stat[-1] if stat else "", frozen_kernels=frozen,
                   global_supervisor_sha256=gs_identity())
        g.write(g.S0 / f"privacy_scan_{args.label}.json", res)
        print(json.dumps(dict(label=args.label, staged=len(paths), findings=len(findings)), indent=1))
        for f in findings[:50]:
            print(f)
        if findings:
            raise SystemExit(1)
        return
    scans = {lab: g.read(g.S0 / f"privacy_scan_{lab}.json") for lab in ("commit1", "commit2")}
    counts = {}
    for name, sha_ in (("commit1", args.sha1), ("commit2", args.sha2)):
        files = git("show", "--name-only", "--format=", sha_).split()
        counts[name] = dict(sha=git("rev-parse", sha_).strip(), files=len(files),
                            subject=git("log", "-1", "--format=%s", sha_).strip())
    gs_diff = git("status", "--porcelain", "Global_Supervisor/").strip()
    receipt = dict(gate="1.14", stage="stage0_git_commit", branch=git("branch", "--show-current").strip(),
                   base_commit="e182b410941418e837ff5a9f45c76954079f1a30", commits=counts,
                   pushed=False, privacy_scans={k: dict(staged_files=v["staged_files"], findings=len(v["findings"]),
                                                       passed=v["passed"]) for k, v in scans.items()},
                   privacy_findings_total=sum(len(v["findings"]) for v in scans.values()),
                   frozen_kernels=frozen, frozen_kernels_match=True,
                   global_supervisor_unmodified=gs_diff == "" and scans["commit2"]["global_supervisor_sha256"]
                   == gs_identity(), global_supervisor_sha256=gs_identity(),
                   head_after=git("rev-parse", "HEAD").strip(),
                   reports_kept_local_scanner_conflict=commit2(with_conflicts=True)[1],
                   reports_kept_local_oversize={p: (REPO / p).stat().st_size for p in oversize_reports()},
                   selection_rule=dict(commit1=list(C1_PATTERNS), commit2_files=list(C2_FILES),
                                       commit2_studies=list(C2_STUDIES), stage_names=list(STAGE_NAMES),
                                       stage_globs=list(STAGE_GLOBS), select_max_bytes=SELECT_MAX_BYTES))
    g.write(g.S0 / "git_commit_receipt.json", receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != "global_supervisor_sha256"}, indent=1))


if __name__ == "__main__":
    main()
