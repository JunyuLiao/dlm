"""Gate 1.14 Stage 5 report (CPU): Stage 3 matrix, paired bootstrap, E2E tables, hygiene, privacy scan and the
mechanical GO / NO-GO verdict of the handoff.

``python -m experiments.gate1_14_report hygiene``   -> ``final_report/attempt002/hygiene.json``
``python -m experiments.gate1_14_report privacy``   -> ``final_report/attempt002/privacy_scan.json`` (every public
    file of the study directory, every ``experiments/gate1_14_*.py`` / ``tests/test_gate1_14_*.py``; no exceptions)
``python -m experiments.gate1_14_report final``     -> ``stage3_matrix.csv``, ``paired_comparisons.json``,
    ``sdar_e2e_probe.csv``, ``e2e_parity.json``, ``go_no_go.json``
``python -m experiments.gate1_14_report complete``  -> ``receipt.json`` + ``final_complete.json`` (after
    ``summary.md`` and ``gpu_release_verification.json`` exist and pass)
"""
import csv
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
CELLS = (("ruler32k_90", "ruler32k", 90), ("ruler32k_95", "ruler32k", 95), ("ruler4k_97", "ruler4k", 97),
         ("humaneval_50", "humaneval", 50))
ARMS = ("allkept_fa4", "em:1", "fsem:1", "em:2", "geo:2:disc=fast")
GEO = "geo:2:disc=fast"
S4_RUN = "stage4_sdar_e2e/attempt002"   # attempt001 failed before any measurement (relative --stage3 path); retained
FORBIDDEN_KEYS = re.compile(r'"(text|prompt|completion|answer|gold)"\s*:')
REQUIRED_FINAL = ("summary.md", "go_no_go.json", "stage3_matrix.csv", "paired_comparisons.json", "sdar_e2e_probe.csv",
                  "e2e_parity.json", "hygiene.json", "privacy_scan.json", "gpu_release_verification.json")


def leaf(arm):
    return arm.replace(":", "_").replace("=", "-")


def rel(p):
    return str(Path(p).resolve().relative_to(REPO))


def arm_dir(g, cell, panel, arm):
    if arm == "allkept_fa4" and panel in ("ruler32k", "humaneval"):
        return g.S2 / f"{panel}_dense" / "allkept_fa4"
    return g.S3 / cell / leaf(arm)


def load(d):
    recs = [json.loads(x) for x in (d / "records.jsonl").read_text().splitlines()]
    return recs, json.loads((d / "score.json").read_text()), json.loads((d / "final_complete.json").read_text())


def summarize(recs, score, panel):
    acc = [r["accounting"] for r in recs]
    elig = sum(a["eligible_tiles"] for a in acc)
    kept = sum(a["kept_tiles"] for a in acc)
    opt = sum(a["optional_tiles"] for a in acc)
    kopt = sum(a["kept_optional_tiles"] for a in acc)
    ref = sum(a["refresh_layer_calls"] for a in acc)
    lc = sum(a["denoise_layer_calls"] for a in acc)
    n, c = sum(r["N"] for r in recs), sum(r["C"] for r in recs)
    clean = [r for r in recs if "clean_S_seconds" in r]
    s = dict(n=len(recs), accuracy=score["accuracy"], global_skip=1 - kept / elig if elig else 0.,
             optional_skip=1 - kopt / opt if opt else 0., eligible_tiles=elig, kept_tiles=kept,
             N=n / len(recs), C=c / len(recs), N_over_C=n / c, T=sum(r["T"] for r in recs) / len(recs),
             refresh_fraction_layer_calls=ref / lc if lc else 0.,
             early_eos=sum(r["early_eos"] for r in recs), early_eos_rate=sum(r["early_eos"] for r in recs) / len(recs),
             finished_rate=sum(r["finished"] for r in recs) / len(recs),
             at_cap_rate=sum(r["at_cap"] for r in recs) / len(recs), clean_requests=len(clean))
    if clean:
        cn = sum(r["N"] for r in clean)
        s.update(S=sum(r["clean_S_seconds"] for r in clean) / len(clean),
                 W=sum(r["clean_W_seconds"] for r in clean) / len(clean),
                 S_over_N_ms=1000 * sum(r["clean_S_seconds"] for r in clean) / cn,
                 clean_N_over_C=cn / sum(r["C"] for r in clean),
                 timed_compile_capture=sum(sum(r["timed_compile_capture"].values()) for r in clean),
                 discarded_compiling_replays=sum(r.get("discarded_compiling_replays", 0) for r in clean))
    if panel == "humaneval":
        s.update(pass_at_1=score["pass_at_1"], parse_fail=sum(r["parse_fail"] for r in recs),
                 parse_fail_rate=sum(r["parse_fail"] for r in recs) / len(recs))
    else:
        s.update(per_task=score["scores"], sample_mean_equal_task=equal_task(recs))
    return s


def equal_task(recs):
    by = {}
    for r in recs:
        by.setdefault(r["task"], []).append(r["score"])
    return sum(sum(v) / len(v) for v in by.values()) / len(by)


def bootstrap(a_recs, b_recs, panel, draws=10000, seed=1729):
    """Paired stratified bootstrap of ``a - b`` (equal-task average for RULER strata = task; HumanEval one stratum)."""
    b_by = {r["id"]: r for r in b_recs}
    pairs = [(r["task"] if panel != "humaneval" else "all", r["score"], b_by[r["id"]]["score"]) for r in a_recs]
    strata = {}
    for t, x, y in pairs:
        strata.setdefault(t, []).append(x - y)
    arrays = [np.asarray(v, dtype=float) for v in strata.values()]
    point = float(np.mean([v.mean() for v in arrays]))
    rng = np.random.default_rng(seed)
    acc = np.zeros(draws)
    for v in arrays:
        idx = rng.integers(0, len(v), (draws, len(v)))
        acc += v[idx].mean(1)
    acc /= len(arrays)
    lo, hi = np.quantile(acc, (.025, .975))
    return dict(diff=point, ci_lo=float(lo), ci_hi=float(hi), strata=len(arrays), pairs=len(pairs), draws=draws,
                seed=seed)


def cells(g):
    out = {}
    for cell, panel, target in CELLS:
        summ, recs, srcs = {}, {}, {}
        for arm in ARMS:
            d = arm_dir(g, cell, panel, arm)
            if not (d / "final_complete.json").exists():
                continue
            r, sc, fc = load(d)
            recs[arm] = r
            summ[arm] = summarize(r, sc, panel)
            srcs[arm] = dict(dir=rel(d), final_complete_sha256=g.sha(d / "final_complete.json"),
                             reused_stage2=arm == "allkept_fa4" and panel in ("ruler32k", "humaneval"))
        comps = {}
        if GEO in recs:
            for arm in ARMS:
                if arm != GEO and arm in recs:
                    comps[arm] = bootstrap(recs[GEO], recs[arm], panel)
        out[cell] = dict(panel=panel, target=target, summaries=summ, comparisons=comps, sources=srcs)
    return out


def matrix_rows(res):
    rows = []
    for cell, r in res.items():
        for arm, s in r["summaries"].items():
            comp = r["comparisons"].get(arm, {})
            rows.append(dict(
                cell=cell, arm=arm, n=s["n"], accuracy=round(s["accuracy"], 4),
                pass_at_1=round(s["pass_at_1"], 4) if "pass_at_1" in s else "",
                parse_fail_rate=round(s["parse_fail_rate"], 4) if "parse_fail_rate" in s else "",
                early_eos_rate=round(s["early_eos_rate"], 4), global_skip=round(s["global_skip"], 6),
                optional_skip=round(s["optional_skip"], 6), N=round(s["N"], 3), C=round(s["C"], 3),
                N_over_C=round(s["N_over_C"], 4), T=round(s["T"], 2),
                S_over_N_ms=round(s["S_over_N_ms"], 3) if "S_over_N_ms" in s else "",
                S=round(s["S"], 4) if "S" in s else "", W=round(s["W"], 4) if "W" in s else "",
                clean_requests=s["clean_requests"], geo_minus_arm=round(comp["diff"], 3) if comp else "",
                ci_lo=round(comp["ci_lo"], 3) if comp else "", ci_hi=round(comp["ci_hi"], 3) if comp else "",
                source=r["sources"][arm]["dir"]))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------- hygiene / privacy

def hygiene(g):
    leaves = {}
    for d in sorted(list(g.S2.glob("*/*/final_complete.json")) + list(g.S3.glob("*/*/final_complete.json"))):
        recs = [json.loads(x) for x in (d.parent / "records.jsonl").read_text().splitlines()]
        clean = [r for r in recs if "timed_compile_capture" in r]
        leaves[rel(d.parent)] = dict(records=len(recs), clean=len(clean),
                                     timed=sum(sum(r["timed_compile_capture"].values()) for r in clean),
                                     discarded=sum(r.get("discarded_compiling_replays", 0) for r in clean))
    receipts = {}
    bench = g.S1 / "sdar_kernel_bench.json"
    if bench.exists():
        b = json.loads(bench.read_text())
        receipts[rel(bench)] = dict(timed="gate1_13_stage1_bench.paired asserts no capture / compile in the timed "
                                          "rounds", gate_final=b["gate_final"])
    e2e = (g.STUDY / S4_RUN) / "sdar_e2e.json"
    if e2e.exists():
        e = json.loads(e2e.read_text())
        receipts[rel(e2e)] = dict(timed="gate1_7_latency.time_graphs asserts the Gate snapshot is unchanged across "
                                        "the timed rounds", configs={k: v.get("status") for k, v in e["configs"].items()})
    inputs = {}
    for b in sorted(list(g.S2.glob("*/*/binding.json")) + list(g.S3.glob("*/*/binding.json"))):
        x = json.loads(b.read_text())
        inputs.setdefault(x["panel"], set()).add(x["input_sha256"])
    audit = json.loads((g.S2 / "prompt_length_audit.json").read_text())
    sealed_ok = all(len(v) == 1 and next(iter(v)) == audit["rendered_private_sha256"][p] for p, v in inputs.items()) \
        and set(inputs) <= {"ruler32k", "ruler4k", "humaneval"}
    refs = {}
    for f in sorted(REPO.glob("experiments/gate1_14_*.py")):
        t = f.read_text().lower()
        hits = [m for m in ("longbench", "aime26", "graphwalks", "unseen_ruler") if m in t]
        if hits:
            refs[rel(f)] = hits
    ok_leaves = all(v["timed"] == 0 for v in leaves.values()) and len(leaves) >= 4
    return dict(clean_leaves=leaves, timing_receipts=receipts,
                sealed=dict(inputs_opened={p: sorted(v) for p, v in inputs.items()}, matches_rendered_audit=sealed_ok,
                            exposed_only=sorted(inputs), reserve_name_mentions_in_code=refs,
                            reserve_name_mentions_note=(
                                "mentions are refusal / exclusion lists only: gate1_14_common.SEALED_MARKERS (the "
                                "runner's sealed_guard), the Stage 0 commit exclusion patterns and this report's own "
                                "mention check; no Gate 1.14 worker reads any file outside the three rendered cohorts "
                                "and the model / adoption pins"),
                            rule="workers read only the three rendered exposed-dev cohorts (sha-checked against the "
                                 "prompt-length audit); gate1_14_common.sealed_guard refuses reserve names"),
                passed=ok_leaves and sealed_ok)


def public_files(g):
    files = []
    for p in sorted(g.STUDY.rglob("*")):
        r = p.relative_to(g.STUDY)
        if p.is_dir() or {"private", "private_cache", "cache"} & set(r.parts):
            continue
        files.append(rel(p))
    files += [rel(p) for p in sorted(REPO.glob("experiments/gate1_14_*.py"))]
    files += [rel(p) for p in sorted(REPO.glob("tests/test_gate1_14_*.py"))]
    return files


def privacy(g):
    from experiments.gate1_14_stage0 import scan_paths
    files = public_files(g)
    findings = scan_paths(files)
    for f in files:
        p = REPO / f
        if p.suffix in (".json", ".jsonl", ".csv", ".md", ".log", ".txt", ".xml"):
            hit = FORBIDDEN_KEYS.search(p.read_text(errors="replace"))
            if hit:
                findings.append(dict(file=f, rule="forbidden_json_key", field=hit.group(1)))
    modes = {}
    for d in sorted(g.STUDY.rglob("private*")):
        if d.is_dir():
            modes[rel(d)] = oct(d.stat().st_mode & 0o777)
    bad_modes = {k: v for k, v in modes.items() if v != "0o700"}
    return dict(files_scanned=len(files), findings=findings, exceptions=[], private_dir_modes=modes,
                private_dirs_not_0700=bad_modes, private_cache_present=(g.STUDY / "private_cache").exists(),
                models_kept=(g.SDAR_DIR / "config.json").exists(),
                rules="gate1_14_stage0.scan_paths (raw text / token fields, credentials, binaries, symlinks, private "
                      "paths, oversize) + any JSON key named text / prompt / completion / answer / gold",
                passed=not findings and not bad_modes and not (g.STUDY / "private_cache").exists())


# ----------------------------------------------------------------------------- verdict

def verdict(g, res, e2e, par, hyg, priv, rel_doc):
    crit = {}
    s0 = json.loads((g.S0 / "git_commit_receipt.json").read_text())
    bench = json.loads((g.S1 / "sdar_kernel_bench.json").read_text())
    junit = (g.S1 / "kernel_tests_junit.xml").read_text()
    m = re.search(r'<testsuite [^>]*errors="(\d+)" failures="(\d+)" skipped="(\d+)" tests="(\d+)"', junit)
    errors, failures, skipped, tests = (int(x) for x in m.groups())
    zero_findings = s0["privacy_findings_total"] == 0 and s0["global_supervisor_unmodified"] and not s0["pushed"]
    crit["1_provenance_kernels"] = dict(
        commits=s0.get("commits"), privacy_findings_zero=zero_findings, frozen=g.assert_frozen() == g.FROZEN,
        kernel_tests=dict(tests=tests, failures=failures, errors=errors, skipped=skipped),
        fast_lse_min_speedup_32k_128k=bench["min_fast_lse_speedup_32k_128k"],
        passed=zero_findings and failures == 0 and errors == 0 and skipped == 0 and bench["pass_requirement"])
    q = json.loads((g.S2 / "qualification_decision.json").read_text())
    crit["2_qualification_parity"] = dict(qualified=q["qualified"], checks=q["checks"],
                                          hf_parity_cosine_min=par.get("cosine_min"),
                                          hf_parity_argmax_min=par.get("argmax_min"),
                                          passed=bool(q["qualified"] and par.get("pass")))
    acc = {}
    ok = True
    for cell in ("ruler32k_90", "ruler32k_95"):
        sm = res[cell]["summaries"]
        drop = sm["allkept_fa4"]["accuracy"] - sm[GEO]["accuracy"]
        ncr = sm[GEO]["N_over_C"] / sm["allkept_fa4"]["N_over_C"]
        acc[cell] = dict(geo=sm[GEO]["accuracy"], allkept=sm["allkept_fa4"]["accuracy"], drop_pp=drop,
                         nc_ratio=ncr, passed=drop <= 2.5 and ncr <= 1.05)
        ok &= acc[cell]["passed"]
    c4 = res["ruler4k_97"]["comparisons"]
    acc["ruler4k_97"] = dict(vs_em1=c4["em:1"], vs_fsem1=c4["fsem:1"],
                             passed=c4["em:1"]["ci_lo"] > 0 and c4["fsem:1"]["ci_lo"] > 0)
    ok &= acc["ruler4k_97"]["passed"]
    he = res["humaneval_50"]["summaries"]
    ncr = he[GEO]["N_over_C"] / he["allkept_fa4"]["N_over_C"]
    collapse = he[GEO]["early_eos"] >= he["allkept_fa4"]["early_eos"] + 3
    acc["humaneval_50"] = dict(geo=he[GEO]["pass_at_1"], em1=he["em:1"]["pass_at_1"], nc_ratio=ncr,
                               early_eos_geo=he[GEO]["early_eos"], early_eos_allkept=he["allkept_fa4"]["early_eos"],
                               collapse=collapse,
                               passed=he[GEO]["pass_at_1"] > he["em:1"]["pass_at_1"] and ncr <= 1.08 and not collapse)
    ok &= acc["humaneval_50"]["passed"]
    crit["3_accuracy_transfer"] = dict(acc, passed=bool(ok))
    e = {}
    for key, need in (("4x32768@95", 1.40), ("8x32768@95", 1.75)):
        c = e2e["configs"].get(key, {})
        if c.get("status") != "complete":
            e[key] = dict(status=c.get("status", "missing"), passed=False)
            continue
        e[key] = dict(speedup=c["speedup_vs_dense"]["method"], ci=c["ratio_vs_dense"]["method"], required=need,
                      method_over_em2b=c["method_vs_em2b_step"],
                      passed=c["speedup_vs_dense"]["method"] >= need and c["method_vs_em2b_step"]["ci_hi"] < 1.0)
    crit["4_e2e"] = dict(e, passed=all(v["passed"] for v in e.values()))
    gate_ok = hyg["passed"] and e2e.get("gate_final") is not None
    crit["5_hygiene_release"] = dict(hygiene=hyg["passed"], privacy=priv.get("passed"),
                                     release=rel_doc.get("status") if rel_doc else "pending",
                                     gpu_hours=rel_doc.get("gpu_hours") if rel_doc else None,
                                     passed=bool(gate_ok and priv.get("passed") and rel_doc
                                                 and rel_doc.get("status") == "verified"
                                                 and rel_doc.get("hard_cap_met")))
    passed = all(v["passed"] for v in crit.values())
    return dict(gate="1.14", decision="D-047", model="JetLM/SDAR-8B-Chat-b32", frozen_method=GEO,
                verdict="GO" if passed else "NO-GO", criteria=crit,
                failed=[k for k, v in crit.items() if not v["passed"]])


def final():
    from experiments import gate1_14_common as g
    g.assert_frozen()
    out = g.FINAL
    out.mkdir(parents=True, exist_ok=True)
    spec = g.S3 / "frozen_stage3_spec.json"
    res = cells(g)
    g.write(out / "paired_comparisons.json", dict(
        cells={c: dict(comparisons=r["comparisons"], sources=r["sources"]) for c, r in res.items()},
        frozen_spec_sha256=g.sha(spec), bootstrap="10000-draw paired stratified (RULER strata = task, equal-task "
        "average; HumanEval one stratum), seed 1729; diff = geo:2:disc=fast - arm (points)"), exist_ok=True)
    write_csv(out / "stage3_matrix.csv", matrix_rows(res))
    shutil.copyfile((g.STUDY / S4_RUN) / "sdar_e2e_probe.csv", out / "sdar_e2e_probe.csv")
    par = json.loads(((g.STUDY / S4_RUN) / "e2e_parity.json").read_text())
    shutil.copyfile((g.STUDY / S4_RUN) / "e2e_parity.json", out / "e2e_parity.json")
    e2e = json.loads(((g.STUDY / S4_RUN) / "sdar_e2e.json").read_text())
    hyg = json.loads((out / "hygiene.json").read_text())
    priv = json.loads((out / "privacy_scan.json").read_text()) if (out / "privacy_scan.json").exists() else {}
    rp = out / "gpu_release_verification.json"
    rel_doc = json.loads(rp.read_text()) if rp.exists() else None
    go = verdict(g, res, e2e, par, hyg, priv, rel_doc)
    go.update(frozen_spec_sha256=g.sha(spec), summaries={c: r["summaries"] for c, r in res.items()},
              e2e={k: {x: v.get(x) for x in ("status", "label", "speedup_vs_dense", "ratio_vs_dense",
                                               "method_vs_em2b_step", "attention_speedup", "dense_attention_share",
                                               "step_ms", "per_canvas_incl_commit_forward", "splits", "budget",
                                               "f_method", "f_em2b", "calls_per_canvas_method",
                                               "calls_per_canvas_em2b")} for k, v in e2e["configs"].items()})
    g.write(out / "go_no_go.json", go, exist_ok=True)
    print(go["verdict"], json.dumps({k: v["passed"] for k, v in go["criteria"].items()}), "failed", go["failed"])


def complete():
    from experiments import gate1_14_common as g
    out = g.FINAL
    missing = [n for n in REQUIRED_FINAL if not (out / n).exists()]
    if missing:
        raise SystemExit(f"missing final artifacts: {missing}")
    rel_doc = json.loads((out / "gpu_release_verification.json").read_text())
    priv = json.loads((out / "privacy_scan.json").read_text())
    go = json.loads((out / "go_no_go.json").read_text())
    if rel_doc.get("status") != "verified" or not rel_doc.get("hard_cap_met"):
        raise SystemExit("GPU release verification did not pass")
    if not priv.get("passed"):
        raise SystemExit("privacy scan did not pass")
    receipt = dict(gate="1.14", decision="D-047", verdict=go["verdict"], frozen_kernels=g.assert_frozen(),
                   source_sha256={rel(p): g.sha(p) for p in sorted(REPO.glob("experiments/gate1_14_*.py"))
                                  + sorted(REPO.glob("tests/test_gate1_14_*.py"))},
                   stage_files={rel(p): g.sha(p) for d in (g.S0, g.S1, g.S2, g.S3, g.S4, g.STUDY / S4_RUN)
                                for p in sorted(d.glob("*.json"))},
                   earlier_attempt_records={rel(p): g.sha(p) for p in sorted(g.STUDY.glob("*/attempt001/overwritten_files.json"))},
                   gpu_hours=rel_doc["gpu_hours"], released_utc=rel_doc["released_utc"],
                   models_kept=priv["models_kept"], private_cache_purged=not priv["private_cache_present"])
    g.write(out / "receipt.json", receipt, exist_ok=True)
    doc = dict(status="complete", gate="1.14", decision="D-047", verdict=go["verdict"],
               criteria={k: v["passed"] for k, v in go["criteria"].items()}, gpu_hours=rel_doc["gpu_hours"],
               files={n: g.sha(out / n) for n in REQUIRED_FINAL + ("receipt.json",)})
    g.write(out / "final_complete.json", doc)
    print(json.dumps({k: v for k, v in doc.items() if k != "files"}, indent=1))


def tables():
    """Markdown tables of the Stage 3 matrix and the E2E probe (printed; pasted into summary.md)."""
    from experiments import gate1_14_common as g
    go = json.loads((g.FINAL / "go_no_go.json").read_text())
    pc = json.loads((g.FINAL / "paired_comparisons.json").read_text())["cells"]
    lines = ["| Cell | Arm | Acc | Skip | N/C | T | S/N ms | W s | geo − arm [95% CI] |", "|---|---|---|---|---|---|---|---|---|"]
    for cell, sm in go["summaries"].items():
        for arm in ARMS:
            if arm not in sm:
                continue
            s = sm[arm]
            c = pc[cell]["comparisons"].get(arm)
            ci = f"{c['diff']:+.2f} [{c['ci_lo']:+.2f}, {c['ci_hi']:+.2f}]" if c else "—"
            extra = f" (pf {s['parse_fail']}, eEOS {s['early_eos']})" if "parse_fail" in s else ""
            lines.append(f"| {cell} | `{arm}` | {s['accuracy']:.2f}{extra} | {100 * s['global_skip']:.1f}% | "
                         f"{s['N_over_C']:.2f} | {s['T']:.1f} | {s.get('S_over_N_ms', float('nan')):.1f} | "
                         f"{s.get('W', float('nan')):.2f} | {ci} |")
    lines += ["", "| Config | Label | B | dense ms | method ms | EM@2B ms | method / dense | method / EM@2B [CI] | "
              "attn share | attn speedup | per-canvas incl. commit |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in go["e2e"].items():
        if c.get("status") != "complete":
            lines.append(f"| {key} | {c.get('label')} | — | {c.get('status')} | | | | | | | |")
            continue
        r = c["ratio_vs_dense"]["method"]
        me = c["method_vs_em2b_step"]
        lines.append(f"| {key} | {c['label']} | {c['budget']} | {c['step_ms']['dense']:.2f} | "
                     f"{c['step_ms']['method_amortized']:.2f} | {c['step_ms']['em2b_amortized']:.2f} | "
                     f"{c['speedup_vs_dense']['method']:.3f}x [{1 / r['ci_hi']:.3f}, {1 / r['ci_lo']:.3f}] | "
                     f"{me['ratio']:.3f} [{me['ci_lo']:.3f}, {me['ci_hi']:.3f}] | {c['dense_attention_share']:.3f} | "
                     f"{c['attention_speedup']['method_vs_dense']:.2f}x | "
                     f"{c['per_canvas_incl_commit_forward']['method_speedup_vs_dense']:.3f}x |")
    print("\n".join(lines))


def main():
    from experiments import gate1_14_common as g
    cmd = sys.argv[1]
    if cmd != "tables" and (g.FINAL / "final_complete.json").exists():
        raise SystemExit(f"{g.FINAL} is complete; a new report needs a new attempt directory")
    if cmd == "hygiene":
        g.write(g.FINAL / "hygiene.json", hygiene(g), exist_ok=True)
        print(json.dumps(json.loads((g.FINAL / "hygiene.json").read_text())["passed"]))
    elif cmd == "privacy":
        doc = privacy(g)
        g.write(g.FINAL / "privacy_scan.json", doc, exist_ok=True)
        print("files", doc["files_scanned"], "findings", len(doc["findings"]), "passed", doc["passed"],
              doc["findings"][:5], doc["private_dirs_not_0700"])
    elif cmd == "final":
        final()
    elif cmd == "complete":
        complete()
    elif cmd == "tables":
        tables()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
