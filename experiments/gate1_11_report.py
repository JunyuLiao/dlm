"""Gate 1.11 tables and the mechanical D-039 GO / NO-GO verdict.

``python -m experiments.gate1_11_report screen <out.json> --leaf KIND:LABEL:DIR ... [--ref LABEL]``
    Stage 2 screen table: per-leaf summary (accuracy, skip, N/C, ...) and paired bootstrap of every leaf against
    ``--ref`` (same kind; differences in accuracy points).

``python -m experiments.gate1_11_report final <plan.json>`` writes into ``final_report/attempt001/``:
``stage3_matrix.csv``, ``paired_comparisons.json``, ``sota_table.csv``, ``real_mask_latency_pareto.csv``,
``batched_serving_probe.csv`` and ``go_no_go.json``. Plan::

    {"cells": [{"cell": "llada/ruler4k/97", "kind": "ruler|humaneval|graphwalks|dg_humaneval",
                "winner": DIR, "gate111": {label: DIR}, "prior": {label: DIR}, "archive": [ref, ...],
                "threshold": float, "nc_ref": label|null, "skip_band": [lo, hi]|null, "mode": "full|screen",
                "sub_em_blat": label|null, "must_beat_ci": label|null}],
     "kernel_proof": [DIR, ...], "pareto": [DIR, ...], "e2e": DIR, "recompile_test": FILE}

Items come from the hash-frozen Gate 1.7 loaders (read-only); differences are winner minus reference with the
10,000-draw paired stratified bootstrap (RULER strata = task; seed 1729, ``gate1_7_analysis.paired_bootstrap``).

D-039 criteria (each mechanical; targets reported next to the pass condition):
1. all-row FP8 discovery >= 1.4x faster than exact BF16 discovery (the method's own mode) on LLaDA 32K-128K
   B = 1, 4, 8 and DG 45K-128K, with 0 unseen-length recompiles (kernel test);
2. amortized real-mask attention strictly faster than SplitDenseFused / paged FA4 (ratio < 1, CI hi < 1) and
   strictly faster than canonical EM@2B (CI hi < 1) on LLaDA 32K-128K B = 4, 8 and DG 45K-128K; targets
   <= 0.55x dense (<= 0.45x at LLaDA 128K B = 8), DG <= 0.44x (45K) / <= 0.30x (128K);
3. accuracy thresholds on all 8 cells, N/C <= 1.05x the all-kept reference where stated, HumanEval skip band
   44-53 %, HumanEval beats same-discovery Sub-EM@B with CI lo > 0, RULER32K95 and DG GW-64 match or beat
   same-discovery Sub-EM@B_lat (diff >= 0);
4. full-model batched E2E decode step faster than SplitDenseFused and than EM@2B at 8x64K and 4x128K (target
   >= 1.15-1.25x vs dense).
"""
import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

G0_MATRIX = "results/gate0_baseline_defect_20261123/final_report/attempt004/baseline_matrix.csv"
G05_TABLE = "results/gate0_5_sota_validation_20261127/final_report/attempt002/validation_table.csv"
SOTA_NAMES = {"sparse_d": "SparseD", "mage_sparse_s0": "MAGE", "mage": "MAGE", "risa_plan": "RISA-plan",
              "step_dllm": "Step-dLLM", "blasst_cti": "BLASST-CTI", "exact_mass": "Exact Mass (Gate 0)",
              "native_dense": "native dense", "allkept_fa4": "all-kept FA4"}


def sota_rows():
    """Verified Gate 0 attempt004 / Gate 0.5 attempt002 external SOTA and sealed-control rows per Gate 1.11 cell
    (accuracy %, achieved GLOBAL skip %, N/C). DG GraphWalks external ports (Gate 0 attempt003) await official
    rescoring and are not quality claims, so no external row is listed for those cells; RULER32K had no external
    run."""
    out = {}
    with (REPO / G0_MATRIX).open() as f:
        for r in csv.DictReader(f):
            target = r["target_skip_percent"]
            cell = {("B1", "95"): "llada/ruler4k/95", ("B1", "97"): "llada/ruler4k/97",
                    ("B2", "50"): "llada/humaneval/50", ("B3", "50"): "dg/humaneval/50"}.get((r["track"], target))
            if cell is None or r["row_type"] not in ("external", "sealed_control"):
                continue
            if cell == "llada/humaneval/50" and r["arm"] != "risa_plan":
                continue                       # the other LLaDA HumanEval arms: Gate 0.5 repaired-official rows
            if r["row_type"] == "sealed_control" and r["arm"] not in ("blasst_cti",):
                continue
            out.setdefault(cell, []).append(dict(
                method=SOTA_NAMES.get(r["arm"], r["arm"]), accuracy=float(r["official_score"]),
                skip=float(r["global_skip_percent"]), N_over_C=float(r["N_per_C"]) if r["N_per_C"] else "",
                source=r["source"], table=G0_MATRIX, row_type=r["row_type"]))
    with (REPO / G05_TABLE).open() as f:
        for r in csv.DictReader(f):
            if r["track"] != "V2":
                continue
            if (r["status"] == "repaired_official" and r["target_percent"] == "50"
                    and r["arm"] in ("sparse_d", "mage_sparse_s0", "step_dllm")) or \
                    (r["status"] == "sealed_control" and r["arm"] in ("blasst_cti", "exact_mass")):
                out.setdefault("llada/humaneval/50", []).append(dict(
                    method=SOTA_NAMES.get(r["arm"], r["arm"]), accuracy=float(r["pass_at_1_percent"]),
                    skip=float(r["physical_skip_percent"]), N_over_C=float(r["N_per_C"]) if r["N_per_C"] else "",
                    source=f"{G05_TABLE}:{r['status']}", table=G05_TABLE, row_type=r["status"]))
    return out


def _rel(path):
    p = Path(path).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def load(kind, directory):
    from experiments import gate1_7_report as r17
    return r17.load(kind, REPO / directory)


def screen(args):
    from experiments import gate1_7_analysis as a17
    from experiments.gate1_11_common import sha, write
    leaves, kinds = {}, {}
    for spec in args.leaf:
        kind, label, d = spec.split(":", 2)
        leaves[label], kinds[label] = load(kind, d), kind
    out = dict(leaves={}, comparisons={})
    for label, items in leaves.items():
        out["leaves"][label] = dict(kind=kinds[label], **a17.summarize(items))
    if args.ref:
        for label, items in leaves.items():
            if label != args.ref and kinds[label] == kinds[args.ref]:
                try:
                    out["comparisons"][f"{label}-vs-{args.ref}"] = a17.paired_bootstrap(items, leaves[args.ref])
                except ValueError as exc:
                    out["comparisons"][f"{label}-vs-{args.ref}"] = dict(error=str(exc))
    out["sources"] = {s.split(":", 2)[1]: s.split(":", 2)[2] for s in args.leaf}
    write(args.output, out)
    for label, s in out["leaves"].items():
        print(f"{label:40s} n={s['n']:4d} acc={s['accuracy']:6.2f} skip={s['skip']:.4f} N/C={s['N_over_C']:.3f}")
    for k, v in out["comparisons"].items():
        print(k, {x: round(y, 3) for x, y in v.items() if isinstance(y, float)})


def cells(plan):
    from experiments import gate1_7_analysis as a17
    from experiments.gate1_11_common import sha
    out = {}
    for c in plan["cells"]:
        arms, sources = {"winner": load(c["kind"], c["winner"])}, {}
        sources["winner"] = dict(dir=c["winner"], group="gate111", mode=c.get("mode", "full"),
                                 final_complete_sha256=sha(REPO / c["winner"] / "final_complete.json"))
        for group in ("gate111", "prior"):
            for name, d in c.get(group, {}).items():
                arms[name] = load(c["kind"], d)
                sources[name] = dict(dir=d, group=group, final_complete_sha256=sha(REPO / d / "final_complete.json"))
        for ref in c.get("archive", ()):
            try:
                arms[ref], sources[ref] = a17.load_archive(f"{c['cell']}/{ref}")
            except Exception as exc:                                        # recorded, never silently dropped
                sources[ref] = dict(kind="archive", error=f"{type(exc).__name__}: {str(exc)[:200]}")
        summaries = {n: a17.summarize(v) for n, v in arms.items()}
        comps = {}
        for n in arms:
            if n != "winner":
                try:
                    comps[n] = a17.paired_bootstrap(arms["winner"], arms[n])
                except ValueError as exc:
                    comps[n] = dict(error=str(exc))
        out[c["cell"]] = dict(kind=c["kind"], summaries=summaries, comparisons=comps, sources=sources)
    return out


def _csv(path, rows):
    with path.open("x", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)


def final(args):
    from experiments import gate1_11_common as c
    plan = json.loads(args.plan.read_text())
    out = c.FINAL
    out.mkdir(parents=True, exist_ok=True)
    res = cells(plan)
    sota_rows_cache = sota_rows()
    c.write(out / "paired_comparisons.json", dict(
        cells=res, plan=_rel(args.plan), plan_sha256=c.sha(args.plan),
        sota_references=sota_rows_cache,
        bootstrap="10000-draw paired stratified (RULER strata = task; others one stratum), seed 1729; diff = "
                  "winner - reference accuracy (points); nc_ratio = winner N/C / reference N/C"))
    matrix = []
    for cell, r in res.items():
        for name, sm in r["summaries"].items():
            src = r["sources"].get(name, {})
            comp = r["comparisons"].get(name, {})
            matrix.append(dict(cell=cell, arm=name, source=src.get("group") or src.get("kind"),
                               mode=src.get("mode", ""), n=sm["n"], accuracy=round(sm["accuracy"], 4),
                               skip=round(sm["skip"], 6), N=round(sm["N"], 4), C=round(sm["C"], 4),
                               N_over_C=round(sm["N_over_C"], 4), T=round(sm["T"], 2),
                               S=round(sm["S"], 4) if "S" in sm else "",
                               S_over_N=round(sm["S_over_N"], 5) if "S_over_N" in sm else "",
                               W=round(sm["W"], 4) if "W" in sm else "", clean_timing=sm["clean_timing"],
                               winner_minus_arm=round(comp["diff"], 3) if "diff" in comp else "",
                               ci_lo=round(comp["ci_lo"], 3) if "ci_lo" in comp else "",
                               ci_hi=round(comp["ci_hi"], 3) if "ci_hi" in comp else "",
                               dir=src.get("dir", src.get("marker", ""))))
    _csv(out / "stage3_matrix.csv", matrix)
    table, sota = [], sota_rows_cache
    for cell, r in res.items():
        win = r["summaries"]["winner"]
        for name, sm in r["summaries"].items():
            table.append(dict(cell=cell, method=name, accuracy=round(sm["accuracy"], 3),
                                  skip=round(sm["skip"], 4), N_over_C=round(sm["N_over_C"], 3),
                                  source=r["sources"].get(name, {}).get("group", "archive")))
        for ref in sota.get(cell, []):
            table.append(dict(cell=cell, method=ref["method"], accuracy=round(ref["accuracy"], 3),
                                  skip=round(ref["skip"] / 100, 4), N_over_C=ref["N_over_C"],
                                  source=ref["source"], winner_margin=round(win["accuracy"] - ref["accuracy"], 3)))
    _csv(out / "sota_table.csv", table)
    # ---- kernel proof (criterion 1)
    proof = {}
    for d in plan.get("kernel_proof", []):
        for f in sorted((REPO / d).glob("state_*.json")):
            s = json.loads(f.read_text())
            mode = s["winner_variant"].split("_")[1]
            proof[f"{s['state']}_b{s['batch']}"] = dict(
                model=s["model"], length=s["length"], batch=s["batch"], mode=mode,
                exact_us=s["phase2_us"]["disc_exact"], afp8_us=s["phase2_us"][f"disc_afp8_{mode}"],
                speedup=s["discovery_speedup_vs_exact"][mode], source=str(f.relative_to(REPO)))
    gated = {k: v for k, v in proof.items() if (v["model"] == "llada" and v["length"] >= 32000
                                                 and v["batch"] in (1, 4, 8))
             or (v["model"] == "dg" and v["length"] >= 45000)}
    recompiles = None
    if plan.get("recompile_test"):
        recompiles = "passed" if " passed" in (REPO / plan["recompile_test"]).read_text() and \
            " failed" not in (REPO / plan["recompile_test"]).read_text() else "failed"
    # ---- real-mask latency (criterion 2)
    pareto_rows, batched_rows, states = [], [], {}
    for d in plan["pareto"]:
        for f in sorted((REPO / d).glob("state_*.json")):
            s = json.loads(f.read_text())
            key = f"{s['state']}_b{s['batch']}"
            states[key] = s
            for arm, a in s["amortized"].items():
                row = dict(state=s["state"], model=s["model"], batch=s["batch"], length=s["length"],
                           budget=s["budget"], arm=arm, held_us=a["held_us"], refresh_us=a["refresh_us"], f=a["f"],
                           commit_us_per_call=a.get("commit_us_per_call", 0.), amortized_us=a["amortized_us"],
                           vs_dense=a["vs_dense"]["ratio"], ci_lo=a["vs_dense"]["ci_lo"],
                           ci_hi=a["vs_dense"]["ci_hi"], dense_us=s["phase2_us"]["dense"],
                           b_lat=json.dumps(s["b_lat"]), source=str(f.relative_to(REPO)))
                pareto_rows.append(row)
                if s["batch"] > 1:
                    batched_rows.append(row)
    e2e = None
    if plan.get("e2e"):
        e2e = json.loads((REPO / plan["e2e"] / "batched_e2e_verify.json").read_text())
        for spec, r in e2e["configs"].items():
            if r.get("status") != "complete":
                continue
            for arm in ("dense", "method_amortized", "em2b_amortized"):
                batched_rows.append(dict(state=f"e2e_{spec}", model="llada_e2e", batch=r["batch"],
                                         length=r["length"], budget=r["budget"], arm=arm, f=e2e["f"],
                                         amortized_us=r["step_ms"][arm] * 1e3,
                                         vs_dense=r["step_ms"][arm] / r["step_ms"]["dense"],
                                         dense_us=r["step_ms"]["dense"] * 1e3,
                                         source=str((REPO / plan["e2e"] / "batched_e2e_verify.json").relative_to(REPO))))
    _csv(out / "real_mask_latency_pareto.csv", pareto_rows)
    _csv(out / "batched_serving_probe.csv", batched_rows)
    primary = {k: s for k, s in states.items() if (s["model"] == "llada" and s["batch"] in (4, 8)
                                                    and s["length"] >= 32000)
               or (s["model"] == "dg" and s["length"] >= 45000)}
    speed = {}
    for k, s in primary.items():
        w = s["amortized"]["winner"]
        em2b = s["amortized"].get(f"em@{min(s['m0'], 2 * s['budget'])}")
        if s["model"] == "dg":
            target = 0.44 if s["length"] < 100000 else 0.30
        else:
            target = 0.45 if (s["length"] >= 100000 and s["batch"] == 8) else 0.55
        r_em = s.get("winner_vs_em2b_ratio") or {}
        speed[k] = dict(vs_dense=w["vs_dense"]["ratio"], vs_dense_ci_hi=w["vs_dense"]["ci_hi"],
                        vs_em2b=r_em.get("ratio"), vs_em2b_ci_hi=r_em.get("ci_hi"),
                        em2b_present=em2b is not None, target=target,
                        target_met=w["vs_dense"]["ratio"] <= target,
                        passed=w["vs_dense"]["ci_hi"] < 1 and em2b is not None and r_em.get("ci_hi", 2) < 1)
    # ---- accuracy (criterion 3)
    acc, subem = {}, {}
    for spec in plan["cells"]:
        cell = spec["cell"]
        win = res[cell]["summaries"]["winner"]
        ok = win["accuracy"] >= spec["threshold"]
        ref = spec.get("nc_ref")
        nc_ok = None if not ref or ref not in res[cell]["summaries"] else \
            win["N_over_C"] <= 1.05 * res[cell]["summaries"][ref]["N_over_C"]
        band = spec.get("skip_band")
        skip_ok = None if not band else band[0] <= win["skip"] <= band[1]
        acc[cell] = dict(accuracy=win["accuracy"], threshold=spec["threshold"], passed=ok,
                         n_over_c=win["N_over_C"], nc_ref=ref, nc_passed=nc_ok, skip=win["skip"], skip_band=band,
                         skip_passed=skip_ok, mode=spec.get("mode", "full"))
        for key in ("sub_em_blat", "must_beat_ci"):
            if spec.get(key):
                comp = res[cell]["comparisons"].get(spec[key], dict(error="missing"))
                subem[f"{cell}:{key}"] = dict(arm=spec[key], requirement="diff >= 0" if key == "sub_em_blat"
                                              else "ci_lo > 0", **comp,
                                              passed=(comp.get("diff", -1) >= 0) if key == "sub_em_blat"
                                              else (comp.get("ci_lo", -1) > 0))
    # ---- E2E (criterion 4)
    e2e_vals = {}
    if e2e:
        for spec in ("8x65536", "4x131072"):
            r = e2e["configs"].get(spec, {})
            if r.get("status") == "complete":
                e2e_vals[spec] = dict(vs_dense=r["speedup_vs_dense"]["method"],
                                      vs_dense_ci=r["ratio_vs_dense"]["method"],
                                      vs_em2b_ratio=r["method_vs_em2b_step"],
                                      target_1_15=r["speedup_vs_dense"]["method"] >= 1.15,
                                      passed=r["ratio_vs_dense"]["method"]["ci_hi"] < 1
                                      and r["method_vs_em2b_step"]["ci_hi"] < 1)
    crit = {
        "1_allrow_fp8_ge_1.4x_exact_and_0_recompiles": dict(
            values=gated, unseen_length_recompile_test=recompiles,
            passed=bool(gated) and all(v["speedup"] >= 1.4 for v in gated.values()) and recompiles == "passed"),
        "2_strictly_faster_than_dense_and_em2b": dict(
            states=speed, passed=bool(speed) and all(v["passed"] for v in speed.values()),
            all_targets_met=bool(speed) and all(v["target_met"] for v in speed.values())),
        "3_accuracy_nc_skip": dict(cells=acc, passed=all(v["passed"] and v["nc_passed"] is not False
                                                         and v["skip_passed"] is not False for v in acc.values())),
        "3_same_discovery_sub_em": dict(comparisons=subem,
                                        passed=bool(subem) and all(v["passed"] for v in subem.values())),
        "4_e2e_beats_dense_and_em2b_8x64k_4x128k": dict(
            values=e2e_vals, passed=len(e2e_vals) == 2 and all(v["passed"] for v in e2e_vals.values()),
            target_1_15_met=len(e2e_vals) == 2 and all(v["target_1_15"] for v in e2e_vals.values())),
    }
    verdict = "GO" if all(v["passed"] for v in crit.values()) else "NO-GO"
    failed = [k for k, v in crit.items() if not v["passed"]]
    c.write(out / "go_no_go.json", dict(
        verdict=verdict, failed_criteria=failed, criteria=crit,
        transparent=dict(kernel_proof_all_states=proof,
                         non_primary_latency_states={k: s["amortized"]["winner"]["vs_dense"]["ratio"]
                                                     for k, s in states.items() if k not in primary}),
        plan=_rel(args.plan), plan_sha256=c.sha(args.plan)))
    print(verdict, json.dumps({k: v["passed"] for k, v in crit.items()}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("output", type=Path)
    s.add_argument("--leaf", nargs="+", required=True)
    s.add_argument("--ref")
    f = sub.add_parser("final")
    f.add_argument("plan", type=Path)
    args = parser.parse_args()
    screen(args) if args.cmd == "screen" else final(args)


if __name__ == "__main__":
    main()
