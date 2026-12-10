"""Gate 1.10 final report tables and the mechanical D-037 GO / NO-GO verdict, from a Stage 3 plan.

``python -m experiments.gate1_10_report <plan.json>`` writes into ``final_report/attempt001/``:
``stage3_matrix.csv``, ``paired_comparisons.json``, ``real_mask_latency_pareto.csv``,
``batched_serving_probe.csv`` and ``go_no_go.json``. Plan::

    {"cells": [{"cell": "llada/ruler4k/97", "kind": "ruler|humaneval|graphwalks|dg_humaneval",
                "winner": DIR, "gate110": {label: DIR}, "prior": {label: DIR}, "archive": [ref, ...],
                "threshold": float|null, "powered": bool, "nc_ref": label|null, "skip_band": [lo, hi]|null,
                "sub_em_blat": label|null, "sub_em_b": label|null, "must_beat_ci": label|null}],
     "pareto": [DIR, ...], "e2e": DIR}

Accuracy items come from the hash-frozen Gate 1.7 loaders (``gate1_7_report.load``,
``gate1_7_analysis.load_archive``, read-only); differences are winner minus reference with the 10,000-draw
paired stratified bootstrap (RULER strata = task; seed 1729, ``gate1_7_analysis.paired_bootstrap``).

D-037 criteria (all must pass): (1) real-mask amortized attention vs dense: LLaDA 32K-128K B = 4, 8 <= 0.45
(strict 0.40), DiffusionGemma 45K-128K <= 0.40 (strict 0.35); LLaDA B = 1 and 4K are reported, not gating;
(2) accuracy thresholds (with N/C <= 1.05x the all-kept reference and the skip band where stated) and
HumanEval beating same-discovery FP8 Sub-EM@B with CI > 0; (3) >= 25% faster than canonical EM@2B on LLaDA
32K-128K B = 4, 8 and on DiffusionGemma 45K-128K, and matching (difference >= 0) same-discovery FP8
Sub-EM@B_lat on RULER32K95 and DG GW-45K; (4) Stage 3.5 full-model E2E decode-step speedup >= 1.30x vs dense
in every batched (B = 4, 8) configuration at 32K-128K.
"""
import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def cells(plan):
    from experiments import gate1_7_analysis as a17
    from experiments import gate1_7_report as r17
    from experiments.gate1_10_common import sha
    out = {}
    for c in plan["cells"]:
        arms, sources = {"winner": r17.load(c["kind"], REPO / c["winner"])}, {}
        sources["winner"] = dict(dir=c["winner"], group="gate110",
                                 final_complete_sha256=sha(REPO / c["winner"] / "final_complete.json"))
        for group in ("gate110", "prior"):
            for name, d in c.get(group, {}).items():
                arms[name] = r17.load(c["kind"], REPO / d)
                sources[name] = dict(dir=d, group=group, final_complete_sha256=sha(REPO / d / "final_complete.json"))
        for ref in c.get("archive", ()):
            try:
                arms[ref], sources[ref] = a17.load_archive(f"{c['cell']}/{ref}")
            except Exception as exc:                                       # recorded, never silently dropped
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    from experiments import gate1_10_common as c
    plan = json.loads(args.plan.read_text())
    out = c.STUDY / "final_report/attempt001"
    out.mkdir(parents=True, exist_ok=True)
    res = cells(plan)
    c.write(out / "paired_comparisons.json", dict(
        cells=res, plan=str(args.plan.resolve().relative_to(REPO)), plan_sha256=c.sha(args.plan),
        bootstrap="10000-draw paired stratified (RULER strata = task; others one stratum), seed 1729; diff = "
                  "winner - reference accuracy (points); nc_ratio = winner N/C / reference N/C"))
    matrix = []
    for cell, r in res.items():
        for name, sm in r["summaries"].items():
            src = r["sources"].get(name, {})
            matrix.append(dict(cell=cell, arm=name, source=src.get("group") or src.get("kind"), n=sm["n"],
                               accuracy=round(sm["accuracy"], 4), skip=round(sm["skip"], 6),
                               N=round(sm["N"], 4), C=round(sm["C"], 4), N_over_C=round(sm["N_over_C"], 4),
                               T=round(sm["T"], 2), S=round(sm["S"], 4) if "S" in sm else "",
                               S_over_N=round(sm["S_over_N"], 5) if "S_over_N" in sm else "",
                               W=round(sm["W"], 4) if "W" in sm else "", clean_timing=sm["clean_timing"],
                               dir=src.get("dir", src.get("marker", ""))))
    with (out / "stage3_matrix.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(matrix[0]))
        w.writeheader()
        w.writerows(matrix)
    # ---- real-mask latency
    pareto_rows, batched_rows, states = [], [], {}
    for d in plan["pareto"]:
        for f in sorted((REPO / d).glob("state_*.json")):
            s = json.loads(f.read_text())
            key = f"{s['state']}_b{s['batch']}"
            states[key] = s
            for arm, a in s["amortized"].items():
                row = dict(state=s["state"], model=s["model"], batch=s["batch"], length=s["length"], budget=s["budget"],
                           arm=arm, held_us=a["held_us"], refresh_us=a["refresh_us"], f=a["f"],
                           commit_us_per_call=a.get("commit_us_per_call", 0.), amortized_us=a["amortized_us"],
                           vs_dense=a["vs_dense"]["ratio"], ci_lo=a["vs_dense"]["ci_lo"], ci_hi=a["vs_dense"]["ci_hi"],
                           dense_us=s["phase2_us"]["dense"], b_lat=json.dumps(s["b_lat"]), source=str(f.relative_to(REPO)))
                pareto_rows.append(row)
                if s["batch"] > 1:
                    batched_rows.append(row)
    e2e = None
    if plan.get("e2e"):
        e2e = json.loads((REPO / plan["e2e"] / "batched_e2e_probe.json").read_text())
        for spec, r in e2e["configs"].items():
            for arm in ("dense", "method_amortized", "em2b_amortized"):
                batched_rows.append(dict(state=f"e2e_{spec}", model="llada_e2e", batch=r["batch"], length=r["length"],
                                         budget=r["budget"], arm=arm, held_us="", refresh_us="", f=e2e["f"],
                                         commit_us_per_call="", amortized_us=r["step_ms"][arm] * 1e3,
                                         vs_dense=r["step_ms"][arm] / r["step_ms"]["dense"], ci_lo="", ci_hi="",
                                         dense_us=r["step_ms"]["dense"] * 1e3, b_lat="",
                                         source=str((REPO / plan["e2e"] / "batched_e2e_probe.json").relative_to(REPO))))
    for name, rows in (("real_mask_latency_pareto.csv", pareto_rows), ("batched_serving_probe.csv", batched_rows)):
        with (out / name).open("x", newline="") as f:
            if rows:
                fields = list(dict.fromkeys(k for r in rows for k in r))
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
    # ---- D-037 criteria
    def ratio(key, arm="winner"):
        return states[key]["amortized"][arm]["vs_dense"]["ratio"]
    llada_bn = {k: ratio(k) for k, s in states.items() if s["model"] == "llada" and s["batch"] in (4, 8)
                and s["length"] >= 32000}
    llada_b1 = {k: ratio(k) for k, s in states.items() if s["model"] == "llada" and s["batch"] == 1}
    dg = {k: ratio(k) for k, s in states.items() if s["model"] == "dg" and s["length"] >= 45000}
    em2b = {}
    for k, s in states.items():
        if (s["model"] == "llada" and s["batch"] in (4, 8) and s["length"] >= 32000) or (
                s["model"] == "dg" and s["length"] >= 45000):
            e = s["amortized"].get(f"em@{min(s['m0'], 2 * s['budget'])}")
            if e:
                em2b[k] = e["amortized_us"] / s["amortized"]["winner"]["amortized_us"] - 1
    acc, subem = {}, {}
    for spec in plan["cells"]:
        cell = spec["cell"]
        win = res[cell]["summaries"]["winner"]
        ok = None if spec.get("threshold") is None else win["accuracy"] >= spec["threshold"]
        ref = spec.get("nc_ref")
        nc_ok = None if not ref or ref not in res[cell]["summaries"] else \
            win["N_over_C"] <= 1.05 * res[cell]["summaries"][ref]["N_over_C"]
        band = spec.get("skip_band")
        skip_ok = None if not band else band[0] <= win["skip"] <= band[1]
        acc[cell] = dict(accuracy=win["accuracy"], threshold=spec.get("threshold"), passed=ok,
                         n_over_c=win["N_over_C"], nc_ref=ref, nc_passed=nc_ok, skip=win["skip"], skip_band=band,
                         skip_passed=skip_ok, gating=spec.get("gating", True))
        for key in ("sub_em_blat", "must_beat_ci"):
            if spec.get(key):
                comp = res[cell]["comparisons"].get(spec[key], dict(error="missing"))
                subem[f"{cell}:{key}"] = dict(arm=spec[key], requirement="diff >= 0" if key == "sub_em_blat"
                                              else "ci_lo > 0", **comp,
                                              passed=(comp.get("diff", -1) >= 0) if key == "sub_em_blat"
                                              else (comp.get("ci_lo", -1) > 0))
    e2e_vals = {}
    if e2e:
        e2e_vals = {s: r["speedup_vs_dense"]["method"] for s, r in e2e["configs"].items()
                    if r["batch"] in (4, 8) and r["length"] >= 32768}
    crit = {
        "1_llada_32k_128k_b4_b8_le_0.45": dict(values=llada_bn, passed=bool(llada_bn) and all(v <= .45 for v in llada_bn.values()),
                                               strict_0_40=bool(llada_bn) and all(v <= .40 for v in llada_bn.values())),
        "1_dg_45k_128k_le_0.40": dict(values=dg, passed=bool(dg) and all(v <= .40 for v in dg.values()),
                                      strict_0_35=bool(dg) and all(v <= .35 for v in dg.values())),
        "2_accuracy_thresholds": dict(cells=acc, passed=all(v["passed"] is not False and v["nc_passed"] is not False
                                                            and v["skip_passed"] is not False
                                                            for v in acc.values() if v["gating"])),
        "3_ge_25pct_faster_than_em2b": dict(speedup=em2b, passed=bool(em2b) and all(v >= .25 for v in em2b.values())),
        "2_3_same_discovery_sub_em": dict(comparisons=subem, passed=bool(subem) and all(v["passed"] for v in subem.values())),
        "4_e2e_batched_speedup_ge_1.30": dict(values=e2e_vals, passed=bool(e2e_vals) and all(v >= 1.30 for v in e2e_vals.values()),
                                               any_ge_1_30=any(v >= 1.30 for v in e2e_vals.values())),
    }
    report = dict(llada_b1_and_4k_transparent=llada_b1)
    verdict = "GO" if all(v["passed"] for v in crit.values()) else "NO-GO"
    c.write(out / "go_no_go.json", dict(verdict=verdict, criteria=crit, transparent=report,
                                        plan=str(args.plan.resolve().relative_to(REPO)), plan_sha256=c.sha(args.plan)))
    print(verdict, json.dumps({k: v["passed"] for k, v in crit.items()}, indent=1))


if __name__ == "__main__":
    main()
