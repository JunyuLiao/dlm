"""Gate 1.9 final report tables: Stage 3 matrix, paired comparisons, real-mask latency Pareto, batched serving
probe and the GO / NO-GO verdict, from a Stage 3 plan.

``python -m experiments.gate1_9_report <plan.json>`` writes into ``final_report/attempt001/``:
``stage3_matrix.csv``, ``paired_comparisons.json``, ``real_mask_latency_pareto.csv``,
``batched_serving_probe.csv`` and ``go_no_go.json``. Plan::

    {"cells": [{"cell": "llada/ruler4k/97", "kind": "ruler|humaneval|graphwalks|dg_humaneval",
                "winner": DIR, "gate19": {label: DIR}, "prior": {label: DIR}, "archive": [ref, ...],
                "threshold": float|null, "powered": bool, "nc_ref": label|null, "skip_band": [lo, hi]|null,
                "sub_em_blat": label|null}],
     "pareto": [DIR, ...], "batched_states": [state, ...]}

Accuracy items come from the hash-frozen Gate 1.7 loaders (``gate1_7_report.load``,
``gate1_7_analysis.load_archive``, read-only); differences are winner minus reference with the 10,000-draw
paired stratified bootstrap (RULER strata = task; seed 1729, ``gate1_7_analysis.paired_bootstrap``).
"""
import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def cells(plan):
    from experiments import gate1_7_analysis as a17
    from experiments import gate1_7_report as r17
    from experiments.gate1_9_common import sha
    out = {}
    for c in plan["cells"]:
        arms, sources = {"winner": r17.load(c["kind"], REPO / c["winner"])}, {}
        sources["winner"] = dict(dir=c["winner"], group="gate19",
                                 final_complete_sha256=sha(REPO / c["winner"] / "final_complete.json"))
        for group in ("gate19", "prior"):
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
    from experiments import gate1_9_common as c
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
    # ---- latency
    pareto_rows, batched_rows, states = [], [], {}
    for d in plan["pareto"]:
        for f in sorted((REPO / d).glob("state_*.json")):
            s = json.loads(f.read_text())
            key = f"{s['state']}_b{s['batch']}"
            states[key] = s
            for arm, a in s["amortized"].items():
                row = dict(state=s["state"], model=s["model"], batch=s["batch"], length=s["length"], budget=s["budget"],
                           arm=arm, held_us=a["held_us"], refresh_us=a["refresh_us"], f=a["f"],
                           amortized_us=a["amortized_us"], vs_dense=a["vs_dense"]["ratio"],
                           ci_lo=a["vs_dense"]["ci_lo"], ci_hi=a["vs_dense"]["ci_hi"],
                           dense_us=s["phase2_us"]["dense"], b_lat=json.dumps(s["b_lat"]), source=str(f.relative_to(REPO)))
                pareto_rows.append(row)
                if s["batch"] > 1 or s["state"] in plan.get("batched_states", []):
                    batched_rows.append(row)
    for name, rows in (("real_mask_latency_pareto.csv", pareto_rows), ("batched_serving_probe.csv", batched_rows)):
        with (out / name).open("x", newline="") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    # ---- GO criteria
    def win_ratio(key):
        s = states.get(key)
        return None if s is None else s["amortized"]["winner"]["vs_dense"]["ratio"]
    llada_b1 = {k: win_ratio(k) for k in states if states[k]["model"] == "llada" and states[k]["batch"] == 1
                and states[k]["length"] >= 32000}
    llada_bn = {k: win_ratio(k) for k in states if states[k]["model"] == "llada" and states[k]["batch"] > 1}
    dg = {k: win_ratio(k) for k in states if states[k]["model"] == "dg"}
    em2b = {}
    for k, s in states.items():
        if s["model"] == "llada" and s["length"] >= 32000:
            two_b = min(s["m0"], 2 * s["budget"])
            e = s["amortized"].get(f"em@{two_b}")
            if e:
                em2b[k] = e["amortized_us"] / s["amortized"]["winner"]["amortized_us"] - 1
    acc, beats = {}, {}
    for spec in plan["cells"]:
        cell = spec["cell"]
        win = res[cell]["summaries"]["winner"]
        ok = None if spec.get("threshold") is None else win["accuracy"] >= spec["threshold"]
        ref = spec.get("nc_ref")
        nc_ok = None if not ref else win["N_over_C"] <= 1.05 * res[cell]["summaries"][ref]["N_over_C"]
        band = spec.get("skip_band")
        skip_ok = None if not band else band[0] <= win["skip"] <= band[1]
        acc[cell] = dict(accuracy=win["accuracy"], threshold=spec.get("threshold"), passed=ok,
                         n_over_c=win["N_over_C"], nc_ref=ref, nc_passed=nc_ok, skip=win["skip"], skip_band=band,
                         skip_passed=skip_ok)
        if spec.get("sub_em_blat"):
            beats[cell] = dict(arm=spec["sub_em_blat"], powered=bool(spec.get("powered")),
                               **res[cell]["comparisons"][spec["sub_em_blat"]])
    powered_wins = [cell for cell, p in beats.items() if p.get("ci_lo", -1) > 0 and p["powered"]]
    crit = {
        "llada_32k_128k_b1_le_0.50": dict(values=llada_b1, passed=bool(llada_b1) and all(v <= .50 for v in llada_b1.values()),
                                          strict_0_45=bool(llada_b1) and all(v <= .45 for v in llada_b1.values())),
        "llada_b4_b8_le_0.40": dict(values=llada_bn, passed=bool(llada_bn) and all(v <= .40 for v in llada_bn.values()),
                                    strict_0_35=bool(llada_bn) and all(v <= .35 for v in llada_bn.values())),
        "dg_45k_128k_le_0.40": dict(values=dg, passed=bool(dg) and all(v <= .40 for v in dg.values())),
        "accuracy_thresholds": dict(cells=acc, passed=all(v["passed"] is not False and v["nc_passed"] is not False
                                                          and v["skip_passed"] is not False for v in acc.values())),
        "ge_30pct_faster_than_em2b_32k_128k": dict(speedup=em2b, passed=bool(em2b) and all(v >= .30 for v in em2b.values())),
        "beat_sub_em_blat_ci_gt0_on_2_powered_cells": dict(comparisons=beats, powered_wins=powered_wins,
                                                          passed=len(powered_wins) >= 2),
    }
    verdict = "GO" if all(v["passed"] for v in crit.values()) else "NO-GO"
    c.write(out / "go_no_go.json", dict(verdict=verdict, criteria=crit, plan=str(args.plan.resolve().relative_to(REPO)),
                                        plan_sha256=c.sha(args.plan)))
    print(verdict, json.dumps({k: v["passed"] for k, v in crit.items()}, indent=1))


if __name__ == "__main__":
    main()
