"""Gate 1.8 GO/NO-GO verdict for Gates 2/3, computed from the final report files. CPU only.

  python -m experiments.gate1_8_verdict FINAL_DIR --latency-dirs DIR [DIR ...] [--blat CELL=B ...]

Reads FINAL_DIR/paired_comparisons.json (``gate1_8_report``) and the real-mask latency
``state_*.json`` files. Every criterion of the Gate 1.8 brief is evaluated mechanically and
written to FINAL_DIR/go_no_go.json, with the input numbers next to each verdict.

Thresholds come from the brief:
  * amortized latency vs fused SplitDense: LLaDA 32K-128K B=1 <= 0.55-0.70x; batched B=4/8 and
    DiffusionGemma <= 0.35-0.50x (pass = within the lenient end; ``strict`` = the tight end);
  * accuracy: RULER4K97 >= 72, RULER4K95 >= 80, RULER32K95 >= 89, non-transductive HumanEval 50 >= 80;
  * N/C <= 1.05x all-kept;
  * clearly beat same-kernel EM@B_lat (paired 95% CI lower bound > 0);
  * dominate or match EM@2B at lower latency (point accuracy difference >= 0 and lower amortized cost;
    the paired CI is reported, since non-significance does not establish non-inferiority).
"""
import argparse
import json
from pathlib import Path

WINNER = "w1_rc2_full"
LAT_B1 = ("g18_ruler32k_95_b1", "g18_ruler32k_97_b1", "llada_128k_stress_b1")
LAT_BATCHED = ("g18_ruler32k_95_b4", "g18_ruler32k_95_b8", "llada_128k_stress_b4", "llada_128k_stress_b8")
LAT_DG = ("g18_dg_gw45k_b64_b1", "dg_128k_stress_b1")
ACC = {"llada/ruler4k/97": 72.0, "llada/ruler4k/95": 80.0, "llada/ruler32k/95": 89.0, "llada/humaneval/50": 80.0}
NC_REF = ("allkept_fa4", "dense_full")
CELL_STATE = {"llada/ruler4k/97": "g18_ruler4k_97_b1", "llada/ruler4k/95": "g18_ruler4k_95_b1",
              "llada/ruler32k/95": "g18_ruler32k_95_b1", "llada/ruler32k/97": "g18_ruler32k_97_b1",
              "dg/graphwalks45k/64": "g18_dg_gw45k_b64_b1"}


def load_states(dirs):
    states = {}
    for d in dirs:
        for f in sorted(Path(d).glob("state_*.json")):
            st = json.loads(f.read_text())
            states[f"{st['state']}_b{st['batch']}"] = dict(st, _path=str(f))
    return states


def ratio(st, arm):
    v = st["amortized"].get(arm)
    return None if v is None else dict(ratio=round(v["vs_dense"]["ratio"], 4), ci_lo=round(v["vs_dense"]["ci_lo"], 4),
                                       ci_hi=round(v["vs_dense"]["ci_hi"], 4), amortized_us=round(v["amortized_us"], 2),
                                       dense_us=round(st["amortized"]["dense_us"], 2))


def latency_block(states, keys, lenient, strict):
    rows = {k: ratio(states[k], WINNER) if k in states else None for k in keys}
    seen = [r["ratio"] for r in rows.values() if r]
    missing = [k for k, r in rows.items() if r is None]
    return dict(threshold_lenient=lenient, threshold_strict=strict, states=rows, missing=missing,
                passed=bool(seen) and not missing and max(seen) <= lenient,
                passed_strict=bool(seen) and not missing and max(seen) <= strict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("final", type=Path)
    parser.add_argument("--latency-dirs", nargs="+", required=True)
    parser.add_argument("--blat", nargs="*", default=[], help="CELL=ARM_NAME of the live EM@B_lat arm per cell")
    args = parser.parse_args()
    comp = json.loads((args.final / "paired_comparisons.json").read_text())["cells"]
    states = load_states(args.latency_dirs)
    out = dict(latency=dict(llada_b1=latency_block(states, LAT_B1, .70, .55),
                            batched=latency_block(states, LAT_BATCHED, .50, .35),
                            dg=latency_block(states, LAT_DG, .50, .35)))
    acc = {}
    for cell, need in ACC.items():
        s = comp[cell]["summaries"]["winner"]
        acc[cell] = dict(threshold=need, accuracy=round(s["accuracy"], 4), passed=s["accuracy"] >= need)
    out["accuracy"] = acc
    nc = {}
    for cell, c in comp.items():
        ref = next((r for r in NC_REF if r in c["summaries"]), None)
        if ref is None:
            continue
        w, r = c["summaries"]["winner"]["N_over_C"], c["summaries"][ref]["N_over_C"]
        nc[cell] = dict(reference=ref, winner=round(w, 4), reference_value=round(r, 4), ratio=round(w / r, 4),
                        passed=w / r <= 1.05)
    out["n_over_c"] = dict(threshold=1.05, cells=nc, passed=all(v["passed"] for v in nc.values()))
    blat = {}
    for spec in args.blat:
        cell, arm = spec.split("=", 1)
        k = comp[cell]["comparisons"].get(f"winner - {arm}", {})
        st = states.get(CELL_STATE.get(cell, ""))
        b = st and st.get("b_lat_vs_w1")
        blat[cell] = dict(arm=arm, b_lat=b, b_lat_is_grid_max=bool(st and b == max(st["em_budgets"])),
                          diff=k.get("diff"), ci_lo=k.get("ci_lo"), ci_hi=k.get("ci_hi"), nc_ratio=k.get("nc_ratio"),
                          winner_latency=st and ratio(st, WINNER), em_latency=st and b and ratio(st, f"em@{b}"),
                          passed=k.get("ci_lo") is not None and k["ci_lo"] > 0)
    out["em_b_lat"] = dict(rule="paired 95% CI lower bound of winner - EM@B_lat > 0", cells=blat,
                           passed=bool(blat) and all(v["passed"] for v in blat.values()))
    em2 = {}
    for cell, c in comp.items():
        k = c["comparisons"].get("winner - exact_mass_2b")
        st = states.get(CELL_STATE.get(cell, ""))
        if not k or "diff" not in k:
            continue
        lat_w = st and ratio(st, WINNER)
        lat_e = st and ratio(st, f"em@{2 * st['budget']}")
        lower = bool(lat_w and lat_e and lat_w["amortized_us"] < lat_e["amortized_us"])
        em2[cell] = dict(diff=k["diff"], ci_lo=k["ci_lo"], ci_hi=k["ci_hi"], winner_latency=lat_w, em2b_latency=lat_e,
                         winner_cheaper=lower if st else None,
                         passed=(k["diff"] >= 0 and lower) if st else None)
    judged = [v["passed"] for v in em2.values() if v["passed"] is not None]
    out["em_2b"] = dict(rule="point difference >= 0 and lower same-kernel amortized cost", cells=em2,
                        passed=bool(judged) and all(judged))
    crit = dict(latency_llada_b1=out["latency"]["llada_b1"]["passed"], latency_batched=out["latency"]["batched"]["passed"],
                latency_dg=out["latency"]["dg"]["passed"], accuracy=all(v["passed"] for v in acc.values()),
                n_over_c=out["n_over_c"]["passed"], em_b_lat=out["em_b_lat"]["passed"], em_2b=out["em_2b"]["passed"])
    out["criteria"] = crit
    out["verdict"] = "GO" if all(crit.values()) else "NO-GO"
    out["inputs"] = dict(paired_comparisons=str(args.final / "paired_comparisons.json"),
                         latency_states={k: v["_path"] for k, v in states.items()})
    (args.final / "go_no_go.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(crit, indent=1), out["verdict"])


if __name__ == "__main__":
    main()
