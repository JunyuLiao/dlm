"""Gate 1.8 report tables: paired comparisons per exposed cell and the real-mask latency Pareto.

CPU only. Reads public per-item records of completed Gate 1.8 cells, Gate 1.7 W1 full-mode cells,
verified archived controls (``gate1_7_analysis.load_archive``) and Gate 1.8 latency state JSONs;
never prompts, gold answers or generations.

  python -m experiments.gate1_8_report PLAN.json OUT_DIR

PLAN: {"cells": [{"cell": "llada/ruler4k/97", "kind": "ruler", "winner": DIR,
                  "fresh": {name: DIR}, "g17": {name: DIR}, "archive": [ref, ...]}],
       "latency": [STATE_JSON, ...], "winner_arm": "w1_rc2_full"}
Writes OUT_DIR/paired_comparisons.json and OUT_DIR/real_mask_latency_pareto.csv.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cells(plan):
    from experiments import gate1_7_analysis as a17
    from experiments import gate1_7_report as r17  # DG HumanEval leaves write `correct`
    out = {}
    for c in plan["cells"]:
        arms, sources = {}, {}
        arms["winner"] = r17.load(c["kind"], REPO / c["winner"])
        sources["winner"] = dict(dir=c["winner"], final_complete_sha256=sha(REPO / c["winner"] / "final_complete.json"))
        for group in ("fresh", "g17"):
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
                    comps[f"winner - {n}"] = a17.paired_bootstrap(arms["winner"], arms[n])
                except ValueError as exc:
                    comps[f"winner - {n}"] = dict(error=str(exc))
        out[c["cell"]] = dict(kind=c["kind"], summaries=summaries, comparisons=comps, sources=sources)
    return out


PARETO_FIELDS = ["state", "batch", "model", "length", "arm", "amortized_us", "vs_dense", "vs_dense_ci_lo",
                 "vs_dense_ci_hi", "held_us", "refresh_us", "refresh_fraction", "dense_us", "step_ms", "kernels"]


def pareto(paths):
    rows = []
    for p in paths:
        st = json.loads(Path(REPO / p).read_text())
        a = st["amortized"]
        kernels = st.get("choices", {}).get("kernels", "stage2")
        base = dict(state=st["state"], batch=st["batch"], model=st["model"], length=st["length"],
                    dense_us=round(a["dense_us"], 2), kernels=kernels)
        rows.append(dict(base, arm="dense_split_kv_fused (best splits)", amortized_us=round(a["dense_us"], 2),
                         vs_dense=1.0, step_ms=round(a["dense_step_ms"], 4)))
        for name, v in a.items():
            if not isinstance(v, dict) or "vs_dense" not in v:
                continue
            r = v["vs_dense"]
            rows.append(dict(base, arm=name, amortized_us=round(v["amortized_us"], 2), vs_dense=round(r["ratio"], 4),
                             vs_dense_ci_lo=round(r["ci_lo"], 4), vs_dense_ci_hi=round(r["ci_hi"], 4),
                             held_us=round(v["held_us"], 2),
                             refresh_us=json.dumps({k: round(x, 2) for k, x in v["refresh_us"].items()}),
                             refresh_fraction=json.dumps({k: round(x, 4) for k, x in v["f"].items() if x}),
                             step_ms=round(v["step_ms"], 4)))
    return rows


GRID_FIELDS = ["kernels", "state", "batch", "model", "length", "tiles", "budget", "item", "role", "us",
               "vs_dense", "vs_dense_ci_lo", "vs_dense_ci_hi", "refresh_fraction"]
BATCH_FIELDS = ["kernels", "state", "batch", "length", "arm", "role", "amortized_us", "amortized_us_per_request",
                "dense_us", "dense_us_per_request", "vs_dense", "vs_dense_ci_lo", "vs_dense_ci_hi"]
COMPONENTS = ("disc_legacy", "disc_v2", "select_wave", "select_wave_fused", "select_wave_legacy", "pack_legacy",
              "held_wave_legacy", "held_wave_g17fold_s8", "refresh_full", "refresh_carry", "held_wave")


def em_role(b, budget, b_lat):
    roles = []
    if b == budget:
        roles.append("EM@B")
    if b_lat is not None and b == b_lat:
        roles.append("EM@B_lat")
    if b == 2 * budget:
        roles.append("EM@2B")
    return "+".join(roles) or "EM grid"


def stage1_tables(dirs, out):
    """Stage 1 deliverables: per-state latency grid and the batched-serving probe (B = 1, 4, 8)."""
    grid, batch_rows = [], []
    for d in dirs:
        for f in sorted((REPO / d).glob("state_*.json")):
            st = json.loads(f.read_text())
            a = st["amortized"]
            kernels = st.get("choices", {}).get("kernels", "stage2")
            B, b_lat = st["budget"], st.get("b_lat_vs_w1")
            base = dict(kernels=kernels, state=st["state"], batch=st["batch"], model=st["model"], length=st["length"],
                        tiles=st["tiles"], budget=B)
            grid.append(dict(base, item="dense_split_kv_fused_best", role="baseline", us=round(a["dense_us"], 2),
                             vs_dense=1.0))
            comp = dict(st.get("phase1_us") or {}, **st.get("phase2_us", {}))
            for name in COMPONENTS:
                if name in comp:
                    grid.append(dict(base, item=name, role="component", us=round(comp[name], 2),
                                     vs_dense=round(comp[name] / a["dense_us"], 4)))
            for name, v in a.items():
                if not isinstance(v, dict) or "vs_dense" not in v:
                    continue
                role = em_role(int(name[3:]), B, b_lat) if name.startswith("em@") else "sparse arm (amortized)"
                r = v["vs_dense"]
                grid.append(dict(base, item=name, role=role, us=round(v["amortized_us"], 2),
                                 vs_dense=round(r["ratio"], 4), vs_dense_ci_lo=round(r["ci_lo"], 4),
                                 vs_dense_ci_hi=round(r["ci_hi"], 4),
                                 refresh_fraction=json.dumps({k: round(x, 4) for k, x in v["f"].items() if x})))
                if st["model"] == "llada" and st["state"] in BATCHED:
                    batch_rows.append(dict(kernels=kernels, state=st["state"], batch=st["batch"], length=st["length"],
                                           arm=name, role=role, amortized_us=round(v["amortized_us"], 2),
                                           amortized_us_per_request=round(v["amortized_us"] / st["batch"], 2),
                                           dense_us=round(a["dense_us"], 2),
                                           dense_us_per_request=round(a["dense_us"] / st["batch"], 2),
                                           vs_dense=round(r["ratio"], 4), vs_dense_ci_lo=round(r["ci_lo"], 4),
                                           vs_dense_ci_hi=round(r["ci_hi"], 4)))
    out.mkdir(parents=True, exist_ok=True)
    for name, fields, rows in (("stage1_latency_grid.csv", GRID_FIELDS, grid),
                               ("batched_serving_probe.csv", BATCH_FIELDS, batch_rows)):
        with (out / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    print("stage1 grid rows", len(grid), "batched rows", len(batch_rows))


BATCHED = ("llada_ruler32k_95", "llada_128k_stress", "g18_ruler32k_95")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage1-dirs", nargs="*", help="latency dirs for the Stage 1 grid / batched probe")
    parser.add_argument("--stage1-out", type=Path)
    args = parser.parse_args()
    if args.stage1_dirs:
        stage1_tables(args.stage1_dirs, args.stage1_out)
        if not args.plan.exists():
            return
    plan = json.loads(args.plan.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    result = dict(cells=cells(plan), plan_sha256=sha(args.plan),
                  bootstrap="10000-draw paired stratified (RULER strata = task; others one stratum), seed 1729; "
                            "diff = winner - reference accuracy (points); nc_ratio = winner N/C / reference N/C")
    (args.output / "paired_comparisons.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    matrix = []
    for cell, c in result["cells"].items():
        for name, sm in c["summaries"].items():
            src = c["sources"].get(name, {})
            matrix.append(dict(cell=cell, arm=name, source=src.get("group") or src.get("kind") or "gate1_8_stage3",
                               n=sm["n"], accuracy=round(sm["accuracy"], 4), skip=round(sm["skip"], 6),
                               N=round(sm["N"], 4), C=round(sm["C"], 4), N_over_C=round(sm["N_over_C"], 4),
                               T=round(sm["T"], 2), S=round(sm["S"], 4) if "S" in sm else "",
                               S_over_N=round(sm["S_over_N"], 5) if "S_over_N" in sm else "",
                               W=round(sm["W"], 4) if "W" in sm else "", clean_timing=sm["clean_timing"]))
    with (args.output / "stage3_matrix.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(matrix[0]) if matrix else ["cell"])
        w.writeheader()
        w.writerows(matrix)
    rows = pareto(plan.get("latency", ()))
    with (args.output / "real_mask_latency_pareto.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PARETO_FIELDS)
        w.writeheader()
        w.writerows(rows)
    for cell, c in result["cells"].items():
        print("==", cell)
        for n, s in c["summaries"].items():
            print(f"  {n:34s} acc {s['accuracy']:6.2f} skip {100 * s['skip']:6.2f} N/C {s['N_over_C']:.3f} n {s['n']}")
        for k, v in c["comparisons"].items():
            if "diff" in v:
                print(f"  {k:44s} {v['diff']:+6.2f} [{v['ci_lo']:+6.2f}, {v['ci_hi']:+6.2f}] N/C x{v['nc_ratio']:.3f}")


if __name__ == "__main__":
    main()
