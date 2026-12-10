"""Gate 1.7 closeout tables: Stage 3 matrix, paired comparisons and the real-mask latency Pareto.

CPU only. Reads public per-item records of completed Gate 1.7 cells, verified archived cells
(via ``gate1_7_analysis.load_archive``) and latency state receipts. Never reads prompts,
gold answers or generations.

``python -m experiments.gate1_7_report OUT_DIR``
"""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

from experiments import gate1_7_analysis as A

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate1_7_dllm_native_alg_20261205"
S1 = STUDY / "stage1_attribution_latency/attempt001"
S2 = STUDY / "stage2_exploration/attempt001"
S3 = STUDY / "stage3_full_verify/attempt001"
W1, W2 = "wave_frozen_2_none_rc2", "budget_mass_2_estra_var_rc2"
NAMES = {W1: "wave_qk_bos0_rc2 (W1)", W2: "capmass2b_estra_rc2 (W2)"}
LAYERS = {"llada22_mini": 20, "diffusiongemma": 5}

CELLS = [
    # (cell label, kind, stage3 dir, archive prefix, references, Gate 1.7 fresh extra arms)
    ("llada/ruler4k/97", "ruler", "llada_ruler4k_97", "llada/ruler4k/97",
     ("wave_static_bos0", "exact_mass_b", "exact_mass_2b", "allkept_fa4"),
     {"wave_qk_bos0_g17": S1 / "llada_ruler4k_97/wave_qk_bos0", "flashblock_g17": S1 / "llada_ruler4k_97/flashblock_exact_res_bos0",
      "estra_wave_g17": S1 / "llada_ruler4k_97/wave_estra_var_tail_bos0"}),
    ("llada/ruler4k/95", "ruler", "llada_ruler4k_95", "llada/ruler4k/95",
     ("wave_static_bos0", "exact_mass_b", "exact_mass_2b", "allkept_fa4"),
     {"wave_qk_bos0_g17": S1 / "llada_ruler4k_95/wave_qk_bos0"}),
    ("llada/humaneval/50", "humaneval", "llada_humaneval_50", "llada/humaneval/50",
     ("wave_static_bos0", "exact_mass_b", "exact_mass_2b", "allkept_fa4"), {}),
    ("llada/ruler32k/95", "ruler", "llada_ruler32k_95", "llada/ruler32k/95",
     ("wave_static_bos0", "exact_mass_b", "exact_mass_2b", "allkept_fa4"), {}),
    ("llada/ruler32k/97", "ruler", "llada_ruler32k_97", "llada/ruler32k/97",
     ("wave_static_bos0", "exact_mass_b", "exact_mass_2b", "allkept_fa4"), {}),
    ("dg/graphwalks45k/64", "graphwalks", "dg_graphwalks45k_64_retry001", "dg/graphwalks45k/64",
     ("wave_static_bos0", "exact_mass_b", "exact_mass_2b", "dense_full"),
     {"wave_static_bos0_v2_g17": S1 / "dg_graphwalks45k_64/wave_static_bos0_v2", "wave_qk_bos0_g17": S1 / "dg_graphwalks45k_64/wave_qk_bos0",
      "em_b_lat_g17": S1 / "dg_graphwalks45k_64_blat/uniformx_1.28125_plain"}),
    ("dg/graphwalks45k/256", "graphwalks", "dg_graphwalks45k_256", "dg/graphwalks45k/256",
     ("wave_static_bos0", "exact_mass_b", "exact_mass_2b", "dense_full"), {}),
    ("dg/humaneval/50", "dg_humaneval", "dg_humaneval_50", "dg/humaneval/50",
     ("exact_mass_2b", "dense_full", "allkept_fa4"), {}),
]


def capture_totals(directory, kind):
    d = Path(directory)
    totals, rows = {}, []
    if kind in ("graphwalks", "dg_humaneval"):
        rows = [json.loads(p.read_text()) for p in sorted(d.glob("*_clean.json"))]
    elif kind == "humaneval":
        rows = [json.loads(line) for line in (d / "records.jsonl").read_text().splitlines()]
    elif (d / "clean.jsonl").exists():
        rows = [json.loads(line) for line in (d / "clean.jsonl").read_text().splitlines()]
    for r in rows:
        for k, v in (r.get("timed_compile_capture") or {}).items():
            totals[k] = totals.get(k, 0) + v
    return dict(clean_rows=len(rows), **totals)


def refresh_fraction(directory, kind, schedule):
    """Fraction of denoising layer calls that refresh (each arm's own audit)."""
    d = Path(directory)
    if kind == "ruler":
        ref = den = 0
        for line in (d / "audit.jsonl").read_text().splitlines():
            c = json.loads(line)["counts"]
            ref += c["refresh_layer_calls"]
            den += c["denoise_layer_calls"]
        return ref / den
    hist = {}
    for p in sorted(d.glob("*_audit.json")):
        for k, v in json.loads(p.read_text()).get("canvas_call_histogram", {}).items():
            hist[int(k)] = hist.get(int(k), 0) + v
    calls = sum(k * v for k, v in hist.items())
    refreshes = sum(v * sum(1 for c in range(1, k + 1) if (c - 1) % 4 == 0 or c in schedule) for k, v in hist.items())
    return refreshes / calls if calls else None


def load(kind, directory):
    """``gate1_7_analysis.load`` (hash-frozen), except DG HumanEval leaves: the Gate 1.7 DG runner's
    independent decoder writes ``correct`` (with ``test_result``) where the frozen loader expects ``passed``."""
    if kind != "dg_humaneval":
        return A.load(kind, directory)
    d = Path(directory)
    rows = json.loads((d / "official_scores.json").read_text())["rows"]
    per = {r["id"]: 100. * bool(r["passed"] if "passed" in r else r["correct"]) for r in rows}
    items = {}
    for f in sorted(d.glob("*_audit.json")):
        r = json.loads(f.read_text())
        c = A._counts(r["counts"])
        cf = d / f"{r['id']}_clean.json"
        cl = json.loads(cf.read_text()) if cf.exists() else None
        items[r["id"]] = dict(stratum="all", score=per[r["id"]], N=c["N"], C=c["C"], T=r["T"],
                              kept=c["global_kept"], eligible=c["global_eligible"],
                              S=cl.get("clean_S_seconds") if cl else None,
                              W=cl.get("clean_W_seconds") if cl else None, clean=cl is not None)
    assert len(items) == len(per)
    return items


def tile_scope(directory, kind):
    """GLOBAL / LOCAL / overall physical tile skip from a Gate 1.7 DG leaf's audit counters."""
    if kind not in ("graphwalks", "dg_humaneval") or directory is None:
        return {}
    t = dict(ge=0, gk=0, le=0, lk=0)
    for f in sorted(Path(directory).glob("*_audit.json")):
        c = json.loads(f.read_text())["counts"]
        t["ge"] += c["global_eligible"]; t["gk"] += c["global_kept"]
        t["le"] += c["local_eligible"]; t["lk"] += c["local_kept"]
    if not t["ge"]:
        return {}
    return dict(local_skip=1 - t["lk"] / t["le"], overall_skip=1 - (t["gk"] + t["lk"]) / (t["ge"] + t["le"]))


def ratio_bootstrap(a, b, key, draws=10000, seed=1729):
    """Paired item bootstrap of sum(a[key]) / sum(b[key]) over shared ids (None if missing)."""
    import numpy as np
    ids = sorted(set(a) & set(b))
    if not ids or any(a[i].get(key) is None or b[i].get(key) is None or not a[i].get("clean") or not b[i].get("clean")
                      for i in ids):
        return None                     # only synchronized clean timing on both sides is compared
    x = np.array([a[i][key] for i in ids], float)
    y = np.array([b[i][key] for i in ids], float)
    idx = np.random.default_rng(seed).integers(0, len(ids), (draws, len(ids)))
    boot = x[idx].sum(1) / y[idx].sum(1)
    lo, hi = np.quantile(boot, (.025, .975))
    return dict(ratio=float(x.sum() / y.sum()), ci_lo=float(lo), ci_hi=float(hi))


def stage3(out):
    rows, comps, missing = [], {}, []
    for label, kind, s3dir, prefix, refs, extra in CELLS:
        arms, sources = {}, {}
        for w in (W1, W2):
            d = S3 / s3dir / w
            if (d / "final_complete.json").exists():
                arms[NAMES[w]] = load(kind, d)
                sources[NAMES[w]] = dict(kind="gate1_7_stage3", directory=str(d.relative_to(REPO)),
                                         captures=capture_totals(d, kind))
            else:
                missing.append(f"{label}:{w}")
        for name, d in extra.items():
            if (Path(d) / "final_complete.json").exists():
                arms[name] = load(kind, d)
                sources[name] = dict(kind="gate1_7_screen", directory=str(Path(d).relative_to(REPO)))
        for ref in refs:
            try:
                arms[ref], sources[ref] = A.load_archive(f"{prefix}/{ref}")
            except Exception as exc:                       # noqa: BLE001 - recorded, not hidden
                sources[ref] = dict(kind="archive", error=f"{type(exc).__name__}: {str(exc)[:200]}")
        for name, items in arms.items():
            s = A.summarize(items)
            d = sources[name].get("directory")
            scope = tile_scope(REPO / d if d else None, kind)
            rows.append(dict(cell=label, arm=name, source=sources[name].get("kind"), **{k: s.get(k) for k in
                        ("n", "accuracy", "skip", "N", "C", "N_over_C", "T", "S", "S_over_N", "W", "clean_timing")},
                        local_skip=scope.get("local_skip", "" if kind.startswith(("graph", "dg")) else "n/a (no LOCAL layers)"),
                        overall_skip=scope.get("overall_skip", "" if kind.startswith(("graph", "dg")) else s.get("skip")),
                        timed_captures=json.dumps(sources[name].get("captures")) if sources[name].get("captures") else ""))
        cell = {}
        for w in (NAMES[W1], NAMES[W2]):
            if w not in arms:
                continue
            for other in arms:
                if other != w and not (other == NAMES[W1] and w == NAMES[W2]):
                    try:
                        c = A.paired_bootstrap(arms[w], arms[other])
                        same = sources[other].get("kind") == "gate1_7_stage3"
                        c["clean_W_ratio"] = ratio_bootstrap(arms[w], arms[other], "W")
                        c["clean_S_ratio"] = ratio_bootstrap(arms[w], arms[other], "S")
                        c["timing_session"] = "same session (Stage 3 job)" if same else "cross-session (archived or screen control)"
                        cell[f"{w} - {other}"] = c
                    except ValueError as exc:
                        cell[f"{w} - {other}"] = dict(error=str(exc))
        comps[label] = dict(comparisons=cell, sources=sources)
    with open(out / "stage3_matrix.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "paired_comparisons.json").write_text(json.dumps(dict(draws=10000, seed=1729, method="paired stratified bootstrap "
                                                                 "(RULER strata = task)", cells=comps, missing=missing),
                                                            indent=2, sort_keys=True) + "\n")
    return rows, comps, missing


STATE_PANEL = {}
for _p, _cell in (("ruler4k_97", "llada/ruler4k/97"), ("ruler4k_95", "llada/ruler4k/95"), ("ruler32k_95", "llada/ruler32k/95"),
                  ("ruler32k_97", "llada/ruler32k/97")):
    for _st in (f"llada_{_p}", f"v2_llada_{_p}", f"v2_w2_{_p}", f"v2_a0_{_p}", f"v3_w2_{_p}", f"v3n_w2_{_p}", f"v3_a0_{_p}"):
        STATE_PANEL[_st] = _cell
for _st in ("dg_gw45k_b64", "v2_dg_gw45k_b64", "v2_w2_dg_gw45k_b64", "v2_w1own_dg_gw45k_b64", "v3_w2_dg_gw45k_b64",
            "v3n_w2_dg_gw45k_b64"):
    STATE_PANEL[_st] = "dg/graphwalks45k/64"
WA, WB = "wave:frozen:2:none:rc2", "budget:mass:2:estra_var:rc2"


def arm_audit(cell, arm):
    """(directory, kind) of the audit that measured this arm's refresh fraction on this panel."""
    kind = "graphwalks" if cell.startswith("dg") else "ruler"
    leaf = {"llada/ruler4k/97": "llada_ruler4k_97", "llada/ruler4k/95": "llada_ruler4k_95",
            "llada/ruler32k/95": "llada_ruler32k_95", "llada/ruler32k/97": "llada_ruler32k_97",
            "dg/graphwalks45k/64": "dg_graphwalks45k_64"}[cell]
    s3leaf = leaf + ("_retry001" if cell.startswith("dg") else "")
    table = {"wave_static_bos0_v2": S1 / leaf / "wave_static_bos0_v2", "wave_qk_bos0": S1 / leaf / "wave_qk_bos0",
             WA: S3 / s3leaf / W1, WB: S3 / s3leaf / W2,
             "budget:mass:2:none:rc2": S3 / s3leaf / W2,     # no-tail lower bound, charged W2's refresh schedule
             "budget:mass:2:estra_var": S2 / "llada_ruler32k_95_screen1/budget_mass_2_estra_var",
             "budget:a0:2:estra_var": S2 / "llada_ruler32k_95_screen1/budget_a0_2_estra_var"}
    d = table.get(arm)
    if d is None or not (d / "final_complete.json").exists() or (arm.startswith("budget:") and "screen1" in str(d) and cell != "llada/ruler32k/95"):
        return None
    return d, kind


def pareto(out, accuracy):
    """Per-state, per-arm attention cost per denoising call on real recorded maps."""
    rows = []
    lp = S3 / "latency_pareto"
    final_llada = lp / "llada_final" if (lp / "llada_final/receipt.json").exists() else lp / "llada_v2"
    final_dg = lp / "dg_final" if (lp / "dg_final/receipt.json").exists() else lp / "dg_v2"
    dirs = [d for d in (S1 / "latency/llada_splitkv", final_llada, final_dg,
                        S3 / "latency_pareto/llada_w2", S3 / "latency_pareto/dg_w2",
                        S3 / "latency_pareto/llada_w2_notail_fallback", S3 / "latency_pareto/dg_w2_notail_fallback") if d.is_dir()]
    for d in dirs:
        for f in sorted(d.glob("state_*.json")):
            st = json.loads(f.read_text())
            if d.name == "llada_splitkv" and any((final_llada / n).exists()
                                                 for n in (f.name, f.name.replace("state_", "state_v2_"))):
                continue                                        # re-timed in the Stage 3 Pareto job
            layers = st["layers_per_step"]
            best = st["dense_best_splits"]
            if isinstance(best, int):                       # Stage 1 (pre split-KV fold) receipt format
                st["dense_cycle_us"] = {f"dense_s{k[1:]}": v for k, v in st["dense_cycle_us"].items()}
                best = st["dense_best_splits"] = f"dense_s{best}"
            dense_call = st["dense_cycle_us"][best] / 4
            dense_s1_call = st["dense_cycle_us"]["dense_s1"] / 4
            cell = STATE_PANEL.get(st["state"])
            base = dict(state=st["state"], panel=cell, model=st["model"], length=st["length"], budget_B=st["budget"],
                        dense_best=best, dense_best_call_us=dense_call, dense_s1_call_us=dense_s1_call,
                        b_lat_vs_first_arm=st["b_lat"], source=str(f.relative_to(REPO)))
            for arm, cycle in st["arm_cycle_us_per_layer"].items():
                call = st.get("arm_call_us_per_layer", {}).get(arm)
                frac = None
                where = arm_audit(cell, arm) if cell else None
                if where:
                    frac = refresh_fraction(*where, (2,) if "rc2" in arm else ())
                refresh = cycle - 4 * call if call is not None else None
                amortized = call + frac * refresh if (call is not None and frac is not None) else None
                stats = st.get("unit_stats_timed_event") or st.get("unit_stats") or {}
                us = stats.get(arm) or next(iter(stats.values()), {})
                rows.append(dict(base, arm=arm, cycle_r4_us=cycle, held_call_us=call, refresh_us=refresh,
                                 refresh_fraction=frac, amortized_call_us=amortized,
                                 amortized_vs_dense_best=(amortized / dense_call) if amortized else None,
                                 cycle_vs_dense_best=st["arm_vs_dense_best"][arm]["ratio"],
                                 cycle_vs_dense_best_ci=f"[{st['arm_vs_dense_best'][arm]['ci_lo']:.3f}, {st['arm_vs_dense_best'][arm]['ci_hi']:.3f}]",
                                 step_attention_ms_amortized=(layers * amortized / 1000) if amortized else None,
                                 units_optional_min=us.get("min"), units_optional_mean=us.get("mean"), units_optional_p90=us.get("p90"),
                                 units_optional_max=us.get("max"), cap_hit_rate=us.get("cap_hit_rate"),
                                 accuracy=accuracy.get((cell, arm))))
            em = {int(k): v for k, v in st["em_cycle_us"].items()}
            em.update({int(k): v for k, v in st.get("em_fine_cycle_us", {}).items()})
            if "wave_static_bos0_v2" in st["arm_cycle_us_per_layer"] or st["state"].endswith("stress"):
                for label, b in (("exact_mass_b", st["budget"]), ("exact_mass_2b", 2 * st["budget"]), ("exact_mass_b_lat", st["b_lat"])):
                    if b and b in em:
                        rows.append(dict(base, arm=f"{label}@{b}", cycle_r4_us=em[b], cycle_vs_dense_best=em[b] / (4 * dense_call),
                                         accuracy=accuracy.get((cell, label))))
            rows.append(dict(base, arm=best + " (split-KV dense)", cycle_r4_us=4 * dense_call,
                             amortized_call_us=dense_call, amortized_vs_dense_best=1.0, cycle_vs_dense_best=1.0,
                             step_attention_ms_amortized=layers * dense_call / 1000,
                             accuracy=accuracy.get((cell, "dense"))))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("state", "panel", "arm", "model", "length"), k))
    with open(out / "real_mask_latency_pareto.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows, comps, missing = stage3(out)
    acc = {}
    label_arm = {NAMES[W1]: WA, NAMES[W2]: WB, "exact_mass_b": "exact_mass_b", "exact_mass_2b": "exact_mass_2b",
                 "wave_qk_bos0_g17": "wave_qk_bos0", "wave_static_bos0_v2_g17": "wave_static_bos0_v2",
                 "em_b_lat_g17": "exact_mass_b_lat", "allkept_fa4": "dense", "dense_full": "dense"}
    for r in rows:
        if r["arm"] in label_arm:
            acc[(r["cell"], label_arm[r["arm"]])] = r["accuracy"]
        if r["arm"] == "wave_static_bos0" and r["cell"].startswith("llada"):   # LLaDA v2 == frozen (130/130, 26/26)
            acc.setdefault((r["cell"], "wave_static_bos0_v2"), r["accuracy"])
    pareto(out, acc)
    print("stage3 rows", len(rows), "missing", missing)


if __name__ == "__main__":
    main()
