"""Gate 1.11B tables and the mechanical D-041 GO / NO-GO verdict for ``f1:2:fl=q:bos=1:disc=afp8:dm=lse``.

``python -m experiments.gate1_11b_report freeze``
    Writes the pre-registered verification spec (``SPEC`` below: cells, thresholds, comparisons, criteria and their
    interpretation) to ``stage1_verify_accuracy/attempt001/frozen_verification_spec.json`` before any generation.
``python -m experiments.gate1_11b_report check``
    Read-only: lists every input leaf / latency state / E2E record the verdict needs and whether it is complete.
``python -m experiments.gate1_11b_report final``
    Asserts the frozen spec is unchanged, then writes into ``final_report/attempt001/``: ``report_plan.json``,
    ``stage3_matrix.csv``, ``paired_comparisons.json`` (incl. the head-to-head f1_lse vs Gate 1.11 f1_amax and vs
    Gate 1.9 exact R1 on every cell), ``sota_table.csv``, ``real_mask_latency_pareto.csv``,
    ``batched_serving_probe.csv``, ``hygiene.json`` and ``go_no_go.json``.

Items come from the hash-frozen Gate 1.7 loaders (read-only, via ``gate1_7_report.load``); differences are
f1_lse minus reference with the 10,000-draw paired stratified bootstrap (RULER strata = task; seed 1729,
``gate1_7_analysis.paired_bootstrap``). Archived Gate 0 / 0.5 SOTA rows come from ``gate1_11_report.sota_rows``.

D-041 criterion groups (all must pass for GO; each mechanical):
1. kernel proof: 94/94 Gate 1.11 kernel + policy tests pass on the frozen kernel ``e4fdf1e8...`` (incl. the
   5-unseen-length zero-recompile test and the one-graph refresh-chain captures) AND the method's own (``lse``)
   all-row FP8 discovery is >= 1.4x faster than exact BF16 discovery on LLaDA 32K-128K B = 1, 4, 8 and DG 45K-128K;
2. amortized real-mask attention on every primary state (LLaDA 32K / 128K at B = 4, 8; DG 45K, 128K): ratio vs
   SplitDenseFused / paged FA4 with CI hi < 1 AND <= the per-state bound (LLaDA 32K 0.60, LLaDA 128K 0.50, DG 45K
   0.48, DG 128K 0.30) AND ratio vs canonical EM@2B with CI hi < 1 (0.88x EM@2B is a reported target);
3. accuracy thresholds on all 8 cells, N/C <= 1.05x all-kept FA4 (HumanEval-50, RULER32K-95), HumanEval skip band
   44-53 %, DG GW-45K mean(B = 64, B = 256) >= 42.0;
4. same-discovery FP8-LSE Sub-EM: HumanEval-50, RULER4K-95 and RULER4K-97 beat Sub-EM@B with CI lo > 0;
   RULER32K-95 and DG GW-45K B = 64 match or beat Sub-EM@B_lat (diff >= 0);
5. batched 20-layer E2E: speedup vs SplitDenseFused >= 1.15x at 8x64K and >= 1.25x at 4x128K (ratio CI hi < 1)
   AND method / EM@2B step ratio CI hi < 1 at both.
"""
import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUDY_REL = "results/gate1_11b_verify_f1_lse_20261208"
S1_REL = f"{STUDY_REL}/stage1_verify_accuracy/attempt001"
S2_REL = f"{STUDY_REL}/stage2_latency_e2e/attempt001"
S0_REL = f"{STUDY_REL}/stage0_kernel_hygiene/attempt001"
G111 = "results/gate1_11_finalize_fp8_allrow_20261207"
G19 = "results/gate1_9_sublinear_rmass_20261206"
G110 = "results/gate1_10_fp8_floored_r1_20261207"
ARM = "f1:2:fl=q:bos=1:disc=afp8:dm=lse"
LEAF = "f1_2_fl-q_bos-1_disc-afp8_dm-lse"
CTRL = "sem_1_disc-afp8_dm-lse"
AMAX = "f1_2_fl-q_bos-1_disc-afp8_dm-amax"
SPEC_NAME = "frozen_verification_spec.json"

SPEC = {
    "gate": "1.11B", "decision": "D-041", "arm": ARM,
    "control": "sem:1:disc=afp8:dm=lse (same all-row FP8 lse discovery, fixed-count commit, same consumer); "
               "B_lat variant sem:1:disc=afp8:dm=lse:n=<b_lat.subem of the own-mask B = 1 latency state>",
    "kernel_sha256": "e4fdf1e8e2c10324f4066791a68ccf9e01fb495ac0ff12f1ff768e30b5f2e668",
    "cells": [
        dict(cell="llada/humaneval/50", kind="humaneval", mode="full", threshold=79.5, winner="llada_humaneval_50",
             nc_ref="allkept_fa4", skip_band=[0.44, 0.53], must_beat_ci="subem_b_lse",
             gate111b={"subem_b_lse": f"llada_humaneval_50_ctrl/{CTRL}"},
             gate111={"g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_humaneval_50/{AMAX}",
                      "g111_subem_b_amax": f"{G111}/stage3_full_verify/attempt001/llada_humaneval_50_ctrl/"
                                           "sem_1_disc-afp8_dm-amax"},
             prior={"g19_exact_r1_bos": f"{G19}/stage3_full_verify/attempt001/llada_humaneval_50/r1_2_bos-1",
                    "g19_subem_b_exact": f"{G19}/stage3_full_verify/attempt001/llada_humaneval_50_ctrl/em_1"},
             archive=["exact_mass_b", "exact_mass_2b", "allkept_fa4", "blasst_cti", "native_dense", "bvsa_fulld"]),
        dict(cell="llada/ruler32k/95", kind="ruler", mode="full", threshold=89.0, winner="llada_ruler32k_95",
             nc_ref="allkept_fa4", sub_em_blat="subem_blat_lse",
             gate111b={"subem_blat_lse": f"llada_ruler32k_95_ctrl/{CTRL}_n-*"},
             gate111={"g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_ruler32k_95/{AMAX}",
                      "g111_subem_blat_amax": f"{G111}/stage3_full_verify/attempt001/llada_ruler32k_95_ctrl/"
                                              "sem_1_disc-afp8_dm-amax_n-65"},
             prior={"g19_exact_r1_bos": f"{G19}/stage3_full_verify/attempt001/llada_ruler32k_95/r1_2_bos-1"},
             archive=["exact_mass_b", "exact_mass_2b", "allkept_fa4", "bvsa_fulld"]),
        dict(cell="llada/ruler32k/97", kind="ruler", mode="full", threshold=87.5, winner="llada_ruler32k_97",
             gate111b={},
             gate111={"g111_f1_amax": f"{G111}/stage3_full_verify/attempt001/llada_ruler32k_97/{AMAX}"},
             prior={"g19_exact_r1_bos": f"{G19}/stage3_full_verify/attempt001/llada_ruler32k_97/r1_2_bos-1"},
             archive=["exact_mass_b", "exact_mass_2b", "allkept_fa4", "bvsa_fulld"]),
        dict(cell="llada/ruler4k/95", kind="ruler", mode="screen", threshold=77.5, winner="llada_ruler4k_95",
             must_beat_ci="subem_b_lse",
             gate111b={"subem_b_lse": f"llada_ruler4k_95_ctrl/{CTRL}"},
             gate111={"g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_ruler4k_95/{AMAX}",
                      "g111_subem_b_amax": f"{G111}/stage3_full_verify/attempt001/llada_ruler4k_95_ctrl/"
                                           "sem_1_disc-afp8_dm-amax"},
             prior={"g19_exact_r1_bos": f"{G19}/stage3_full_verify/attempt001/llada_ruler4k_95/r1_2_bos-1"},
             archive=["exact_mass_b", "exact_mass_2b", "allkept_fa4", "uniform_jdtc", "bvsa_fulld"]),
        dict(cell="llada/ruler4k/97", kind="ruler", mode="screen", threshold=71.5, winner="llada_ruler4k_97",
             must_beat_ci="subem_b_lse",
             gate111b={"subem_b_lse": f"llada_ruler4k_97_ctrl/{CTRL}"},
             gate111={"g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_ruler4k_97/{AMAX}",
                      "g111_f1_lse_replicate": f"{G111}/stage2_f1_vs_fm/attempt001/s2_ruler4k_97/{LEAF}",
                      "g111_subem_b_amax": f"{G111}/stage3_full_verify/attempt001/llada_ruler4k_97_ctrl/"
                                           "sem_1_disc-afp8_dm-amax"},
             prior={"g19_exact_r1_bos": f"{G19}/stage3_full_verify/attempt001/llada_ruler4k_97/r1_2_bos-1"},
             archive=["exact_mass_b", "exact_mass_2b", "allkept_fa4", "uniform_jdtc", "bvsa_fulld"]),
        dict(cell="dg/graphwalks45k/256", kind="graphwalks", mode="full", threshold=38.0,
             winner="dg_graphwalks45k_256", gate111b={},
             gate111={"g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_dg_gw45k_256_f1/{AMAX}"},
             prior={"g19_exact_r1_bos": f"{G19}/stage3_full_verify/attempt001/dg_graphwalks45k_256/r1_2_bos-1"},
             archive=["exact_mass_b", "exact_mass_2b", "dense_full", "allkept_fa4", "bvsa_fulld"]),
        dict(cell="dg/graphwalks45k/64", kind="graphwalks", mode="full", threshold=42.0,
             winner="dg_graphwalks45k_64", sub_em_blat="subem_blat_lse",
             gate111b={"subem_blat_lse": f"dg_graphwalks45k_64_ctrl/{CTRL}_n-*"},
             gate111={"g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_dg_gw45k_64/{AMAX}",
                      "g111_subem_blat_amax": f"{G111}/stage3_full_verify/attempt001/dg_graphwalks45k_64_ctrl/"
                                              "sem_1_disc-afp8_dm-amax_n-96"},
             prior={"g19_exact_r1_bos": f"{G19}/stage3_full_verify/attempt001/dg_graphwalks45k_64/r1_2_bos-1"},
             archive=["exact_mass_b", "exact_mass_2b", "dense_full", "allkept_fa4", "uniform_jdtc", "bvsa_fulld"]),
        dict(cell="dg/humaneval/50", kind="dg_humaneval", mode="full", threshold=94.5, winner="dg_humaneval_50",
             gate111b={},
             gate111={"g111_f1_amax": f"{G111}/stage3_full_verify/attempt001/dg_humaneval_50/{AMAX}"},
             prior={"g19_exact_r1_bos": f"{G19}/stage3_full_verify/attempt001/dg_humaneval_50/r1_2_bos-1"},
             archive=["exact_mass_2b", "dense_full", "allkept_fa4", "bvsa_fulld"]),
    ],
    "dg_graphwalks_mean": dict(cells=["dg/graphwalks45k/64", "dg/graphwalks45k/256"], threshold=42.0),
    "head_to_head": ["g111_f1_amax", "g19_exact_r1_bos"],
    "kernel_tests": dict(expected=94, files=["tests/test_gate1_11_kernels.py (88)", "tests/test_gate1_11_policy.py (6)"],
                         required_tests=["test_cuda_gate111_zero_recompile_unseen_lengths_and_graph_capture",
                                         "test_cuda_dg_refresh_chain_one_graph"]),
    "discovery_speedup_min": 1.4,
    "latency_primary_bounds": {"llada_32k_b4": 0.60, "llada_32k_b8": 0.60, "llada_128k_b4": 0.50,
                               "llada_128k_b8": 0.50, "dg_45k": 0.48, "dg_128k": 0.30},
    "latency_em2b_target": 0.88,
    "e2e": {"8x65536": 1.15, "4x131072": 1.25},
    "interpretation": [
        "Criterion 2: the per-state dense bounds are pass conditions (D-041 lists them without 'targeting'); "
        "0.88x EM@2B is a reported target. The CI-only reading (D-039 style) is reported as 'ci_only_passed'.",
        "Criterion 3 keeps the Gate 1.11 HumanEval-50 skip band 44-53 % and N/C <= 1.05x all-kept FA4 "
        "(HumanEval-50, RULER32K-95).",
        "Criterion 5: speedup = median dense step / median amortized method step (Gate 1.11 E2E definition); the "
        "dense ratio CI hi < 1 and method / EM@2B CI hi < 1 are also required.",
        "RULER4K cells are screen-mode leaves (audit pass only, no clean timing), as in Gates 1.10 / 1.11.",
        "Sub-EM@B_lat uses b_lat.subem of the own-mask latency state at B = 1 (Gate 1.11 convention); if b_lat.subem "
        "is null (no grid budget as fast as the method), the control runs at the smallest grid budget and is labeled.",
    ],
}


def _rel(path):
    p = Path(path).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def _resolve(entry, base=S1_REL):
    """A leaf entry relative to Stage 1 (Gate 1.11B) or the repo (earlier gates); ``*`` must match exactly one leaf
    directory (the DG runner also writes a ``<leaf>.json`` protocol file next to each leaf)."""
    path = entry if entry.startswith("results/") else f"{base}/{entry}"
    if "*" in path:
        hits = sorted(p for p in REPO.glob(path) if p.is_dir())
        if len(hits) != 1:
            return None, f"{len(hits)} matches for {path}"
        return _rel(hits[0]), None
    return path, None


def _complete(path):
    try:
        return json.loads((REPO / path / "final_complete.json").read_text()).get("status") == "complete"
    except (OSError, ValueError):
        return False


def build_plan(spec=SPEC, winner_override=None):
    """Resolve every cell's leaves; returns (plan, problems)."""
    problems, cells = [], []
    for c in spec["cells"]:
        cell = dict(c)
        if winner_override:
            cell["winner"] = winner_override[c["cell"]]
        else:
            cell["winner"], err = _resolve(f"{c['winner']}/{LEAF}")
            if err:
                problems.append(f"{c['cell']}: winner {err}")
        for group in ("gate111b", "gate111", "prior"):
            resolved = {}
            for name, entry in c.get(group, {}).items():
                path, err = _resolve(entry)
                if err or not _complete(path):
                    problems.append(f"{c['cell']}: {group}/{name} {err or 'incomplete: ' + str(path)}")
                    continue
                resolved[name] = path
            cell[group] = resolved
        if cell["winner"] and not _complete(cell["winner"]):
            problems.append(f"{c['cell']}: winner incomplete: {cell['winner']}")
        cells.append(cell)
    plan = dict(cells=cells, kernel_tests=f"{S0_REL}/kernel_tests_junit.xml",
                kernel_tests_text=f"{S0_REL}/kernel_tests.txt",
                pareto=[f"{S2_REL}/latency_llada", f"{S2_REL}/latency_dg"], e2e=f"{S2_REL}/batched_e2e_lse")
    return plan, problems


def load(kind, directory):
    from experiments import gate1_7_report as r17
    return r17.load(kind, REPO / directory)


def cells(plan):
    from experiments import gate1_7_analysis as a17
    from experiments import gate1_7_report as r17
    from experiments.gate1_11b_common import sha
    out = {}
    for c in plan["cells"]:
        try:
            arms, sources = {"winner": load(c["kind"], c["winner"])}, {}
        except Exception as exc:                        # an incomplete / missing f1_lse leaf fails its cell
            out[c["cell"]] = dict(kind=c["kind"], summaries={}, comparisons={}, sources={},
                                  error=f"winner {c['winner']}: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        sources["winner"] = dict(dir=c["winner"], group="gate111b", mode=c.get("mode", "full"),
                                 final_complete_sha256=sha(REPO / c["winner"] / "final_complete.json"),
                                 **r17.tile_scope(REPO / c["winner"], c["kind"]))
        for group in ("gate111b", "gate111", "prior"):
            for name, d in c.get(group, {}).items():
                arms[name] = load(c["kind"], d)
                sources[name] = dict(dir=d, group=group, final_complete_sha256=sha(REPO / d / "final_complete.json"),
                                     **r17.tile_scope(REPO / d, c["kind"]))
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


def kernel_tests(junit, text, spec=SPEC):
    import xml.etree.ElementTree as ET
    path = REPO / junit
    if not path.exists():
        return dict(passed=False, error=f"missing {junit}")
    cases = []
    for tc in ET.parse(path).iter("testcase"):
        status = "passed"
        for tag in ("failure", "error", "skipped"):
            if tc.find(tag) is not None:
                status = tag
        cases.append(dict(name=tc.get("name"), file=tc.get("classname", "").split(".")[-1], status=status))
    by_file = {}
    for case in cases:
        by_file.setdefault(case["file"], {}).setdefault(case["status"], 0)
        by_file[case["file"]][case["status"]] += 1
    passed = sum(c["status"] == "passed" for c in cases)
    required = {name: any(c["name"].split("[")[0] == name and c["status"] == "passed" for c in cases)
                for name in spec["kernel_tests"]["required_tests"]}
    tail = (REPO / text).read_text().strip().splitlines()[-1] if (REPO / text).exists() else ""
    expected = spec["kernel_tests"]["expected"]
    return dict(total=len(cases), passed_tests=passed, by_file=by_file, required=required, summary_line=tail,
                expected=expected,
                passed=len(cases) == expected and passed == expected and all(required.values()))


def _csv(path, rows):
    with path.open("x", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)


def latency(plan, spec=SPEC):
    """Real-mask states (own masks): kernel-proof values, primary-state speed checks and Pareto / batched rows."""
    states, pareto_rows, batched_rows = {}, [], []
    for d in plan["pareto"]:
        for f in sorted((REPO / d).glob("state_*.json")):
            s = json.loads(f.read_text())
            key = f"{s['state']}_b{s['batch']}"
            states[key] = (s, _rel(f))
            for arm, a in s["amortized"].items():
                row = dict(state=s["state"], model=s["model"], batch=s["batch"], length=s["length"],
                           budget=s["budget"], arm=arm, held_us=a["held_us"], refresh_us=a["refresh_us"], f=a["f"],
                           commit_us_per_call=a.get("commit_us_per_call", 0.), amortized_us=a["amortized_us"],
                           vs_dense=a["vs_dense"]["ratio"], ci_lo=a["vs_dense"]["ci_lo"],
                           ci_hi=a["vs_dense"]["ci_hi"], dense_us=s["phase2_us"]["dense"],
                           b_lat=json.dumps(s["b_lat"]), source=_rel(f))
                pareto_rows.append(row)
                if s["batch"] > 1:
                    batched_rows.append(row)
    proof, speed = {}, {}
    for key, (s, src) in states.items():
        mode = s["winner_variant"].split("_")[1]
        llada_gated = s["model"] == "llada" and s["length"] >= 32000 and s["batch"] in (1, 4, 8)
        dg_gated = s["model"] == "dg" and s["length"] >= 45000
        proof[key] = dict(model=s["model"], length=s["length"], batch=s["batch"], mode=mode,
                          exact_us=s["phase2_us"]["disc_exact"], afp8_us=s["phase2_us"][f"disc_afp8_{mode}"],
                          speedup=s["discovery_speedup_vs_exact"][mode], gated=llada_gated or dg_gated, source=src)
        if s["model"] == "llada" and s["length"] >= 32000 and s["batch"] in (4, 8):
            bound_key = f"llada_{'128k' if s['length'] >= 100000 else '32k'}_b{s['batch']}"
        elif dg_gated:
            bound_key = f"dg_{'128k' if s['length'] >= 100000 else '45k'}"
        else:
            continue
        w = s["amortized"]["winner"]
        r_em = s.get("winner_vs_em2b_ratio") or {}
        bound = spec["latency_primary_bounds"][bound_key]
        ci_only = w["vs_dense"]["ci_hi"] < 1 and r_em.get("ci_hi", 2) < 1
        speed[key] = dict(bound_key=bound_key, vs_dense=w["vs_dense"]["ratio"], vs_dense_ci_hi=w["vs_dense"]["ci_hi"],
                          dense_bound=bound, dense_bound_met=w["vs_dense"]["ratio"] <= bound,
                          vs_em2b=r_em.get("ratio"), vs_em2b_ci=[r_em.get("ci_lo"), r_em.get("ci_hi")],
                          em2b_target=spec["latency_em2b_target"],
                          em2b_target_met=r_em.get("ratio", 2) <= spec["latency_em2b_target"],
                          b_lat=s["b_lat"], ci_only_passed=ci_only,
                          passed=ci_only and w["vs_dense"]["ratio"] <= bound, source=src)
    return states, proof, speed, pareto_rows, batched_rows


def hygiene(plan):
    """0 timed captures / compiles across every clean leaf, the latency receipts and the E2E record."""
    totals, leaves = {}, {}
    for c in plan["cells"]:
        d = REPO / c["winner"]
        recs = []
        if c["kind"] == "humaneval":
            recs = [json.loads(x) for x in (d / "records.jsonl").read_text().splitlines()]
        elif c["kind"] == "ruler" and (d / "clean.jsonl").exists():
            recs = [json.loads(x) for x in (d / "clean.jsonl").read_text().splitlines()]
        elif c["kind"] in ("graphwalks", "dg_humaneval"):
            recs = [json.loads(f.read_text()) for f in sorted(d.glob("*_clean.json"))]
        t = dict(records=len(recs), timed=0, inside=0)
        for r in recs:
            t["timed"] += sum(int(v) for v in (r.get("timed_compile_capture") or {}).values())
            t["inside"] += int(r.get("captures_inside", 0)) + int(r.get("compiles_inside", 0))
        leaves[c["cell"]] = dict(t, mode=c.get("mode"), dir=c["winner"])
    for d in plan["pareto"]:
        for f in sorted((REPO / d).glob("receipt_*.json")):
            r = json.loads(f.read_text())
            totals[_rel(f)] = dict(timed_captures=r.get("timed_captures"), timed_compiles=r.get("timed_compiles"))
    e2e = REPO / plan["e2e"] / "batched_e2e_verify.json"
    if e2e.exists():
        r = json.loads(e2e.read_text())
        totals[_rel(e2e)] = dict(timed_captures=r.get("timed_captures"), timed_compiles=r.get("timed_compiles"))
    full_ok = all(v["timed"] == 0 and v["inside"] == 0 and (v["records"] > 0 or v["mode"] == "screen")
                  for v in leaves.values())
    other_ok = all(v["timed_captures"] == 0 and v["timed_compiles"] == 0 for v in totals.values())
    return dict(clean_leaves=leaves, timing_receipts=totals, passed=full_ok and other_ok and len(totals) >= 3)


def e2e_values(plan, spec=SPEC):
    path = REPO / plan["e2e"] / "batched_e2e_verify.json"
    if not path.exists():
        return None, {}, []
    e2e = json.loads(path.read_text())
    rows = []
    for cfg, r in e2e["configs"].items():
        if r.get("status") != "complete":
            continue
        for arm in ("dense", "method_amortized", "em2b_amortized"):
            rows.append(dict(state=f"e2e_{cfg}", model="llada_e2e", batch=r["batch"], length=r["length"],
                             budget=r["budget"], arm=arm, f=e2e["f"], amortized_us=r["step_ms"][arm] * 1e3,
                             vs_dense=r["step_ms"][arm] / r["step_ms"]["dense"], dense_us=r["step_ms"]["dense"] * 1e3,
                             method_vs_em2b=r["method_vs_em2b_step"]["ratio"] if arm == "method_amortized" else "",
                             source=_rel(path)))
    vals = {}
    for cfg, bar in spec["e2e"].items():
        r = e2e["configs"].get(cfg, {})
        if r.get("status") != "complete":
            vals[cfg] = dict(status=r.get("status", "missing"), passed=False)
            continue
        sp = r["speedup_vs_dense"]["method"]
        vals[cfg] = dict(speedup_vs_dense=sp, bar=bar, bar_met=sp >= bar, ratio_vs_dense=r["ratio_vs_dense"]["method"],
                         em2b_speedup_vs_dense=r["speedup_vs_dense"]["em2b"], method_vs_em2b=r["method_vs_em2b_step"],
                         passed=sp >= bar and r["ratio_vs_dense"]["method"]["ci_hi"] < 1
                         and r["method_vs_em2b_step"]["ci_hi"] < 1)
    return e2e, vals, rows


def verdict(plan, res, spec=SPEC):
    kt = kernel_tests(plan["kernel_tests"], plan["kernel_tests_text"], spec)
    states, proof, speed, pareto_rows, batched_rows = latency(plan, spec)
    gated = {k: v for k, v in proof.items() if v["gated"]}
    need_proof = {"llada_32k": {1, 4, 8}, "llada_128k": {1, 4, 8}, "dg_45k": {1}, "dg_128k": {1}}
    have = {}
    for v in gated.values():
        tag = f"{v['model']}_{'128k' if v['length'] >= 100000 else ('45k' if v['model'] == 'dg' else '32k')}"
        have.setdefault(tag, set()).add(v["batch"])
    proof_complete = all(need_proof[t] <= have.get(t, set()) for t in need_proof)
    speed_complete = set(spec["latency_primary_bounds"]) == {v["bound_key"] for v in speed.values()}
    acc, subem = {}, {}
    for c in plan["cells"]:
        cell = c["cell"]
        if "winner" not in res[cell]["summaries"]:
            acc[cell] = dict(accuracy=None, threshold=c["threshold"], passed=False, nc_passed=None,
                             skip_passed=None, error=res[cell].get("error"), mode=c.get("mode"))
            for key in ("sub_em_blat", "must_beat_ci"):
                if c.get(key):
                    subem[f"{cell}:{key}"] = dict(arm=c[key], error="winner missing", passed=False)
            continue
        win = res[cell]["summaries"]["winner"]
        ref = c.get("nc_ref")
        nc_ok = None if not ref else (ref in res[cell]["summaries"]
                                      and win["N_over_C"] <= 1.05 * res[cell]["summaries"][ref]["N_over_C"])
        band = c.get("skip_band")
        skip_ok = None if not band else band[0] <= win["skip"] <= band[1]
        acc[cell] = dict(accuracy=win["accuracy"], threshold=c["threshold"], passed=win["accuracy"] >= c["threshold"],
                         n=win["n"], n_over_c=win["N_over_C"], nc_ref=ref,
                         nc_ref_value=res[cell]["summaries"].get(ref, {}).get("N_over_C") if ref else None,
                         nc_passed=nc_ok, skip=win["skip"], skip_band=band, skip_passed=skip_ok, mode=c.get("mode"))
        for key in ("sub_em_blat", "must_beat_ci"):
            if c.get(key):
                comp = res[cell]["comparisons"].get(c[key], dict(error="missing"))
                subem[f"{cell}:{key}"] = dict(arm=c[key], requirement="diff >= 0" if key == "sub_em_blat"
                                              else "ci_lo > 0", **comp,
                                              passed=(comp.get("diff", -1) >= 0) if key == "sub_em_blat"
                                              else (comp.get("ci_lo", -1) > 0))
    gw = spec["dg_graphwalks_mean"]
    gw_vals = [acc[c]["accuracy"] for c in gw["cells"]]
    gw_mean = None if None in gw_vals else sum(gw_vals) / len(gw_vals)
    gw_ok = gw_mean is not None and gw_mean >= gw["threshold"]
    e2e, e2e_vals, e2e_rows = e2e_values(plan, spec)
    crit = {
        "1_kernel_tests_and_discovery_ge_1.4x": dict(
            kernel_tests=kt, discovery=gated, discovery_states_complete=proof_complete,
            passed=kt["passed"] and proof_complete
            and all(v["speedup"] >= spec["discovery_speedup_min"] for v in gated.values())),
        "2_attention_vs_dense_bounds_and_em2b": dict(
            states=speed, states_complete=speed_complete,
            passed=speed_complete and all(v["passed"] for v in speed.values()),
            ci_only_passed=speed_complete and all(v["ci_only_passed"] for v in speed.values()),
            em2b_target_met_all=speed_complete and all(v["em2b_target_met"] for v in speed.values())),
        "3_accuracy_nc_skip": dict(
            cells=acc, dg_graphwalks_mean=dict(value=gw_mean, threshold=gw["threshold"], passed=gw_ok),
            passed=all(v["passed"] and v["nc_passed"] is not False and v["skip_passed"] is not False
                       for v in acc.values()) and gw_ok),
        "4_same_discovery_fp8_lse_sub_em": dict(
            comparisons=subem, passed=len(subem) == 5 and all(v["passed"] for v in subem.values())),
        "5_e2e_vs_dense_and_em2b": dict(
            values=e2e_vals, passed=bool(e2e_vals) and all(v["passed"] for v in e2e_vals.values())),
    }
    out = dict(verdict="GO" if all(v["passed"] for v in crit.values()) else "NO-GO",
               failed_criteria=[k for k, v in crit.items() if not v["passed"]], criteria=crit,
               transparent=dict(kernel_proof_all_states=proof,
                                non_primary_latency_states={k: s["amortized"]["winner"]["vs_dense"]["ratio"]
                                                            for k, (s, _) in states.items() if k not in speed}))
    return out, pareto_rows, batched_rows + e2e_rows, e2e


def head_to_head(res, spec=SPEC):
    out = {}
    for cell, r in res.items():
        if "winner" not in r["summaries"]:
            out[cell] = dict(error=r.get("error"))
            continue
        row = {}
        for name in spec["head_to_head"] + [n for n in r["comparisons"] if n.startswith(("subem", "g111_f1_lse"))]:
            comp = r["comparisons"].get(name)
            if comp is None:
                continue
            row[name] = dict(reference_accuracy=r["summaries"][name]["accuracy"],
                             winner_accuracy=r["summaries"]["winner"]["accuracy"], **comp)
        out[cell] = row
    return out


def freeze(args):
    from experiments import gate1_11b_common as b
    out = b.S1
    out.mkdir(parents=True, exist_ok=True)
    path = out / SPEC_NAME
    with path.open("x") as f:
        json.dump(SPEC, f, indent=1, sort_keys=True)
        f.write("\n")
    print(path, b.sha(path))


def check(args):
    plan, problems = build_plan()
    print(json.dumps(dict(problems=problems, winners={c["cell"]: c["winner"] for c in plan["cells"]}), indent=1))
    for d in plan["pareto"] + [plan["e2e"]]:
        print(d, sorted(p.name for p in (REPO / d).glob("*.json")) if (REPO / d).exists() else "missing")


def g111_validation_plan():
    """CPU validation only: the Gate 1.11 frozen f1_amax leaves, kernel tests, latency and E2E in place of the
    Gate 1.11B ones (the published Gate 1.11 accuracy / CI / latency numbers must be reproduced)."""
    g = json.loads((REPO / G111 / "stage3_full_verify/attempt001/report_plan.json").read_text())
    winners = {c["cell"]: c["winner"] for c in g["cells"]}
    plan, problems = build_plan(winner_override=winners)
    s1 = f"{G111}/stage1_allrow_fp8/attempt001"
    plan.update(kernel_tests=f"{s1}/kernel_tests_junit.xml", kernel_tests_text=f"{s1}/kernel_tests.txt",
                pareto=g["pareto"], e2e=g["e2e"], validation="Gate 1.11 f1_amax leaves (pipeline check only)")
    return plan, problems


def final(args):
    from experiments import gate1_11b_common as b
    from experiments.gate1_11_report import sota_rows
    spec_path = b.S1 / SPEC_NAME
    if args.validate_g111:
        plan, problems = g111_validation_plan()
    else:
        frozen = json.loads(spec_path.read_text())
        if frozen != json.loads(json.dumps(SPEC)):
            raise SystemExit("frozen_verification_spec.json differs from the module SPEC")
        plan, problems = build_plan()
    out = Path(args.out).resolve() if args.out else b.FINAL
    out.mkdir(parents=True, exist_ok=True)
    spec_sha = b.sha(spec_path) if spec_path.exists() else None
    plan.update(frozen_spec=f"{S1_REL}/{SPEC_NAME}", frozen_spec_sha256=spec_sha, resolution_problems=problems)
    b_plan = out / "report_plan.json"
    with b_plan.open("x") as f:
        json.dump(plan, f, indent=1)
        f.write("\n")
    res = cells(plan)
    sota = sota_rows()
    h2h = head_to_head(res)
    from experiments.gate1_11_common import write
    write(out / "paired_comparisons.json", dict(
        cells=res, head_to_head=h2h, plan=_rel(b_plan), plan_sha256=b.sha(b_plan), sota_references=sota,
        bootstrap="10000-draw paired stratified (RULER strata = task; others one stratum), seed 1729; diff = "
                  "f1_lse - reference accuracy (points); nc_ratio = f1_lse N/C / reference N/C"))
    matrix = []
    for cell, r in res.items():
        for name, sm in r["summaries"].items():
            src = r["sources"].get(name, {})
            comp = r["comparisons"].get(name, {})
            matrix.append(dict(cell=cell, arm=name, source=src.get("group") or src.get("kind"),
                               mode=src.get("mode", ""), n=sm["n"], accuracy=round(sm["accuracy"], 4),
                               skip=round(sm["skip"], 6), local_skip=round(src["local_skip"], 6)
                               if "local_skip" in src else "", overall_skip=round(src["overall_skip"], 6)
                               if "overall_skip" in src else "", N=round(sm["N"], 4), C=round(sm["C"], 4),
                               N_over_C=round(sm["N_over_C"], 4), T=round(sm["T"], 2),
                               S=round(sm["S"], 4) if "S" in sm else "",
                               S_over_N=round(sm["S_over_N"], 5) if "S_over_N" in sm else "",
                               W=round(sm["W"], 4) if "W" in sm else "", clean_timing=sm["clean_timing"],
                               winner_minus_arm=round(comp["diff"], 3) if "diff" in comp else "",
                               ci_lo=round(comp["ci_lo"], 3) if "ci_lo" in comp else "",
                               ci_hi=round(comp["ci_hi"], 3) if "ci_hi" in comp else "",
                               dir=src.get("dir", src.get("marker", ""))))
    _csv(out / "stage3_matrix.csv", matrix)
    table = []
    for cell, r in res.items():
        if "winner" not in r["summaries"]:
            continue
        win = r["summaries"]["winner"]
        for name, sm in r["summaries"].items():
            table.append(dict(cell=cell, method=name, accuracy=round(sm["accuracy"], 3), skip=round(sm["skip"], 4),
                              N_over_C=round(sm["N_over_C"], 3),
                              source=r["sources"].get(name, {}).get("group", "archive")))
        for ref in sota.get(cell, []):
            table.append(dict(cell=cell, method=ref["method"], accuracy=round(ref["accuracy"], 3),
                              skip=round(ref["skip"] / 100, 4), N_over_C=ref["N_over_C"], source=ref["source"],
                              winner_margin=round(win["accuracy"] - ref["accuracy"], 3)))
    _csv(out / "sota_table.csv", table)
    go, pareto_rows, batched_rows, _ = verdict(plan, res)
    _csv(out / "real_mask_latency_pareto.csv", pareto_rows)
    _csv(out / "batched_serving_probe.csv", batched_rows)
    hyg = hygiene(plan)
    write(out / "hygiene.json", hyg)
    go.update(hygiene_passed=hyg["passed"], plan=_rel(b_plan), plan_sha256=b.sha(b_plan),
              frozen_spec_sha256=spec_sha, resolution_problems=problems,
              validation=plan.get("validation"))
    write(out / "go_no_go.json", go)
    print(go["verdict"], json.dumps({k: v["passed"] for k, v in go["criteria"].items()}, indent=1),
          "hygiene", hyg["passed"], "problems", problems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("freeze", "check"):
        sub.add_parser(name)
    f = sub.add_parser("final")
    f.add_argument("--out", help="output directory (default final_report/attempt001)")
    f.add_argument("--validate-g111", action="store_true",
                   help="CPU pipeline check on the Gate 1.11 f1_amax leaves (write to a scratch --out)")
    args = parser.parse_args()
    dict(freeze=freeze, check=check, final=final)[args.cmd](args)


if __name__ == "__main__":
    main()
