"""Gate 1.12 tables and the mechanical D-043 GO / NO-GO verdict for the single unified L2-MR arm.

``python -m experiments.gate1_12_report freeze``
    Writes the pre-registered verification spec (``SPEC``: cells, thresholds, comparisons, criteria and their
    interpretation) to ``stage3_full_verify/attempt001/frozen_verification_spec.json`` before Stage 2 generation.
``python -m experiments.gate1_12_report check``
    Read-only: resolves every input leaf / latency state / E2E record the verdict needs and reports what is missing.
``python -m experiments.gate1_12_report final``
    Asserts the frozen spec is unchanged, then writes into ``final_report/attempt001/``: ``report_plan.json``,
    ``stage3_matrix.csv``, ``paired_comparisons.json`` (head-to-head vs dense / all-kept, EM@B, EM@2B, Sub-EM, Gate 1.9
    exact R1, Gate 1.11 f1_amax and Gate 1.11B f1_lse on every cell they exist for), ``sota_table.csv``,
    ``real_mask_latency_pareto.csv``, ``batched_serving_probe.csv`` and ``go_no_go.json``.

Leaves come from ``stage3_full_verify/attempt001/frozen_winner_spec.json`` (winner + controls, incl. labeled reuse of
the frozen arm's own Stage 2 leaves and of Gate 1.11B FP8-LSE Sub-EM leaves when the kernel and budget match). Items
come from the hash-frozen Gate 1.7 loaders (read-only); differences are winner minus reference with the 10,000-draw
paired stratified bootstrap (RULER strata = task; seed 1729). Archived SOTA rows come from
``gate1_11_report.sota_rows``.
"""
import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUDY_REL = "results/gate1_12_l2mr_lossless_20261208"
S1_REL = f"{STUDY_REL}/stage1_kernels/attempt001"
S3_REL = f"{STUDY_REL}/stage3_full_verify/attempt001"
S4_REL = f"{STUDY_REL}/stage4_latency_e2e/attempt001"
G111 = "results/gate1_11_finalize_fp8_allrow_20261207"
G111B = "results/gate1_11b_verify_f1_lse_20261208/stage1_verify_accuracy/attempt001"
G19 = "results/gate1_9_sublinear_rmass_20261206/stage3_full_verify/attempt001"
AMAX = "f1_2_fl-q_bos-1_disc-afp8_dm-amax"
LSE = "f1_2_fl-q_bos-1_disc-afp8_dm-lse"
SPEC_NAME = "frozen_verification_spec.json"
SOTA5 = ("SparseD", "MAGE", "RISA-plan", "Step-dLLM", "BLASST-CTI")

SPEC = {
    "gate": "1.12", "decision": "D-043",
    "winner": "the single arm in frozen_winner_spec.json (written by gate1_12_screen freeze before Stage 3)",
    "kernel_sha256_frozen_g111": "e4fdf1e8e2c10324f4066791a68ccf9e01fb495ac0ff12f1ff768e30b5f2e668",
    "cells": [
        dict(cell="llada/ruler32k/90", group=2, threshold=89.5, kind="ruler",
             refs={}, archive=["allkept_fa4", "exact_mass_b", "exact_mass_2b", "bvsa_fulld"]),
        dict(cell="llada/ruler32k/95", group=2, threshold=89.0, kind="ruler", nc_ref="allkept_fa4",
             sub_em_blat="subem_blat",
             refs={"g111b_f1_lse": f"{G111B}/llada_ruler32k_95/{LSE}",
                   "g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_ruler32k_95/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/llada_ruler32k_95/r1_2_bos-1"},
             archive=["allkept_fa4", "exact_mass_b", "exact_mass_2b", "bvsa_fulld"]),
        dict(cell="llada/ruler4k/95", group=2, threshold=79.5, kind="ruler", must_beat_ci="subem_b",
             refs={"g111b_f1_lse": f"{G111B}/llada_ruler4k_95/{LSE}",
                   "g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_ruler4k_95/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/llada_ruler4k_95/r1_2_bos-1"},
             archive=["allkept_fa4", "exact_mass_b", "exact_mass_2b", "uniform_jdtc", "bvsa_fulld"]),
        dict(cell="llada/humaneval/35", group=2, threshold=82.5, kind="humaneval", refs={},
             archive=["allkept_fa4", "native_dense", "blasst_cti"]),
        dict(cell="llada/humaneval/50", group=2, threshold=79.5, kind="humaneval", nc_ref="allkept_fa4",
             skip_band=[0.44, 0.53], must_beat_ci="subem_b", beat_sota=list(SOTA5),
             refs={"g111b_f1_lse": f"{G111B}/llada_humaneval_50/{LSE}",
                   "g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_humaneval_50/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/llada_humaneval_50/r1_2_bos-1"},
             archive=["allkept_fa4", "native_dense", "exact_mass_b", "exact_mass_2b", "blasst_cti", "bvsa_fulld"]),
        dict(cell="dg/humaneval/50", group=2, threshold=94.5, kind="dg_humaneval",
             refs={"g111b_f1_lse": f"{G111B}/dg_humaneval_50/{LSE}",
                   "g111_f1_amax": f"{G111}/stage3_full_verify/attempt001/dg_humaneval_50/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/dg_humaneval_50/r1_2_bos-1"},
             archive=["dense_full", "allkept_fa4", "exact_mass_2b", "bvsa_fulld"]),
        dict(cell="dg/graphwalks45k/256", group=2, threshold=44.0, kind="graphwalks",
             refs={"g111b_f1_lse": f"{G111B}/dg_graphwalks45k_256/{LSE}",
                   "g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_dg_gw45k_256_f1/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/dg_graphwalks45k_256/r1_2_bos-1"},
             archive=["dense_full", "allkept_fa4", "exact_mass_b", "exact_mass_2b", "bvsa_fulld"]),
        dict(cell="llada/ruler32k/97", group=3, threshold=87.5, kind="ruler",
             refs={"g111b_f1_lse": f"{G111B}/llada_ruler32k_97/{LSE}",
                   "g111_f1_amax": f"{G111}/stage3_full_verify/attempt001/llada_ruler32k_97/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/llada_ruler32k_97/r1_2_bos-1"},
             archive=["allkept_fa4", "exact_mass_b", "exact_mass_2b", "bvsa_fulld"]),
        dict(cell="llada/ruler4k/97", group=3, threshold=71.5, kind="ruler", must_beat_ci="subem_b",
             refs={"g111b_f1_lse": f"{G111B}/llada_ruler4k_97/{LSE}",
                   "g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_ruler4k_97/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/llada_ruler4k_97/r1_2_bos-1"},
             archive=["allkept_fa4", "exact_mass_b", "exact_mass_2b", "uniform_jdtc", "bvsa_fulld"]),
        dict(cell="dg/graphwalks45k/64", group=3, threshold=42.0, kind="graphwalks", sub_em_blat="subem_blat",
             refs={"g111b_f1_lse": f"{G111B}/dg_graphwalks45k_64/{LSE}",
                   "g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_dg_gw45k_64/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/dg_graphwalks45k_64/r1_2_bos-1"},
             archive=["dense_full", "allkept_fa4", "exact_mass_b", "exact_mass_2b", "uniform_jdtc", "bvsa_fulld"]),
    ],
    "kernel_tests": dict(files=["tests/test_gate1_12_kernels.py", "tests/test_gate1_12_policy.py"], min_cuda=80,
                         required_tests=["test_cuda_gate112_zero_recompile_unseen_lengths",
                                         "test_cuda_llada_refresh_chain_one_graph",
                                         "test_cuda_dg_refresh_chain_one_graph"]),
    "discovery_speedup_min": 1.4,
    "discovery_states": {"llada_32k": [1, 4, 8], "llada_128k": [1, 4, 8], "dg_45k": [1], "dg_128k": [1]},
    "latency_primary": ["llada_ruler32k_95_b4", "llada_ruler32k_95_b8", "llada_128k_95_b4", "llada_128k_95_b8",
                        "dg_gw45k_256_b1", "dg_gw45k_64_b1", "dg_128k_stress_b1"],
    "latency_em2b_target": 0.88,
    "e2e": {"95": {"8x65536": 1.15, "4x131072": 1.25}, "90": {"8x65536": 1.0, "4x131072": 1.0}},
    "selector_overhead_max": 1.05,
    "interpretation": [
        "Group 1: one frozen arm (same name) produced every Stage 3 winner leaf on both models; the arm records "
        "epsilon_used = False and query_subsampling = False; every collected Gate 1.12 kernel / policy test passes "
        "(>= 80 CUDA tests incl. the 5-unseen-length zero-recompile test and the one-graph LLaDA / DG refresh "
        "chains); hygiene.json reports 0 timed captures / compiles; the winner's own discovery is >= 1.4x faster "
        "than exact BF16 discovery on LLaDA 32K / 128K at B = 1, 4, 8 and DG 45K / 128K. The Stage 1 selector "
        "overhead (select_l2mr <= 1.05x select_floored_r1) is reported, not gating.",
        "Group 2/3: thresholds on the point accuracy; N/C <= 1.05x all-kept FA4 (32K-95, HumanEval-50); HumanEval-50 "
        "skip in [0.44, 0.53]; 'beats all 5 external SOTAs' = accuracy strictly above each of SparseD, MAGE, "
        "RISA-plan, Step-dLLM, BLASST-CTI rows of gate1_11_report.sota_rows; Sub-EM@B: paired CI lo > 0; "
        "Sub-EM@B_lat: paired diff >= 0. RULER4K cells are screen-mode leaves (no clean timing).",
        "Group 4: on every primary state (LLaDA 32K-95 / 128K-95 at B = 4, 8; DG 45K own-mask states B = 256 and "
        "B = 64; DG 128K stress) the amortized winner / dense ratio has CI hi < 1 AND the winner / canonical EM@2B "
        "ratio has CI hi < 1; 0.88x EM@2B is a reported target.",
        "Group 5: E2E speedup = median dense step / median amortized method step; at 95 % skip >= 1.15x (8x64K) and "
        ">= 1.25x (4x128K) with dense-ratio CI hi < 1 and method / EM@2B CI hi < 1; at 90 % skip > 1.0x with "
        "dense-ratio CI hi < 1 at both configs.",
        "Sub-EM@B_lat = b_lat.subem of the frozen arm's own-mask B = 1 latency state (fallback: smallest grid budget, "
        "labeled). Gate 1.11B FP8-LSE Sub-EM leaves are reused only for an lse / afp8 winner with matching B_lat.",
    ],
}


def _rel(path):
    p = Path(path).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def _complete(path):
    try:
        return json.loads((REPO / path / "final_complete.json").read_text()).get("status") == "complete"
    except (OSError, ValueError):
        return False


def leaf_name(arm):
    return arm.replace(":", "_").replace("=", "-")


def _blat(cell):
    p = REPO / S3_REL / f"blat_{cell.replace('/', '_')}.json"
    return json.loads(p.read_text()) if p.exists() else None


def build_plan(spec=SPEC):
    problems = []
    fws = REPO / S3_REL / "frozen_winner_spec.json"
    if not fws.exists():
        return dict(cells=[], problems=["missing frozen_winner_spec.json"]), ["missing frozen_winner_spec.json"]
    frozen = json.loads(fws.read_text())
    arm = frozen["winner"]
    by_cell = {c["cell"]: c for c in frozen["stage3_cells"]}
    ctrls = {}
    for c in frozen["controls"]:
        ctrls.setdefault(c["cell"], []).append(c)
    cells = []
    for c in spec["cells"]:
        cell = dict(c, refs=dict(c["refs"]))
        st = by_cell[c["cell"]]
        winner = st.get("reuse") or f"{st['out']}/{leaf_name(arm)}"
        cell.update(winner=winner, winner_reused=bool(st.get("reuse")), mode=st["mode"])
        if not _complete(winner):
            problems.append(f"{c['cell']}: winner incomplete: {winner}")
        for ctl in ctrls.get(c["cell"], []):
            if ctl["name"] == "subem_b":
                path = ctl.get("reuse") or f"{ctl['out']}/{leaf_name(ctl['arm'])}"
            else:
                b = _blat(c["cell"])
                if b is None:
                    problems.append(f"{c['cell']}: missing B_lat record")
                    continue
                if ctl.get("reuse_if_b_lat") is not None and b["n"] == ctl["reuse_if_b_lat"] \
                        and not b["fallback_min_grid"]:
                    path = ctl["reuse_candidate"]
                else:
                    path = f"{ctl['out']}/{leaf_name(ctl['arm'].replace('<b_lat>', str(b['n'])))}"
            if _complete(path):
                cell["refs"][ctl["name"]] = path
            elif not ctl.get("optional"):
                problems.append(f"{c['cell']}: control {ctl['name']} incomplete: {path}")
        for name, path in list(cell["refs"].items()):
            if not _complete(path):
                problems.append(f"{c['cell']}: ref {name} incomplete: {path}")
                cell["refs"].pop(name)
        cells.append(cell)
    plan = dict(winner_arm=arm, frozen_winner_spec=_rel(fws), cells=cells,
                kernel_tests=f"{S1_REL}/kernel_tests_junit.xml", kernel_tests_text=f"{S1_REL}/kernel_tests.txt",
                pareto=[f"{S4_REL}/latency_llada", f"{S4_REL}/latency_dg"],
                e2e={"95": f"{S4_REL}/batched_e2e_95", "90": f"{S4_REL}/batched_e2e_90"})
    return plan, problems


def load(kind, directory):
    from experiments import gate1_7_report as r17
    return r17.load(kind, REPO / directory)


def cells(plan):
    from experiments import gate1_7_analysis as a17
    from experiments import gate1_7_report as r17
    from experiments.gate1_12_common import sha
    out = {}
    for c in plan["cells"]:
        try:
            arms, sources = {"winner": load(c["kind"], c["winner"])}, {}
        except Exception as exc:
            out[c["cell"]] = dict(kind=c["kind"], summaries={}, comparisons={}, sources={},
                                  error=f"winner {c['winner']}: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        sources["winner"] = dict(dir=c["winner"], group="gate112", mode=c["mode"], reused=c["winner_reused"],
                                 final_complete_sha256=sha(REPO / c["winner"] / "final_complete.json"),
                                 **r17.tile_scope(REPO / c["winner"], c["kind"]))
        for name, d in c["refs"].items():
            try:
                arms[name] = load(c["kind"], d)
            except Exception as exc:
                sources[name] = dict(dir=d, error=f"{type(exc).__name__}: {str(exc)[:200]}")
                continue
            sources[name] = dict(dir=d, group="gate112" if d.startswith(STUDY_REL) else "prior",
                                 final_complete_sha256=sha(REPO / d / "final_complete.json"),
                                 **r17.tile_scope(REPO / d, c["kind"]))
        for ref in c.get("archive", ()):
            try:
                arms[ref], sources[ref] = a17.load_archive(f"{c['cell']}/{ref}")
            except Exception as exc:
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
    # The TRITON_INTERPRET kernel-body tests skip on the GPU run by design; they count only if the separate CPU
    # interpreter run (``kernel_tests_interpreter_junit.xml`` next to ``junit``) passed every one of them.
    interp_pass = set()
    ipath = path.with_name("kernel_tests_interpreter_junit.xml")
    if ipath.exists():
        for tc in ET.parse(ipath).iter("testcase"):
            if all(tc.find(tag) is None for tag in ("failure", "error", "skipped")):
                interp_pass.add(tc.get("name"))
    for c in cases:
        if c["status"] == "skipped" and c["name"].startswith("test_interpreter_") and c["name"] in interp_pass:
            c["status"] = "passed"
            c["via"] = "cpu_interpreter_junit"
    passed = sum(c["status"] == "passed" for c in cases)
    cuda = sum(c["name"].startswith("test_cuda") for c in cases)
    cuda_passed = sum(c["name"].startswith("test_cuda") and c["status"] == "passed" for c in cases)
    required = {name: any(c["name"].split("[")[0] == name and c["status"] == "passed" for c in cases)
                for name in spec["kernel_tests"]["required_tests"]}
    tail = (REPO / text).read_text().strip().splitlines()[-1] if (REPO / text).exists() else ""
    return dict(total=len(cases), passed_tests=passed, cuda_tests=cuda, cuda_passed=cuda_passed, required=required,
                interpreter_tests_passed_on_cpu=sum(c.get("via") == "cpu_interpreter_junit" for c in cases),
                failed=[c["name"] for c in cases if c["status"] != "passed"],
                summary_line=tail, passed=len(cases) > 0 and passed == len(cases)
                and cuda_passed >= spec["kernel_tests"]["min_cuda"] and all(required.values()))


def _csv(path, rows):
    with path.open("x", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)


def latency(plan, spec=SPEC):
    states, rows = {}, []
    for d in plan["pareto"]:
        for f in sorted((REPO / d).glob("state_*.json")):
            s = json.loads(f.read_text())
            key = f"{s['state']}_b{s['batch']}"
            states[key] = (s, _rel(f))
            for arm, a in s["amortized"].items():
                rows.append(dict(state=s["state"], model=s["model"], batch=s["batch"], length=s["length"],
                                 budget=s["budget"], arm=arm, held_us=a["held_us"], refresh_us=a["refresh_us"],
                                 f=a["f"], commit_us_per_call=a.get("commit_us_per_call", 0.),
                                 amortized_us=a["amortized_us"], vs_dense=a["vs_dense"]["ratio"],
                                 ci_lo=a["vs_dense"]["ci_lo"], ci_hi=a["vs_dense"]["ci_hi"],
                                 dense_us=s["phase2_us"]["dense"], b_lat=json.dumps(s["b_lat"]), source=_rel(f)))
    proof, speed, selector = {}, {}, {}
    for key, (s, src) in states.items():
        tag = None
        if s["model"] == "llada" and s["length"] >= 32000:
            tag = f"llada_{'128k' if s['length'] >= 100000 else '32k'}"
        elif s["model"] == "dg" and s["length"] >= 45000:
            tag = f"dg_{'128k' if s['length'] >= 100000 else '45k'}"
        proof[key] = dict(model=s["model"], length=s["length"], batch=s["batch"], tag=tag,
                          exact_us=s["phase2_us"]["disc_exact"], win_us=s["phase2_us"]["disc_win"],
                          speedup=s["discovery_speedup_vs_exact"]["win"], gated=tag is not None
                          and s["batch"] in spec["discovery_states"].get(tag, []), source=src)
        selector[key] = s.get("selector_bench")
        if key in spec["latency_primary"]:
            w = s["amortized"]["winner"]
            r_em = s.get("winner_vs_em2b_ratio") or {}
            speed[key] = dict(vs_dense=w["vs_dense"]["ratio"], vs_dense_ci=[w["vs_dense"]["ci_lo"],
                                                                            w["vs_dense"]["ci_hi"]],
                              vs_em2b=r_em.get("ratio"), vs_em2b_ci=[r_em.get("ci_lo"), r_em.get("ci_hi")],
                              em2b_target=spec["latency_em2b_target"],
                              em2b_target_met=(r_em.get("ratio") or 2) <= spec["latency_em2b_target"],
                              b_lat=s["b_lat"], passed=w["vs_dense"]["ci_hi"] < 1 and (r_em.get("ci_hi") or 2) < 1,
                              source=src)
    return states, proof, speed, selector, rows


def hygiene(plan):
    totals, leaves = {}, {}
    for c in plan["cells"]:
        d = REPO / c["winner"]
        recs = []
        if c["kind"] == "humaneval" and (d / "records.jsonl").exists():
            recs = [json.loads(x) for x in (d / "records.jsonl").read_text().splitlines()]
        elif c["kind"] == "ruler" and (d / "clean.jsonl").exists():
            recs = [json.loads(x) for x in (d / "clean.jsonl").read_text().splitlines()]
        elif c["kind"] in ("graphwalks", "dg_humaneval"):
            recs = [json.loads(f.read_text()) for f in sorted(d.glob("*_clean.json"))]
        t = dict(records=len(recs), timed=0, inside=0)
        for r in recs:
            t["timed"] += sum(int(v) for v in (r.get("timed_compile_capture") or {}).values())
            t["inside"] += int(r.get("captures_inside", 0)) + int(r.get("compiles_inside", 0))
        leaves[c["cell"]] = dict(t, mode=c["mode"], dir=c["winner"])
    for d in plan["pareto"]:
        for f in sorted((REPO / d).glob("receipt_*.json")):
            r = json.loads(f.read_text())
            totals[_rel(f)] = dict(timed_captures=r.get("timed_captures"), timed_compiles=r.get("timed_compiles"))
    for d in plan["e2e"].values():
        e2e = REPO / d / "batched_e2e_verify.json"
        if e2e.exists():
            r = json.loads(e2e.read_text())
            totals[_rel(e2e)] = dict(timed_captures=r.get("timed_captures"), timed_compiles=r.get("timed_compiles"))
    full_ok = all(v["timed"] == 0 and v["inside"] == 0 and (v["records"] > 0 or v["mode"] == "screen")
                  for v in leaves.values()) and len(leaves) == len(SPEC["cells"])
    other_ok = all(v["timed_captures"] == 0 and v["timed_compiles"] == 0 for v in totals.values())
    return dict(clean_leaves=leaves, timing_receipts=totals, passed=full_ok and other_ok and len(totals) >= 4)


def e2e_values(plan, spec=SPEC):
    vals, rows, records = {}, [], {}
    for skip, d in plan["e2e"].items():
        path = REPO / d / "batched_e2e_verify.json"
        if not path.exists():
            for cfg in spec["e2e"][skip]:
                vals[f"{skip}:{cfg}"] = dict(status="missing", passed=False)
            continue
        e2e = json.loads(path.read_text())
        records[skip] = _rel(path)
        for cfg, r in e2e["configs"].items():
            if r.get("status") != "complete":
                continue
            for arm in ("dense", "method_amortized", "em2b_amortized"):
                rows.append(dict(state=f"e2e_{skip}_{cfg}", model="llada_e2e", skip=skip, batch=r["batch"],
                                 length=r["length"], budget=r["budget"], arm=arm, f=e2e["f"],
                                 amortized_us=r["step_ms"][arm] * 1e3,
                                 vs_dense=r["step_ms"][arm] / r["step_ms"]["dense"],
                                 dense_us=r["step_ms"]["dense"] * 1e3,
                                 method_vs_em2b=r["method_vs_em2b_step"]["ratio"] if arm == "method_amortized" else "",
                                 source=_rel(path)))
        for cfg, bar in spec["e2e"][skip].items():
            r = e2e["configs"].get(cfg, {})
            if r.get("status") != "complete":
                vals[f"{skip}:{cfg}"] = dict(status=r.get("status", "missing"), passed=False)
                continue
            sp = r["speedup_vs_dense"]["method"]
            dense_ok = r["ratio_vs_dense"]["method"]["ci_hi"] < 1
            em_ok = r["method_vs_em2b_step"]["ci_hi"] < 1
            ok = (sp >= bar and dense_ok and em_ok) if skip == "95" else (sp > bar and dense_ok)
            vals[f"{skip}:{cfg}"] = dict(speedup_vs_dense=sp, bar=bar, ratio_vs_dense=r["ratio_vs_dense"]["method"],
                                         em2b_speedup_vs_dense=r["speedup_vs_dense"]["em2b"],
                                         method_vs_em2b=r["method_vs_em2b_step"], passed=ok)
    return vals, rows, records


def verdict(plan, res, hyg, spec=SPEC):
    kt = kernel_tests(plan["kernel_tests"], plan["kernel_tests_text"], spec)
    states, proof, speed, selector, pareto_rows = latency(plan, spec)
    gated = {k: v for k, v in proof.items() if v["gated"]}
    have = {}
    for v in gated.values():
        have.setdefault(v["tag"], set()).add(v["batch"])
    proof_complete = all(set(b) <= have.get(t, set()) for t, b in spec["discovery_states"].items())
    fws = json.loads((REPO / plan["frozen_winner_spec"]).read_text())
    arm = fws["arm"]
    binding_arms = set()
    for c in plan["cells"]:
        d = REPO / c["winner"]
        name = None
        if (d / "binding.json").exists():
            name = json.loads((d / "binding.json").read_text())["arm"]["name"]
        else:
            proto = d.parent / f"{d.name}.json"
            if proto.exists():
                p = json.loads(proto.read_text())
                name = (p.get("arm") or {}).get("name") if isinstance(p.get("arm"), dict) else p.get("arm")
        binding_arms.add(name or Path(c["winner"]).name)
    unified = len(binding_arms) == 1 and fws["unified"] and not arm.get("epsilon_used") \
        and arm.get("query_subsampling") is False
    sel_ok = all(v is not None and v["ratio"] <= spec["selector_overhead_max"] for v in selector.values()) \
        if selector else False
    acc, comps = {}, {}
    for c in plan["cells"]:
        cell = c["cell"]
        r = res[cell]
        if "winner" not in r["summaries"]:
            acc[cell] = dict(accuracy=None, threshold=c["threshold"], group=c["group"], passed=False,
                             error=r.get("error"))
            continue
        win = r["summaries"]["winner"]
        checks = dict(threshold=win["accuracy"] >= c["threshold"])
        if c.get("nc_ref"):
            ref = r["summaries"].get(c["nc_ref"])
            checks["nc"] = ref is not None and win["N_over_C"] <= 1.05 * ref["N_over_C"]
        if c.get("skip_band"):
            checks["skip_band"] = c["skip_band"][0] <= win["skip"] <= c["skip_band"][1]
        if c.get("must_beat_ci"):
            comp = r["comparisons"].get(c["must_beat_ci"], dict(error="missing"))
            checks["subem_b_ci_lo_gt_0"] = comp.get("ci_lo", -1) > 0
            comps[f"{cell}:subem_b"] = dict(requirement="ci_lo > 0", **comp, passed=checks["subem_b_ci_lo_gt_0"])
        if c.get("sub_em_blat"):
            comp = r["comparisons"].get(c["sub_em_blat"], dict(error="missing"))
            checks["subem_blat_diff_ge_0"] = comp.get("diff", -1) >= 0
            comps[f"{cell}:subem_blat"] = dict(requirement="diff >= 0", **comp, passed=checks["subem_blat_diff_ge_0"])
        if c.get("beat_sota"):
            from experiments.gate1_11_report import sota_rows
            rows = [x for x in sota_rows().get(cell, []) if x["method"] in c["beat_sota"]]
            found = {x["method"] for x in rows}
            checks["beats_5_sota"] = found == set(c["beat_sota"]) and all(win["accuracy"] > x["accuracy"] for x in rows)
            comps[f"{cell}:sota"] = dict(rows={x["method"]: x["accuracy"] for x in rows}, winner=win["accuracy"],
                                         passed=checks["beats_5_sota"])
        acc[cell] = dict(accuracy=win["accuracy"], threshold=c["threshold"], group=c["group"], n=win["n"],
                         n_over_c=win["N_over_C"], skip=win["skip"], mode=c["mode"], reused=c["winner_reused"],
                         checks=checks, passed=all(checks.values()))
    e2e_vals, e2e_rows, e2e_records = e2e_values(plan, spec)
    speed_complete = set(spec["latency_primary"]) == set(speed)
    crit = {
        "1_unified_clean_kernels_discovery": dict(
            unified=unified, winner_leaf_arms=sorted(map(str, binding_arms)), kernel_tests=kt,
            hygiene_passed=hyg["passed"], discovery=gated, discovery_states_complete=proof_complete,
            selector_overhead=dict(states=selector, max=spec["selector_overhead_max"], all_within=sel_ok,
                                   gating=False),
            passed=unified and kt["passed"] and hyg["passed"] and proof_complete
            and all(v["speedup"] >= spec["discovery_speedup_min"] for v in gated.values())),
        "2_lossless_headline_accuracy": dict(
            cells={k: v for k, v in acc.items() if v["group"] == 2},
            passed=all(v["passed"] for v in acc.values() if v["group"] == 2)),
        "3_extreme_sparsity": dict(
            cells={k: v for k, v in acc.items() if v["group"] == 3},
            passed=all(v["passed"] for v in acc.values() if v["group"] == 3)),
        "4_attention_vs_dense_and_em2b": dict(
            states=speed, states_complete=speed_complete,
            em2b_target_met_all=speed_complete and all(v["em2b_target_met"] for v in speed.values()),
            passed=speed_complete and all(v["passed"] for v in speed.values())),
        "5_batched_e2e": dict(values=e2e_vals, records=e2e_records,
                              passed=bool(e2e_vals) and all(v["passed"] for v in e2e_vals.values())),
    }
    out = dict(verdict="GO" if all(v["passed"] for v in crit.values()) else "NO-GO",
               failed_criteria=[k for k, v in crit.items() if not v["passed"]], criteria=crit,
               comparisons=comps, winner=plan["winner_arm"],
               transparent=dict(discovery_all_states=proof,
                                non_primary_latency={k: dict(vs_dense=s["amortized"]["winner"]["vs_dense"]["ratio"],
                                                             vs_em2b=(s.get("winner_vs_em2b_ratio") or {}).get("ratio"))
                                                     for k, (s, _) in states.items() if k not in speed}))
    return out, pareto_rows, [r for r in pareto_rows if r["batch"] > 1] + e2e_rows


def head_to_head(res):
    out = {}
    for cell, r in res.items():
        if "winner" not in r["summaries"]:
            out[cell] = dict(error=r.get("error"))
            continue
        out[cell] = {name: dict(reference_accuracy=r["summaries"][name]["accuracy"],
                                winner_accuracy=r["summaries"]["winner"]["accuracy"], **comp)
                     for name, comp in r["comparisons"].items() if name in r["summaries"]}
    return out


def freeze(args):
    from experiments import gate1_12_common as g12
    g12.S3.mkdir(parents=True, exist_ok=True)
    path = g12.S3 / SPEC_NAME
    with path.open("x") as f:
        json.dump(SPEC, f, indent=1, sort_keys=True)
        f.write("\n")
    print(path, g12.sha(path))


def check(args):
    plan, problems = build_plan()
    print(json.dumps(dict(problems=problems, winners={c["cell"]: c.get("winner") for c in plan["cells"]}), indent=1))


def final(args):
    from experiments import gate1_12_common as g12
    from experiments.gate1_11_common import write
    from experiments.gate1_11_report import sota_rows
    spec_path = g12.S3 / SPEC_NAME
    frozen = json.loads(spec_path.read_text())
    if frozen != json.loads(json.dumps(SPEC)):
        raise SystemExit("frozen_verification_spec.json differs from the module SPEC")
    plan, problems = build_plan()
    out = Path(args.out).resolve() if args.out else g12.FINAL
    out.mkdir(parents=True, exist_ok=True)
    plan.update(frozen_spec=f"{S3_REL}/{SPEC_NAME}", frozen_spec_sha256=g12.sha(spec_path),
                resolution_problems=problems)
    b_plan = out / "report_plan.json"
    with b_plan.open("x") as f:
        json.dump(plan, f, indent=1)
        f.write("\n")
    res = cells(plan)
    sota = sota_rows()
    write(out / "paired_comparisons.json", dict(
        cells=res, head_to_head=head_to_head(res), plan=_rel(b_plan), plan_sha256=g12.sha(b_plan),
        sota_references=sota, winner=plan["winner_arm"],
        bootstrap="10000-draw paired stratified (RULER strata = task; others one stratum), seed 1729; diff = "
                  "winner - reference accuracy (points)"))
    matrix = []
    for cell, r in res.items():
        for name, sm in r["summaries"].items():
            src = r["sources"].get(name, {})
            comp = r["comparisons"].get(name, {})
            matrix.append(dict(cell=cell, arm=name, source=src.get("group") or src.get("kind"),
                               mode=src.get("mode", ""), reused=src.get("reused", ""), n=sm["n"],
                               accuracy=round(sm["accuracy"], 4), skip=round(sm["skip"], 6),
                               local_skip=round(src["local_skip"], 6) if "local_skip" in src else "",
                               overall_skip=round(src["overall_skip"], 6) if "overall_skip" in src else "",
                               N=round(sm["N"], 4), C=round(sm["C"], 4), N_over_C=round(sm["N_over_C"], 4),
                               T=round(sm["T"], 2), S=round(sm["S"], 4) if "S" in sm else "",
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
    hyg = json.loads((out / "hygiene.json").read_text()) if (out / "hygiene.json").exists() else None
    if hyg is None:
        hyg = hygiene(plan)
        write(out / "hygiene.json", hyg)
    go, pareto_rows, batched_rows = verdict(plan, res, hyg)
    _csv(out / "real_mask_latency_pareto.csv", pareto_rows)
    _csv(out / "batched_serving_probe.csv", batched_rows)
    fws_doc = json.loads((REPO / plan["frozen_winner_spec"]).read_text()) if plan.get("frozen_winner_spec") else {}
    go.update(plan=_rel(b_plan), plan_sha256=g12.sha(b_plan), frozen_spec_sha256=g12.sha(spec_path),
              resolution_problems=problems,
              stage2_route_informational=dict(               # not a criterion: how the frozen arm was chosen
                  route=fws_doc.get("route"), winner=fws_doc.get("winner"),
                  stage2_results={a: {w: round(v["accuracy"], 3) for w, v in r.items()}
                                  for a, r in fws_doc.get("stage2_results", {}).items()}))
    write(out / "go_no_go.json", go)
    print(go["verdict"], json.dumps({k: v["passed"] for k, v in go["criteria"].items()}, indent=1),
          "problems", problems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("freeze", "check"):
        sub.add_parser(name)
    f = sub.add_parser("final")
    f.add_argument("--out", help="output directory (default final_report/attempt001)")
    args = parser.parse_args()
    dict(freeze=freeze, check=check, final=final)[args.cmd](args)


if __name__ == "__main__":
    main()
