"""Gate 1.13 tables and the mechanical D-045 GO / NO-GO verdict for the single unified first-principles arm.

``python -m experiments.gate1_13_report freeze``
    Writes the pre-registered verification spec (``SPEC``: cells, thresholds, comparisons, criteria and their
    interpretation) to ``stage3_full_verify/attempt001/frozen_verification_spec.json`` before Stage 2 generation.
``python -m experiments.gate1_13_report check``
    Read-only: resolves every input leaf / latency state / E2E record the verdict needs and reports what is missing.
``python -m experiments.gate1_13_report final``
    Asserts the frozen spec is unchanged, then writes into ``final_report/attempt001/``: ``report_plan.json``,
    ``stage3_matrix.csv``, ``paired_comparisons.json`` (vs dense / all-kept, EM@B, EM@2B, Sub-EM, Gate 1.9 exact R1,
    Gate 1.11 f1_amax, Gate 1.11B f1_lse and Gate 1.12 l2x_lse on every cell they exist for), ``sota_table.csv``,
    ``real_mask_latency_pareto.csv``, ``batched_serving_probe.csv`` and ``go_no_go.json``.

Leaves come from ``stage3_full_verify/attempt001/frozen_winner_spec.json``. Items come from the hash-frozen Gate 1.7
loaders (read-only); differences are winner minus reference with the 10,000-draw paired stratified bootstrap (RULER
strata = task; seed 1729). Archived SOTA rows come from ``gate1_11_report.sota_rows``.
"""
import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUDY_REL = "results/gate1_13_principled_alloc_fast_lse_20261208"
S1_REL = f"{STUDY_REL}/stage1_kernels/attempt001"
S3_REL = f"{STUDY_REL}/stage3_full_verify/attempt001"
S4_REL = f"{STUDY_REL}/stage4_latency_e2e/attempt001"
G111 = "results/gate1_11_finalize_fp8_allrow_20261207"
G111B = "results/gate1_11b_verify_f1_lse_20261208/stage1_verify_accuracy/attempt001"
G112 = "results/gate1_12_l2mr_lossless_20261208"
G19 = "results/gate1_9_sublinear_rmass_20261206/stage3_full_verify/attempt001"
AMAX = "f1_2_fl-q_bos-1_disc-afp8_dm-amax"
LSE = "f1_2_fl-q_bos-1_disc-afp8_dm-lse"
L2X = "l2x_2_dm-lse"
SPEC_NAME = "frozen_verification_spec.json"
SOTA5 = ("SparseD", "MAGE", "RISA-plan", "Step-dLLM", "BLASST-CTI")
G112_S2 = f"{G112}/stage2_screen/attempt001"
G112_S3 = f"{G112}/stage3_full_verify/attempt001"

SPEC = {
    "gate": "1.13", "decision": "D-045",
    "winner": "the single arm in frozen_winner_spec.json (written by gate1_13_screen freeze before Stage 3)",
    "kernel_sha256_frozen_g111": "e4fdf1e8e2c10324f4066791a68ccf9e01fb495ac0ff12f1ff768e30b5f2e668",
    "cells": [
        dict(cell="llada/ruler32k/90", group=2, threshold=89.0, kind="ruler", nc_ref="allkept_fa4",
             refs={"g112_l2x_lse": f"{G112_S3}/llada_ruler32k_90/{L2X}"},
             archive=["allkept_fa4", "exact_mass_b", "exact_mass_2b", "bvsa_fulld"]),
        dict(cell="llada/ruler32k/95", group=2, threshold=89.0, kind="ruler", nc_ref="allkept_fa4",
             sub_em_blat="subem_blat",
             refs={"g111b_f1_lse": f"{G111B}/llada_ruler32k_95/{LSE}",
                   "g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_ruler32k_95/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/llada_ruler32k_95/r1_2_bos-1",
                   "g112_l2x_lse": f"{G112_S2}/w1_llada_ruler32k_95/{L2X}"},
             archive=["allkept_fa4", "exact_mass_b", "exact_mass_2b", "bvsa_fulld"]),
        dict(cell="llada/ruler4k/95", group=2, threshold=78.0, kind="ruler", must_beat_ci="subem_b",
             refs={"g111b_f1_lse": f"{G111B}/llada_ruler4k_95/{LSE}",
                   "g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_ruler4k_95/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/llada_ruler4k_95/r1_2_bos-1",
                   "g112_l2x_lse": f"{G112_S3}/llada_ruler4k_95/{L2X}"},
             archive=["allkept_fa4", "exact_mass_b", "exact_mass_2b", "uniform_jdtc", "bvsa_fulld"]),
        dict(cell="llada/humaneval/35", group=2, threshold=82.0, kind="humaneval", nc_ref="allkept_fa4",
             refs={"g112_l2x_lse": f"{G112_S3}/llada_humaneval_35/{L2X}"},
             archive=["allkept_fa4", "native_dense", "blasst_cti"]),
        dict(cell="llada/humaneval/50", group=2, threshold=79.5, kind="humaneval", nc_ref="allkept_fa4",
             skip_band=[0.44, 0.53], must_beat_diff=dict(ref="subem_b", diff=4.5), beat_sota=list(SOTA5),
             refs={"g111b_f1_lse": f"{G111B}/llada_humaneval_50/{LSE}",
                   "g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_humaneval_50/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/llada_humaneval_50/r1_2_bos-1",
                   "g112_l2x_lse": f"{G112_S2}/w4_llada_humaneval_50/{L2X}"},
             archive=["allkept_fa4", "native_dense", "exact_mass_b", "exact_mass_2b", "blasst_cti", "bvsa_fulld"]),
        dict(cell="dg/humaneval/50", group=2, threshold=94.5, kind="dg_humaneval",
             refs={"g111b_f1_lse": f"{G111B}/dg_humaneval_50/{LSE}",
                   "g111_f1_amax": f"{G111}/stage3_full_verify/attempt001/dg_humaneval_50/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/dg_humaneval_50/r1_2_bos-1",
                   "g112_l2x_lse": f"{G112_S3}/dg_humaneval_50/{L2X}"},
             archive=["dense_full", "allkept_fa4", "exact_mass_2b", "bvsa_fulld"]),
        dict(cell="dg/graphwalks45k/256", group=2, threshold=44.0, kind="graphwalks", runaway_max=2,
             refs={"g111b_f1_lse": f"{G111B}/dg_graphwalks45k_256/{LSE}",
                   "g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_dg_gw45k_256_f1/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/dg_graphwalks45k_256/r1_2_bos-1",
                   "g112_l2x_lse": f"{G112_S2}/w3_dg_graphwalks45k_256/{L2X}"},
             archive=["dense_full", "allkept_fa4", "exact_mass_b", "exact_mass_2b", "bvsa_fulld"]),
        dict(cell="llada/ruler32k/97", group=3, threshold=87.5, kind="ruler",
             refs={"g111b_f1_lse": f"{G111B}/llada_ruler32k_97/{LSE}",
                   "g111_f1_amax": f"{G111}/stage3_full_verify/attempt001/llada_ruler32k_97/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/llada_ruler32k_97/r1_2_bos-1",
                   "g112_l2x_lse": f"{G112_S3}/llada_ruler32k_97/{L2X}"},
             archive=["allkept_fa4", "exact_mass_b", "exact_mass_2b", "bvsa_fulld"]),
        dict(cell="llada/ruler4k/97", group=3, threshold=71.5, kind="ruler", must_beat_ci="subem_b",
             beat_sota=list(SOTA5),
             refs={"g111b_f1_lse": f"{G111B}/llada_ruler4k_97/{LSE}",
                   "g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_ruler4k_97/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/llada_ruler4k_97/r1_2_bos-1",
                   "g112_l2x_lse": f"{G112_S2}/w2_llada_ruler4k_97/{L2X}"},
             archive=["allkept_fa4", "exact_mass_b", "exact_mass_2b", "uniform_jdtc", "bvsa_fulld"]),
        dict(cell="dg/graphwalks45k/64", group=3, threshold=42.0, kind="graphwalks", sub_em_blat="subem_blat",
             beat_archive="exact_mass_b",
             refs={"g111b_f1_lse": f"{G111B}/dg_graphwalks45k_64/{LSE}",
                   "g111_f1_amax": f"{G111}/stage2_f1_vs_fm/attempt001/s2_dg_gw45k_64/{AMAX}",
                   "g19_exact_r1_bos": f"{G19}/dg_graphwalks45k_64/r1_2_bos-1",
                   "g112_l2x_lse": f"{G112_S3}/dg_graphwalks45k_64/{L2X}"},
             archive=["dense_full", "allkept_fa4", "exact_mass_b", "exact_mass_2b", "uniform_jdtc", "bvsa_fulld"]),
    ],
    "runaway_cap_T": 32768,
    "kernel_tests": dict(files=["tests/test_gate1_13_kernels.py", "tests/test_gate1_13_policy.py"], min_cuda=100,
                         required_tests=["test_cuda_gate113_zero_recompile_unseen_lengths",
                                         "test_cuda_llada_refresh_chain_one_graph",
                                         "test_cuda_dg_refresh_chain_one_graph"]),
    "discovery_speedup_min": 1.5,
    "discovery_states": {"llada_32k": [1, 4, 8], "llada_128k": [1, 4, 8], "dg_45k": [1], "dg_128k": [1]},
    "selector_overhead_max": 1.05,
    "latency_primary": ["llada_ruler32k_95_b4", "llada_ruler32k_95_b8", "llada_128k_95_b4", "llada_128k_95_b8",
                        "dg_gw45k_64_b1", "dg_128k_stress_b1"],
    "latency_em2b_only": ["dg_gw45k_256_b1"],
    "latency_em2b_target": 0.88,
    "e2e": {"95": {"8x65536": 1.18, "4x131072": 1.25}, "90": {"8x65536": 1.0, "4x131072": 1.0}},
    "interpretation": [
        "Group 1: one frozen arm (same name) produced every Stage 3 winner leaf on both models; that arm is a "
        "first-principles zero-floor form (r1_gf_005 fails group 1 by definition); it records epsilon_used = False, "
        "query_subsampling = False and cummin_used = False; every collected Gate 1.13 kernel / policy test passes "
        "(>= 100 CUDA tests incl. the 5-unseen-length zero-recompile test and the one-graph LLaDA / DG refresh "
        "chains); hygiene.json reports 0 timed captures / compiles; the privacy scan has 0 residual findings; "
        "the winner's select_principled form is <= 1.05x select_floored_r1 on every state of the Stage 1 selector "
        "bench and of every Stage 4 latency state; the winner's own discovery is >= 1.5x faster than exact BF16 "
        "discovery on LLaDA 32K / 128K at B = 1, 4, 8 and DG 45K / 128K (Stage 4 latency states).",
        "Group 2/3: thresholds on the point accuracy; N/C <= 1.05x all-kept FA4 where an all-kept archive row exists "
        "(32K-90, 32K-95, HumanEval-35, HumanEval-50); HumanEval-50 skip in [0.44, 0.53]; 'beats all 5 external "
        "SOTAs' = accuracy strictly above each of the SparseD, MAGE, RISA-plan, Step-dLLM, BLASST-CTI rows of "
        "gate1_11_report.sota_rows for the cell; Sub-EM@B with CI: paired CI lo > 0; HumanEval-50 vs Sub-EM@B: "
        "paired diff >= +4.5 points (CI lo > 0 reported as the target); Sub-EM@B_lat: paired diff >= 0 (32K-95 and "
        "GW-64, the cells with a B_lat control); GW-256: runaways (T >= 32768) <= 2 of 15; GW-64 beats the archived "
        "EM@B row. RULER4K cells are screen-mode leaves (no clean timing).",
        "Group 4: on every primary state (LLaDA 32K-95 / 128K-95 at B = 4, 8; DG 45K own-mask B = 64; DG 128K "
        "stress) the amortized winner / dense ratio has CI hi < 1 AND the winner / canonical EM@2B ratio has CI hi "
        "< 1; on DG 45K B = 256 the winner / EM@2B ratio has CI hi < 1 (dense ratio reported); 0.88x EM@2B is a "
        "reported target.",
        "Group 5: E2E speedup = median dense step / median amortized method step; at 95 % skip >= 1.18x (8x64K) and "
        ">= 1.25x (4x128K) with dense-ratio CI hi < 1 and method / EM@2B CI hi < 1; at 90 % skip > 1.0x with "
        "dense-ratio CI hi < 1 at both configs (method / EM@2B at 90 % reported).",
        "Sub-EM controls use the winner's own discovery (fsem = fast lse Sub-EM when fast lse was adopted; else the "
        "e4fdf1e8 lse Sub-EM, reusing Gate 1.11B / Gate 1.12 leaves when the kernel, discovery and budget match). "
        "Sub-EM@B_lat = b_lat.subem of the frozen arm's own-mask B = 1 latency state (fallback: smallest grid budget, "
        "labeled).",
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
                selector_bench=f"{S1_REL}/selector_bench.json", fast_lse_bench=f"{S1_REL}/fast_lse_bench.json",
                fast_lse_adoption=f"{S1_REL}/fast_lse_adoption.json", ptx_audit=f"{S1_REL}/ptx_audit.json",
                pareto=[f"{S4_REL}/latency_llada", f"{S4_REL}/latency_dg"],
                e2e={"95": f"{S4_REL}/batched_e2e_95", "90": f"{S4_REL}/batched_e2e_90"},
                parity=(frozen.get("parity_check") or None))
    return plan, problems


def load(kind, directory):
    from experiments import gate1_7_report as r17
    return r17.load(kind, REPO / directory)


def runaways(kind, items, cap=SPEC["runaway_cap_T"]):
    return sum(1 for x in items.values() if x["T"] >= cap) if kind == "graphwalks" else None


def cells(plan):
    from experiments import gate1_7_analysis as a17
    from experiments import gate1_7_report as r17
    from experiments.gate1_13_common import sha
    out = {}
    for c in plan["cells"]:
        try:
            arms, sources = {"winner": load(c["kind"], c["winner"])}, {}
        except Exception as exc:
            out[c["cell"]] = dict(kind=c["kind"], summaries={}, comparisons={}, sources={},
                                  error=f"winner {c['winner']}: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        sources["winner"] = dict(dir=c["winner"], group="gate113", mode=c["mode"], reused=c["winner_reused"],
                                 final_complete_sha256=sha(REPO / c["winner"] / "final_complete.json"),
                                 **r17.tile_scope(REPO / c["winner"], c["kind"]))
        for name, d in c["refs"].items():
            try:
                arms[name] = load(c["kind"], d)
            except Exception as exc:
                sources[name] = dict(dir=d, error=f"{type(exc).__name__}: {str(exc)[:200]}")
                continue
            sources[name] = dict(dir=d, group="gate113" if d.startswith(STUDY_REL) else "prior",
                                 final_complete_sha256=sha(REPO / d / "final_complete.json"),
                                 **r17.tile_scope(REPO / d, c["kind"]))
        for ref in c.get("archive", ()):
            try:
                arms[ref], sources[ref] = a17.load_archive(f"{c['cell']}/{ref}")
            except Exception as exc:
                sources[ref] = dict(kind="archive", error=f"{type(exc).__name__}: {str(exc)[:200]}")
        summaries = {n: dict(a17.summarize(v), runaways=runaways(c["kind"], v)) for n, v in arms.items()}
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
                          speedup=s["discovery_speedup_vs_exact"]["win"],
                          all_speedups=s["discovery_speedup_vs_exact"], gated=tag is not None
                          and s["batch"] in spec["discovery_states"].get(tag, []), source=src)
        selector[key] = s.get("selector_bench")
        if key in spec["latency_primary"] or key in spec["latency_em2b_only"]:
            w = s["amortized"]["winner"]
            r_em = s.get("winner_vs_em2b_ratio") or {}
            em_ok = (r_em.get("ci_hi") or 2) < 1
            dense_ok = w["vs_dense"]["ci_hi"] < 1
            speed[key] = dict(vs_dense=w["vs_dense"]["ratio"], vs_dense_ci=[w["vs_dense"]["ci_lo"],
                                                                            w["vs_dense"]["ci_hi"]],
                              vs_em2b=r_em.get("ratio"), vs_em2b_ci=[r_em.get("ci_lo"), r_em.get("ci_hi")],
                              em2b_target=spec["latency_em2b_target"],
                              em2b_target_met=(r_em.get("ratio") or 2) <= spec["latency_em2b_target"],
                              b_lat=s["b_lat"], dense_required=key in spec["latency_primary"],
                              passed=em_ok and (dense_ok or key not in spec["latency_primary"]), source=src)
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
    for name in ("selector_bench", "fast_lse_bench"):
        p = REPO / plan[name]
        if p.exists():
            r = json.loads(p.read_text())
            totals[_rel(p)] = dict(timed_captures=r.get("timed_captures"), timed_compiles=r.get("timed_compiles"))
    for d in plan["e2e"].values():
        e2e = REPO / d / "batched_e2e_verify.json"
        if e2e.exists():
            r = json.loads(e2e.read_text())
            totals[_rel(e2e)] = dict(timed_captures=r.get("timed_captures"), timed_compiles=r.get("timed_compiles"))
    full_ok = all(v["timed"] == 0 and v["inside"] == 0 and (v["records"] > 0 or v["mode"] == "screen")
                  for v in leaves.values()) and len(leaves) == len(SPEC["cells"])
    other_ok = all(v["timed_captures"] == 0 and v["timed_compiles"] == 0 for v in totals.values())
    return dict(clean_leaves=leaves, timing_receipts=totals, passed=full_ok and other_ok and len(totals) >= 6)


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
                                         method_vs_em2b=r["method_vs_em2b_step"], em2b_ci_hi_lt_1=em_ok, passed=ok)
    return vals, rows, records


def selector_overhead(plan, form, latency_selector, spec=SPEC):
    """Winner form vs select_floored_r1: every Stage 1 selector-bench state and every Stage 4 latency state."""
    out = dict(stage1={}, stage4={}, max=spec["selector_overhead_max"])
    p = REPO / plan["selector_bench"]
    if p.exists():
        sb = json.loads(p.read_text())
        for k, s in sb["states"].items():
            r = s["ratio_vs_r1"].get(form)
            out["stage1"][k] = r
    for k, s in latency_selector.items():
        out["stage4"][k] = None if s is None else s.get("ratio")
    vals = [v for v in list(out["stage1"].values()) + list(out["stage4"].values())]
    out["worst"] = max((v for v in vals if v is not None), default=None)
    out["passed"] = bool(vals) and all(v is not None and v <= spec["selector_overhead_max"] for v in vals) \
        and bool(out["stage1"]) and bool(out["stage4"])
    return out


def verdict(plan, res, hyg, privacy, spec=SPEC):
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
        and arm.get("query_subsampling") is False and arm.get("cummin_used") is False
    first_principles = bool(arm.get("first_principles"))
    sel = selector_overhead(plan, arm.get("rank"), selector)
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
        if c.get("runaway_max") is not None:
            checks["runaways"] = win["runaways"] is not None and win["runaways"] <= c["runaway_max"]
        if c.get("nc_ref"):
            ref = r["summaries"].get(c["nc_ref"])
            checks["nc"] = ref is not None and win["N_over_C"] <= 1.05 * ref["N_over_C"]
        if c.get("skip_band"):
            checks["skip_band"] = c["skip_band"][0] <= win["skip"] <= c["skip_band"][1]
        if c.get("must_beat_ci"):
            comp = r["comparisons"].get(c["must_beat_ci"], dict(error="missing"))
            checks["subem_b_ci_lo_gt_0"] = comp.get("ci_lo", -1) > 0
            comps[f"{cell}:subem_b"] = dict(requirement="ci_lo > 0", **comp, passed=checks["subem_b_ci_lo_gt_0"])
        if c.get("must_beat_diff"):
            req = c["must_beat_diff"]
            comp = r["comparisons"].get(req["ref"], dict(error="missing"))
            checks["subem_b_diff_ge_4_5"] = comp.get("diff", -1e9) >= req["diff"]
            comps[f"{cell}:subem_b"] = dict(requirement=f"diff >= {req['diff']} (target ci_lo > 0)", **comp,
                                            ci_target_met=comp.get("ci_lo", -1) > 0,
                                            passed=checks["subem_b_diff_ge_4_5"])
        if c.get("sub_em_blat"):
            comp = r["comparisons"].get(c["sub_em_blat"], dict(error="missing"))
            checks["subem_blat_diff_ge_0"] = comp.get("diff", -1) >= 0
            comps[f"{cell}:subem_blat"] = dict(requirement="diff >= 0", **comp, passed=checks["subem_blat_diff_ge_0"])
        if c.get("beat_archive"):
            ref = r["summaries"].get(c["beat_archive"])
            checks[f"beats_{c['beat_archive']}"] = ref is not None and win["accuracy"] > ref["accuracy"]
        if c.get("beat_sota"):
            from experiments.gate1_11_report import sota_rows
            rows = [x for x in sota_rows().get(cell, []) if x["method"] in c["beat_sota"]]
            found = {x["method"] for x in rows}
            checks["beats_5_sota"] = found == set(c["beat_sota"]) and all(win["accuracy"] > x["accuracy"] for x in rows)
            comps[f"{cell}:sota"] = dict(rows={x["method"]: x["accuracy"] for x in rows}, winner=win["accuracy"],
                                         passed=checks["beats_5_sota"])
        acc[cell] = dict(accuracy=win["accuracy"], threshold=c["threshold"], group=c["group"], n=win["n"],
                         n_over_c=win["N_over_C"], skip=win["skip"], runaways=win.get("runaways"), mode=c["mode"],
                         reused=c["winner_reused"], checks=checks, passed=all(checks.values()))
    e2e_vals, e2e_rows, e2e_records = e2e_values(plan, spec)
    need = set(spec["latency_primary"]) | set(spec["latency_em2b_only"])
    speed_complete = need == set(speed)
    crit = {
        "1_unified_clean_kernels_discovery": dict(
            unified=unified, first_principles=first_principles, winner_leaf_arms=sorted(map(str, binding_arms)),
            kernel_tests=kt, hygiene_passed=hyg["passed"], privacy_passed=privacy.get("passed"),
            discovery=gated, discovery_states_complete=proof_complete, selector_overhead=sel,
            passed=unified and first_principles and kt["passed"] and hyg["passed"] and bool(privacy.get("passed"))
            and sel["passed"] and proof_complete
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


def parity(plan):
    """Fast-lse vs e4fdf1e8-lse zero-drift check on RULER4K-97 (frozen winner, same panel and mode)."""
    p = plan.get("parity")
    if not p:
        return dict(status="not_applicable (fast lse not adopted)")
    from experiments import gate1_7_analysis as a17
    a = REPO / p["compare_to"] if p.get("compare_to") else None
    b = REPO / p["out"] / leaf_name(p["arm"])
    if a is None or not _complete(_rel(b)) or not _complete(_rel(a)):
        return dict(status="missing", fast=str(p.get("compare_to")), frozen=_rel(b))
    ia, ib = load("ruler", _rel(a)), load("ruler", _rel(b))
    comp = a17.paired_bootstrap(ia, ib)
    same = sum(1 for i in ia if ia[i]["score"] == ib[i]["score"])
    return dict(status="complete", fast_leaf=_rel(a), frozen_lse_leaf=_rel(b),
                fast_accuracy=a17.summarize(ia)["accuracy"], frozen_lse_accuracy=a17.summarize(ib)["accuracy"],
                items_same_score=same, items=len(ia), paired=comp,
                description="fast lse minus e4fdf1e8 lse on the frozen winner (exposed RULER4K-97, screen mode)")


def freeze(args):
    from experiments import gate1_13_common as g13
    g13.S3.mkdir(parents=True, exist_ok=True)
    path = g13.S3 / SPEC_NAME
    with path.open("x") as f:
        json.dump(SPEC, f, indent=1, sort_keys=True)
        f.write("\n")
    print(path, g13.sha(path))


def check(args):
    plan, problems = build_plan()
    print(json.dumps(dict(problems=problems, winners={c["cell"]: c.get("winner") for c in plan["cells"]}), indent=1))


def final(args):
    from experiments import gate1_13_common as g13
    from experiments.gate1_11_common import write
    from experiments.gate1_11_report import sota_rows
    spec_path = g13.S3 / SPEC_NAME
    frozen = json.loads(spec_path.read_text())
    if frozen != json.loads(json.dumps(SPEC)):
        raise SystemExit("frozen_verification_spec.json differs from the module SPEC")
    plan, problems = build_plan()
    out = Path(args.out).resolve() if args.out else g13.FINAL
    out.mkdir(parents=True, exist_ok=True)
    plan.update(frozen_spec=f"{S3_REL}/{SPEC_NAME}", frozen_spec_sha256=g13.sha(spec_path),
                resolution_problems=problems)
    b_plan = out / "report_plan.json"
    with b_plan.open("x") as f:
        json.dump(plan, f, indent=1)
        f.write("\n")
    res = cells(plan)
    sota = sota_rows()
    par = parity(plan)
    write(out / "paired_comparisons.json", dict(
        cells=res, head_to_head=head_to_head(res), plan=_rel(b_plan), plan_sha256=g13.sha(b_plan),
        sota_references=sota, winner=plan["winner_arm"], fast_lse_parity=par,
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
                               runaways=sm.get("runaways") if sm.get("runaways") is not None else "",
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
    priv_path = out / "privacy_scan.json"
    privacy = json.loads(priv_path.read_text()) if priv_path.exists() else dict(passed=None, missing=True)
    go, pareto_rows, batched_rows = verdict(plan, res, hyg, privacy)
    _csv(out / "real_mask_latency_pareto.csv", pareto_rows)
    _csv(out / "batched_serving_probe.csv", batched_rows)
    fws_doc = json.loads((REPO / plan["frozen_winner_spec"]).read_text()) if plan.get("frozen_winner_spec") else {}
    adoption = json.loads((REPO / plan["fast_lse_adoption"]).read_text()) \
        if (REPO / plan["fast_lse_adoption"]).exists() else None
    go.update(plan=_rel(b_plan), plan_sha256=g13.sha(b_plan), frozen_spec_sha256=g13.sha(spec_path),
              resolution_problems=problems, fast_lse_parity=par,
              fast_lse_adoption=None if adoption is None else dict(adopted=adoption.get("adopted"),
                                                                   variant=adoption.get("variant"),
                                                                   geomean_speedup=adoption.get("geomean_speedup")),
              stage2_route_informational=dict(               # not a criterion: how the frozen arm was chosen
                  route=fws_doc.get("route"), winner=fws_doc.get("winner"), label=fws_doc.get("label"),
                  stage2_results={a: {w: (round(v["accuracy"], 3), v.get("runaways")) for w, v in r.items()}
                                  for a, r in fws_doc.get("stage2_results", {}).items()}))
    write(out / "go_no_go.json", go)
    print(go["verdict"], json.dumps({k: v["passed"] for k, v in go["criteria"].items()}, indent=1),
          "problems", problems)


REQUIRED_FINAL = ("batched_serving_probe.csv", "exploration_log.md", "go_no_go.json", "gpu_release_verification.json",
                  "hygiene.json", "paired_comparisons.json", "privacy_scan.json", "real_mask_latency_pareto.csv",
                  "receipt.json", "report_plan.json", "sota_table.csv", "stage3_matrix.csv", "summary.md")


def complete(args):
    """Completion marker: every Stage 5 artifact present, the GPU release verified, the privacy scan clean."""
    from experiments import gate1_13_common as g13
    out = g13.FINAL
    missing = [n for n in REQUIRED_FINAL if not (out / n).exists()]
    if missing:
        raise SystemExit(f"missing final artifacts: {missing}")
    rel = json.loads((out / "gpu_release_verification.json").read_text())
    priv = json.loads((out / "privacy_scan.json").read_text())
    go = json.loads((out / "go_no_go.json").read_text())
    if rel.get("status") != "verified" or not rel.get("hard_cap_met"):
        raise SystemExit("GPU release verification did not pass")
    if not priv.get("passed"):
        raise SystemExit("privacy scan did not pass")
    doc = dict(status="complete", gate="1.13", decision="D-045", verdict=go["verdict"],
               criteria={k: v["passed"] for k, v in go["criteria"].items()}, winner=go["winner"],
               frozen_spec_sha256=go["frozen_spec_sha256"], gpu_hours=rel.get("gpu_hours"),
               files={n: g13.sha(out / n) for n in REQUIRED_FINAL})
    with (out / "final_complete.json").open("x") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: v for k, v in doc.items() if k != "files"}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("freeze", "check", "complete"):
        sub.add_parser(name)
    f = sub.add_parser("final")
    f.add_argument("--out", help="output directory (default final_report/attempt001)")
    args = parser.parse_args()
    dict(freeze=freeze, check=check, final=final, complete=complete)[args.cmd](args)


if __name__ == "__main__":
    main()
