"""Gate 1.14 Stage 2 qualification decision and Stage 3 freeze (CPU).

``qualify``: applies the pre-registered Stage 2 rule to the dense control runs
(``stage2_dense_sanity/attempt001/{ruler32k_dense,humaneval_dense}``) and writes ``qualification_decision.json``:
SDAR-8B-Chat-b32 qualifies iff dense (``native_dense``) RULER 32K >= 60.0, HumanEval pass@1 >= 65.0 and native
N/C >= 5.0 on HumanEval or >= 4.0 on RULER 32K (official threshold 0.9), with native_dense vs allkept_fa4 logit cosine
>= 0.999 (first canvas of the parity requests).

``freeze``: writes ``stage3_method_verify/attempt001/frozen_stage3_spec.json`` (write-once) before any Stage 3 worker:
arms, cells, budgets, run/timing rules, early-EOS and parse-fail definitions, the bootstrap, the GO thresholds and the
source hashes of every Stage 3 worker file.
"""
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
RULE = dict(ruler32k_min=60.0, humaneval_min=65.0, nc_humaneval_min=5.0, nc_ruler32k_min=4.0, logit_cosine_min=0.999,
            dense_arm="native_dense", threshold=0.9,
            description="Pre-registered Gate 1.14 Stage 2 rule (handoff): SDAR-8B-Chat-b32 passes and locks as the "
                        "third model iff dense RULER 32K (n=26) >= 60.0 %, dense HumanEval (n=164) pass@1 >= 65.0 %, "
                        "and native adaptive N/C >= 5.0 on HumanEval or >= 4.0 on RULER 32K; otherwise fall back to "
                        "Dream-org/DreamReasoner-8B. If N/C fails at the official 0.9 threshold, 0.95 is checked as a "
                        "labelled audit before fallback.")


def records(leaf):
    return [json.loads(x) for x in (Path(leaf) / "records.jsonl").read_text().splitlines()]


def counts(recs):
    n = sum(r["N"] for r in recs)
    c = sum(r["C"] for r in recs)
    return dict(N=n, C=c, N_over_C=n / c, T_mean=sum(r["T"] for r in recs) / len(recs),
                finished_rate=sum(r["finished"] for r in recs) / len(recs),
                at_cap_rate=sum(r["at_cap"] for r in recs) / len(recs),
                early_eos=sum(r["early_eos"] for r in recs))


def qualify():
    from experiments import gate1_14_common as g
    g.assert_frozen()
    out = {}
    for panel in ("ruler32k", "humaneval"):
        leaf = g.S2 / f"{panel}_dense"
        assert (leaf / "native_dense/final_complete.json").exists() and (leaf / "allkept_fa4/final_complete.json").exists()
        nd, ak = records(leaf / "native_dense"), records(leaf / "allkept_fa4")
        sn, sa = g.read(leaf / "native_dense/score.json"), g.read(leaf / "allkept_fa4/score.json")
        par = g.read(leaf / "parity.json")
        same = sum(a["output_sha256"] == b["output_sha256"] for a, b in zip(nd, ak))
        out[panel] = dict(native_dense=dict(accuracy=sn["accuracy"], **counts(nd)),
                          allkept_fa4=dict(accuracy=sa["accuracy"], **counts(ak)),
                          identical_outputs=same, requests=len(nd),
                          parity=dict(requests=par["requests_measured"], cosine_min=par["cosine_min"],
                                      argmax_agreement_min=par["argmax_agreement_min"]))
    r, h = out["ruler32k"]["native_dense"], out["humaneval"]["native_dense"]
    checks = dict(ruler32k=r["accuracy"] >= RULE["ruler32k_min"], humaneval=h["accuracy"] >= RULE["humaneval_min"],
                  native_nc=h["N_over_C"] >= RULE["nc_humaneval_min"] or r["N_over_C"] >= RULE["nc_ruler32k_min"],
                  logit_parity=min(out[p]["parity"]["cosine_min"] for p in out) >= RULE["logit_cosine_min"])
    passed = all(checks.values())
    doc = dict(rule=RULE, panels=out, checks=checks, qualified=passed,
               decision="sdar_qualified_primary_locked" if passed else "sdar_disqualified",
               threshold_095_audit_needed=not checks["native_nc"],
               fallback_triggered=not passed, model="JetLM/SDAR-8B-Chat-b32",
               frozen_kernels=g.assert_frozen())
    g.write(g.S2 / "qualification_decision.json", doc)
    print(json.dumps(dict(checks=checks, decision=doc["decision"],
                          ruler32k=r["accuracy"], humaneval=h["accuracy"], nc=(r["N_over_C"], h["N_over_C"])), indent=1))


def freeze(clean_rule):
    from experiments import gate1_14_common as g
    from experiments.gate1_14_sdar_runner import SKIP, SKIP_SOURCE, SOURCES
    from experiments.gate1_bvsa_selectors import prefix_budget
    q = g.read(g.S2 / "qualification_decision.json")
    assert q["qualified"], "Stage 3 runs only on a qualified model"
    rend = g.read(g.S2 / "prompt_length_audit.json")
    cells = {}
    for (panel, target), n in g.PANELS.items():
        skip = SKIP[(panel, target)]
        lo, hi = rend["panels"][panel]["prompt_tokens_min"], rend["panels"][panel]["prompt_tokens_max"]
        tiles = [math.ceil((x + 32) / 64) for x in (lo, hi)]
        cells[f"{panel}_{target}"] = dict(panel=panel, target=target, requests=n, budget_skip=skip,
                                          budget_rule="gate1_bvsa_selectors.prefix_budget(tiles, 1, skip) per "
                                                      "request-layer refresh (tiles of the visible range)",
                                          budget_at_prompt_min_max=[prefix_budget(t, 1, skip) for t in tiles],
                                          arms=["allkept_fa4", "em:1", "fsem:1", "em:2", "geo:2:disc=fast"])
    spec = dict(
        gate="Gate 1.14 (D-047) Stage 3", model="JetLM/SDAR-8B-Chat-b32", qualification_sha256=g.sha(
            g.S2 / "qualification_decision.json"), frozen_method="geo:2:disc=fast (R1-Geo + fast_lse; zero changes)",
        cells=cells, skip_source=SKIP_SOURCE,
        allkept_rule=("allkept_fa4 for RULER 32K and HumanEval is the Stage 2 same-lease run (identical engine, "
                      "prefill path and code; allkept does not depend on the budget); RULER 4K runs allkept_fa4 in "
                      "its Stage 3 process."),
        run_order="item-major: one dense prefill per request shared by every arm of the cell process",
        refresh="r = 4: refresh at calls 1, 5, 9, ... of each canvas; held calls reuse the per-layer maps",
        consumer="FoldedSparse splits 1 for allkept and every sparse arm; commit forwards dense FA4 for every arm",
        timing=clean_rule,
        metrics=dict(accuracy="official RULER equal-task average (per-task scores) / HumanEval pass@1",
                     skip="physical GLOBAL skip = 1 - kept / eligible tiles over all denoising layer-calls "
                          "(mandatory tile included; 'optional_skip' excludes it)",
                     N="denoising calls", C="canvases", T="generated tokens incl. the first stop id",
                     S="clean decode seconds (denoising + commit forwards)", W="prefill + S",
                     S_over_N="S / N (amortized per denoising call)",
                     early_eos="request finished (stop id) with T <= 32 (inside its first canvas)",
                     early_eos_collapse="method early-EOS count >= allkept_fa4 count + 3 on HumanEval",
                     parse_fail="HumanEval extraction != 'parsed' (score_humaneval)"),
        bootstrap=dict(draws=10000, seed=1729, kind="paired stratified (by task for RULER, single stratum for "
                       "HumanEval) resampling of request-level score differences geo:2:disc=fast minus each arm; "
                       "RULER differences use the equal-task average", ci=0.95),
        go_thresholds=dict(accuracy_32k_max_drop_pp=2.5, nc_32k_max_ratio=1.05, he_nc_max_ratio=1.08,
                           ruler4k_ci_lo_gt_0_vs=["em:1", "fsem:1"], he_point_beats="em:1"),
        source_sha256={s: g.sha(REPO / s) for s in SOURCES}, frozen_kernels=g.assert_frozen(),
        sealed=dict(opened_cohorts=["ruler32k exposed n=26", "ruler4k exposed n=130", "humaneval n=164"],
                    gate2_reserves="untouched"))
    g.write(g.S3 / "frozen_stage3_spec.json", spec)
    print("frozen", g.S3 / "frozen_stage3_spec.json")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "qualify":
        qualify()
    elif cmd == "freeze":
        freeze(sys.argv[2])
    else:
        raise SystemExit(__doc__)
