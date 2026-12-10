"""Gate 1.13 Stage 2 live screen (first-principles zero-floor allocators + the ``r1_gf_005`` mechanism probe):
pre-registration, mechanical fast-fail wave pruning, the single optional pre-logged refinement, the PI-mandate
freeze and the Stage 3 / 4 queue helpers. Every decision file is write-once; queue jobs call this module between
GPU workers (CPU only).

``plan``                 reads ``stage0_decision.json`` (+ ``fast_lse_adoption.json``) and writes
                         ``screen_plan.json`` before any Stage 2 generation.
``arms <w1..w4>``        records ``decision_<wave>.json`` from the completed earlier waves and prints the arms of
                         the wave (empty = skip).
``refine-args <r1..r4>`` records ``decision_<r>.json`` and prints the runner arguments of the refinement step
                         (``SKIP`` = no refinement / stopped).
``freeze``               writes ``stage3_full_verify/attempt001/frozen_winner_spec.json``.
``parity-args``          runner arguments of the fast-``lse`` vs ``e4fdf1e8`` ``lse`` parity check (or ``SKIP``).
``status``               read-only summary of the Stage 2 leaves.
"""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True

WAVES = (  # (wave, model, panel, point, kind, mode, record_masks, bar, prune, max_arms)
    ("w1", "llada", "ruler4k", 97, "ruler", "screen", 20, 71.5, 70.0, 4),
    ("w2", "llada", "ruler32k", 95, "ruler", "full", 20, 89.0, 89.0, 4),
    ("w3", "dg", "graphwalks45k", 256, "graphwalks", "full", 20, 44.0, 44.0, 4),
    ("w4", "llada", "humaneval", 50, "humaneval", "full", 0, 79.5, 79.5, 2),
)
CELL_OF = {w[0]: f"{w[1]}/{w[2]}/{w[3]}" for w in WAVES}
RUNAWAY_CAP_T = 32768
RUNAWAY_MAX = {"w3": 2}
NARROW = {"w1": dict(pp=2.0), "w2": dict(pp=2.0), "w3": dict(pp=3.0, runaways=3), "w4": dict(pp=2.0)}
RULES = dict(
    survive="Fast-fail order W1 (LLaDA RULER4K-97 screen) -> W2 (RULER32K-95 full) -> W3 (DG GW-45K B=256 full) -> W4 "
            "(LLaDA HumanEval-50 full). An arm survives a wave if it ran it and: W1 >= 70.0 (the pruning threshold; "
            "the W1 bar 71.5 still counts for eligibility), W2 >= 89.0, W3 >= 44.0 with <= 2/15 runaways (T at the "
            "32,768-token cap). W1 runs the 3 Stage 0 first-principles arms + r1_gf_005. W2 runs every W1 survivor. "
            "W3 runs up to 3 first-principles survivors of W1-W2 (by mean margin) plus r1_gf_005 if it survived. W4 "
            "runs the top 2 survivors of W1-W3 (first-principles before r1_gf_005, then mean margin). Whenever fewer "
            "arms survive than a wave needs to reach a decision (0 for W2 / W3, < 2 for W4), the best remaining arms "
            "by (bars met, mean margin) fill the wave, flagged no_arm_meets_bars, so the freeze has complete data.",
    margin="margin = accuracy - bar of the cell (W1 bar 71.5); mean margin over the cells an arm ran; ties: minimum "
           "margin, then Stage 0 form order (r1_gf_005 last).",
    eligible="Eligible = ran W1-W4 and met all 4 bars (W1 >= 71.5, W2 >= 89.0, W3 >= 44.0 with <= 2/15 runaways, W4 "
             ">= 79.5).",
    refine="Wave 2 (at most one pre-logged refinement point, only if no first-principles arm is eligible after W4): "
           "the best first-principles arm by (bars met, mean margin) whose run cells show exactly one missed bar "
           "with a narrow gap (<= 2 pp; W3: <= 3 pp and <= 3/15 runaways). R1-Geo (beta = 1/2) -> R1-Pow beta = 3/4 "
           "if the miss is W3 (DG active-head starvation: more normalisation), else beta = 1/4 (closer to R1), same "
           "row / unit variant. Renorm-L1 / Renorm-L2 -> Renorm-L1.5 (same unit / worst-row variant) only if the "
           "other Renorm arm met the missed bar (it brackets the optimum); otherwise (and for R1-Rel) no "
           "refinement. The refinement runs the missed cell first, then the other cells in wave order, and stops "
           "at the first missed bar.",
    freeze="PI mandate: (1) the best eligible first-principles arm (main or refinement) by mean margin, minimum "
           "margin, Stage 0 order; (2) else r1_gf_005 if eligible, unless a first-principles arm that ran all 4 "
           "cells trails it by <= 0.5 pp mean accuracy (then that first-principles arm, labeled); (3) else the best "
           "arm that ran all 4 cells by (bars met, first-principles first, mean margin), labeled "
           "no_arm_meets_all_bars. r1_gf_005 is labeled a diagnostic engineering patch whenever frozen.",
    unified="One arm (same name, form, discovery, cap, zero floor, zero cummin) is frozen for LLaDA2.2-mini and "
            "DiffusionGemma-26B-A4B.",
    parity="If fast lse was adopted (Stage 2 arms use disc=fast), the frozen winner also runs on LLaDA RULER4K-97 "
           "(screen) with the frozen e4fdf1e8 lse discovery (dm=lse, disc=afp8) as the zero-drift parity check.",
)


def _c():
    from experiments import gate1_13_common as g13
    return g13


def leaf_name(arm):
    return arm.replace(":", "_").replace("=", "-")


def wave_spec(wave):
    return next(w for w in WAVES if w[0] == wave)


def wave_dir(wave):
    w = wave_spec(wave)
    return _c().S2 / f"{wave}_{w[1]}_{w[2]}_{w[3]}"


def _write_once(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=1, sort_keys=True)
        f.write("\n")


def _read(path):
    return json.loads(Path(path).read_text())


def adoption():
    g13 = _c()
    path = g13.S1 / "fast_lse_adoption.json"
    return _read(path) if path.exists() else None


def arm_of(short, fast):
    return f"{short}:2" + (":disc=fast" if fast else ":dm=lse")


def plan(args):
    g13 = _c()
    from experiments import gate1_13_policy as p13
    dec = _read(g13.S0 / "stage0_decision.json")
    ad = adoption()
    if ad is None:
        raise SystemExit("Stage 1A adoption record missing: run gate1_13_stage1_bench adopt first")
    fast = bool(ad.get("adopted"))
    forms = list(dec["stage2_forms"])
    fp_arms = [arm_of(p13.SHORT_OF[f], fast) for f in forms]
    probe = arm_of("gf", fast)
    arms = fp_arms + [probe]
    for a in arms:
        p13.parse_arm113(a)
    value = dict(gate="1.13", decision="D-045", stage0_decision=str((g13.S0 / "stage0_decision.json").relative_to(REPO)),
                 stage0_decision_sha256=g13.sha(g13.S0 / "stage0_decision.json"),
                 fast_lse_adoption_sha256=g13.sha(g13.S1 / "fast_lse_adoption.json"), fast_lse_adopted=fast,
                 discovery="fast lse (Gate 1.13 kernel, adopted)" if fast else "frozen e4fdf1e8 lse",
                 forms=forms, first_principles_arms=fp_arms, probe_arm=probe, arms=arms,
                 waves=[dict(wave=w[0], cell=CELL_OF[w[0]], kind=w[4], mode=w[5], record_masks=w[6], bar=w[7],
                             prune=w[8], max_arms=w[9], runaway_max=RUNAWAY_MAX.get(w[0])) for w in WAVES],
                 runaway_definition=f"T >= {RUNAWAY_CAP_T} (finish at the output cap)", narrow_gap=NARROW,
                 rules=RULES, cohorts="exposed development cohorts only (LLaDA RULER4K n=130, RULER32K n=26, "
                                      "HumanEval n=164; DG GW-45K n=15); Gate 2 reserves sealed; no third model",
                 method="first-principles zero-floor zero-cummin allocation: global top-K of the form's priorities "
                        "per request-layer, cap 2B, exact bos_subtract, r = 4, zero offline epsilon, all query rows")
    g13.S2.mkdir(parents=True, exist_ok=True)
    _write_once(g13.S2 / "screen_plan.json", value)
    print(" ".join(arms))


# ----------------------------------------------------------------------------- results

def _leaf_result(kind, directory):
    from experiments import gate1_7_analysis as a17
    from experiments import gate1_7_report as r17
    d = Path(directory)
    if not (d / "final_complete.json").exists():
        return None
    try:
        items = r17.load(kind, d)
        summ = a17.summarize(items)
    except Exception:
        return None
    out = dict(accuracy=summ["accuracy"], n=summ["n"], N_over_C=summ["N_over_C"], skip=summ["skip"],
               dir=str(d.relative_to(REPO)))
    if kind == "graphwalks":
        out["runaways"] = sum(1 for x in items.values() if x["T"] >= RUNAWAY_CAP_T)
    return out


def _dirs(wave):
    """Leaf directories of a main wave (``w*``) or of a refinement step (``r*``, any cell)."""
    g13 = _c()
    if wave.startswith("w"):
        d = wave_dir(wave)
        return [(wave, d)] if d.exists() else []
    return [(w[0], g13.S2 / f"{wave}_{w[1]}_{w[2]}_{w[3]}") for w in WAVES
            if (g13.S2 / f"{wave}_{w[1]}_{w[2]}_{w[3]}").exists()]


def results(plan_value):
    """{arm: {wave: result}} over the completed Stage 2 leaves (main waves and refinement steps)."""
    out = {}
    known = set(plan_value["arms"]) | set(refinement_candidates(plan_value))
    for wave in [w[0] for w in WAVES] + ["r1", "r2", "r3", "r4"]:
        for cell_wave, d in _dirs(wave):
            for leaf in sorted(p for p in d.iterdir() if p.is_dir() and p.name not in ("worker", "private")):
                arm = next((a for a in known if leaf_name(a) == leaf.name), None)
                if arm is None:
                    continue
                r = _leaf_result(wave_spec(cell_wave)[4], leaf)
                if r is not None:
                    out.setdefault(arm, {})[cell_wave] = r
    return out


def refinement_candidates(plan_value):
    """Every pre-logged refinement point of the plan's first-principles arms (names only)."""
    out = []
    for a in plan_value["first_principles_arms"]:
        head, rest = a.split(":", 1)
        for h in {"geo": ("pw25", "pw75"), "geou": ("pwu25", "pwu75"), "rl1": ("rl15",), "rl2": ("rl15",),
                  "rl1w": ("rl15w",), "rl2w": ("rl15w",)}.get(head, ()):
            out.append(f"{h}:{rest}")
    return sorted(set(out))


def met(wave, r):
    w = wave_spec(wave)
    return r["accuracy"] >= w[7] and r.get("runaways", 0) <= RUNAWAY_MAX.get(wave, 10 ** 9)


def survived(wave, r):
    w = wave_spec(wave)
    return r["accuracy"] >= w[8] and r.get("runaways", 0) <= RUNAWAY_MAX.get(wave, 10 ** 9)


def is_fp(arm):
    from experiments import gate1_13_policy as p13
    return p13.parse_arm113(arm).first_principles


def score(arm, res, plan_value):
    ran = res.get(arm, {})
    margins = [ran[w]["accuracy"] - wave_spec(w)[7] for w in ran]
    order = plan_value["arms"].index(arm) if arm in plan_value["arms"] else len(plan_value["arms"])
    return dict(met=sum(met(w, ran[w]) for w in ran), ran=len(ran), mean=sum(margins) / len(margins) if margins
                else -1e9, min=min(margins) if margins else -1e9, fp=is_fp(arm), order=order,
                mean_accuracy=sum(ran[w]["accuracy"] for w in ran) / len(ran) if ran else None)


def rank_key(s):
    return (-s["mean"], -s["min"], s["order"])


def fill_key(s):
    return (-s["met"], -s["mean"], -s["min"], s["order"])


def decide_wave(wave, plan_value, res):
    """Arms to run in main wave ``wave`` from the completed earlier waves (mechanical)."""
    idx = [w[0] for w in WAVES].index(wave)
    arms = plan_value["arms"]
    if idx == 0:
        return list(arms), dict(note="all Stage 2 arms (3 first-principles + r1_gf_005)")
    prev = [w[0] for w in WAVES[:idx]]
    complete = [a for a in arms if all(p in res.get(a, {}) for p in prev)]
    scores = {a: score(a, res, plan_value) for a in complete}
    surv = [a for a in complete if all(survived(p, res[a][p]) for p in prev)]
    flag = None
    if wave == "w2":
        pick = surv
        if not pick:
            pick, flag = sorted(complete, key=lambda a: fill_key(scores[a]))[:2], "no_arm_meets_bars"
    elif wave == "w3":
        fp = sorted([a for a in surv if scores[a]["fp"]], key=lambda a: rank_key(scores[a]))[:3]
        pick = fp + [a for a in surv if not scores[a]["fp"]]
        if not pick:
            pick, flag = sorted(complete, key=lambda a: fill_key(scores[a]))[:2], "no_arm_meets_bars"
    else:
        pick = sorted(surv, key=lambda a: (0 if scores[a]["fp"] else 1,) + rank_key(scores[a]))[:2]
        if len(pick) < 2:
            rest = sorted([a for a in complete if a not in pick], key=lambda a: fill_key(scores[a]))
            pick = pick + rest[:2 - len(pick)]
            flag = "fewer_than_2_survivors_filled"
    return pick, dict(scores=scores, survivors=surv, flag=flag)


def eligible(res, arms):
    return [a for a in arms if all(w[0] in res.get(a, {}) for w in WAVES)
            and all(met(w[0], res[a][w[0]]) for w in WAVES)]


def refinement(plan_value, res):
    """None, or dict(arm, order, source, missed) of the single pre-logged refinement point."""
    fp = plan_value["first_principles_arms"]
    if eligible(res, fp):
        return None
    scores = {a: score(a, res, plan_value) for a in fp if a in res}
    for a in sorted(scores, key=lambda a: fill_key(scores[a])):
        ran = res[a]
        missed = [w for w in ran if not met(w, ran[w])]
        if len(missed) != 1:
            continue
        w = missed[0]
        r = ran[w]
        gap = wave_spec(w)[7] - r["accuracy"]
        narrow = gap <= NARROW[w]["pp"] and r.get("runaways", 0) <= NARROW[w].get("runaways", 10 ** 9)
        if not narrow:
            return dict(arm=None, source=a, missed=w, note="best first-principles arm's single miss is not narrow")
        head, rest = a.split(":", 1)
        point = None
        if head in ("geo", "geou"):
            beta = "75" if w == "w3" else "25"
            point = f"{'pw' if head == 'geo' else 'pwu'}{beta}:{rest}"
        elif head in ("rl1", "rl1w", "rl2", "rl2w"):
            wrow = head.endswith("w")
            other = {"rl1": "rl2", "rl2": "rl1", "rl1w": "rl2w", "rl2w": "rl1w"}[head] + ":" + rest
            alt = next((x for x in fp if x.split(":", 1)[0] in (("rl1w", "rl2w") if wrow else ("rl1", "rl2"))
                        and x != a), None) or other
            if w in res.get(alt, {}) and met(w, res[alt][w]):
                point = f"{'rl15w' if wrow else 'rl15'}:{rest}"
        if point is None:
            return dict(arm=None, source=a, missed=w, note="no pre-logged refinement point applies")
        order = [w] + [x[0] for x in WAVES if x[0] != w]
        return dict(arm=point, source=a, missed=w, gap_pp=gap, order=order)
    return dict(arm=None, note="no first-principles arm with exactly one missed bar")


def arms_cmd(args):
    g13 = _c()
    plan_value = _read(g13.S2 / "screen_plan.json")
    path = g13.S2 / f"decision_{args.wave}.json"
    if path.exists():
        arms = _read(path)["arms"]
    else:
        res = results(plan_value)
        arms, detail = decide_wave(args.wave, plan_value, res)
        _write_once(path, dict(wave=args.wave, arms=arms, results=res, detail=detail,
                               screen_plan_sha256=g13.sha(g13.S2 / "screen_plan.json")))
    print(" ".join(arms))


def refine_args(args):
    """Runner arguments of refinement step ``r<k>`` or SKIP."""
    g13 = _c()
    plan_value = _read(g13.S2 / "screen_plan.json")
    k = int(args.step[1:])
    path = g13.S2 / f"decision_{args.step}.json"
    if path.exists():
        print(_read(path)["args"])
        return
    res = results(plan_value)
    if k == 1:
        ref = refinement(plan_value, res)
    else:
        ref = _read(g13.S2 / "decision_r1.json").get("refinement")
    line, note = "SKIP", None
    if not ref or not ref.get("arm"):
        note = "no refinement" if not ref else ref.get("note")
    else:
        done = res.get(ref["arm"], {})
        prior = ref["order"][:k - 1]
        if any(p not in done for p in prior):
            note = "refinement stopped (an earlier refinement cell is missing)"
        elif any(not met(p, done[p]) for p in prior):
            note = "refinement stopped at the first missed bar"
        else:
            w = wave_spec(ref["order"][k - 1])
            out = g13.S2 / f"{args.step}_{w[1]}_{w[2]}_{w[3]}"
            masks = f" --record-masks {w[6]}" if w[6] else ""
            line = f"{w[1]} {w[2]} {w[3]} {out} --arms {ref['arm']} --mode {w[5]}{masks}"
    _write_once(path, dict(step=args.step, refinement=ref, args=line, note=note, results=res,
                           screen_plan_sha256=g13.sha(g13.S2 / "screen_plan.json")))
    print(line)


def choose(plan_value, res):
    """The unified winner (RULES['freeze'])."""
    ref = None
    r1 = _c().S2 / "decision_r1.json"
    if r1.exists():
        ref = (_read(r1).get("refinement") or {}).get("arm")
    cands = list(plan_value["arms"]) + ([ref] if ref else [])
    scores = {a: score(a, res, plan_value) for a in cands if a in res}
    elig = eligible(res, cands)
    fp_elig = sorted([a for a in elig if scores[a]["fp"]], key=lambda a: rank_key(scores[a]))
    if fp_elig:
        route = "first_principles_eligible" if fp_elig[0] in plan_value["arms"] else "refinement_eligible"
        return fp_elig[0], dict(route=route, scores=scores, eligible=elig)
    complete = [a for a in scores if scores[a]["ran"] == len(WAVES)]
    gf = [a for a in elig if not scores[a]["fp"]]
    if gf:
        g = gf[0]
        close = sorted([a for a in complete if scores[a]["fp"]
                        and scores[a]["mean_accuracy"] >= scores[g]["mean_accuracy"] - 0.5],
                       key=lambda a: rank_key(scores[a]))
        if close:
            return close[0], dict(route="first_principles_within_0.5pp_of_r1_gf", scores=scores, eligible=elig,
                                  probe=g)
        return g, dict(route="r1_gf_005_only_eligible_diagnostic_patch", scores=scores, eligible=elig)
    if not complete:
        return None, dict(route="no_complete_arm", scores=scores)
    best = sorted(complete, key=lambda a: (-scores[a]["met"], 0 if scores[a]["fp"] else 1) + rank_key(scores[a]))[0]
    return best, dict(route="no_arm_meets_all_bars", scores=scores, eligible=elig)


# ----------------------------------------------------------------------------- freeze

STAGE3 = (  # (cell, model, panel, point, kind, mode, record_masks, regime)
    ("llada/ruler32k/90", "llada", "ruler32k", 90, "ruler", "full", 20, "A"),
    ("llada/ruler32k/95", "llada", "ruler32k", 95, "ruler", "full", 20, "A"),
    ("llada/ruler4k/95", "llada", "ruler4k", 95, "ruler", "screen", 20, "A"),
    ("llada/humaneval/35", "llada", "humaneval", 35, "humaneval", "full", 0, "A"),
    ("llada/humaneval/50", "llada", "humaneval", 50, "humaneval", "full", 0, "A"),
    ("dg/humaneval/50", "dg", "humaneval", 50, "dg_humaneval", "full", 0, "A"),
    ("dg/graphwalks45k/256", "dg", "graphwalks45k", 256, "graphwalks", "full", 20, "A"),
    ("llada/ruler32k/97", "llada", "ruler32k", 97, "ruler", "full", 0, "B"),
    ("llada/ruler4k/97", "llada", "ruler4k", 97, "ruler", "screen", 20, "B"),
    ("dg/graphwalks45k/64", "dg", "graphwalks45k", 64, "graphwalks", "full", 20, "B"),
)
WAVE_OF = {CELL_OF[w]: w for w in CELL_OF}
G111B = "results/gate1_11b_verify_f1_lse_20261208/stage1_verify_accuracy/attempt001/"
G111B_SUBEM = {"llada/humaneval/50": G111B + "llada_humaneval_50_ctrl/sem_1_disc-afp8_dm-lse",
               "llada/ruler4k/95": G111B + "llada_ruler4k_95_ctrl/sem_1_disc-afp8_dm-lse",
               "llada/ruler4k/97": G111B + "llada_ruler4k_97_ctrl/sem_1_disc-afp8_dm-lse"}
G112_SUBEM = {"llada/humaneval/35": "results/gate1_12_l2mr_lossless_20261208/stage3_full_verify/attempt001/"
                                    "llada_humaneval_35_ctrl/sem_1_disc-afp8_dm-lse"}
G111B_BLAT = {"llada/ruler32k/95": (65, G111B + "llada_ruler32k_95_ctrl/sem_1_disc-afp8_dm-lse_n-65"),
              "dg/graphwalks45k/64": (96, G111B + "dg_graphwalks45k_64_ctrl/sem_1_disc-afp8_dm-lse_n-96")}
EM_LEAF = {"llada": "results/gate1_8_commit_sync_fast_20261205/stage3_full_verify/attempt001/"
                    "llada_ruler32k_95_em_blat_retry001/uniform_78",
           "llada4k": "results/gate1_8_commit_sync_fast_20261205/stage3_full_verify/attempt001/"
                      "llada_ruler4k_95_em_blat_fairpack/uniform_6",
           "dg": "results/gate1_7_dllm_native_alg_20261205/stage1_attribution_latency/attempt001/"
                 "dg_graphwalks45k_64_blat/uniformx_1.28125_plain"}


def freeze(args):
    g13 = _c()
    plan_value = _read(g13.S2 / "screen_plan.json")
    res = results(plan_value)
    winner, detail = choose(plan_value, res)
    if winner is None:
        raise SystemExit("no complete Stage 2 arm: cannot freeze")
    from experiments.gate1_13_policy import parse_arm113
    arm = parse_arm113(winner)
    fast = arm.disc == "fast"
    ctrl_b = "fsem:1" if fast else "sem:1:disc=afp8:dm=lse"
    cells = []
    for cell, model, panel, point, kind, mode, masks, regime in STAGE3:
        entry = dict(cell=cell, model=model, panel=panel, point=point, kind=kind, mode=mode, record_masks=masks,
                     regime=regime, out=str((g13.S3 / f"{model}_{panel}_{point}").relative_to(REPO)))
        w = WAVE_OF.get(cell)
        ran = res.get(winner, {}).get(w) if w else None
        if ran and wave_spec(w)[5] == mode and wave_spec(w)[6] >= masks:
            entry.update(reuse=ran["dir"], reuse_note="Stage 2 leaf of the frozen arm (same deterministic arm, "
                                                     "panel, mode and mask recording)")
        cells.append(entry)
    controls = []
    for cell, panel, point, kind, model in (("llada/humaneval/50", "humaneval", 50, "humaneval", "llada"),
                                            ("llada/ruler4k/95", "ruler4k", 95, "ruler", "llada"),
                                            ("llada/ruler4k/97", "ruler4k", 97, "ruler", "llada"),
                                            ("llada/humaneval/35", "humaneval", 35, "humaneval", "llada")):
        c = dict(cell=cell, name="subem_b", arm=ctrl_b, model=model, panel=panel, point=point, kind=kind,
                 mode="screen", out=str((g13.S3 / f"{model}_{panel}_{point}_ctrl").relative_to(REPO)),
                 optional=cell == "llada/humaneval/35")
        if not fast and cell in G111B_SUBEM:
            c.update(reuse=G111B_SUBEM[cell], reuse_note="Gate 1.11B same-discovery FP8-lse Sub-EM@B leaf (frozen "
                                                         "kernel e4fdf1e8, same discovery and budget)")
        if not fast and cell in G112_SUBEM:
            c.update(reuse=G112_SUBEM[cell], reuse_note="Gate 1.12 same-discovery FP8-lse Sub-EM@B leaf (frozen "
                                                        "kernel e4fdf1e8, same arm, discovery and budget)")
        controls.append(c)
    for cell, panel, point, kind, model in (("llada/ruler32k/95", "ruler32k", 95, "ruler", "llada"),
                                            ("dg/graphwalks45k/64", "graphwalks45k", 64, "graphwalks", "dg")):
        c = dict(cell=cell, name="subem_blat", arm=ctrl_b + ":n=<b_lat>", model=model, panel=panel, point=point,
                 kind=kind, mode="screen", out=str((g13.S3 / f"{model}_{panel}_{point}_ctrl").relative_to(REPO)),
                 b_lat_rule="b_lat.subem of the frozen arm's own-mask B = 1 latency state (fallback: smallest grid "
                            "budget, labeled)")
        if not fast:
            c.update(reuse_if_b_lat=G111B_BLAT[cell][0], reuse_candidate=G111B_BLAT[cell][1])
        controls.append(c)
    parity = None
    if fast:
        parity = dict(cell="llada/ruler4k/97", arm=winner.replace(":disc=fast", ":dm=lse"), mode="screen",
                      record_masks=0, out=str((g13.S2 / "parity_llada_ruler4k_97").relative_to(REPO)),
                      compare_to=res.get(winner, {}).get("w1", {}).get("dir"))
    value = dict(
        gate="1.13", decision="D-045", winner=winner, arm=arm.describe(), unified=True,
        first_principles=arm.first_principles,
        label=("first-principles zero-floor zero-cummin allocator" if arm.first_principles else
               "DIAGNOSTIC ENGINEERING PATCH (r1_gf_005 mechanism probe): no first-principles arm cleared Stage 2"),
        models=["LLaDA2.2-mini", "DiffusionGemma-26B-A4B"], route=detail["route"], selection=detail,
        stage2_results=res, screen_plan_sha256=g13.sha(g13.S2 / "screen_plan.json"),
        stage0_decision_sha256=plan_value["stage0_decision_sha256"], fast_lse_adopted=fast,
        kernel_sha256={p: g13.sha(REPO / p) for p in ("experiments/gate1_11_kernels.py",
                                                     "experiments/gate1_13_kernels.py")},
        stage3_cells=cells, controls=controls, parity_check=parity, rules=RULES,
        stage4=dict(
            llada_states=dict(llada_ruler32k_90=dict(masks="llada/ruler32k/90", batches=[1, 4, 8]),
                              llada_ruler32k_95=dict(masks="llada/ruler32k/95", batches=[1, 4, 8]),
                              llada_128k_90=dict(stress=True, length=131072, budget=204, batches=[1, 4, 8]),
                              llada_128k_95=dict(stress=True, length=131072, budget=102, batches=[1, 4, 8]),
                              llada_ruler4k_95=dict(masks="llada/ruler4k/95", batches=[1])),
            dg_states=dict(dg_gw45k_256=dict(masks="dg/graphwalks45k/256"),
                           dg_gw45k_64=dict(masks="dg/graphwalks45k/64"),
                           dg_128k_stress=dict(stress=True, length=131072, budget=102)),
            e2e=dict(skips=[0.95, 0.90], configs=["1x32768", "4x32768", "8x32768", "4x65536", "8x65536",
                                                  "1x131072", "4x131072"], skip_parity=True)),
        note="Stage 2 cells are exposed development cohorts; reusing the frozen arm's Stage 2 leaves in Stage 3 is "
             "deterministic replay (same code, arm, panel, mode), labeled per cell.")
    g13.S3.mkdir(parents=True, exist_ok=True)
    _write_once(g13.S3 / "frozen_winner_spec.json", value)
    print(winner, detail["route"])


def status(args):
    g13 = _c()
    plan_value = _read(g13.S2 / "screen_plan.json")
    res = results(plan_value)
    print(json.dumps({a: {w: (round(v["accuracy"], 2), v.get("runaways")) for w, v in r.items()}
                      for a, r in res.items()}, indent=1))
    print("eligible", eligible(res, list(res)))


# ----------------------------------------------------------------------------- queue helpers (Stage 2 parity, 3, 4)

def _frozen():
    return _read(_c().S3 / "frozen_winner_spec.json")


def parity_args(args):
    f = _frozen()
    p = f.get("parity_check")
    if not p:
        print("SKIP")
        return
    print(f"llada ruler4k 97 {REPO / p['out']} --arms {p['arm']} --mode {p['mode']}")


def winner_leaf(cell):
    f = _frozen()
    c = next(x for x in f["stage3_cells"] if x["cell"] == cell)
    return c.get("reuse") or f"{c['out']}/{leaf_name(f['winner'])}"


def stage3_args(args):
    f = _frozen()
    c = next(x for x in f["stage3_cells"] if x["cell"] == args.cell)
    if c.get("reuse"):
        print("SKIP")
        return
    extra = f" --record-masks {c['record_masks']}" if c["record_masks"] else ""
    print(f"{c['model']} {c['panel']} {c['point']} {REPO / c['out']} --arms {f['winner']} --mode {c['mode']}{extra}")


def blat(args):
    g13 = _c()
    state = {"llada/ruler32k/95": g13.S4 / "latency_llada/state_llada_ruler32k_95_b1.json",
             "dg/graphwalks45k/64": g13.S4 / "latency_dg/state_dg_gw45k_64_b1.json"}[args.cell]
    path = g13.S3 / f"blat_{args.cell.replace('/', '_')}.json"
    if not path.exists():
        st = _read(state)
        n = st["b_lat"]["subem"]
        fallback = n is None
        n = min(st["budgets"]) if fallback else n
        _write_once(path, dict(source=str(state.relative_to(REPO)), b_lat=st["b_lat"], budget=st["budget"],
                               budgets=st["budgets"], n=n, fallback_min_grid=fallback))
    print(_read(path)["n"])


def control_args(args):
    f = _frozen()
    c = next(x for x in f["controls"] if x["cell"] == args.cell and x["name"] == args.name)
    if c.get("reuse"):
        print("SKIP")
        return
    arm = c["arm"]
    if c["name"] == "subem_blat":
        b = _read(_c().S3 / f"blat_{args.cell.replace('/', '_')}.json")
        if c.get("reuse_if_b_lat") is not None and b["n"] == c["reuse_if_b_lat"] and not b["fallback_min_grid"]:
            print("SKIP")
            return
        arm = arm.replace("<b_lat>", str(b["n"]))
    print(f"{c['model']} {c['panel']} {c['point']} {REPO / c['out']} --arms {arm} --mode {c['mode']}")


def latency_plan(args):
    g13 = _c()
    f = _frozen()
    st = f["stage4"]["llada_states" if args.model == "llada" else "dg_states"]
    out = {}
    hist = winner_leaf("llada/ruler32k/95" if args.model == "llada" else "dg/graphwalks45k/64")
    for label, spec in st.items():
        em = EM_LEAF["llada4k" if "4k" in label else args.model]
        if spec.get("stress"):
            out[label] = dict(model=args.model, kind="stress", length=spec["length"], budget=spec["budget"], seed=11,
                              winner_leaf=hist, em_leaf=em)
        else:
            leaf = winner_leaf(spec["masks"])
            out[label] = dict(model=args.model, kind="real", masks=leaf, winner_leaf=leaf, em_leaf=em)
    out["_note"] = ("Gate 1.13 own-mask latency of the frozen arm " + f["winner"] + "; em_leaf entries as the "
                    "Gate 1.11 stage1_plan.json (canonical EM refresh histograms); 128K states are planted-stress "
                    "geometries with the frozen rule's own maps")
    g13.S4.mkdir(parents=True, exist_ok=True)
    path = g13.S4 / f"latency_plan_{args.model}.json"
    if not path.exists():
        _write_once(path, out)
    batched = [k for k, v in st.items() if len(v.get("batches", [1])) > 1]
    print(" ".join(k for k in st), "|", " ".join(batched))


def leaf_cmd(args):
    print(REPO / winner_leaf(args.cell))


def winner_cmd(args):
    print(_frozen()["winner"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    a = sub.add_parser("arms")
    a.add_argument("wave", choices=[w[0] for w in WAVES])
    a = sub.add_parser("refine-args")
    a.add_argument("step", choices=["r1", "r2", "r3", "r4"])
    for name in ("freeze", "status", "winner", "parity-args"):
        sub.add_parser(name)
    for name in ("stage3-args", "blat", "leaf"):
        x = sub.add_parser(name)
        x.add_argument("cell")
    x = sub.add_parser("control-args")
    x.add_argument("cell")
    x.add_argument("name")
    x = sub.add_parser("latency-plan")
    x.add_argument("model", choices=("llada", "dg"))
    args = parser.parse_args()
    dict(plan=plan, arms=arms_cmd, freeze=freeze, status=status, winner=winner_cmd, leaf=leaf_cmd, blat=blat,
         **{"refine-args": refine_args, "stage3-args": stage3_args, "control-args": control_args,
            "latency-plan": latency_plan, "parity-args": parity_args})[args.cmd](args)


if __name__ == "__main__":
    main()
