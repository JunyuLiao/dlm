"""Gate 1.12 Stage 2 live screen ``L2-MR x {lse, amax}``: pre-registration, mechanical wave pruning, the single
pre-logged refinement round and the unified freeze. Every decision file is write-once; queue jobs call this
module between GPU workers (CPU only).

``plan``         reads ``stage0_forensic/attempt001/stage0_decision.json`` and writes ``screen_plan.json`` (arms,
                 waves, bars, pruning / selection / refinement rules) before any Stage 2 generation.
``arms <wave>``  records ``decision_<wave>.json`` from the completed earlier waves and prints the arms to run in
                 ``<wave>`` (``w1`` .. ``w4``, ``r1`` .. ``r4`` for the refinement round; empty = skip).
``freeze``       writes ``stage3_full_verify/attempt001/frozen_winner_spec.json`` (one arm for both models, the
                 Stage 3 cells, controls, reused Stage 2 leaves and the Stage 4 latency / E2E plan).
``status``       read-only summary of the Stage 2 leaves.
"""
import argparse
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True

WAVES = (  # (wave, model, panel, point, kind, mode, record_masks, bar, max_arms)
    ("w1", "llada", "ruler32k", 95, "ruler", "full", 20, 89.5, 4),
    ("w2", "llada", "ruler4k", 97, "ruler", "screen", 20, 72.0, 4),
    ("w3", "dg", "graphwalks45k", 256, "graphwalks", "full", 20, 45.0, 3),
    ("w4", "llada", "humaneval", 50, "humaneval", "full", 0, 80.0, 3),
)
SHORT = {"l2_unit": "l2u", "l2_rowmax": "l2x", "l2_rowmean": "l2m"}
RULES = dict(
    survive="After each wave an arm survives if it meets the bar of every Stage 2 cell it has run. If no arm "
            "survives, the two arms with the highest mean margin (accuracy - bar, over the cells run) continue, "
            "flagged no_arm_meets_bars, so the freeze has complete data. A wave runs at most max_arms survivors, "
            "ranked by mean margin, then minimum margin, then lse before amax, then the Stage 0 form order.",
    select="Eligible = ran all four cells and met all four bars. Rank eligible arms by mean margin, then minimum "
           "margin, then lse before amax, then Stage 0 form order. lse is the default estimator: a top-ranked amax "
           "arm is chosen only if it clears every bar on both models AND is within 1.0 pp of its same-form lse "
           "partner on DG GW-45K B=256 and LLaDA RULER4K-97 (amax >= lse - 1.0 on each cell the lse partner ran); "
           "otherwise the next-ranked arm is considered.",
    refine="Exactly one pre-logged refinement round, only if no arm is eligible after w4: the best Stage 2 arm "
           "(most bars met, then mean margin, then the survive tie-breaks) re-runs with a one-tile per-unit floor "
           "(':fl=1', the minimal non-zero floor; everything else unchanged) through the same four cells in the same "
           "order, stopping at the first missed bar. If it is eligible it is the winner; otherwise the winner is the "
           "best complete arm by (bars met, mean margin) and Stage 3 reports the honest result.",
    unified="One arm (same name, selector, estimator, discovery, cap, floor) is frozen for LLaDA2.2-mini and "
            "DiffusionGemma-26B-A4B.",
)


def _c():
    from experiments import gate1_12_common as g12
    return g12


def leaf_name(arm):
    return arm.replace(":", "_").replace("=", "-")


def wave_dir(wave):
    w = next(x for x in WAVES if x[0] == ("w" + wave[1:]))
    return _c().S2 / f"{wave}_{w[1]}_{w[2]}_{w[3]}"


def _write_once(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=1, sort_keys=True)
        f.write("\n")


def plan(args):
    g12 = _c()
    dec = json.loads((g12.S0 / "stage0_decision.json").read_text())
    forms = dec["stage2_forms"]
    disc = dec["discovery_choice"]
    if disc not in ("afp8", "afp8t0"):
        disc = "afp8"                         # a per-tile scale would need a new kernel: not adopted in Gate 1.12
    suffix = ":disc=afp8t0" if disc == "afp8t0" else ""
    arms = [f"{SHORT[f]}:2:dm={dm}{suffix}" for f in forms for dm in ("lse", "amax")]
    for a in arms:
        from experiments.gate1_12_policy import parse_arm112
        parse_arm112(a)
    value = dict(gate="1.12", decision="D-043", stage0_decision=str((g12.S0 / "stage0_decision.json").relative_to(REPO)),
                 stage0_decision_sha256=g12.sha(g12.S0 / "stage0_decision.json"), forms=forms, discovery=disc,
                 arms=arms, waves=[dict(wave=w[0], model=w[1], panel=w[2], point=w[3], kind=w[4], mode=w[5],
                                        record_masks=w[6], bar=w[7], max_arms=w[8]) for w in WAVES],
                 rules=RULES, cohorts="exposed development cohorts only (LLaDA RULER32K n=26, RULER4K n=130, "
                                      "HumanEval n=164; DG GW-45K n=15); Gate 2 reserves sealed",
                 method="parameter-free convex L2-MR: global top-K of L2 marginal-residual priorities, zero floor, "
                        "cap 2B, exact bos_subtract, r = 4, zero offline epsilon, all query rows")
    g12.S2.mkdir(parents=True, exist_ok=True)
    _write_once(g12.S2 / "screen_plan.json", value)
    print(" ".join(arms))


def _accuracy(kind, directory):
    from experiments import gate1_7_analysis as a17
    from experiments import gate1_7_report as r17
    d = Path(directory)
    if not (d / "final_complete.json").exists():
        return None
    try:
        return a17.summarize(r17.load(kind, d))["accuracy"]
    except Exception:
        return None


def results(plan_value):
    """{arm: {wave: accuracy}} over the completed Stage 2 leaves (main and refinement waves)."""
    out = {}
    for w in WAVES:
        for wave in (w[0], "r" + w[0][1:]):
            d = wave_dir(wave)
            if not d.exists():
                continue
            for leaf in sorted(p for p in d.iterdir() if p.is_dir() and p.name not in ("worker", "private")):
                arm = next((a for a in _all_arms(plan_value) if leaf_name(a) == leaf.name), None)
                if arm is None:
                    continue
                acc = _accuracy(w[4], leaf)
                if acc is not None:
                    out.setdefault(arm, {})[w[0]] = dict(accuracy=acc, dir=str(leaf.relative_to(REPO)))
    return out


def _all_arms(plan_value):
    return plan_value["arms"] + [a + ":fl=1" for a in plan_value["arms"]]


def _bars():
    return {w[0]: w[7] for w in WAVES}


def _score(arm, res, plan_value):
    bars = _bars()
    ran = res.get(arm, {})
    margins = [ran[w]["accuracy"] - bars[w] for w in ran]
    met = sum(m >= 0 for m in margins)
    mean = sum(margins) / len(margins) if margins else -1e9
    low = min(margins) if margins else -1e9
    base = arm.replace(":fl=1", "")
    form_rank = plan_value["forms"].index(next(f for f, s in SHORT.items() if base.startswith(s + ":")))
    return dict(met=met, ran=len(margins), all_met=met == len(margins), mean=mean, min=low,
                lse=":dm=lse" in arm, form_rank=form_rank)


def _rank_key(s):
    return (-s["mean"], -s["min"], 0 if s["lse"] else 1, s["form_rank"])


def decide_arms(wave, plan_value, res):
    """Arms to run in ``wave`` from the completed earlier waves (mechanical)."""
    idx = int(wave[1:]) - 1
    w = WAVES[idx]
    if wave.startswith("w"):
        cand = list(plan_value["arms"])
        if idx == 0:
            return cand, dict(note="all Stage 2 arms")
        prev = [x[0] for x in WAVES[:idx]]
        complete = [a for a in cand if all(p in res.get(a, {}) for p in prev)]
        scores = {a: _score(a, res, plan_value) for a in complete}
        survivors = [a for a in complete if scores[a]["all_met"]]
        flag = None
        if not survivors:
            survivors = sorted(complete, key=lambda a: _rank_key(scores[a]))[:2]
            flag = "no_arm_meets_bars"
        survivors = sorted(survivors, key=lambda a: _rank_key(scores[a]))[:w[8]]
        return survivors, dict(scores=scores, flag=flag)
    # refinement waves
    ref = refinement_arm(plan_value, res)
    if ref is None:
        return [], dict(note="no refinement (an arm is eligible)" if wave == "r1" else "no refinement")
    prev = [x[0] for x in WAVES[:idx]]
    ran = res.get(ref, {})
    if not all(p in ran for p in prev):
        return [], dict(note="refinement stopped (an earlier refinement cell is missing)", arm=ref)
    if any(ran[p]["accuracy"] < _bars()[p] for p in prev):
        return [], dict(note="refinement stopped at the first missed bar", arm=ref)
    return [ref], dict(arm=ref)


def eligible(plan_value, res, arms=None):
    out = []
    for a in (arms or plan_value["arms"]):
        ran = res.get(a, {})
        if all(w[0] in ran for w in WAVES) and all(ran[w[0]]["accuracy"] >= w[7] for w in WAVES):
            out.append(a)
    return out


def refinement_arm(plan_value, res):
    """None if a main Stage 2 arm is eligible after w4, else the fl=1 refinement of the best Stage 2 arm."""
    if eligible(plan_value, res):
        return None
    scores = {a: _score(a, res, plan_value) for a in plan_value["arms"] if a in res}
    if not scores:
        return None
    best = sorted(scores, key=lambda a: (-scores[a]["met"],) + _rank_key(scores[a]))[0]
    return best + ":fl=1"


def choose(plan_value, res):
    """The unified winner (see RULES['select'] / RULES['refine'])."""
    elig = eligible(plan_value, res)
    scores = {a: _score(a, res, plan_value) for a in res}
    trail = []
    for a in sorted(elig, key=lambda a: _rank_key(scores[a])):
        if ":dm=amax" in a:
            partner = a.replace(":dm=amax", ":dm=lse")
            pr = res.get(partner, {})
            ok = all(res[a][w]["accuracy"] >= pr[w]["accuracy"] - 1.0 for w in ("w2", "w3") if w in pr)
            trail.append(dict(arm=a, amax_within_1pp_of_lse=ok, partner=partner))
            if not ok:
                continue
        return a, dict(route="eligible", trail=trail, scores=scores)
    ref = refinement_arm(plan_value, res)
    if ref is not None and eligible(plan_value, res, [ref]):
        return ref, dict(route="refinement_eligible", scores=scores)
    complete = [a for a in res if all(w[0] in res[a] for w in WAVES)]
    if not complete:
        return None, dict(route="no_complete_arm", scores=scores)
    best = sorted(complete, key=lambda a: (-scores[a]["met"],) + _rank_key(scores[a]))[0]
    return best, dict(route="best_complete_no_arm_meets_all_bars", scores=scores)


def arms_cmd(args):
    g12 = _c()
    plan_value = json.loads((g12.S2 / "screen_plan.json").read_text())
    path = g12.S2 / f"decision_{args.wave}.json"
    if path.exists():
        arms = json.loads(path.read_text())["arms"]
    else:
        res = results(plan_value)
        arms, detail = decide_arms(args.wave, plan_value, res)
        _write_once(path, dict(wave=args.wave, arms=arms, results=res, detail=detail,
                               screen_plan_sha256=g12.sha(g12.S2 / "screen_plan.json")))
    print(" ".join(arms))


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
WAVE_OF = {"llada/ruler32k/95": "w1", "llada/ruler4k/97": "w2", "dg/graphwalks45k/256": "w3",
           "llada/humaneval/50": "w4"}
G111B_SUBEM = {"llada/humaneval/50": "results/gate1_11b_verify_f1_lse_20261208/stage1_verify_accuracy/attempt001/"
                                     "llada_humaneval_50_ctrl/sem_1_disc-afp8_dm-lse",
               "llada/ruler4k/95": "results/gate1_11b_verify_f1_lse_20261208/stage1_verify_accuracy/attempt001/"
                                   "llada_ruler4k_95_ctrl/sem_1_disc-afp8_dm-lse",
               "llada/ruler4k/97": "results/gate1_11b_verify_f1_lse_20261208/stage1_verify_accuracy/attempt001/"
                                   "llada_ruler4k_97_ctrl/sem_1_disc-afp8_dm-lse"}
G111B_BLAT = {"llada/ruler32k/95": (65, "results/gate1_11b_verify_f1_lse_20261208/stage1_verify_accuracy/attempt001/"
                                        "llada_ruler32k_95_ctrl/sem_1_disc-afp8_dm-lse_n-65"),
              "dg/graphwalks45k/64": (96, "results/gate1_11b_verify_f1_lse_20261208/stage1_verify_accuracy/attempt001/"
                                          "dg_graphwalks45k_64_ctrl/sem_1_disc-afp8_dm-lse_n-96")}


def freeze(args):
    g12 = _c()
    plan_value = json.loads((g12.S2 / "screen_plan.json").read_text())
    res = results(plan_value)
    winner, detail = choose(plan_value, res)
    if winner is None:
        raise SystemExit("no complete Stage 2 arm: cannot freeze")
    from experiments.gate1_12_policy import parse_arm112
    arm = parse_arm112(winner)
    same_disc_ctrl = f"sem:1:disc=afp8:dm={arm.dmode}"
    reuse_g111b_ctrl = arm.dmode == "lse" and arm.disc == "afp8"
    cells = []
    for cell, model, panel, point, kind, mode, masks, regime in STAGE3:
        entry = dict(cell=cell, model=model, panel=panel, point=point, kind=kind, mode=mode, record_masks=masks,
                     regime=regime, out=str((g12.S3 / f"{model}_{panel}_{point}").relative_to(REPO)))
        w = WAVE_OF.get(cell)
        ran = res.get(winner, {}).get(w) if w else None
        wave_spec = next((x for x in WAVES if x[0] == w), None)
        if ran and wave_spec[5] == mode and wave_spec[6] >= masks:
            entry.update(reuse=ran["dir"], reuse_note="Stage 2 leaf of the frozen arm (same deterministic arm, "
                                                     "panel, mode and mask recording)")
        cells.append(entry)
    controls = []
    for cell, panel, point, kind, model in (("llada/humaneval/50", "humaneval", 50, "humaneval", "llada"),
                                            ("llada/ruler4k/95", "ruler4k", 95, "ruler", "llada"),
                                            ("llada/ruler4k/97", "ruler4k", 97, "ruler", "llada"),
                                            ("llada/humaneval/35", "humaneval", 35, "humaneval", "llada")):
        c = dict(cell=cell, name="subem_b", arm=same_disc_ctrl, model=model, panel=panel, point=point, kind=kind,
                 mode="screen", out=str((g12.S3 / f"{model}_{panel}_{point}_ctrl").relative_to(REPO)),
                 optional=cell == "llada/humaneval/35")
        if reuse_g111b_ctrl and cell in G111B_SUBEM:
            c.update(reuse=G111B_SUBEM[cell], reuse_note="Gate 1.11B same-discovery FP8-LSE Sub-EM@B leaf (frozen "
                                                         "kernel e4fdf1e8, same discovery and budget)")
        controls.append(c)
    for cell, panel, point, kind, model in (("llada/ruler32k/95", "ruler32k", 95, "ruler", "llada"),
                                            ("dg/graphwalks45k/64", "graphwalks45k", 64, "graphwalks", "dg")):
        c = dict(cell=cell, name="subem_blat", arm=same_disc_ctrl + ":n=<b_lat>", model=model, panel=panel,
                 point=point, kind=kind, mode="screen",
                 out=str((g12.S3 / f"{model}_{panel}_{point}_ctrl").relative_to(REPO)),
                 b_lat_rule="b_lat.subem of the frozen arm's own-mask B = 1 latency state (fallback: smallest grid "
                            "budget, labeled)")
        if reuse_g111b_ctrl:
            c.update(reuse_if_b_lat=G111B_BLAT[cell][0], reuse_candidate=G111B_BLAT[cell][1])
        controls.append(c)
    value = dict(
        gate="1.12", decision="D-043", winner=winner, arm=arm.describe(), unified=True,
        models=["LLaDA2.2-mini", "DiffusionGemma-26B-A4B"], route=detail["route"], selection=detail,
        stage2_results=res, screen_plan_sha256=g12.sha(g12.S2 / "screen_plan.json"),
        stage0_decision_sha256=plan_value["stage0_decision_sha256"], kernel_sha256={
            "experiments/gate1_11_kernels.py": g12.sha(REPO / "experiments/gate1_11_kernels.py"),
            "experiments/gate1_12_kernels.py": g12.sha(REPO / "experiments/gate1_12_kernels.py")},
        stage3_cells=cells, controls=controls, rules=RULES,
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
    g12.S3.mkdir(parents=True, exist_ok=True)
    _write_once(g12.S3 / "frozen_winner_spec.json", value)
    print(winner, detail["route"])


def status(args):
    g12 = _c()
    plan_value = json.loads((g12.S2 / "screen_plan.json").read_text())
    res = results(plan_value)
    print(json.dumps({a: {w: round(v["accuracy"], 2) for w, v in r.items()} for a, r in res.items()}, indent=1))
    print("eligible", eligible(plan_value, res), "refinement", refinement_arm(plan_value, res))


# ----------------------------------------------------------------------------- queue helpers (Stage 3 / 4)

def _frozen():
    g12 = _c()
    return json.loads((g12.S3 / "frozen_winner_spec.json").read_text())


def winner_leaf(cell):
    """The frozen arm's leaf for ``cell`` (the reused Stage 2 leaf or the Stage 3 one)."""
    f = _frozen()
    c = next(x for x in f["stage3_cells"] if x["cell"] == cell)
    return c.get("reuse") or f"{c['out']}/{leaf_name(f['winner'])}"


def stage3_args(args):
    """Runner arguments for one Stage 3 winner cell, or SKIP (reused Stage 2 leaf)."""
    f = _frozen()
    c = next(x for x in f["stage3_cells"] if x["cell"] == args.cell)
    if c.get("reuse"):
        print("SKIP")
        return
    extra = f" --record-masks {c['record_masks']}" if c["record_masks"] else ""
    print(f"{c['model']} {c['panel']} {c['point']} {REPO / c['out']} --arms {f['winner']} --mode {c['mode']}{extra}")


def blat(args):
    """B_lat record for a Sub-EM@B_lat control from the frozen arm's own-mask B = 1 latency state."""
    g12 = _c()
    state = {"llada/ruler32k/95": g12.S4 / "latency_llada/state_llada_ruler32k_95_b1.json",
             "dg/graphwalks45k/64": g12.S4 / "latency_dg/state_dg_gw45k_64_b1.json"}[args.cell]
    path = g12.S3 / f"blat_{args.cell.replace('/', '_')}.json"
    if not path.exists():
        st = json.loads(state.read_text())
        n = st["b_lat"]["subem"]
        fallback = n is None
        n = min(st["budgets"]) if fallback else n
        _write_once(path, dict(source=str(state.relative_to(REPO)), b_lat=st["b_lat"], budget=st["budget"],
                               budgets=st["budgets"], n=n, fallback_min_grid=fallback))
    print(json.loads(path.read_text())["n"])


def control_args(args):
    """Runner arguments for one Stage 3 control, or SKIP (reused leaf / optional control over budget)."""
    f = _frozen()
    c = next(x for x in f["controls"] if x["cell"] == args.cell and x["name"] == args.name)
    if c.get("reuse"):
        print("SKIP")
        return
    arm = c["arm"]
    if c["name"] == "subem_blat":
        g12 = _c()
        b = json.loads((g12.S3 / f"blat_{args.cell.replace('/', '_')}.json").read_text())
        if c.get("reuse_if_b_lat") is not None and b["n"] == c["reuse_if_b_lat"] and not b["fallback_min_grid"]:
            print("SKIP")
            return
        arm = arm.replace("<b_lat>", str(b["n"]))
    print(f"{c['model']} {c['panel']} {c['point']} {REPO / c['out']} --arms {arm} --mode {c['mode']}")


EM_LEAF = {"llada": "results/gate1_8_commit_sync_fast_20261205/stage3_full_verify/attempt001/"
                    "llada_ruler32k_95_em_blat_retry001/uniform_78",
           "llada4k": "results/gate1_8_commit_sync_fast_20261205/stage3_full_verify/attempt001/"
                      "llada_ruler4k_95_em_blat_fairpack/uniform_6",
           "dg": "results/gate1_7_dllm_native_alg_20261205/stage1_attribution_latency/attempt001/"
                 "dg_graphwalks45k_64_blat/uniformx_1.28125_plain"}


def latency_plan(args):
    """Write ``stage4_latency_e2e/attempt001/latency_plan_<model>.json`` from the frozen spec (own masks)."""
    g12 = _c()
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
    out["_note"] = ("Gate 1.12 own-mask latency of the frozen arm " + f["winner"] + "; em_leaf entries as the "
                    "Gate 1.11 stage1_plan.json (canonical EM refresh histograms); 128K states are planted-stress "
                    "geometries with the frozen rule's own maps")
    g12.S4.mkdir(parents=True, exist_ok=True)
    path = g12.S4 / f"latency_plan_{args.model}.json"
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
    a.add_argument("wave", choices=[w[0] for w in WAVES] + ["r" + w[0][1:] for w in WAVES])
    sub.add_parser("freeze")
    sub.add_parser("status")
    sub.add_parser("winner")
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
         **{"stage3-args": stage3_args, "control-args": control_args, "latency-plan": latency_plan})[args.cmd](args)


if __name__ == "__main__":
    main()
