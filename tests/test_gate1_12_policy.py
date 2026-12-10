"""Gate 1.12 policy / runner / Stage 0 unit tests (CPU): arm grammar, plan (no floor, cap 2B), worker guards
(exposed cohorts only, whole cohorts, allowed arms), CPU refresh through the policies, and the Stage 0 shared scorer,
metrics and pre-registered decision rule."""
import argparse
import json
import math

import pytest
import torch

from experiments import gate1_12_common as g12
from experiments import gate1_12_kernels as k12
from experiments import gate1_12_policy as p12
from experiments import gate1_12_stage0 as s0


def test_parse_l2_arm_defaults_and_options():
    a = p12.parse_arm112("l2u:2")
    assert (a.select, a.rank, a.cap, a.floor, a.disc, a.bos, a.dmode, a.budget) == \
        ("l2u", "l2_unit", 2.0, "0", "afp8", True, "lse", 1.0)
    assert a.is_l2 and a.describe()["query_subsampling"] is False and a.describe()["floor_used"] == 0
    b = p12.parse_arm112("l2x:2:dm=amax:disc=afp8t0:bos=0:fl=1")
    assert (b.rank, b.dmode, b.disc, b.bos, b.floor) == ("l2_rowmax", "amax", "afp8t0", False, "1")
    assert p12.parse_arm112("l2m:2:disc=exact").rank == "l2_rowmean"


@pytest.mark.parametrize("name", ["l2u:2:disc=exact:dm=amax", "l2u:2:fl=q", "l2u:2:eps=0.1", "l2u", "l2u:2:3",
                                  "l2u:2:disc=fp8", "l2u:2:dm=max"])
def test_parse_l2_arm_rejects(name):
    with pytest.raises(KeyError):
        p12.parse_arm112(name)


def test_non_l2_names_fall_through_to_gate111():
    a = p12.parse_arm112(g12.DRIVER_ARM)
    assert type(a).__name__ == "Arm111" and a.select == "f1" and a.dmode == "lse"
    s = p12.parse_arm112("sem:1:disc=afp8:dm=lse:n=65")
    assert s.select == "sem" and s.tiles == 65
    assert p12.is_gate112("l2u:2") and p12.is_gate112("sem:1:disc=afp8:dm=amax")


@pytest.mark.parametrize("budget,optional", [(26, 500), (1, 60), (64, 700), (256, 600), (5, 4)])
def test_plan_has_no_floor_and_cap_2b(budget, optional):
    quota, cap, floor = p12.plan(p12.parse_arm112("l2u:2"), budget, optional)
    assert quota == min(optional, budget) and cap == min(optional, max(3, 2 * budget)) and floor == 0


def test_llada_runner_allowed_arms_and_guard():
    from experiments import gate1_12_llada_runner as r12
    for ok in ("l2u:2:dm=lse", "l2x:2:dm=amax", g12.DRIVER_ARM, "sem:1:disc=afp8:dm=lse",
               "sem:1:disc=afp8:dm=amax:n=65"):
        assert r12.allowed_arm(ok)
    for bad in ("f1:2:fl=q:bos=1:disc=afp8:dm=amax", "fm:2:disc=afp8", "sem:1:disc=afp8:dm=lse:n=x",
                "m3:R3", "dense"):
        assert not r12.allowed_arm(bad)
    ns = lambda **kw: argparse.Namespace(**dict(dict(panel="ruler32k", target=95, limit=0, arms=["l2u:2"]), **kw))
    r12.guard(ns())
    for kw in (dict(target=93), dict(panel="ruler4k", target=90), dict(panel="humaneval", target=60), dict(limit=3),
               dict(arms=["f1:2"])):
        with pytest.raises(SystemExit):
            r12.guard(ns(**kw))


def test_dg_runner_guard():
    from experiments import gate1_12_dg_runner as r12dg
    r12dg.guard(["graphwalks45k", "256", "out", "--arms", "l2u:2:dm=lse", "--mode", "full"])
    r12dg.guard(["humaneval", "50", "out", "--arms", "sem:1:disc=afp8:dm=lse"])
    for argv in (["graphwalks45k", "128", "out", "--arms", "l2u:2"], ["graphwalks90k", "64", "out", "--arms", "l2u:2"],
                 ["humaneval", "50", "out", "--arms", "l2u:2", "--limit", "3"],
                 ["humaneval", "50", "out", "--arms", "l2u:2", "--ids", "1"],
                 ["humaneval", "50", "out", "--arms", "m3:R3"]):
        with pytest.raises(SystemExit):
            r12dg.guard(argv)


def test_exposed_panels_only():
    assert g12.LLADA_PANELS == {("humaneval", 35), ("humaneval", 50), ("ruler32k", 90), ("ruler32k", 95),
                                ("ruler32k", 97), ("ruler4k", 95), ("ruler4k", 97)}
    assert g12.DG_PANELS == {("graphwalks45k", 64), ("graphwalks45k", 256), ("humaneval", 50)}
    assert g12.WORKER_CUTOFF_HOURS == 11.5 and g12.HARD_CAP_HOURS == 12.0


def _policy(cls, name):
    return cls(p12.parse_arm112(name), kv_heads=4 if cls is p12.Policy112 else 2, record_masks=0)


@pytest.mark.parametrize("name", ["l2u:2:disc=exact", "l2x:2:disc=exact", "l2m:2:disc=exact:bos=0"])
def test_llada_policy_cpu_refresh_matches_reference(name):
    torch.manual_seed(0)
    tiles, m0 = 40, 39
    q = torch.randn(16, 32, 128)
    k = torch.randn(4, 64 * tiles - 10, 128)
    lm = torch.randn(16, tiles, 32) * 3
    pol = _policy(p12.Policy112, name)
    pol.reset_request()
    keep = pol.refresh19(3, q, k, k.shape[1], range(m0, tiles), 5, 0.088, discover=lambda: lm)
    arm = pol.arm
    ref = k12.l2mr_reference(lm, range(m0, tiles), 10, 16 * 5, mode=arm.rank, tiles=tiles,
                             mandatory_tiles=range(m0, tiles), bos=arm.bos, q=q, k=k, scale=0.088)
    assert torch.equal(keep, ref) and int(keep[:, :m0].sum()) == 80
    assert pol.cycle[3]["kind"] == "full"


def test_llada_policy_non_l2_arm_uses_gate111_path(monkeypatch):
    pol = _policy(p12.Policy112, g12.DRIVER_ARM)
    called = {}

    def fake(self, *a, **kw):
        called["yes"] = True
        return "inherited"
    monkeypatch.setattr(p12.p11.Policy111, "refresh19", fake)
    assert pol.refresh19(0, None, None, 0, range(0, 1), 1, 1., discover=None) == "inherited" and called


def test_dg_policy_cpu_refresh_exact_with_phantom(monkeypatch):
    torch.manual_seed(1)
    tiles, m0, n = 30, 26, 256
    q = torch.randn(16, n, 512)
    units = 16 * 2
    lm = torch.randn(units, tiles, 128) * 3
    bos = torch.randn(units, 128)
    pol = _policy(p12.Policy112DG, "l2u:2:disc=exact")
    pol.reset_request()
    monkeypatch.setattr(pol, "bos_logits", lambda q, d: bos)
    keep = pol.refresh(5, q, 64 * tiles - 3, range(m0, tiles), 4, kind="full", discover=lambda: lm)
    ext = k12.k9.bos_phantom(lm, bos)
    ref = k12.l2mr_reference(ext, range(m0, tiles + 1), 8, units * 4, mode="l2_unit", tiles=tiles,
                             mandatory_tiles=range(m0, tiles))
    assert torch.equal(keep, ref) and int(keep[:, :m0].sum()) == units * 4


# ----------------------------------------------------------------------------- Stage 0

def test_stage0_scores_all_matches_reference_for_every_selector():
    torch.manual_seed(2)
    lm = torch.randn(16, 50, 32) * 3
    mand = range(49, 50)
    bos = torch.randn(16, 32)
    ids, vals = s0.scores_all(lm, mand, 12, bos)
    for name, sel in s0.SELECTORS.items():
        i, v = k12.l2mr_scores_reference(lm, mand, 12, sel["mode"], bos_logit=bos, power=sel.get("power", 2.))
        assert torch.equal(i, ids), name
        assert torch.allclose(v, vals[name], rtol=1e-5, atol=1e-7), name


def test_stage0_tile_reduce_and_units():
    x = torch.randn(3, 2, 130)
    lse = s0.tile_reduce(x, 130, "lse")
    assert lse.shape == (3, 2, 3)
    assert torch.allclose(lse[..., 2], torch.logsumexp(x[..., 128:130], -1))
    assert torch.equal(s0.tile_reduce(x, 130, "amax")[..., 0], x[..., :64].amax(-1))
    u = s0.dg_units(torch.randn(16, 200, 7), 16, 200)
    assert u.shape == (32, 7, 128) and torch.isinf(u[1::2, :, 72:]).all()


def test_stage0_exact_llada_matches_einsum():
    torch.manual_seed(3)
    q, k = torch.randn(16, 32, 128), torch.randn(4, 300, 128)
    ex, bos = s0.llada_exact(q, k, 0.1, 300)
    d = torch.einsum("hrd,hnd->hrn", q, k.repeat_interleave(4, 0)) * 0.1
    assert torch.allclose(ex["lse"][:, 1], torch.logsumexp(d[..., 64:128], -1), atol=1e-5)
    assert torch.allclose(bos, d[..., 0], atol=1e-5)


def test_stage0_keep_metrics_counts_needles_and_residuals():
    units, tiles, rows = 4, 10, 8
    lm = torch.full((units, tiles, rows), -30.)
    lm[:, 9] = 0.
    lm[:, 3] = 1.                                                   # needle tile 3 in every unit
    mand = range(9, 10)
    P, mand_p, live, _ = k12.unit_probabilities(lm, mand)
    keep = torch.zeros(units, tiles, dtype=torch.bool)
    keep[:, 9] = True
    keep[:2, 3] = True
    m = s0.keep_metrics(keep, P, mand_p, live, 9, 4)
    assert m["needles"] == 4 and m["needle_hits"] == 2 and m["units_zero"] == 2
    assert m["Rmax"] > 0.5 and m["E2"] == pytest.approx(2 * m["Rmax"] ** 2, rel=1e-6)


def _write_audits(tmp_path, t0_rmse, lat_ratio, forms):
    variants, latency, table = {}, {"x": dict(ratio=lat_ratio)}, {}
    for label in ("llada_ruler32k", "dg_graphwalks45k"):
        for name, rmse in (("fp8_cur", 1.), ("fp8_nobos_t0", t0_rmse), ("fp8_cur_fp32acc", 1.), ("fp8_pertile", 1.)):
            variants[f"{label}|b|{name}|lse"] = dict(sq_sum=rmse ** 2 * 100, count=100, iou=0.8,
                                                     retained_l2_unit=0.9)
        for f, e2 in forms.items():
            table[f"{label}|b|fp8_lse|{f}"] = dict(E2=e2)
    (tmp_path / "fp8_audit.json").write_text(json.dumps(dict(variants=variants, latency=latency)))
    (tmp_path / "allocator_audit.json").write_text(json.dumps(dict(table=table)))


@pytest.mark.parametrize("t0_rmse,lat,expect", [(0.7, 1.02, "afp8t0"), (0.85, 1.0, "afp8"), (0.7, 1.08, "afp8")])
def test_stage0_decide_fp8_rule(tmp_path, t0_rmse, lat, expect):
    _write_audits(tmp_path, t0_rmse, lat, dict(l2_unit=1., l2_rowmax=1.1, l2_rowmean=1.2))
    s0.decide(argparse.Namespace(out=str(tmp_path)))
    d = json.loads((tmp_path / "stage0_decision.json").read_text())
    assert d["discovery_choice"] == expect and d["stage2_forms"] == ["l2_unit", "l2_rowmax"]
    with pytest.raises(FileExistsError):                             # write-once
        s0.decide(argparse.Namespace(out=str(tmp_path)))


def test_stage0_decide_rowmean_replaces_only_when_strong(tmp_path):
    _write_audits(tmp_path, 1., 1., dict(l2_unit=1.0, l2_rowmax=1.3, l2_rowmean=1.2))
    s0.decide(argparse.Namespace(out=str(tmp_path)))
    assert json.loads((tmp_path / "stage0_decision.json").read_text())["stage2_forms"] == ["l2_unit", "l2_rowmean"]
    (tmp_path / "stage0_decision.json").unlink()
    _write_audits(tmp_path, 1., 1., dict(l2_unit=1.0, l2_rowmax=1.25, l2_rowmean=1.2))
    s0.decide(argparse.Namespace(out=str(tmp_path)))
    assert json.loads((tmp_path / "stage0_decision.json").read_text())["stage2_forms"] == ["l2_unit", "l2_rowmax"]


# ----------------------------------------------------------------------------- Stage 2 screen decisions

from experiments import gate1_12_screen as scr

PLAN = dict(forms=["l2_unit", "l2_rowmax"], arms=["l2u:2:dm=lse", "l2u:2:dm=amax", "l2x:2:dm=lse", "l2x:2:dm=amax"])


def _res(table):
    return {a: {w: dict(accuracy=v, dir=f"x/{w}/{a}") for w, v in r.items()} for a, r in table.items()}


def test_screen_w2_keeps_arms_meeting_w1_bar():
    res = _res({"l2u:2:dm=lse": {"w1": 90.0}, "l2u:2:dm=amax": {"w1": 89.0}, "l2x:2:dm=lse": {"w1": 92.0},
                "l2x:2:dm=amax": {"w1": 89.6}})
    arms, d = scr.decide_arms("w2", PLAN, res)
    assert arms == ["l2x:2:dm=lse", "l2u:2:dm=lse", "l2x:2:dm=amax"] and d["flag"] is None


def test_screen_no_survivor_keeps_top2_flagged_and_caps_w3():
    res = _res({a: {"w1": 80.0 + i} for i, a in enumerate(PLAN["arms"])})
    arms, d = scr.decide_arms("w2", PLAN, res)
    assert arms == ["l2x:2:dm=amax", "l2x:2:dm=lse"] and d["flag"] == "no_arm_meets_bars"
    res = _res({a: {"w1": 95.0, "w2": 80.0} for a in PLAN["arms"]})
    arms, _ = scr.decide_arms("w3", PLAN, res)
    assert len(arms) == 3 and arms[0] == "l2u:2:dm=lse"            # tie -> lse first, then form order


def test_screen_choose_lse_default_and_amax_rule():
    full = lambda a, b, c, d: {"w1": a, "w2": b, "w3": c, "w4": d}
    res = _res({"l2u:2:dm=lse": full(90, 73, 46, 81), "l2u:2:dm=amax": full(96, 72.5, 45.5, 81)})
    win, d = scr.choose(PLAN, res)
    assert win == "l2u:2:dm=amax" and d["route"] == "eligible"      # higher mean margin, within 1 pp on w2 / w3
    res = _res({"l2u:2:dm=lse": full(90, 74, 47, 81), "l2u:2:dm=amax": full(99, 72.5, 45.5, 81)})
    win, d = scr.choose(PLAN, res)
    assert win == "l2u:2:dm=lse" and d["trail"][0]["amax_within_1pp_of_lse"] is False


def test_screen_refinement_and_best_complete():
    full = lambda a, b, c, d: {"w1": a, "w2": b, "w3": c, "w4": d}
    res = _res({"l2u:2:dm=lse": full(90, 73, 40, 81), "l2x:2:dm=lse": full(85, 70, 41, 79)})
    assert scr.refinement_arm(PLAN, res) == "l2u:2:dm=lse:fl=1"
    arms, _ = scr.decide_arms("r1", PLAN, res)
    assert arms == ["l2u:2:dm=lse:fl=1"]
    res2 = _res({"l2u:2:dm=lse": full(90, 73, 40, 81), "l2u:2:dm=lse:fl=1": {"w1": 88.0}})
    assert scr.decide_arms("r2", PLAN, res2)[0] == []                 # stopped at the first missed bar
    win, d = scr.choose(PLAN, res2)
    assert win == "l2u:2:dm=lse" and d["route"] == "best_complete_no_arm_meets_all_bars"
    res3 = _res({"l2u:2:dm=lse": full(90, 73, 40, 81), "l2u:2:dm=lse:fl=1": full(90, 73, 46, 81)})
    assert scr.choose(PLAN, res3)[0] == "l2u:2:dm=lse:fl=1"


def test_screen_leaf_names_and_waves():
    assert scr.leaf_name("l2u:2:dm=lse:disc=afp8t0") == "l2u_2_dm-lse_disc-afp8t0"
    assert [w[7] for w in scr.WAVES] == [89.5, 72.0, 45.0, 80.0]
    cells = {c[0] for c in scr.STAGE3}
    assert len(cells) == 10 and set(scr.WAVE_OF) <= cells


def test_report_spec_matches_d043():
    from experiments import gate1_12_report as rep
    th = {c["cell"]: (c["group"], c["threshold"]) for c in rep.SPEC["cells"]}
    assert th == {"llada/ruler32k/90": (2, 89.5), "llada/ruler32k/95": (2, 89.0), "llada/ruler4k/95": (2, 79.5),
                  "llada/humaneval/35": (2, 82.5), "llada/humaneval/50": (2, 79.5), "dg/humaneval/50": (2, 94.5),
                  "dg/graphwalks45k/256": (2, 44.0), "llada/ruler32k/97": (3, 87.5), "llada/ruler4k/97": (3, 71.5),
                  "dg/graphwalks45k/64": (3, 42.0)}
    assert {c[0] for c in scr.STAGE3} == set(th)
    assert rep.SPEC["e2e"]["95"] == {"8x65536": 1.15, "4x131072": 1.25}


def test_e2e_install_routes_l2_ranks_only(monkeypatch):
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_11_policy as p11
    from experiments import gate1_12_batched_e2e as e2e
    for mod, name in ((k11, "select_floored_fast"), (p11, "parse_arm111"), (p11, "plan"), (k10, "FP8Keys"),
                      (k11, "llada_fp8_allrow_discovery")):
        monkeypatch.setattr(mod, name, getattr(mod, name))           # restored after the test
    arm, routing = e2e.install("l2x:2:dm=lse")
    assert arm.rank == "l2_rowmax" and "gate1_10_kernels.FP8Keys" not in routing["routing"]
    torch.manual_seed(4)
    lm = torch.randn(16, 40, 32) * 3
    mand = range(39, 40)
    got = k11.select_floored_fast(lm, mand, 10, 48, tiles=40, mandatory_tiles=mand, rank="l2_rowmax", floor=0)
    ref = k12.l2mr_reference(lm, mand, 10, 48, mode="l2_rowmax", tiles=40, mandatory_tiles=mand)
    assert torch.equal(got, ref)
    em = k11.select_floored_fast(lm, mand, 5, 0, tiles=40, mandatory_tiles=mand, fixed=5)
    assert int(em[:, :39].sum()) == 16 * 5                          # Exact Mass path untouched
    assert p11.parse_arm111("l2x:2:dm=lse").rank == "l2_rowmax"
    arm, routing = e2e.install("l2u:2:dm=lse:disc=afp8t0")
    assert k10.FP8Keys is k12.FP8KeysNoBos and p11.parse_arm111("l2u:2:dm=lse:disc=afp8t0").disc == "afp8"
