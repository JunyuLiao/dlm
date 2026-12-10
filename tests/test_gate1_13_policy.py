"""Gate 1.13 CPU tests: arm grammar / plan / runner guard, the Stage 0 decision, the Stage 1A adoption helpers, the
Stage 2 mechanical screen (waves, refinement, PI-mandate freeze with synthetic results), the D-045 report helpers,
the E2E routing, the frozen Gate 1.11 kernel hash and the public-JSON field-name rule."""
import json
import math
from types import SimpleNamespace

import pytest
import torch

from experiments import gate1_10_kernels as k10
from experiments import gate1_11_kernels as k11
from experiments import gate1_11_policy as p11
from experiments import gate1_13_kernels as k13
from experiments import gate1_13_policy as p13

FORBIDDEN = {"text", "prompt", "completion", "answer", "gold"}


# ----------------------------------------------------------------------------- grammar and plan

@pytest.mark.parametrize("short", sorted(p13.FORM_OF))
def test_parse_every_form(short):
    a = p13.parse_arm113(f"{short}:2:dm=lse")
    assert a.is_principled and a.rank == p13.FORM_OF[short] and a.disc == "afp8" and a.dmode == "lse"
    assert a.first_principles == (short in p13.FIRST_PRINCIPLES)
    assert a.floor == ("q" if short == "gf" else "0") and a.cap == 2.0 and a.bos
    d = a.describe()
    assert d["epsilon_used"] is False and d["query_subsampling"] is False and d["cummin_used"] is False
    assert d["gate"] == "1.13"


def test_first_principles_set_excludes_diagnostics():
    assert not ({"rel1", "rel2", "gf"} & p13.FIRST_PRINCIPLES)
    assert all(p13.FORM_OF[s] in k13.FORMS for s in p13.FORM_OF)


def test_parse_options_and_errors():
    a = p13.parse_arm113("rl2w:2:disc=fast")
    assert a.disc == "fast" and a.dmode == "lse"
    assert p13.parse_arm113("geo:2:bos=0:b=1.5").budget == 1.5
    assert not p13.parse_arm113("geo:2:bos=0").bos
    with pytest.raises(KeyError):
        p13.parse_arm113("geo:2:disc=fast:dm=amax")
    with pytest.raises(KeyError):
        p13.parse_arm113("geo:2:fl=q")
    with pytest.raises(KeyError):
        p13.parse_arm113("geo:2:disc=exact")
    with pytest.raises(KeyError):
        p13.parse_arm113("geo")


def test_fsem_defaults_to_fast_discovery_and_plans_as_sub_em():
    a = p13.parse_arm113("fsem:1")
    assert a.is_fsem and a.disc == "fast" and a.rank == "residual" and not a.is_principled
    b = p13.parse_arm113("fsem:1:n=65")
    assert b.tiles == 65
    assert p13.plan(b, 30, 500) == (65, 65, 0)
    assert p13.plan(a, 30, 500) == (30, 30, 0)


def test_other_names_fall_through_to_gate112_grammar():
    a = p13.parse_arm113("l2x:2:dm=lse")
    assert a.select == "l2x" and not getattr(a, "is_principled", False)
    assert p13.is_gate113("geo:2") and p13.is_gate113("fsem:1") and p13.is_gate113("f1:2:fl=q:bos=1:disc=afp8:dm=lse")


@pytest.mark.parametrize("budget,opt", [(26, 500), (2, 40), (128, 700), (1, 2)])
def test_plan_zero_floor_except_gf(budget, opt):
    for short in p13.FORM_OF:
        quota, cap, floor = p13.plan(p13.parse_arm113(f"{short}:2"), budget, opt)
        assert quota == min(opt, budget) and cap == min(opt, max(3, math.ceil(2 * budget)))
        assert floor == (min(cap, quota // 4) if short == "gf" else 0)
        assert floor == min(cap, k13.form_floor(p13.FORM_OF[short], quota))


def test_runner_allowed_arms():
    from experiments import gate1_13_llada_runner as run
    for name in ("geo:2:dm=lse", "rl1w:2:disc=fast", "gf:2:dm=lse", "fsem:1", "fsem:1:n=65",
                 "sem:1:disc=afp8:dm=lse", "sem:1:disc=afp8:dm=lse:n=96", "f1:2:fl=q:bos=1:disc=afp8:dm=lse"):
        assert run.allowed_arm(name), name
    for name in ("l2x:2:dm=lse", "fm:2:disc=afp8:dm=amax", "f1:2:fl=q:bos=1:disc=afp8:dm=amax", "fsem:2",
                 "sem:1:disc=afp8:dm=amax", "fsem:1:n=x"):
        assert not run.allowed_arm(name), name


def test_runner_guard_refuses_sealed_panels_and_limits():
    from experiments import gate1_13_llada_runner as run
    ok = SimpleNamespace(panel="ruler4k", target=97, limit=None, arms=["geo:2:dm=lse"])
    run.guard(ok)
    for bad in (dict(panel="ruler4k", target=90), dict(panel="ruler64k", target=95), dict(limit=5),
                dict(arms=["l2x:2:dm=lse"])):
        with pytest.raises(SystemExit):
            run.guard(SimpleNamespace(**dict(vars(ok), **bad)))


def test_dg_runner_guard_refuses_subsets():
    from experiments import gate1_13_dg_runner as run
    with pytest.raises(SystemExit):
        run.guard(["graphwalks45k", "256", "out", "--ids", "1"])
    with pytest.raises(SystemExit):
        run.guard(["graphwalks45k", "256", "out", "--limit", "3"])


def test_policy_cpu_refresh_uses_principled_select(monkeypatch):
    """Policy113.refresh19 calls select_principled with the plan's cap, U * quota and the form's floor."""
    calls = {}

    def fake_select(lm, mand, cap, total, **kw):
        calls.update(cap=cap, total=total, **kw)
        keep = torch.zeros((lm.shape[0], kw["tiles"]), dtype=torch.bool)
        keep[:, mand.start:mand.stop] = True
        return keep
    monkeypatch.setattr(k13, "select_principled", fake_select)
    pol = p13.Policy113.__new__(p13.Policy113)
    pol.arm = p13.parse_arm113("gf:2:dm=lse")
    pol.principled_discovery = lambda layer, q, k, length, m0, scale: torch.zeros(16, k10.tile_count(length), 32)
    recorded = {}
    monkeypatch.setattr(p13.p10, "_record", lambda *a: recorded.update(args=a))
    q, k = torch.zeros(16, 32, 128), torch.zeros(4, 6400, 128)
    tiles = k10.tile_count(6400)
    pol.refresh19(0, q, k, 6400, range(tiles - 1, tiles), 12, 1.0, discover=None)
    assert calls["cap"] == 24 and calls["total"] == 16 * 12 and calls["floor"] == 3
    assert calls["form"] == "r1_gf_005" and calls["bos"] is True and calls["units_per_kv"] == 4


# ----------------------------------------------------------------------------- Stage 0 decision

def _table(values):
    """values: {selector: {(cell, metric): v}} -> allocator_audit table keyed cell|fp8_lse|selector."""
    from experiments import gate1_13_stage0 as s0
    out = {}
    for sel in s0.SELECTORS:
        for cell, metric, direction in s0.PRIMARY:
            v = values.get(sel, {}).get((cell, metric), 1.0)
            out.setdefault(f"{cell}|fp8_lse|{sel}", {})[metric] = v
    return out


def _decide(tmp_path, values, ratios=None):
    from experiments import gate1_13_stage0 as s0
    (tmp_path / "allocator_audit.json").write_text(json.dumps(dict(table=_table(values))))
    worst = {f: 1.0 for f in ("r1_geo_row", "r1_geo_unit", "renorm_l1_unit", "renorm_l1_wrow", "renorm_l2_unit",
                              "renorm_l2_wrow", "renorm_l15_unit", "r1_rel_01", "r1_gf_005")}
    worst.update(ratios or {})
    bench = tmp_path / "selector_bench.json"
    bench.write_text(json.dumps(dict(worst_ratio_vs_r1=worst)))
    monkey = s0.REPO
    try:
        s0.REPO = tmp_path
        s0.decide(SimpleNamespace(out=str(tmp_path), selector_bench=bench))
    finally:
        s0.REPO = monkey
    return json.loads((tmp_path / "stage0_decision.json").read_text())


def test_stage0_ties_keep_canonical_variants(tmp_path):
    d = _decide(tmp_path, {})
    assert d["stage2_forms"] == ["r1_geo_row", "renorm_l1_unit", "renorm_l2_unit"]
    assert d["mechanism_probe"] == "r1_gf_005" and d["r1_rel"]["vs_selected_geo"]["beats_on_every_primary"] is False


def test_stage0_family_head_to_head_and_margin(tmp_path):
    from experiments import gate1_13_stage0 as s0
    better = {}
    for cell, metric, direction in s0.PRIMARY:
        better[(cell, metric)] = 0.5 if direction == "min" else 2.0
    tiny = {k: (1.005 if v == 0.5 else 0.995) for k, v in better.items()}          # within the 1 % margin
    d = _decide(tmp_path, {"r1_geo_unit": better, "renorm_l1_wrow": tiny})
    assert d["stage2_forms"][:2] == ["r1_geo_unit", "renorm_l1_unit"]


def test_stage0_rel_replaces_weakest_renorm_only_if_it_beats_geo_everywhere(tmp_path):
    from experiments import gate1_13_stage0 as s0
    better = {(c, m): (0.5 if d == "min" else 2.0) for c, m, d in s0.PRIMARY}
    worse_l2 = {(c, m): (1.5 if d == "min" else 0.5) for c, m, d in s0.PRIMARY}
    d = _decide(tmp_path, {"r1_rel_02": better, "renorm_l2_unit": worse_l2, "renorm_l2_wrow": worse_l2})
    assert d["stage2_forms"] == ["r1_geo_row", "renorm_l1_unit", "r1_rel_02"]
    almost = dict(better)
    almost[s0.PRIMARY[-1][:2]] = 1.0                                                # one metric tied -> no swap
    (tmp_path / "stage0_decision.json").unlink()
    d = _decide(tmp_path, {"r1_rel_01": almost, "renorm_l2_unit": worse_l2})
    assert "r1_rel_01" not in d["stage2_forms"]


# ----------------------------------------------------------------------------- Stage 1A helpers

def test_llada_table_bins_and_default():
    from experiments import gate1_13_stage1_bench as b
    states = {"a": dict(model="llada", kv=4, tiles=66), "b": dict(model="llada", kv=4, tiles=530),
              "c": dict(model="llada", kv=4, tiles=2048), "d": dict(model="llada", kv=16, tiles=530),
              "e": dict(model="llada", kv=16, tiles=2048), "f": dict(model="llada", kv=32, tiles=530),
              "g": dict(model="llada", kv=32, tiles=2048), "h": dict(model="dg", kv=2, tiles=704)}
    best = {s: dict(tpp=8 * (i + 1), tpi=1, warps=8, stages=3) for i, s in enumerate(states)}
    table, default = b.llada_table(best, states)
    assert default == dict(tpp=56, tpi=1, warps=8, stages=3)
    assert [k13.llada_fast_launch(4, t, table)["tpp"] for t in (66, 530, 1024, 2048)] == [8, 16, 16, 24]
    assert k13.llada_fast_launch(16, 530, table)["tpp"] == 32 and k13.llada_fast_launch(16, 2048, table)["tpp"] == 40
    assert k13.llada_fast_launch(16, 66, table)["tpp"] == 32                    # nearest benched bin
    assert k13.llada_fast_launch(32, 530, table)["tpp"] == 48
    assert k13.llada_fast_launch(32, 2048, table) == {k: int(v) for k, v in k13.LLADA_FAST_CFG.items()}


def test_sweep_configs_include_frozen_and_divide():
    from experiments import gate1_13_stage1_bench as b
    st = SimpleNamespace(model="llada", m0=529, frozen_cfg=lambda: dict(tpp=16, tpi=4, warps=8, stages=3))
    cfgs = b.sweep_configs(st)
    assert any(c == dict(tpp=16, tpi=4, warps=8, stages=3) for c in cfgs)
    assert all(c["tpp"] % c["tpi"] == 0 and 4 <= c["tpp"] <= 64 for c in cfgs)
    assert b.geomean([1.0, 4.0]) == pytest.approx(2.0)


def test_adoption_rule_constants():
    from experiments import gate1_13_stage1_bench as b
    assert b.ADOPTION_RULE["geomean_min"] == 1.08 and b.ADOPTION_RULE["worst_ratio_max"] == 1.02
    assert b.ERROR_LIMIT == 0.005


# ----------------------------------------------------------------------------- Stage 2 screen

@pytest.fixture
def screen(tmp_path, monkeypatch):
    from experiments import gate1_13_screen as sc
    fake = SimpleNamespace(S2=tmp_path, S1=tmp_path, S0=tmp_path, sha=lambda p: "0" * 64)
    monkeypatch.setattr(sc, "_c", lambda: fake)
    plan = dict(arms=["geo:2:disc=fast", "rl1:2:disc=fast", "rl2:2:disc=fast", "gf:2:disc=fast"],
                first_principles_arms=["geo:2:disc=fast", "rl1:2:disc=fast", "rl2:2:disc=fast"])
    return sc, plan


def _r(acc, runaways=None):
    out = dict(accuracy=acc, n=10, N_over_C=4.0, skip=0.95)
    if runaways is not None:
        out["runaways"] = runaways
    return out


def test_screen_w1_runs_all_and_w2_prunes(screen):
    sc, plan = screen
    assert sc.decide_wave("w1", plan, {})[0] == plan["arms"]
    res = {"geo:2:disc=fast": {"w1": _r(72.0)}, "rl1:2:disc=fast": {"w1": _r(69.9)},
           "rl2:2:disc=fast": {"w1": _r(70.0)}, "gf:2:disc=fast": {"w1": _r(73.0)}}
    pick, detail = sc.decide_wave("w2", plan, res)
    assert pick == ["geo:2:disc=fast", "rl2:2:disc=fast", "gf:2:disc=fast"] and detail["flag"] is None


def test_screen_w3_runaway_rule_and_w4_prefers_first_principles(screen):
    sc, plan = screen
    res = {"geo:2:disc=fast": {"w1": _r(72.0), "w2": _r(90.0)},
           "rl2:2:disc=fast": {"w1": _r(71.0), "w2": _r(89.5)},
           "gf:2:disc=fast": {"w1": _r(75.0), "w2": _r(92.0)},
           "rl1:2:disc=fast": {"w1": _r(60.0)}}
    pick, _ = sc.decide_wave("w3", plan, res)
    assert pick == ["geo:2:disc=fast", "rl2:2:disc=fast", "gf:2:disc=fast"]
    res["geo:2:disc=fast"]["w3"] = _r(45.0, runaways=3)                          # too many runaways
    res["rl2:2:disc=fast"]["w3"] = _r(44.0, runaways=2)
    res["gf:2:disc=fast"]["w3"] = _r(50.0, runaways=0)
    pick, detail = sc.decide_wave("w4", plan, res)
    assert pick == ["rl2:2:disc=fast", "gf:2:disc=fast"]
    assert not sc.met("w3", res["geo:2:disc=fast"]["w3"]) and sc.met("w3", res["rl2:2:disc=fast"]["w3"])


def _full(acc1, acc2, acc3, acc4, run=0):
    return {"w1": _r(acc1), "w2": _r(acc2), "w3": _r(acc3, runaways=run), "w4": _r(acc4)}


def test_choose_prefers_eligible_first_principles(screen):
    sc, plan = screen
    res = {"geo:2:disc=fast": _full(72, 89.5, 44.5, 80), "rl2:2:disc=fast": _full(73, 90, 45, 81),
           "gf:2:disc=fast": _full(76, 92, 50, 84)}
    win, detail = sc.choose(plan, res)
    assert win == "rl2:2:disc=fast" and detail["route"] == "first_principles_eligible"


def test_choose_gf_disqualified_when_first_principles_within_half_point(screen):
    sc, plan = screen
    res = {"geo:2:disc=fast": _full(71.0, 89.5, 44.5, 80),                      # misses W1 bar 71.5
           "gf:2:disc=fast": _full(71.6, 89.6, 44.6, 80.1)}
    win, detail = sc.choose(plan, res)
    assert win == "geo:2:disc=fast" and detail["route"] == "first_principles_within_0.5pp_of_r1_gf"
    res["geo:2:disc=fast"] = _full(65.0, 89.5, 44.5, 80)
    win, detail = sc.choose(plan, res)
    assert win == "gf:2:disc=fast" and detail["route"] == "r1_gf_005_only_eligible_diagnostic_patch"


def test_choose_without_eligible_arm_labels_it(screen):
    sc, plan = screen
    res = {"geo:2:disc=fast": _full(70, 88, 40, 78), "gf:2:disc=fast": _full(70, 88, 41, 77, run=4)}
    win, detail = sc.choose(plan, res)
    assert win == "geo:2:disc=fast" and detail["route"] == "no_arm_meets_all_bars"


def test_refinement_points(screen):
    sc, plan = screen
    res = {"geo:2:disc=fast": _full(72, 89.5, 42.5, 80, run=1), "rl1:2:disc=fast": _full(60, 80, 30, 70),
           "rl2:2:disc=fast": _full(60, 80, 30, 70)}
    ref = sc.refinement(plan, res)
    assert ref["arm"] == "pw75:2:disc=fast" and ref["order"][0] == "w3"
    res["geo:2:disc=fast"] = _full(70.0, 89.5, 45, 80)                          # W1 narrow miss -> beta 1/4
    assert sc.refinement(plan, res)["arm"] == "pw25:2:disc=fast"
    res["geo:2:disc=fast"] = _full(60.0, 89.5, 45, 80)                          # wide miss -> none
    assert sc.refinement(plan, res)["arm"] is None
    res = {"rl1:2:disc=fast": _full(72, 88.0, 45, 80), "rl2:2:disc=fast": _full(72, 89.5, 44, 70),
           "geo:2:disc=fast": _full(60, 80, 30, 70)}
    assert sc.refinement(plan, res)["arm"] == "rl15:2:disc=fast"
    assert "pw75:2:disc=fast" in sc.refinement_candidates(plan)


# ----------------------------------------------------------------------------- report helpers

def test_report_spec_thresholds_match_d045():
    from experiments import gate1_13_report as rep
    th = {c["cell"]: c["threshold"] for c in rep.SPEC["cells"]}
    assert th == {"llada/ruler32k/90": 89.0, "llada/ruler32k/95": 89.0, "llada/ruler4k/95": 78.0,
                  "llada/humaneval/35": 82.0, "llada/humaneval/50": 79.5, "dg/humaneval/50": 94.5,
                  "dg/graphwalks45k/256": 44.0, "llada/ruler32k/97": 87.5, "llada/ruler4k/97": 71.5,
                  "dg/graphwalks45k/64": 42.0}
    assert rep.SPEC["e2e"]["95"] == {"8x65536": 1.18, "4x131072": 1.25}
    assert rep.SPEC["kernel_tests"]["min_cuda"] >= 100 and rep.SPEC["selector_overhead_max"] == 1.05
    assert rep.SPEC["discovery_speedup_min"] == 1.5


def test_report_kernel_test_parser(tmp_path, monkeypatch):
    from experiments import gate1_13_report as rep
    monkeypatch.setattr(rep, "REPO", tmp_path)
    cases = "".join(f'<testcase classname="tests.test_gate1_13_kernels" name="test_cuda_x[{i}]"/>' for i in range(100))
    cases += '<testcase classname="t" name="test_cuda_gate113_zero_recompile_unseen_lengths"/>'
    cases += '<testcase classname="t" name="test_cuda_llada_refresh_chain_one_graph[a]"/>'
    cases += '<testcase classname="t" name="test_cuda_dg_refresh_chain_one_graph[a]"/>'
    cases += '<testcase classname="t" name="test_interpreter_y"><skipped/></testcase>'
    (tmp_path / "j.xml").write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>")
    kt = rep.kernel_tests("j.xml", "none.txt")
    assert not kt["passed"] and kt["failed"] == ["test_interpreter_y"]
    (tmp_path / "kernel_tests_interpreter_junit.xml").write_text(
        '<testsuites><testsuite><testcase classname="t" name="test_interpreter_y"/></testsuite></testsuites>')
    kt = rep.kernel_tests("j.xml", "none.txt")
    assert kt["passed"] and kt["cuda_passed"] == 103 and all(kt["required"].values())


def test_report_selector_overhead_gate(tmp_path, monkeypatch):
    from experiments import gate1_13_report as rep
    monkeypatch.setattr(rep, "REPO", tmp_path)
    (tmp_path / "sb.json").write_text(json.dumps(dict(states={"a": dict(ratio_vs_r1={"r1_geo_row": 1.03}),
                                                              "b": dict(ratio_vs_r1={"r1_geo_row": 1.049})})))
    out = rep.selector_overhead(dict(selector_bench="sb.json"), "r1_geo_row", {"s": dict(ratio=1.01)})
    assert out["passed"] and out["worst"] == pytest.approx(1.049)
    out = rep.selector_overhead(dict(selector_bench="sb.json"), "r1_geo_row", {"s": dict(ratio=1.06)})
    assert not out["passed"]


# ----------------------------------------------------------------------------- E2E routing, hashes, privacy

def test_e2e_install_routes_principled_forms_only(monkeypatch):
    from experiments import gate1_13_batched_e2e as e2e
    for mod, name in ((k11, "select_floored_fast"), (k11, "llada_fp8_allrow_discovery"), (p11, "parse_arm111"),
                      (p11, "plan")):
        monkeypatch.setattr(mod, name, getattr(mod, name))
    seen = []
    monkeypatch.setattr(k13, "select_principled", lambda *a, **kw: seen.append(("p", kw["form"])) or "principled")
    original = k11.select_floored_fast
    arm, receipt = e2e.install("geo:2:dm=lse")
    assert k11.select_floored_fast is not original and p11.plan is p13.plan
    assert k11.select_floored_fast(None, range(1, 2), 4, 8, rank="r1_geo_row", tiles=2,
                                   mandatory_tiles=range(1, 2)) == "principled"
    assert seen == [("p", "r1_geo_row")]
    assert p11.parse_arm111("geo:2:disc=fast").disc == "afp8"                    # engine assertion sees afp8
    assert p11.parse_arm111("sem:1:disc=afp8:dm=lse").select == "sem"
    assert receipt["rank"] == "r1_geo_row" and receipt["fast_lse"] is None
    with pytest.raises(SystemExit):
        e2e.install("l2x:2:dm=lse")


def test_frozen_gate111_kernel_hash():
    from experiments import gate1_13_common as g13
    assert g13.assert_g111_kernel() == g13.G111_KERNEL_SHA256


def _keys(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield k
            yield from _keys(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _keys(v)


def test_public_json_specs_use_no_forbidden_field_names():
    from experiments import gate1_13_report as rep
    from experiments import gate1_13_screen as sc
    from experiments import gate1_13_stage0 as s0
    from experiments import gate1_13_stage1_bench as b
    for doc in (rep.SPEC, sc.RULES, s0.SELECTION_RULE, b.ADOPTION_RULE):
        assert not (set(_keys(json.loads(json.dumps(doc)))) & FORBIDDEN)


def test_stage0_purge_verifies_hashes_and_requires_freeze(tmp_path, monkeypatch):
    from experiments import gate1_13_common as g13
    from experiments import gate1_13_stage0 as s0
    monkeypatch.setattr(s0, "REPO", tmp_path)
    monkeypatch.setattr(g13, "S3", tmp_path / "s3")
    cap = tmp_path / "s0" / "capture_llada_ruler4k"
    snap = cap / "snapshots" / "private"
    snap.mkdir(parents=True)
    (snap / "snap_000.pt").write_bytes(b"abc")
    rec = dict(label="llada_ruler4k", snapshot_dir="s0/capture_llada_ruler4k/snapshots/private",
               files={"snap_000.pt": dict(sha256=g13.sha(snap / "snap_000.pt"), bytes=3)})
    (cap / "capture_receipt.json").write_text(json.dumps(rec))
    with pytest.raises(SystemExit):
        s0.purge(SimpleNamespace(out=str(tmp_path / "s0")))                       # not frozen yet
    (tmp_path / "s3").mkdir()
    (tmp_path / "s3" / "frozen_winner_spec.json").write_text("{}")
    (snap / "snap_000.pt").write_bytes(b"abd")                                     # tampered: refuse
    with pytest.raises(SystemExit):
        s0.purge(SimpleNamespace(out=str(tmp_path / "s0")))
    assert (snap / "snap_000.pt").exists()
    (snap / "snap_000.pt").write_bytes(b"abc")
    s0.purge(SimpleNamespace(out=str(tmp_path / "s0")))
    got = json.loads((cap / "snapshot_purge_receipt.json").read_text())
    assert not (snap / "snap_000.pt").exists() and got["all_receipt_files_deleted"] and snap.is_dir()


def test_stage0_selector_bound_restricts_family_choice(tmp_path):
    from experiments import gate1_13_stage0 as s0
    better = {(c, m): (0.5 if d == "min" else 2.0) for c, m, d in s0.PRIMARY}
    # renorm_l1_wrow wins every metric but violates the 1.05x selector bound -> renorm_l1_unit
    d = _decide(tmp_path, {"renorm_l1_wrow": better, "r1_rel_01": better},
                ratios={"renorm_l1_wrow": 1.12, "renorm_l2_wrow": 1.12, "r1_rel_01": 1.13})
    assert d["stage2_forms"] == ["r1_geo_row", "renorm_l1_unit", "renorm_l2_unit"]
    assert d["families"]["Renorm-L1"]["selector_eligible"] == {"renorm_l1_unit": True, "renorm_l1_wrow": False}
    assert d["r1_rel"]["selector_eligible"] is False and d["r1_rel"]["selector_worst_ratio"] == 1.13
    # r1_rel_02 is unbenched: it inherits the worst ratio of its kernel mode (r1_rel_01)
    assert d["selector_worst_ratio"]["r1_rel_02"] == 1.13
    (tmp_path / "stage0_decision.json").unlink()
    d = _decide(tmp_path, {}, ratios={"r1_geo_row": 1.06, "r1_geo_unit": 1.07})
    assert d["stage2_forms"][0] == "r1_geo_row" and d["families"]["R1-Geo"]["flag"] == "selector_bound_violated"
