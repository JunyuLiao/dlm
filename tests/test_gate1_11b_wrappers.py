"""Gate 1.11B wrapper tests (CPU): frozen kernel hash, read-only re-pointing of ``gate1_11_common`` (paths, 3.2 h
cutoff, 3.5 h cap, lease clock), arm / panel guards, leaf naming, pre-registered spec, kernel-test parsing and the
report pipeline reproducing the published Gate 1.11 numbers on the Gate 1.11 leaves.

``python -m pytest -q tests/test_gate1_11b_wrappers.py``
"""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest

from experiments import gate1_11b_common as b

REPO = Path(__file__).resolve().parents[1]
ATTRS = ("STUDY", "LEASE", "FIRST_LEASE", "PRIVATE_CACHE", "WORKER_CUTOFF_HOURS", "HARD_CAP_HOURS", "S1", "S2", "S3",
         "S35", "FINAL")


@pytest.fixture
def common():
    from experiments import gate1_11_common as c
    saved = {a: getattr(c, a) for a in ATTRS}
    yield c
    for a, v in saved.items():
        setattr(c, a, v)


def _lease(root, hours_ago):
    lease = root / "reservation/attempt001"
    lease.mkdir(parents=True)
    started = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    (lease / "lease.json").write_text(json.dumps(dict(started_utc=started.isoformat(), status="held")))
    return lease


def test_frozen_kernel_hash():
    assert b.assert_kernel() == b.KERNEL_SHA256 == "e4fdf1e8e2c10324f4066791a68ccf9e01fb495ac0ff12f1ff768e30b5f2e668"


def test_configure_repoints_every_gate111_path(common):
    c = b.configure()
    assert c.STUDY == REPO / "results/gate1_11b_verify_f1_lse_20261208"
    assert c.LEASE == c.FIRST_LEASE == c.STUDY / "reservation/attempt001"
    assert c.PRIVATE_CACHE == c.STUDY / "private_cache"
    assert (c.WORKER_CUTOFF_HOURS, c.HARD_CAP_HOURS) == (3.2, 3.5)
    for a in ("S1", "S2", "S3", "S35", "FINAL"):
        assert Path(getattr(c, a)).is_relative_to(c.STUDY), a
    assert "gate1_11_finalize" not in str(c.G18_DISC_CONFIG)       # read-only Gate 1.8 launch table stays


def test_checkpoint_uses_new_lease_and_3p2h_cutoff(common, tmp_path):
    c = b.configure(study=tmp_path / "fresh")
    _lease(tmp_path / "fresh", 3.1)
    c.checkpoint()                                                  # 3.1 h < 3.2 h
    c2 = b.configure(study=tmp_path / "late")
    _lease(tmp_path / "late", 3.25)
    with pytest.raises(TimeoutError):
        c2.checkpoint()
    with pytest.raises(TimeoutError):                               # a caller cannot extend past 3.2 h
        c2.checkpoint(stop_hours=11.5)
    c3 = b.configure(study=tmp_path / "released")
    lease = _lease(tmp_path / "released", 0.1)
    (lease / "release_requested.json").write_text("{}")
    with pytest.raises(TimeoutError):
        c3.checkpoint()


def test_bind_caches_private_to_new_study(common, tmp_path, monkeypatch):
    c = b.configure(study=tmp_path)
    for k in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH", "HF_MODULES_CACHE", "VLLM_CACHE_ROOT"):
        monkeypatch.delenv(k, raising=False)
    c.bind_caches()
    import os
    assert all(os.environ[k].startswith(str(tmp_path / "private_cache"))
               for k in ("TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "VLLM_CACHE_ROOT"))


@pytest.mark.parametrize("name,ok", [
    ("f1:2:fl=q:bos=1:disc=afp8:dm=lse", True), ("sem:1:disc=afp8:dm=lse", True),
    ("sem:1:disc=afp8:dm=lse:n=65", True), ("f1:2:fl=q:bos=1:disc=afp8:dm=amax", False),
    ("fm:2:fl=q:bos=1:disc=afp8:dm=lse", False), ("sem:1:disc=afp8:dm=amax", False),
    ("sem:1:disc=afp8:dm=lse:n=0", False), ("sem:1:disc=afp8:dm=lse:n=x", False), ("uniformx:2", False)])
def test_arm_guard(name, ok):
    assert b.allowed_arm(name) is ok


def test_runner_guards_exposed_panels_and_whole_cohorts():
    from experiments import gate1_11b_dg_runner as dg
    from experiments import gate1_11b_llada_runner as ll
    ll.guard(["humaneval", "50", "/x", "--arms", b.ARM, "--mode", "full", "--record-masks", "20"])
    ll.guard(["ruler32k", "95", "/x", "--arms", "sem:1:disc=afp8:dm=lse:n=65", "--mode", "screen"])
    for argv in (["ruler4k", "90", "/x", "--arms", b.ARM], ["humaneval", "50", "/x", "--arms", b.ARM, "--limit", "3"],
                 ["ruler4k", "95", "/x", "--arms", "f1:2:fl=q:bos=1:disc=afp8:dm=amax"]):
        with pytest.raises(SystemExit):
            ll.guard(argv)
    dg.guard(["graphwalks45k", "64", "/x", "--arms", b.ARM, "--mode", "full", "--record-masks", "20"])
    for argv in (["graphwalks45k", "128", "/x", "--arms", b.ARM], ["humaneval", "50", "/x", "--arms", b.ARM, "--ids", "a"]):
        with pytest.raises(SystemExit):
            dg.guard(argv)


def test_leaf_names_match_runner_convention():
    from experiments import gate1_11b_report as rep
    assert b.LEAF == rep.LEAF == "f1_2_fl-q_bos-1_disc-afp8_dm-lse"
    assert b.CONTROL_LEAF == rep.CTRL == "sem_1_disc-afp8_dm-lse"
    assert b.ARM == rep.ARM


def test_arm_parses_to_the_preregistered_method():
    from experiments import gate1_11_policy as p11
    arm = p11.parse_arm111(b.ARM)
    assert (arm.select, arm.disc, arm.dmode, arm.bos, str(arm.floor)) == ("f1", "afp8", "lse", True, "q")
    assert arm.rank == "residual" and not arm.probe
    ctrl = p11.parse_arm111("sem:1:disc=afp8:dm=lse:n=65")
    assert (ctrl.select, ctrl.disc, ctrl.dmode, ctrl.tiles) == ("sem", "afp8", "lse", 65)


def test_preregistered_spec_matches_d041():
    from experiments import gate1_11b_report as rep
    s = rep.SPEC
    th = {c["cell"]: c["threshold"] for c in s["cells"]}
    assert th == {"llada/humaneval/50": 79.5, "llada/ruler32k/95": 89.0, "llada/ruler32k/97": 87.5,
                  "llada/ruler4k/95": 77.5, "llada/ruler4k/97": 71.5, "dg/graphwalks45k/256": 38.0,
                  "dg/graphwalks45k/64": 42.0, "dg/humaneval/50": 94.5}
    assert s["dg_graphwalks_mean"]["threshold"] == 42.0
    assert s["e2e"] == {"8x65536": 1.15, "4x131072": 1.25}
    assert s["latency_primary_bounds"] == {"llada_32k_b4": .60, "llada_32k_b8": .60, "llada_128k_b4": .50,
                                           "llada_128k_b8": .50, "dg_45k": .48, "dg_128k": .30}
    must = {c["cell"]: c.get("must_beat_ci") for c in s["cells"] if c.get("must_beat_ci")}
    blat = {c["cell"]: c.get("sub_em_blat") for c in s["cells"] if c.get("sub_em_blat")}
    assert set(must) == {"llada/humaneval/50", "llada/ruler4k/95", "llada/ruler4k/97"}
    assert set(blat) == {"llada/ruler32k/95", "dg/graphwalks45k/64"}
    assert all({"g111_f1_amax"} <= set(c["gate111"]) and {"g19_exact_r1_bos"} <= set(c["prior"]) for c in s["cells"])
    frozen = b.S1 / rep.SPEC_NAME
    if frozen.exists():
        assert json.loads(frozen.read_text()) == json.loads(json.dumps(s))


def test_kernel_test_parser_requires_all_94(tmp_path):
    from experiments import gate1_11b_report as rep
    names = [f"test_x{i}" for i in range(92)] + rep.SPEC["kernel_tests"]["required_tests"]

    def junit(fail=None):
        cases = "".join(f'<testcase classname="tests.test_gate1_11_kernels" name="{n}">'
                        + ('<failure message="x"/>' if n == fail else "") + "</testcase>" for n in names)
        return f'<testsuites><testsuite name="pytest">{cases}</testsuite></testsuites>'
    (tmp_path / "ok.xml").write_text(junit())
    (tmp_path / "bad.xml").write_text(junit("test_cuda_dg_refresh_chain_one_graph"))
    ok = rep.kernel_tests(str(tmp_path / "ok.xml"), str(tmp_path / "missing.txt"))
    bad = rep.kernel_tests(str(tmp_path / "bad.xml"), str(tmp_path / "missing.txt"))
    assert ok["passed"] and ok["passed_tests"] == 94
    assert not bad["passed"] and not bad["required"]["test_cuda_dg_refresh_chain_one_graph"]


def test_report_pipeline_reproduces_published_gate111_numbers():
    from experiments import gate1_11b_report as rep
    plan, problems = rep.g111_validation_plan()
    res = rep.cells(plan)
    go, _, _, _ = rep.verdict(plan, res)
    acc = go["criteria"]["3_accuracy_nc_skip"]["cells"]
    assert round(acc["llada/humaneval/50"]["accuracy"], 2) == 78.66
    assert round(acc["llada/ruler4k/97"]["accuracy"], 2) == 69.58
    r1 = res["llada/humaneval/50"]["comparisons"]["g19_exact_r1_bos"]
    assert (round(r1["diff"], 2), round(r1["ci_lo"], 2), round(r1["ci_hi"], 2)) == (-2.44, -8.54, 3.66)
    sp = go["criteria"]["2_attention_vs_dense_bounds_and_em2b"]["states"]
    assert round(sp["llada_ruler32k_95_b4"]["vs_dense"], 3) == 0.550 and round(sp["dg_128k_stress_b1"]["vs_dense"], 3) == 0.272
    e2e = go["criteria"]["5_e2e_vs_dense_and_em2b"]["values"]
    assert round(e2e["8x65536"]["speedup_vs_dense"], 3) == 1.247 and round(e2e["4x131072"]["speedup_vs_dense"], 3) == 1.315
    assert go["criteria"]["1_kernel_tests_and_discovery_ge_1.4x"]["kernel_tests"]["passed_tests"] == 94


def test_wildcard_leaf_resolves_to_the_directory_not_the_dg_protocol_file(tmp_path, monkeypatch):
    from experiments import gate1_11b_report as rep
    monkeypatch.setattr(rep, "REPO", tmp_path)
    base = tmp_path / "results/x/ctrl"
    (base / "sem_1_disc-afp8_dm-lse_n-96").mkdir(parents=True)
    (base / "sem_1_disc-afp8_dm-lse_n-96.json").write_text("{}")
    path, err = rep._resolve("results/x/ctrl/sem_1_disc-afp8_dm-lse_n-*")
    assert err is None and path.endswith("sem_1_disc-afp8_dm-lse_n-96")
