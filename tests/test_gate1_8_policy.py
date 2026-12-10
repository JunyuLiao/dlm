"""Gate 1.8 policy: event schedule, candidate pool, drift subset, carry and diagnostics (CPU)."""
import math

import pytest
import torch

from experiments import gate1_7_dllm_kernels as g7
from experiments import gate1_8_policy as p8


def test_parse_and_schedule():
    w1 = p8.parse_arm("wave:frozen:2:rc2=full")
    pool = p8.parse_arm("wave:frozen:1.5:rc2=pool:pool=8")
    carry = p8.parse_arm("wave:frozen:2:rc2=carry")
    base = p8.parse_arm("wave:frozen:2")
    em = p8.parse_arm("uniformx:1.62")
    assert pool.cap == 1.5 and pool.pool == 8 and pool.rc2 == "pool"
    assert em.select == "uniform" and em.tail == "plain" and em.budget == 1.62 and em.rc2 == "off"
    assert [w1.event(c, False) for c in range(1, 7)] == ["full", "full", None, None, "full", None]
    assert [pool.event(c, True) for c in range(1, 6)] == ["full", "pool", None, None, "full"]
    assert [carry.event(c, True) for c in range(1, 4)] == ["carry", "full", None]
    assert carry.event(1, False) == "full"
    assert [base.event(c, False) for c in range(1, 10)] == ["full", None, None, None, "full", None, None, None, "full"]
    for arm in (w1, pool, carry, base):
        for c in range(1, 12):
            assert arm.is_refresh(c) == (arm.event(c, True) is not None) == (arm.event(c, False) is not None)
    with pytest.raises(KeyError):
        p8.parse_arm("wave:frozen:2:rc2=bogus")


def _log_mass(units, tiles, rows, seed, sharp=4.):
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(units, tiles, rows, generator=gen) * sharp).contiguous()


def test_group_pool_takes_group_max_and_appends_mandatory():
    lm = _log_mass(16, 40, 32, 0)
    must = range(39, 40)
    policy = p8.Policy(p8.parse_arm("wave:0.3:2"), kv_heads=4)
    _, work = policy._wave(lm, must, .3, 6)
    pool = p8.group_pool(work.scores, 4, must, 10)
    assert pool.shape == (4, 11) and pool.dtype == torch.int32
    assert (pool[:, -1] == 39).all()
    probs = p8._probs(lm).amax(-1).view(4, 4, 40).amax(1)                  # [HK, T]
    probs[:, 39] = -1
    for h in range(4):
        assert set(pool[h, :10].tolist()) == set(probs[h].topk(10).indices.tolist())


def _q(heads=16, rows=32, dim=8, seed=0):
    return torch.randn(heads, rows, dim, generator=torch.Generator().manual_seed(seed))


def test_pool_event_equals_full_when_pool_covers_everything():
    arm = p8.parse_arm("wave:0.2:2:rc2=pool:pool=100")
    policy = p8.Policy(arm, kv_heads=4)
    lm1, lm2 = _log_mass(16, 30, 32, 1), _log_mass(16, 30, 32, 2)
    must = range(29, 30)
    q = _q()
    k1 = policy.refresh(0, q, 30 * 64, must, 3, kind="full", call=1, discover=lambda: lm1)
    pool = policy.pools[0]
    assert pool.shape == (4, 30)                                           # all 29 optional + mandatory
    k2 = policy.refresh(0, q, 30 * 64, must, 3, kind="pool", call=2,
                        pool_discover=lambda idx: lm2.gather(1, p8.unit_pool(idx, 16)[..., None].expand(-1, -1, 32))
                        .contiguous())
    full = g7.wave_select_v2(lm2, must, .2, 6)
    assert torch.equal(k2, full)
    assert policy.stats.events == dict(full=1, pool=1, drift=0, carry=0)


def test_drift_event_refreshes_only_selected_groups():
    arm = p8.parse_arm("wave:0.2:2:rc2=drift:p=0.5")
    policy = p8.Policy(arm, kv_heads=4)
    lm1, lm2 = _log_mass(16, 30, 32, 3), _log_mass(16, 30, 32, 4)
    must = range(29, 30)
    q1 = _q(seed=1)
    k1 = policy.refresh(0, q1, 30 * 64, must, 3, kind="full", call=1, discover=lambda: lm1)
    q2 = q1.clone()
    q2[4:8] += 5.                                                          # KV group 1 drifts most
    q2[12:16] += 2.                                                        # then group 3
    seen = {}

    def group_discover(groups):
        seen["groups"] = sorted(groups.tolist())
        return lm2
    k2 = policy.refresh(0, q2, 30 * 64, must, 3, kind="drift", call=2, group_discover=group_discover)
    assert seen["groups"] == [1, 3]
    fresh = g7.wave_select_v2(lm2, must, .2, 6)
    for g in range(4):
        rows = slice(4 * g, 4 * g + 4)
        assert torch.equal(k2[rows], fresh[rows] if g in (1, 3) else k1[rows])


def test_carry_extends_previous_canvas_support():
    arm = p8.parse_arm("wave:0.2:2:rc2=carry")
    policy = p8.Policy(arm, kv_heads=4)
    lm = _log_mass(16, 30, 32, 5)
    k1 = policy.refresh(0, _q(), 30 * 64 - 32, range(29, 30), 3, kind="full", call=1, discover=lambda: lm)
    policy.new_canvas()
    assert policy.event(0, 1) == "carry" and policy.event(1, 1) == "full"
    k2 = policy.refresh(0, _q(), 31 * 64 - 32, range(30, 31), 3, kind="carry", call=1)
    assert k2.shape == (16, 31)
    assert torch.equal(k2[:, :30], k1) and k2[:, 30].all()
    policy.reset_request()
    assert policy.event(0, 1) == "full"


def test_uniform_exact_mass_quota():
    arm = p8.parse_arm("uniform:4")
    policy = p8.Policy(arm, kv_heads=4)
    lm = _log_mass(16, 30, 32, 6)
    keep = policy.refresh(0, _q(), 30 * 64, range(29, 30), 3, kind="full", call=1, discover=lambda: lm)
    assert (keep[:, :29].sum(1) == 4).all() and keep[:, 29].all()


def test_diagnostics_record_pool_recall_drift_and_carry():
    arm = p8.parse_arm("wave:0.3:2:rc2=full")
    policy = p8.Policy(arm, kv_heads=4, diagnose=True, pool_mults=(2, 8))
    must = range(29, 30)
    lm1, lm2 = _log_mass(16, 30, 32, 7), _log_mass(16, 30, 32, 8)
    policy.refresh(0, _q(seed=2), 30 * 64, must, 2, kind="full", call=1, discover=lambda: lm1)
    policy.refresh(0, _q(seed=3), 30 * 64, must, 2, kind="full", call=2, discover=lambda: lm2)
    rec = policy.stats.diag[-1]
    assert rec["call"] == 2 and len(rec["drift"]) == 16 and set(rec["pools"]) == {"2", "8"}
    assert rec["pools"]["8"]["size"] == 16 and rec["pools"]["2"]["size"] == 12      # floor 12
    for pool in rec["pools"].values():
        assert 0 <= pool["tile_recall"] <= rec["kept_optional"]
        assert 0 < pool["mass_mean"] <= 1 + 1e-6
    policy.new_canvas()
    policy.refresh(0, _q(seed=4), 30 * 64 + 32, must, 2, kind="full", call=1, discover=lambda: lm2)
    rec = policy.stats.diag[-1]
    assert rec["call"] == 1 and "carry" in rec and rec["carry"]["overlap"] <= rec["carry"]["kept_optional"]


@pytest.mark.parametrize("name", ["wave:0.3:2:rc2=full", "wave:0.3:2:rc2=pool:pool=4", "uniform:4"])
def test_fused_flag_gives_identical_keeps_on_cpu(name):
    """``fused=True`` routes through ``select_fused`` (CPU fallback = the same references)."""
    lm1, lm2 = _log_mass(16, 30, 32, 11), _log_mass(16, 30, 32, 12)
    must = range(29, 30)
    keeps = []
    for fused in (False, True):
        policy = p8.Policy(p8.parse_arm(name), kv_heads=4, fused=fused)
        k1 = policy.refresh(0, _q(), 30 * 64, must, 3, kind="full", call=1, discover=lambda: lm1)
        kind = policy.event(0, 2) or "full"
        k2 = policy.refresh(0, _q(seed=1), 30 * 64, must, 3, kind=kind, call=2, discover=lambda: lm2,
                            pool_discover=lambda idx: lm2.gather(
                                1, p8.unit_pool(idx, 16)[..., None].expand(-1, -1, 32)).contiguous())
        keeps.append((k1, k2))
    assert torch.equal(keeps[0][0], keeps[1][0]) and torch.equal(keeps[0][1], keeps[1][1])
