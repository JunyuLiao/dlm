"""Gate 1.10 policy / runner wiring (CPU)."""
import math

import pytest
import torch

from experiments import gate1_8_policy as p8
from experiments import gate1_10_kernels as k10
from experiments import gate1_10_policy as p10


def test_parse_and_plan():
    a = p10.parse_arm110("f1:2:fl=q:bos=1:disc=fp8:qp=8:dm=amax")
    assert (a.select, a.disc, a.probe, a.dmode, a.floor, a.bos, a.cap) == ("f1", "fp8", 8, "amax", "q", True, 2.0)
    assert p10.plan(a, 26, 511) == (26, 52, 6)
    assert p10.plan(a, 2, 63) == (2, 4, 0)
    assert p10.plan(p10.parse_arm110("f1:2:fl=m:bos=1"), 2, 63) == (2, 4, 1)
    assert p10.plan(p10.parse_arm110("f1:2:fl=m:bos=1"), 26, 511) == p10.plan(p10.parse_arm110("f1:2:fl=q"), 26, 511)
    s = p10.parse_arm110("sem:1:disc=fp8:n=65")
    assert p10.plan(s, 26, 511) == (65, 65, 0)
    assert p10.plan(p10.parse_arm110("fm:2"), 8, 100)[2] == 2 and p10.parse_arm110("fm:2").rank == "marginal"
    assert [c for c in range(1, 12) if a.is_refresh(c)] == [1, 5, 9]
    with pytest.raises(KeyError):
        p10.parse_arm110("f1:2:rc2=full")
    for b in range(1, 600):
        q, m = k10.floor_count(b, "q"), k10.floor_count(b, "m")
        assert q == b // 4 and (m == q if b >= 4 else m == (1 if b >= 2 else 0))


def test_dg_policy_survives_patched_factory(monkeypatch):
    """The DG runners replace ``p8.Policy`` with a factory function; Policy110DG must still initialise."""
    real = p8.Policy

    def factory(arm, **kw):
        return p10.Policy110DG(arm, **kw) if isinstance(arm, p10.Arm110) else real(arm, **kw)
    monkeypatch.setattr(p8, "Policy", factory)
    arm = p10.parse_arm110("f1:2:fl=q:bos=1:disc=fp8:qp=32")
    pol = p8.Policy(arm, kv_heads=2, record_masks=5, diagnose=False, fused=True)
    assert pol.arm is arm and pol.kv_heads == 2 and pol.work == {} and pol.f8 == {}
    assert pol.event(0, 1) == "full" and pol.event(0, 2) is None
    pol.reset_request()
    assert pol.f8 == {} and pol.arm is arm


def test_llada_policy_cpu_refresh_matches_reference():
    torch.manual_seed(0)
    units, tiles, rows = 16, 40, 32
    lm = torch.randn(units, tiles, rows)
    arm = p10.parse_arm110("f1:2:fl=q:bos=0")
    pol = p10.Policy110(arm, kv_heads=4, record_masks=2)
    must = range(tiles - 1, tiles)
    q = torch.randn(units, rows, 128, dtype=torch.bfloat16)
    k = torch.randn(4, 64 * tiles, 128, dtype=torch.bfloat16)
    keep = pol.refresh19(0, q, k, 64 * tiles, must, 8, 128 ** -.5, discover=lambda: lm, instrument=True)
    quota, cap, floor = p10.plan(arm, 8, tiles - 1)
    ref = k10.floor_reference(lm, must, cap, units * quota, floor=floor, tiles=tiles, mandatory_tiles=must)
    assert torch.equal(keep, ref) and int(keep[:, :tiles - 1].sum()) == units * quota
    assert (keep[:, :tiles - 1].sum(1) >= floor).all() and len(pol.masks) == 1 and pol.masks[0]["floor"] == floor
