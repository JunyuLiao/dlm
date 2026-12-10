"""Gate 1.11 policy / runner wiring (CPU): arm grammar, Gate 1.10 delegation, all-row FP8 refresh on CPU
references (LLaDA and DiffusionGemma), and the DG factory patch."""
import math

import pytest
import torch

from experiments import gate1_8_policy as p8
from experiments import gate1_10_kernels as k10
from experiments import gate1_10_policy as p10
from experiments import gate1_11_kernels as k11
from experiments import gate1_11_policy as p11


def test_parse_afp8_and_delegation():
    a = p11.parse_arm111("fm:2:fl=q:bos=1:disc=afp8:dm=amax")
    assert isinstance(a, p11.Arm111) and isinstance(a, p10.Arm110)
    assert (a.select, a.disc, a.dmode, a.floor, a.bos, a.cap, a.rank, a.probe) == \
        ("fm", "afp8", "amax", "q", True, 2.0, "marginal", 0)
    assert a.name == "fm:2:fl=q:bos=1:disc=afp8:dm=amax" and a.describe()["gate"] == "1.11"
    assert p11.plan(a, 26, 511) == (26, 52, 6) and p11.plan(a, 256, 700) == (256, 512, 64)
    s = p11.parse_arm111("sem:1:disc=afp8:dm=amax:n=65")
    assert s.disc == "afp8" and p11.plan(s, 26, 511) == (65, 65, 0)
    old = p11.parse_arm111("f1:2:fl=q:bos=1:disc=fp8:qp=8:dm=amax")
    assert type(old) is p10.Arm110 and old.probe == 8
    with pytest.raises(KeyError):
        p11.parse_arm111("f1:2:disc=afp8:qp=8")
    assert [c for c in range(1, 12) if a.is_refresh(c)] == [1, 5, 9]


def test_dg_policy_survives_patched_factory(monkeypatch):
    real = p8.Policy

    def factory(arm, **kw):
        return p11.Policy111DG(arm, **kw) if isinstance(arm, p10.Arm110) else real(arm, **kw)
    monkeypatch.setattr(p8, "Policy", factory)
    arm = p11.parse_arm111("fm:2:fl=q:bos=1:disc=afp8:dm=amax")
    pol = p8.Policy(arm, kv_heads=2, record_masks=5, diagnose=False, fused=True)
    assert pol.arm is arm and pol.kv_heads == 2 and pol.work == {} and pol.f8 == {}
    assert pol.event(0, 1) == "full" and pol.event(0, 2) is None


@pytest.mark.parametrize("name", ["f1:2:fl=q:bos=1:disc=afp8:dm=amax", "fm:2:fl=q:bos=1:disc=afp8:dm=lse",
                                  "sem:1:disc=afp8:dm=amax"])
def test_llada_policy_cpu_afp8_refresh_matches_reference(name):
    torch.manual_seed(0)
    units, tiles = 16, 40
    length = 64 * tiles - 20
    arm = p11.parse_arm111(name)
    pol = p11.Policy111(arm, kv_heads=4, record_masks=2)
    pol.reset_request()
    must = range(tiles - 1, tiles)
    q = torch.randn(units, 32, 128, dtype=torch.bfloat16)
    k = torch.randn(4, length, 128, dtype=torch.bfloat16)
    keep = pol.refresh19(0, q, k, length, must, 8, 128 ** -.5, discover=None, instrument=True)
    f8 = pol.f8[0]
    lm = k11.llada_allrow_reference(q, k, f8.buf, f8.chan, 128 ** -.5, tiles - 1, length, mode=arm.dmode)
    quota, cap, floor = p11.plan(arm, 8, tiles - 1)
    sem = arm.select == "sem"
    ref = k10.floor_reference(lm, must, cap, 0 if sem else units * quota, floor=floor, tiles=tiles,
                              mandatory_tiles=must, bos=True if not sem else arm.bos, q=q, k=k, scale=128 ** -.5,
                              fixed=quota if sem else None, rank=arm.rank)
    assert torch.equal(keep, ref)
    assert int(keep[:, :tiles - 1].sum()) == units * quota
    assert len(pol.masks) == 1 and pol.masks[0]["floor"] == floor


def test_dg_policy_cpu_afp8_refresh_matches_reference():
    torch.manual_seed(3)
    ps, n, length = 16, 256, 5000
    pages = (length + ps - 1) // ps
    cache = (torch.randn(pages, 2, ps, 1024) * 0.2).bfloat16()
    table = torch.arange(pages, dtype=torch.int32)
    q = (torch.randn(16, n, 512) * 0.2).bfloat16()
    tiles = k10.tile_count(length)
    m0 = (length - n) // 64
    must = range(m0, tiles)

    def discover():                                  # the closure the DG runner passes (cache, table)
        return (cache, table)
    arm = p11.parse_arm111("fm:2:fl=q:bos=1:disc=afp8:dm=amax")
    pol = p11.Policy111DG(arm, kv_heads=2, record_masks=2)
    pol.reset_request()
    keep = pol.refresh(0, q, length, must, 16, kind="full", discover=discover)
    f8 = pol.f8[0]
    lm = k11.dg_allrow_reference(q, cache, table, f8.buf, f8.chan, m0, length, mode="amax")
    bos = pol.bos_logits(q, discover)
    ref_lm = __import__("experiments.gate1_9_kernels", fromlist=["x"]).bos_phantom(lm, bos)
    quota, cap, floor = p11.plan(arm, 16, m0)
    ref = k10.floor_reference(ref_lm, range(m0, tiles + 1), cap, 32 * quota, floor=floor, tiles=tiles,
                              mandatory_tiles=must, rank="marginal")
    assert torch.equal(keep, ref) and int(keep[:, :m0].sum()) == 32 * quota
