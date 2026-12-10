"""Gate 1.9 policy tests (CPU): arm parsing and schedules, R1 / Exact Mass / R2 keep maps with exact and
sub-linear (A5) discovery, incremental FP8 key copy, mask survival across a clean-replay reset, and the
runner's arm dispatch."""
import math

import pytest
import torch

from experiments import gate1_9_kernels as k9
from experiments import gate1_9_policy as p19
from experiments import gate1_8_kernels as k8


def test_parse_and_schedule():
    a = p19.parse_arm19("r1:2:disc=sub:pool=8:bos=1:rc2=full")
    assert (a.select, a.disc, a.pool, a.bos, a.rc2, a.cap) == ("r1", "sub", 8.0, True, "full", 2.0)
    assert [c for c in range(1, 14) if a.is_refresh(c)] == [1, 2, 5, 9, 13]
    b = p19.parse_arm19("r2:2:eta=0.25")
    assert b.select == "r2" and b.eta == 0.25 and b.rc2 == "off"
    assert [c for c in range(1, 14) if b.is_refresh(c)] == [1, 5, 9, 13]
    e = p19.parse_arm19("em:2:disc=sub")
    assert e.select == "em" and e.budget == 2.0
    assert a.describe()["epsilon_used"] is False and a.eps is None
    assert p19.is_gate19("r1:2") and not p19.is_gate19("uniformx:1") and not p19.is_gate19("wave:frozen:2")
    with pytest.raises(KeyError):
        p19.parse_arm19("r1:2:foo=1")


def _layer(length, seed):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(16, 32, 128, generator=gen)
    k = torch.randn(4, length, 128, generator=gen)
    return q, k


def _refresh(policy, q, k, length, budget, layer=0, instrument=True):
    tiles = k9.tile_count(length)
    must = range(tiles - 1, tiles)
    scale = 128 ** -.5
    full = k8.llada_discovery_reference(q, k, scale)

    def pool_discover(idx):
        return full.gather(1, idx.long().repeat_interleave(4, 0)[..., None].expand(-1, -1, 32)).contiguous()
    keep = policy.refresh19(layer, q, k, length, must, budget, scale, discover=lambda: full.contiguous(),
                            pool_discover=pool_discover, instrument=instrument)
    return keep, full, must


@pytest.mark.parametrize("bos", [False, True])
def test_r1_exact_keeps_exactly_k(bos):
    length = 64 * 40 + 32
    q, k = _layer(length, 1)
    pol = p19.Policy19(p19.parse_arm19(f"r1:2:bos={int(bos)}"))
    keep, full, must = _refresh(pol, q, k, length, 3)
    assert keep[:, must.start].all()
    assert int(keep[:, :must.start].sum()) == 16 * 3
    ref = k9.residual_reference(full, must, 6, 48, tiles=must.stop, mandatory_tiles=must, bos=bos, q=q, k=k,
                                scale=128 ** -.5)
    assert torch.equal(keep, ref)
    assert pol.stats.events["full"] == 1


def test_em_exact_is_uniform_quota():
    length = 64 * 30 + 32
    q, k = _layer(length, 2)
    pol = p19.Policy19(p19.parse_arm19("em:2"))
    keep, _, must = _refresh(pol, q, k, length, 3)
    assert torch.equal(keep[:, :must.start].sum(1), torch.full((16,), 6))


def test_sub_discovery_pool_contains_kept_tiles_and_exact_count():
    length = 64 * 120 + 32                      # 120 optional tiles; pool M = max(32, 4 * 3) = 32
    q, k = _layer(length, 3)
    pol = p19.Policy19(p19.parse_arm19("r1:2:disc=sub:pool=4"))
    keep, full, must = _refresh(pol, q, k, length, 3)
    assert pol.stats.events["sub"] == 1
    assert int(keep[:, :must.start].sum()) == 48
    # the kept optional tiles lie in each KV group's coarse pool
    k8buf, cs = pol.fp8[0][0][:, :64 * must.start], pol.fp8[0][1]
    rows = k9.coarse_rows_reference(q, k8buf, 128 ** -.5, must.start, probe=8, chan_scale=cs, k=k)
    pool = k9.topm_reference(k9.rownorm_reference(rows, must.start, must.stop), must.start, 32)
    allowed = torch.zeros(4, must.stop, dtype=torch.bool)
    allowed.scatter_(1, pool.long(), True)
    assert not (keep & ~allowed.repeat_interleave(4, 0)).any()


def test_sub_falls_back_to_exact_when_pool_covers_everything():
    length = 64 * 20 + 32                       # 20 optional tiles < floor 32
    q, k = _layer(length, 4)
    pol = p19.Policy19(p19.parse_arm19("r1:2:disc=sub"))
    keep, full, must = _refresh(pol, q, k, length, 2)
    assert pol.stats.events["sub"] == 0 and pol.stats.events["full"] == 1
    exact = p19.Policy19(p19.parse_arm19("r1:2"))
    keep2, _, _ = _refresh(exact, q, k, length, 2)
    assert torch.equal(keep, keep2)


def test_fp8_copy_is_incremental():
    q, k = _layer(64 * 50, 5)
    pol = p19.Policy19(p19.parse_arm19("r1:2:disc=sub"))
    buf, scale = pol._fp8(0, k[:, :64 * 30], 64 * 20)
    buf, scale = pol._fp8(0, k[:, :64 * 50], 64 * 45)          # grows past the initial headroom-free length
    ref = (k[:, :64 * 45].float() / scale[:, None, :]).clamp(-448, 448).to(torch.float8_e4m3fn)
    assert torch.equal(buf[:, :64 * 45].view(torch.uint8), ref.view(torch.uint8))
    assert pol.fp8[0][2] == 64 * 45


def test_r2_first_layer_matches_r1_then_tracks_the_target():
    length = 64 * 60 + 32
    pol = p19.Policy19(p19.parse_arm19("r2:2"))
    r1 = p19.Policy19(p19.parse_arm19("r1:2"))
    kept = []
    for layer in range(6):
        q, k = _layer(length, 10 + layer)
        keep, _, must = _refresh(pol, q, k, length, 4, layer=layer)
        if layer == 0:
            ref, _, _ = _refresh(r1, q, k, length, 4, layer=layer)
            assert torch.equal(keep, ref)
        kept.append(int(keep[:, :must.start].sum()))
    target = 16 * 4
    assert abs(sum(kept) / len(kept) - target) / target < 0.5
    assert len(pol.r2_log) == 6


def test_masks_survive_one_reset():
    length = 64 * 10 + 32
    q, k = _layer(length, 6)
    pol = p19.Policy19(p19.parse_arm19("r1:2"), record_masks=4)
    _refresh(pol, q, k, length, 2)
    assert len(pol.masks) == 1
    pol.reset_request()                          # clean replay reset
    _refresh(pol, q, k, length, 2, instrument=False)
    assert len(pol.masks) == 1                   # the audit pass's map is still available
    pol.reset_request()
    assert pol.masks == []


def test_runner_dispatch():
    from experiments import gate1_8_llada_runner as r8
    from experiments import gate1_8_policy as p8
    saved = (r8.STUDY, r8.LEASE, r8.WORKER_CUTOFF_HOURS, dict(r8.KERNELS), r8.source_hashes, p8.parse_arm, r8.Route)
    try:
        from experiments import gate1_9_llada_runner as runner
        runner.configure()
        assert isinstance(p8.parse_arm("r1:2:disc=sub"), p19.Arm19)
        assert p8.parse_arm("uniformx:1").select == "uniform"
        assert r8.KERNELS["name"] == "v2" and r8.KERNELS["fused"]
        assert "results/gate1_9" in str(r8.STUDY)
    finally:
        r8.STUDY, r8.LEASE, r8.WORKER_CUTOFF_HOURS, kernels, r8.source_hashes, p8.parse_arm, r8.Route = saved
        r8.KERNELS.clear()
        r8.KERNELS.update(kernels)


@pytest.mark.parametrize("name,budget", [("r1:2", 5), ("em:1", 5), ("r2:2", 5), ("r1:2", 40)])
def test_dg_policy_refresh_interface(name, budget):
    gen = torch.Generator().manual_seed(8)
    tiles, rows = 70, 256
    units = 16 * 2
    lm = (torch.randn(units, tiles, 128, generator=gen) * 3).contiguous()
    must = range(tiles - 4, tiles)
    q = torch.randn(16, rows, 512, generator=gen)
    pol = p19.Policy19DG(p19.parse_arm19(name), record_masks=2)
    keep = pol.refresh(0, q, 64 * tiles - 10, must, budget, kind="full", discover=lambda: lm)
    assert keep[:, must.start:].all()
    quota = min(must.start, budget)
    if name.startswith("r1"):
        assert int(keep[:, :must.start].sum()) == units * quota
        ref = k9.residual_reference(lm, must, min(must.start, 2 * budget), units * quota, tiles=tiles,
                                    mandatory_tiles=must)
        assert torch.equal(keep, ref)
    elif name.startswith("em"):
        assert torch.equal(keep[:, :must.start].sum(1), torch.full((units,), quota))
    assert pol.event(0, 5) == "full" and pol.event(0, 3) is None
    assert len(pol.masks) == 1


def test_dg_runner_dispatch():
    from experiments import gate1_8_dg_runner as r8dg
    from experiments import gate1_8_policy as p8
    saved = (r8dg.STUDY, r8dg.LEASE, r8dg.WORKER_CUTOFF_HOURS, p8.parse_arm, p8.Policy)
    try:
        from experiments import gate1_9_dg_runner as runner
        runner.configure()
        arm = p8.parse_arm("r1:2")
        assert isinstance(p8.Policy(arm, kv_heads=2, record_masks=0, diagnose=False, fused=True), p19.Policy19DG)
        assert isinstance(p8.Policy(p8.parse_arm("uniformx:1"), kv_heads=2), saved[4])
        with pytest.raises(ValueError):
            p8.Policy(p8.parse_arm("r1:2:disc=sub"), kv_heads=2)
    finally:
        r8dg.STUDY, r8dg.LEASE, r8dg.WORKER_CUTOFF_HOURS, p8.parse_arm, p8.Policy = saved


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bos_phantom_ranks_like_in_kernel_bos(seed):
    """bos_phantom + mandatory phantom column == the LLaDA in-kernel bos_subtract rule (R1 and EM)."""
    gen = torch.Generator().manual_seed(seed)
    tiles, length = 24, 64 * 24 - 10
    q = torch.randn(16, 32, 128, generator=gen)
    k = torch.randn(4, length, 128, generator=gen)
    k[:, 0] *= 3                                    # a strong BOS sink so the subtraction matters
    scale = 128 ** -.5
    full = k8.llada_discovery_reference(q, k, scale)
    must = range(tiles - 1, tiles)
    bos_logit = scale * (q.float() * k[:, 0].float().repeat_interleave(4, 0)[:, None, :]).sum(-1)
    ext = k9.bos_phantom(full, bos_logit)
    assert ext.shape == (16, tiles + 1, 32)
    z0 = torch.logsumexp(full.double(), 1)
    z1 = torch.logsumexp(ext.double(), 1)
    assert torch.allclose(z0, z1, atol=1e-4)
    for cap, total, fixed in ((4, 16 * 2, None), (3, 0, 2)):
        ref = k9.residual_reference(full, must, cap, total, tiles=tiles, mandatory_tiles=must, bos=True, q=q, k=k,
                                    scale=scale, fixed=fixed)
        got = k9.residual_reference(ext, range(tiles - 1, tiles + 1), cap, total, tiles=tiles, mandatory_tiles=must,
                                    fixed=fixed)
        assert int((ref != got).sum()) <= 2       # float rounding near ties only
        assert int(got[:, :must.start].sum()) == int(ref[:, :must.start].sum())


def test_dg_policy_bos_uses_runtime_cache_keys():
    gen = torch.Generator().manual_seed(9)
    tiles, rows, pages, page = 40, 256, 48, 64
    length = 64 * tiles - 7
    q = torch.randn(16, rows, 512, generator=gen)
    cache = torch.randn(pages, 2, page, 1024, generator=gen)
    table = torch.randperm(pages, generator=gen)[:tiles].int()
    units = 16 * 2
    lm = (torch.randn(units, tiles, 128, generator=gen) * 3).contiguous()
    must = range(tiles - 4, tiles)
    out = lm

    def discover():                                 # same free-variable names as the Gate 1.8 DG runtime closure
        return out if (cache is not None and table is not None) else None
    pol = p19.Policy19DG(p19.parse_arm19("r1:2:bos=1"))
    k0 = pol.bos_keys(discover)
    assert torch.equal(k0, cache[table[0].long(), :, 0, :512])
    logit = pol.bos_logits(q, discover)
    assert logit.shape == (units, 128)
    h, r = 9, 130                                   # head 9 (KV 1), row 130 = block 1 row 2
    assert torch.allclose(logit[h * 2 + 1, 2], (q[h, r] * cache[table[0].long(), 1, 0, :512]).sum(), atol=1e-3)
    keep = pol.refresh(0, q, length, must, 5, kind="full", discover=discover)
    ext = k9.bos_phantom(lm, logit)
    ref = k9.residual_reference(ext, range(tiles - 4, tiles + 1), 10, units * 5, tiles=tiles, mandatory_tiles=must,
                                units_per_group=units // 2)
    assert torch.equal(keep, ref)
    assert int(keep[:, :must.start].sum()) == units * 5 and keep[:, must.start:].all()


def test_em_fixed_tile_quota():
    a = p19.parse_arm19("em:1:n=3")
    assert a.select == "em" and a.tiles == 3
    length = 64 * 30 + 32
    q, k = _layer(length, 12)
    keep, _, must = _refresh(p19.Policy19(a), q, k, length, 7)
    assert torch.equal(keep[:, :must.start].sum(1), torch.full((16,), 3))
