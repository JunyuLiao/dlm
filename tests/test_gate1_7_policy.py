"""CPU tests for the Gate 1.7 arm policy and latency helpers."""
import math

import pytest
import torch

from experiments import gate1_7_dllm_kernels as g
from experiments.gate1_5b_jdtc_kernels import KVCache
from experiments.gate1_7_policy import ARMS, Arm, Policy, Stats, parse_arm


def make_state(seed=0, heads=8, kv=2, rows=32, length=64 * 12 + 32, dim=16, scale=None):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(heads, rows, dim, generator=gen)
    q = q * torch.linspace(.3, 3., heads)[:, None, None]
    k = torch.randn(kv, length, dim, generator=gen)
    v = torch.randn(kv, length, dim, generator=gen)
    scale = scale or dim ** -.5
    return q, KVCache(k, v), scale


def discover_fn(q, cache, scale):
    """[H, T, R] exact log-mass per (head, KV64 tile, row), BOS included (LLaDA layout, QB=1)."""
    heads, rows, _ = q.shape
    kv, length = cache.key.shape[:2]
    group = heads // kv
    k = cache.key.repeat_interleave(group, 0)
    logits = scale * torch.einsum("hrd,htd->hrt", q.double(), k.double())
    tiles = math.ceil(length / 64)
    pad = tiles * 64 - length
    logits = torch.nn.functional.pad(logits, (0, pad), value=-math.inf)
    lm = logits.view(heads, rows, tiles, 64).logsumexp(-1)
    return lambda: lm.transpose(1, 2).contiguous().float()


def dense(q, cache, scale):
    heads = q.shape[0]
    group = heads // cache.key.shape[0]
    k = cache.key.repeat_interleave(group, 0).double()
    v = cache.value.repeat_interleave(group, 0).double()
    w = torch.softmax(scale * torch.einsum("hrd,htd->hrt", q.double(), k), -1)
    return torch.einsum("hrt,htd->hrd", w, v)


def refresh(arm, q, cache, scale, *, budget=3, eps=.3, committed_rows=None, force=None):
    length = cache.key.shape[1]
    tiles = math.ceil(length / 64)
    policy = Policy(arm, kv_heads=cache.key.shape[0], capacity_tiles=tiles + 4)
    policy.force_keep = force
    keep, entry = policy.refresh(0, q, cache, length, range(tiles - 1, tiles), budget, scale,
                                 discover_fn(q, cache, scale), eps=eps, committed_rows=committed_rows)
    return policy, keep, entry


def test_named_and_structured_arms():
    assert {"wave_static_bos0_v2", "wave_qk_bos0", "wave_exact_lse_tail_bos0", "wave_estra_var_tail_bos0",
            "flashblock_exact_res_bos0", "exact_mass_b_r4", "exact_mass_2b_r4"} <= set(ARMS)
    a = parse_arm("budget:a0:2:jensen")
    assert (a.select, a.score, a.cap, a.tail, a.aggregate, a.committed_weight) == ("budget", "a0", 2., "jensen", "max", None)
    a = parse_arm("budget:mass:1.5:none:mean:cw0")
    assert (a.cap, a.tail, a.aggregate, a.committed_weight) == (1.5, "none", "mean", 0.)
    a = parse_arm("uniform:7:plain")
    assert (a.select, a.fixed_budget, a.needs_tail) == ("uniform", 7, False)
    a = parse_arm("wave:frozen:4:jensen:cw0")
    assert a.eps is None and a.cap == 4. and a.committed_weight == 0.
    a = parse_arm("budget:mass:2:none:rc2")
    assert a.refresh_at == (2,) and a.tail == "none" and a.aggregate == "max"
    assert [c for c in range(1, 11) if a.is_refresh(c)] == [1, 2, 5, 9]
    assert [c for c in range(1, 11) if ARMS["wave_static_bos0_v2"].is_refresh(c)] == [1, 5, 9]
    assert parse_arm("wave:frozen:2:jensen:rc2+3").refresh_at == (2, 3)
    with pytest.raises(KeyError):
        parse_arm("bogus:1")


def test_wave_arm_matches_frozen_rule_and_cap():
    q, cache, scale = make_state(1)
    _, keep, _ = refresh(ARMS["wave_qk_bos0"], q, cache, scale, budget=3, eps=.3)
    lm = discover_fn(q, cache, scale)()
    tiles = lm.shape[1]
    want = g.cpu_wave_select(lm, range(tiles - 1, tiles), .3, min(tiles - 1, max(3, math.ceil(2 * 3))))
    assert torch.equal(keep, want)
    assert keep[:, -1].all()


def test_uniform_and_budget_counts():
    q, cache, scale = make_state(2)
    tiles = math.ceil(cache.key.shape[1] / 64)
    _, keep, _ = refresh(ARMS["exact_mass_2b_r4"], q, cache, scale, budget=3)
    assert (keep[:, :tiles - 1].sum(1) == 6).all()
    _, keep, _ = refresh(parse_arm("uniform:5:plain"), q, cache, scale, budget=3)
    assert (keep[:, :tiles - 1].sum(1) == 5).all()
    _, keep, _ = refresh(parse_arm("uniformx:1.5:plain"), q, cache, scale, budget=3)
    assert (keep[:, :tiles - 1].sum(1) == 5).all()
    for score in ("mass", "a0", "a1", "a2"):
        _, keep, _ = refresh(parse_arm(f"budget:{score}:2:jensen"), q, cache, scale, budget=3)
        counts = keep[:, :tiles - 1].sum(1)
        assert int(counts.sum()) == q.shape[0] * 3, score       # exact skip, zero calibration
        assert int(counts.max()) <= max(3, math.ceil(2 * 3)), score
        assert keep[:, -1].all()


def test_flashblock_merge_is_exact_dense_attention():
    q, cache, scale = make_state(3)
    length = cache.key.shape[1]
    policy, keep, entry = refresh(ARMS["flashblock_exact_res_bos0"], q, cache, scale, budget=2, eps=.5)
    # kept partition: attention over kept tiles excluding BOS token 0
    heads = q.shape[0]
    group = heads // cache.key.shape[0]
    k = cache.key.repeat_interleave(group, 0).double()
    v = cache.value.repeat_interleave(group, 0).double()
    logits = scale * torch.einsum("hrd,htd->hrt", q.double(), k)
    tile_of = torch.arange(length) // 64
    kept_tokens = keep[:, tile_of][:, None, :].expand_as(logits).clone()
    kept_tokens[..., 0] = False
    masked = logits.masked_fill(~kept_tokens, -math.inf)
    lse = masked.logsumexp(-1)
    value = torch.einsum("hrt,htd->hrd", torch.softmax(masked, -1), v)
    out = policy.merge(0, q, cache, value.float(), lse.float(), scale)
    assert torch.allclose(out.double(), dense(q, cache, scale), atol=2e-4)


@pytest.mark.parametrize("name", ["wave_static_bos0_v2", "wave_qk_bos0", "wave_exact_lse_tail_bos0",
                                  "wave_estra_var_tail_bos0", "budget:a2:2:jensen"])
def test_tail_arms_merge_finite_and_near_dense(name):
    q, cache, scale = make_state(4)
    policy, keep, _ = refresh(parse_arm(name), q, cache, scale, budget=4, eps=.2)
    heads = q.shape[0]
    group = heads // cache.key.shape[0]
    k = cache.key.repeat_interleave(group, 0).double()
    v = cache.value.repeat_interleave(group, 0).double()
    logits = scale * torch.einsum("hrd,htd->hrt", q.double(), k)
    tile_of = torch.arange(cache.key.shape[1]) // 64
    kept_tokens = keep[:, tile_of][:, None, :].expand_as(logits).clone()
    kept_tokens[..., 0] = False
    masked = logits.masked_fill(~kept_tokens, -math.inf)
    out = policy.merge(0, q, cache, torch.einsum("hrt,htd->hrd", torch.softmax(masked, -1), v).float(),
                       masked.logsumexp(-1).float(), scale)
    assert out.isfinite().all()
    err = (out.double() - dense(q, cache, scale)).norm() / dense(q, cache, scale).norm()
    # Unstructured random keys make every sparse approximation coarse; Wave arms keep
    # 2B tiles per unit here. Budget arms reallocate across heads (A2's dispersion bound
    # favours diffuse heads on random values), so only a sanity bound applies to them.
    assert err < (.5 if name.startswith("wave") else 1.5)


def test_force_keep_substitutes_after_selection():
    q, cache, scale = make_state(5)
    tiles = math.ceil(cache.key.shape[1] / 64)
    forced = torch.zeros(q.shape[0], tiles, dtype=torch.bool)
    forced[:, -1] = True
    forced[:, 2] = True
    _, keep, entry = refresh(ARMS["wave_static_bos0_v2"], q, cache, scale, force=forced)
    assert keep is forced and entry["keep"] is forced


def test_committed_rows_do_not_drive_selection():
    q, cache, scale = make_state(6)
    rows = q.shape[1]
    committed = torch.zeros(rows, dtype=torch.bool)
    committed[:24] = True
    arm = parse_arm("budget:mass:2:jensen:cw0")
    _, keep_b1, _ = refresh(arm, q, cache, scale, budget=3, committed_rows=committed)
    # Equivalent: drop committed rows from the discovery tensor before selection.
    tiles = math.ceil(cache.key.shape[1] / 64)
    sub_q = q[:, 24:]
    _, keep_sub, _ = refresh(parse_arm("budget:mass:2:jensen"), sub_q, cache, scale, budget=3)
    assert torch.equal(keep_b1, keep_sub)
    # All rows committed -> every row drives selection (no empty-set degeneracy).
    _, keep_all, _ = refresh(arm, q, cache, scale, budget=3, committed_rows=torch.ones(rows, dtype=torch.bool))
    _, keep_plain, _ = refresh(parse_arm("budget:mass:2:jensen"), q, cache, scale, budget=3)
    assert torch.equal(keep_all, keep_plain)
    assert keep_b1[:, :tiles - 1].sum() == q.shape[0] * 3


def test_stats_summary_and_instrument_flag():
    q, cache, scale = make_state(7)
    length = cache.key.shape[1]
    tiles = math.ceil(length / 64)
    policy = Policy(ARMS["wave_qk_bos0"], kv_heads=2, capacity_tiles=tiles, record_masks=2)
    for instrument in (True, False, True, True):
        policy.refresh(0, q, cache, length, range(tiles - 1, tiles), 3, scale, discover_fn(q, cache, scale),
                       eps=.3, committed_rows=torch.zeros(q.shape[1], dtype=torch.bool), instrument=instrument)
    s = policy.stats.summary()
    assert s["refreshes"] == 3 and len(policy.masks) == 2
    assert 0 <= s["cap_hit_unit_rate"] <= 1 and s["optional_max"] <= 6
    assert Stats().summary() == dict(refreshes=0)


def test_latency_unit_stats():
    from experiments.gate1_7_latency import ratio_ci, unit_stats
    keep = torch.zeros(4, 10, dtype=torch.bool)
    keep[0, :6] = True
    keep[1, :1] = True
    keep[:, -1] = True
    s = unit_stats([dict(keep=keep, m0=9, cap=6, budget=3)])
    assert (s["min"], s["max"], s["mean"], s["cap_hit_rate"]) == (0., 6., 7 / 4, .25)
    r = ratio_ci([2.] * 24, [1.] * 24)
    assert r["ratio"] == 2. and r["ci_lo"] == r["ci_hi"] == 2.
