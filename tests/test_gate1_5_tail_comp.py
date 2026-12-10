import pytest
import torch

from experiments.gate1_5_tail_comp import (
    Partition, bos_partition, bos_views, hoeffding, keep_tiles, log_weights, merge,
    partition, tail_summary, tile_masks, tile_summary, token_logits,
)


MODELS = [(128, 4, 128 ** -.5), (512, 2, 1.)]


@pytest.mark.parametrize("d,hkv,scale", MODELS)
@pytest.mark.parametrize("length,mutable_start", [(157, 112), (96, 31), (211, 192)])
def test_exact_merge(d, hkv, scale, length, mutable_start):
    generator = torch.Generator().manual_seed(1729)
    q = torch.randn(hkv, 4, d, generator=generator) / d ** .5
    k = torch.randn(hkv, length, d, generator=generator)
    v = torch.randn(hkv, length, d, generator=generator)
    v[:, 1::2] = -v[:, :length - 1:2]
    logits = token_logits(q, k, scale)
    valid, mandatory = tile_masks(length, mutable_start)
    logits_by_tile = torch.nn.functional.pad(logits, (0, valid.numel() - length), value=-torch.inf)
    tile_lse = logits_by_tile.unflatten(-1, valid.shape).logsumexp(-1)
    score = (tile_lse - logits.logsumexp(-1, keepdim=True)).amax(-2)
    expected = logits.double().softmax(-1) @ v.double()
    for budget in (0, 1, len(mandatory)):
        tiles = keep_tiles(score, mandatory, budget)
        assert tiles[:, mandatory].all()
        assert (tiles.sum(-1) == mandatory.sum() + min(budget, (~mandatory).sum())).all()
        keep = tiles.repeat_interleave(64, dim=-1)[:, None, :length]
        left = partition(logits, v, keep)
        right = partition(logits, v, ~keep)
        actual, fraction = merge(left, right)
        torch.testing.assert_close(actual.value.double(), expected, rtol=0, atol=1e-6)
        torch.testing.assert_close(actual.log_z, logits.logsumexp(-1), rtol=0, atol=1e-6)
        if keep.all():
            assert (fraction == 0).all()
            assert torch.equal(actual.value, left.value)


@pytest.mark.parametrize("d,hkv,scale", MODELS)
def test_bos_partition_and_zero_copy(d, hkv, scale):
    generator = torch.Generator().manual_seed(44)
    q = torch.randn(hkv, 3, d, generator=generator) / d ** .5
    cache = torch.randn(hkv, 96, 2 * d, generator=generator).bfloat16()
    keys, values = cache[..., :d], cache[..., d:]
    keys[:, 0] = 10 * q[:, 0].sign()
    values[:, 0] = 32.
    key0, value0 = bos_views(keys, values)
    assert key0.data_ptr() == keys.data_ptr()
    assert value0.data_ptr() == values.data_ptr()
    assert key0.untyped_storage().data_ptr() == value0.untyped_storage().data_ptr()
    assert (key0.numel() + value0.numel()) * cache.element_size() == 2 * hkv * d * 2 > 1024

    logits = token_logits(q.double(), keys.double(), scale)
    positions = torch.arange(keys.shape[-2])
    full = partition(logits, values.double(), positions < 96)
    rest = partition(logits, values.double(), positions != 0)
    single = bos_partition(q.double(), key0.double(), value0.double(), scale,
                           torch.ones_like(full.log_z, dtype=torch.bool))
    reconstructed, _ = merge(rest, single)
    torch.testing.assert_close(reconstructed.log_z, full.log_z, rtol=0, atol=1e-12)
    torch.testing.assert_close(reconstructed.value, full.value, rtol=0, atol=1e-12)
    _, ordinary, _ = tile_summary(keys[:, None, :64], values[:, None, :64], positions[:64] < 64)
    _, without_bos, _ = tile_summary(keys[:, None, :64], values[:, None, :64], positions[:64] != 0)
    assert (ordinary - without_bos).abs().mean() > .45
    torch.testing.assert_close(without_bos[:, 0], values[:, 1:64].float().mean(1))
    absent = bos_partition(q.double(), key0.double(), value0.double(), scale,
                           torch.zeros_like(full.log_z, dtype=torch.bool))
    torch.testing.assert_close(merge(rest, absent)[0].value, rest.value)


@pytest.mark.parametrize("d,hkv,scale", MODELS)
def test_exact_gradient_and_uniform_shift(d, hkv, scale):
    generator = torch.Generator().manual_seed(51)
    keys = torch.randn(hkv, 24, d, generator=generator, dtype=torch.float64)
    values = keys.neg()
    q0 = torch.randn(hkv, 29, d, generator=generator, dtype=torch.float64) / d ** .5
    q = torch.randn(hkv, 29, d, generator=generator, dtype=torch.float64) / d ** .5
    include = torch.rand(hkv, 29, 24, generator=generator) > .3
    include[..., :2] = True
    refresh = tail_summary(token_logits(q0, keys, scale), keys, values, include)
    truth = partition(token_logits(q, keys, scale), values, include)
    assert (truth.log_z + 1e-12 >= refresh.at(q, q0, scale).log_z).all()

    keys[..., 0] = 1.25
    q = q0.clone()
    q[..., 0] += .75
    refresh = tail_summary(token_logits(q0, keys, scale), keys, values, include)
    truth = partition(token_logits(q, keys, scale), values, include)
    updated = refresh.at(q, q0, scale)
    torch.testing.assert_close(updated.log_z, truth.log_z, rtol=0., atol=1e-12)
    torch.testing.assert_close(updated.value, truth.value, rtol=0., atol=1e-12)


def test_hoeffding_interval_and_empty_tail():
    generator = torch.Generator().manual_seed(2)
    keys = torch.randn(8, 5, 7, generator=generator, dtype=torch.float64)
    values = torch.randn(8, 5, 7, generator=generator, dtype=torch.float64)
    valid = torch.ones(8, 5, dtype=torch.bool)
    valid[0, 0] = False
    valid[-1, 3:] = False
    center, mean_v, radius = tile_summary(keys, values, valid)
    q0 = torch.randn(201, 7, generator=generator, dtype=torch.float64)
    q = torch.randn(201, 7, generator=generator, dtype=torch.float64)
    scale = .5
    logits = token_logits(q0, center, scale) + valid.sum(-1).log().double()
    proxy = tail_summary(logits, center, mean_v, valid.any(-1)).at(q, q0, scale)
    exact = partition(token_logits(q, keys.flatten(0, 1), scale), values.flatten(0, 1), valid.flatten())
    kept = torch.zeros_like(exact.log_z)
    a, b, bound, width = hoeffding(q, q0, scale, radius.max(), center.norm(dim=-1).max(), proxy.log_z, kept)
    assert ((a > 0) & (b > 0) & (width >= 0)).all()
    gap = exact.log_z - proxy.log_z
    assert ((gap >= -1e-7) & (gap <= bound + 1e-7)).all()
    assert ((exact.log_z.sigmoid() - proxy.log_z.sigmoid()) <= width + 1e-7).all()

    z, p = log_weights(torch.full((5, 4), -torch.inf))
    assert z.isneginf().all() and (p == 0.).all()
    empty = Partition(z, torch.zeros(5, 7))
    both, fraction = merge(empty, empty)
    assert both.log_z.isneginf().all() and (fraction == 0.).all()
    assert torch.equal(both.value, empty.value)


def test_stable_optional_quota_does_not_keep_invalid_tiles():
    scores = torch.tensor([[0., 0., -torch.inf, -1.], [-torch.inf, 0., -torch.inf, -torch.inf]])
    mandatory = torch.tensor([False, False, False, True])
    expected = torch.tensor([[True, False, False, True], [False, True, False, False]])
    assert torch.equal(keep_tiles(scores, mandatory, 1), expected)
