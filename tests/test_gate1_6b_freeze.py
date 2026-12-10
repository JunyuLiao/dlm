import importlib.util
import math
from pathlib import Path

import pytest
import torch

from experiments.gate1_5b_jdtc_kernels import KVCache, TileMetadata
from experiments.gate1_6b_freeze import (
    bos_fold, drift_overshoot, exact_omitted_log_z, interpolated_skip, next_epsilon,
    predict_full_skip, unit_rows,
)

NO_BOS = (Path(__file__).resolve().parents[1] / "results/gate1_6_wave_jdtc_20261203"
          / "stage4_ablations_profile/attempt002/no_bos.py")


def test_bos_fold_matches_two_term_logsumexp():
    z = torch.tensor([[0.3, -math.inf, 2.0]])
    bos = torch.tensor([[1.1, -0.4, -3.0]])
    omitted = torch.tensor([[True, True, False]])
    folded = bos_fold(z, bos, omitted)
    assert torch.allclose(folded[0, 0], torch.logsumexp(torch.tensor([0.3, 1.1]), 0))
    assert folded[0, 1] == -0.4 and folded[0, 2] == 2.0


def test_exact_omitted_log_z_matches_token_bruteforce():
    torch.manual_seed(0)
    heads, rows, tiles, dim = 2, 130, 5, 8
    q = torch.randn(heads, rows, dim)
    k = torch.randn(heads, tiles * 64, dim)
    logits = q @ k.transpose(1, 2)
    qb = math.ceil(rows / 128)
    padded = torch.full((heads, qb * 128, tiles * 64), -math.inf)
    padded[:, :rows] = logits
    per_tile = padded.unflatten(-1, (tiles, 64)).logsumexp(-1)
    log_mass = per_tile.view(heads, qb, 128, tiles).permute(0, 1, 3, 2).reshape(heads * qb, tiles, 128).contiguous()
    keep = torch.rand(heads * qb, tiles) > .5
    keep[:, -1] = True
    got = exact_omitted_log_z(log_mass, keep, heads, rows)
    token_keep = keep.view(heads, qb, tiles).repeat_interleave(128, 1)[:, :rows].repeat_interleave(64, -1)
    assert torch.equal(unit_rows(keep[:, 0], heads, rows), token_keep[..., 0])
    want = logits.masked_fill(token_keep, -math.inf).logsumexp(-1)
    assert torch.allclose(got, want, atol=1e-5, equal_nan=True)


def test_zero_drift_has_no_shift_and_never_worsens():
    torch.manual_seed(1)
    heads, rows, dim = 4, 20, 16
    q = torch.randn(heads, rows, dim)
    centroid = torch.randn(heads, rows, dim)
    log_z = torch.randn(heads, rows)
    log_z[0, :3] = -math.inf
    kept = torch.randn(heads, rows)
    bos = torch.randn(heads, rows)
    omitted = torch.rand(heads, rows) > .5
    exact = torch.randn(heads, rows)
    stats = drift_overshoot(q, q.clone(), centroid, log_z, kept, bos, omitted, exact, 1.)
    for name in ("abs_drift_logit", "merge_weight_shift", "effective_merge_weight_shift", "drift_worse"):
        values, valid = stats[name]
        assert values[valid].abs().max() == 0
    assert not stats["abs_drift_logit"][1][0, :3].any()
    assert torch.equal(stats["effective_merge_weight_shift"][1][0, :3], omitted[0, :3])


def test_drift_metrics_follow_the_merge_formula():
    q = torch.tensor([[[1., 2.]]])
    anchor = torch.tensor([[[0., 1.]]])
    centroid = torch.tensor([[[0.5, -1.]]])
    log_z, kept, bos = torch.tensor([[0.2]]), torch.tensor([[1.0]]), torch.tensor([[-0.5]])
    omitted, exact = torch.tensor([[True]]), torch.tensor([[0.4]])
    stats = drift_overshoot(q, anchor, centroid, log_z, kept, bos, omitted, exact, 2.)
    drift = 2. * (1 * .5 + 1 * -1.)
    assert math.isclose(stats["abs_drift_logit"][0].item(), abs(drift), rel_tol=1e-6)
    sigmoid = lambda x: 1 / (1 + math.exp(-x))
    lit = abs(sigmoid(0.2 + drift - 1.) - sigmoid(0.2 - 1.))
    assert math.isclose(stats["merge_weight_shift"][0].item(), lit, rel_tol=1e-5)
    z0f = math.log(math.exp(0.2) + math.exp(-0.5))
    zdf = math.log(math.exp(0.2 + drift) + math.exp(-0.5))
    assert math.isclose(stats["static_logz_error"][0].item(), abs(z0f - 0.4), rel_tol=1e-5)
    assert math.isclose(stats["drift_logz_error"][0].item(), abs(zdf - 0.4), rel_tol=1e-5)
    assert stats["drift_worse"][0].item() == float(abs(zdf - 0.4) > abs(z0f - 0.4))


def test_full_skip_prediction_recovers_anchors_and_interpolates():
    a = {i: (40 + i, 100 + 2 * i) for i in range(10)}
    b = {i: (20 + i, 100 + 2 * i) for i in range(10)}
    subset, panel = [1, 5, 9], list(range(10))
    for lam in (0., .3, 1.):
        measured = interpolated_skip(a, b, subset, lam)
        skip, fitted = predict_full_skip(a, b, subset, panel, measured)
        assert math.isclose(fitted, lam, abs_tol=1e-9)
        assert math.isclose(skip, interpolated_skip(a, b, panel, lam), rel_tol=1e-12)
    with pytest.raises(ValueError):
        predict_full_skip(a, b, subset, panel, 1.5)


def test_next_epsilon_inverts_piecewise_linear_curve():
    points = [(.1875, .45), (.5, .616)]
    assert math.isclose(next_epsilon(points, .501), .1875 + (.501 - .45) / (.616 - .45) * .3125)
    points.append((.28, .49))
    assert .28 < next_epsilon(points, .501) < .5
    assert next_epsilon([(.2, .4), (.3, .45)], .5) == pytest.approx(.4)


def test_frozen_no_bos_ablation_restores_unsplit_tile_zero():
    spec = importlib.util.spec_from_file_location("frozen_no_bos", NO_BOS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(2)
    key, value = torch.randn(2, 192, 8), torch.randn(2, 192, 8)
    cache = KVCache(key, value)
    meta = TileMetadata.allocate(cache, 3)
    module.include_bos(cache, meta)
    assert torch.allclose(meta.key[:, 0].float(), key[:, :64].mean(1), atol=1e-6)
    assert torch.allclose(meta.value[:, 0].float(), value[:, :64].mean(1), atol=1e-6)
    assert meta.count[0] == 64 and meta.count[1:].eq(0).all()
