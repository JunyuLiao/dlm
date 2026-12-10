import math

import pytest
import torch

from experiments.gate1_bvsa_selectors import relative_loto, shortlist_log_total


def test_relative_loto_matches_direct_deletion_and_rescaling():
    mass = torch.tensor([.90, .06, .04], dtype=torch.float32)
    values = torch.tensor([[0., 0.], [4., -2.], [2., 5.]])
    ref = (mass[:, None] * values).sum(0)
    direct = []
    for j in range(len(mass)):
        keep = torch.arange(len(mass)) != j
        masked = (mass[keep, None] * values[keep]).sum(0) / mass[keep].sum()
        direct.append((masked - ref).norm() / ref.norm())
    actual = relative_loto(mass.log(), values, ref)
    torch.testing.assert_close(actual, torch.stack(direct))
    torch.testing.assert_close(actual, relative_loto(mass.log(), values * 8, ref * 8))
    assert actual[0].item() == pytest.approx(9)
    assert torch.isfinite(relative_loto(torch.zeros(1), values[:1], torch.zeros(2))).all()


def test_shortlist_normalizes_only_retained_tiles_and_mandatory():
    mass = torch.tensor([[[.54, .20], [.06, .20], [.18, .40], [.22, .20]]])
    indices = torch.tensor([[0, 1]])
    total = shortlist_log_total(mass.log(), indices, range(3, 4))
    torch.testing.assert_close(total.exp(), torch.tensor([[.82, .60]]))
    p = (mass.log()[:, 0] - total).exp()[0, 0]
    assert p.item() == pytest.approx(.54 / .82)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="H100 required")
@pytest.mark.parametrize("dim,rows", [(128, 32), (512, 133)])
def test_h100_loto_and_ordinary_torch_parity(dim, rows):
    from experiments.gate1_bvsa_kernels import shortlist_omission
    from experiments.gate1_bvsa_selectors import torch_omission
    from test_gate1_bvsa_selectors import attention_state

    q, k, v, ref, logs, scale = attention_state(dim, rows, "cuda")
    candidates = torch.tensor([[0, 2]], device="cuda").repeat(len(logs), 1)
    totals = logs.logsumexp(1)
    totals.masked_fill_(totals == -math.inf, 0)
    observed, ordinary = shortlist_omission(
        q, k, v, ref, candidates, logs, totals, scale, relative=True, with_ordinary=True,
    )
    for relative, score in ((True, observed), (False, ordinary)):
        expected = torch_omission(q, k, v, ref, candidates, totals, scale, relative=relative)
        torch.testing.assert_close(score, expected, rtol=.014, atol=.0007)
