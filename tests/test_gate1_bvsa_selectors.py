import functools
import math

import pytest
import torch

from experiments.gate1_bvsa_selectors import (
    Selector,
    centroid_norms,
    pack_norms,
    prefix_budget,
    torch_omission,
)


@pytest.mark.parametrize("budget", [0, 1, 3, 4])
@pytest.mark.parametrize("name", ["exact_mass_b", "exact_mass_2b", "val_norm_mass"])
def test_mass_and_norm_controls(name, budget):
    p = torch.tensor([[[.10, .05], [.08, .28], [.30, .10],
                       [.42, .47], [.03, .06], [.07, .04]]])
    mandatory = range(2, 4)
    norms = torch.tensor([[.1, .3, 5, 5, 3, 2]])
    values = p.amax(-1)[0]
    if name == "val_norm_mass":
        values *= norms[0]
    order = sorted((0, 1, 4, 5), key=lambda i: -float(values[i]))
    quota = min(4, budget * (2 if name == "exact_mass_2b" else 1))
    expected = {*mandatory, *order[:quota]}
    keep = Selector(name).select(p.log(), mandatory, budget, norms=norms, audit=True)
    assert set(keep[0].nonzero().flatten().tolist()) == expected


@pytest.mark.parametrize("alpha, expected", [
    (0.0, {3, 4, 5, 7}),
    (0.3, {3, 4, 5, 7}),
    (0.5, {0, 4, 5, 7}),
])
def test_core_and_complement_have_exact_quota(alpha, expected):
    logs = torch.tensor([[[8.], [7.], [6.], [5.], [4.], [3.], [2.], [12.], [1.], [0.]]])
    seen = []

    def score(ids, log_total):
        seen.extend(ids[0].tolist())
        assert torch.equal(log_total, logs.logsumexp(1))
        return ids.float()

    keep = Selector("bvsa_shortlist_2b", alpha).select(logs, range(7, 8), 3, omission=score, audit=True)
    assert seen == list(range(math.floor(alpha * 3), 6))
    assert set(keep[0].nonzero().flatten().tolist()) == expected


def test_padded_rows_zero_norms_and_partial_canvas_quota():
    log_mass = torch.full((2, 6, 2), -torch.inf)
    log_mass[:, :, 0] = 0.0
    keep = Selector("val_norm_mass").select(log_mass, range(0, 2), 2, norms=torch.zeros(2, 6), audit=True)
    assert keep[:, :2].all() and (keep.sum(1) == 4).all()
    assert [prefix_budget(n, 1, .97) for n in (1, 2, 33, 64)] == [0, 1, 1, 1]
    assert prefix_budget(65, 1, .95) == 3


def test_committed_norms_and_gqa_mapping():
    values = torch.ones(128, 2, 4, dtype=torch.bfloat16)
    values[:64, 1] = 2
    values[64:, 0] = -3
    norms = centroid_norms(values)
    assert torch.equal(norms, torch.tensor([[2., 6.], [4., 2.]]))
    units = pack_norms(norms, 4, 129, 3)
    assert torch.equal(units, torch.tensor([[2., 6., 0.]] * 4 + [[4., 2., 0.]] * 4))


def attention_state(dim, rows, device):
    rng = torch.Generator(device=device).manual_seed(17)
    q = torch.randn(rows, 4, dim, generator=rng, device=device, dtype=torch.bfloat16)
    k, v = torch.randn(2, 149, 2, dim, generator=rng, device=device, dtype=torch.bfloat16)
    scale = dim ** -0.5
    logits = torch.einsum("qhd,khd->hqk", q.float(), k.float().repeat_interleave(2, dim=1)) * scale
    prob = logits.softmax(-1)
    reference = torch.einsum("hqk,khd->qhd", prob, v.float().repeat_interleave(2, dim=1)).to(q.dtype)
    pad_rows = (-rows) % 128
    logits_by_tile = torch.nn.functional.pad(logits, (0, 43, 0, pad_rows), value=-torch.inf)
    logs = logits_by_tile.reshape(-1, 128, 3, 64).logsumexp(-1).transpose(1, 2).contiguous()
    return q, k, v, reference, logs, scale


def test_torch_omission_matches_explicit_partial_output():
    q, k, v, ref, logs, scale = attention_state(128, 5, "cpu")
    candidates = torch.tensor([[0, 2]]).expand(4, -1)
    scores = torch_omission(q, k, v, ref, candidates, logs.logsumexp(1), scale)
    logits = q[:, 0].float() @ k[:, 0].float().T * scale
    p = logits.softmax(dim=-1)[:, 128:]
    partial = p @ v[128:, 0].float()
    exact = (partial - p.sum(-1, keepdim=True) * ref[:, 0].float()).norm(dim=-1).amax()
    torch.testing.assert_close(scores[0, 1], exact, rtol=.01, atol=.001)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for shortlist kernel parity")
@pytest.mark.parametrize("dim,rows,paged", [(128, 32, False), (512, 133, True)])
def test_cuda_shortlist_parity(dim, rows, paged):
    from experiments.gate1_bvsa_kernels import shortlist_omission

    q, k, v, ref, logs, scale = attention_state(dim, rows, "cuda")
    candidates = torch.tensor([[0, 2]], device="cuda").repeat(len(logs), 1)
    totals = logs.logsumexp(1)
    totals.masked_fill_(totals == -torch.inf, 0)
    expected = torch_omission(q, k, v, ref, candidates, totals, scale)
    if paged:
        table = torch.tensor([2, 0, 1], device="cuda", dtype=torch.int32)

        def pages(x):
            logical = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 43)).reshape(3, 64, 2, dim)
            return logical[torch.tensor([1, 2, 0], device="cuda")].transpose(1, 2)

        k, v = pages(k), pages(v)
        scorer = functools.partial(shortlist_omission, page_table=table, length=149)
    else:
        scorer = shortlist_omission
    actual = scorer(q, k, v, ref, candidates, logs, totals, scale)
    torch.testing.assert_close(actual, expected, rtol=.012, atol=.0006)
