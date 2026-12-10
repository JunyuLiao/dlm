import pytest
import torch

from experiments.gate1_bvsa_allocation import head_budgets
from experiments.gate1_bvsa_selectors import Selector
from experiments.gate1_llada_budget_runtime import CanvasPolicy
from experiments.gate1_vdir import CommittedValueRMS, head_vdir_bounds, normalize_impact


def test_committed_rms_reuses_only_completed_tiles():
    values = torch.arange(192 * 2 * 8, dtype=torch.float32).reshape(192, 2, 8).bfloat16()
    cache = CommittedValueRMS()
    for tiles in (1, 1, 2):
        expected = values[:64 * tiles].float().square().sum(-1).mean(0).sqrt()
        torch.testing.assert_close(cache.get(3, tiles, values), expected)
    cache.clear()
    torch.testing.assert_close(cache.get(3, 1, 2 * values), 2 * values[:64].float().square().sum(-1).mean(0).sqrt())


@pytest.mark.parametrize("optional,budget,expected", [(3, 1, (1, 3)), (4, 2, (1, 4)), (5, 1, (0, 5)), (64, 2, (0, 6)), (512, 24, (12, 48))])
def test_vdir_exact_head_budget(optional, budget, expected):
    assert head_vdir_bounds(budget, optional) == expected
    floor, cap = expected
    impact = torch.arange(8, 0, -1).float()[:, None] * torch.arange(cap, 0, -1)
    ranked = normalize_impact(impact, torch.tensor([1., 2.]))
    budgets = head_budgets(ranked, budget, bounds=expected)
    assert budgets.sum() == 8 * budget
    assert budgets.min() >= floor and budgets.max() <= cap
    if optional == 3:
        assert budgets.tolist() == [1] * 8


def test_head_rms_preserves_ranking_under_independent_kv_scales():
    impact = torch.tensor([[2., 1.], [4., 3.], [7., 1.], [9., 6.]])
    rms = torch.tensor([2., 3.])
    scales = torch.tensor([4., .25])
    torch.testing.assert_close(normalize_impact(impact * scales.repeat_interleave(2)[:, None], rms * scales),
                               normalize_impact(impact, rms))


def test_layer1_never_starves_a_layer():
    policy = CanvasPolicy("alloc_head_vdir", layer1=True, layer_errors=[20.] + [1.] * 19)
    quotas = policy.layer_quotas(64, 2)
    assert min(quotas) == 1 and max(quotas) == 3 and sum(quotas) == 40


@pytest.mark.parametrize("budget", [1, 2, 3])
def test_ordinary_small_budget_alpha_equivalence(budget):
    torch.manual_seed(42)
    logs = torch.randn((8, 12, 4))
    def omission(indices, totals):
        return indices.float()
    args = (logs, range(11, 12), budget)
    for name in ("bvsa_shortlist_2b", "bvsa_shortlist_2b_selfref"):
        assert torch.equal(Selector(name, .3).select(*args, omission=omission),
                           Selector(name, 0.).select(*args, omission=omission))
