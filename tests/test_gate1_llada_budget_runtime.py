import pytest
import torch

pytest.importorskip("triton")

from experiments.gate1_llada_budget_runtime import CanvasPolicy
from experiments.gate1_bvsa_allocation import head_budgets


def test_phase_changes_support_at_native_half_canvas():
    policy = CanvasPolicy("alloc_step")
    policy.observe(0, 14, 32)
    assert policy.budget(17, 4, 2) == 6
    assert policy.should_refresh(0, None, 6)
    policy.observe(1, 16, 32)
    assert policy.budget(17, 4, 2) == 2
    assert policy.should_refresh(1, 6, 2)
    policy.observe(2, 17, 32)
    assert not policy.should_refresh(2, 2, 2)


def test_progress_decision_is_shared_across_layers():
    policy = CanvasPolicy("uniform", "refresh_progress", .25)
    policy.observe(0, 4, 32)
    assert policy.should_refresh(0, None, 4)
    policy.observe(1, 12, 32)
    assert all(policy.should_refresh(1, 4, 4) for _ in range(20))
    policy.observe(2, 17, 32)
    assert not policy.should_refresh(2, 4, 4)
    with pytest.raises(RuntimeError, match="diverged"):
        policy.should_refresh(3, 4, 4)


def test_tight_probability_head_quotas_preserve_work_at_short_long_boundary():
    policy = CanvasPolicy("alloc_head_p_tight")
    probabilities = torch.tensor([[.9, .05, .02], [.03, .02, .01],
                                  [.8, .1, .05], [.2, .1, .05]])
    short = head_budgets(probabilities, 1, bounds=policy.head_bounds(1, 4))
    long = head_budgets(probabilities, 1, bounds=policy.head_bounds(1, 5))
    assert short.tolist() == [1, 1, 1, 1]
    assert long.tolist() == [1, 0, 2, 1]
    assert short.sum() == long.sum() == 4
    assert policy.head_bounds(2, 63) == (0, 4)
    assert policy.head_bounds(15, 511) == (7, 30)


def test_nonzero_layer_allocation_is_confined_to_long_prefixes():
    policy = CanvasPolicy("alloc_head_p_tight", layer1=True, layer_errors=range(1, 21))
    for optional, budget in ((4, 2), (63, 1), (63, 2), (511, 10)):
        quotas = [policy.budget(optional + 1, budget, layer) for layer in range(20)]
        assert sum(quotas) == 20 * budget
        if optional == 4 or budget == 1:
            assert set(quotas) == {budget}
        else:
            assert min(quotas) >= max(1, budget // 2)
            assert budget < max(quotas) <= max(3, 2 * budget - 1)
