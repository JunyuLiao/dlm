import pytest
import torch

from experiments.gate1_bvsa_allocation import (
    RefreshClock,
    calibrate_length_budget,
    head_budgets,
    layer_budgets,
    length_budget,
    phase_budget,
)


def test_length_and_phase_budgets():
    assert [length_budget(n, .8, 2) for n in (0, 1, 2, 3, 12)] == [0, 1, 2, 2, 4]
    assert phase_budget(12, 3, 15, 32) == 5
    assert phase_budget(12, 3, 16, 32) == 1
    assert phase_budget(3, 3, 0, 32) == 3
    assert phase_budget(0, 0, 0, 32) == 0


def test_length_fit_respects_integer_and_floor_limits():
    _, achieved = calibrate_length_budget({3: 20, 15: 5}, .5, 2)
    assert achieved == .5
    _, bound = calibrate_length_budget({66: 1}, .97, 2)
    assert bound == 1 - 3 / 67


@pytest.mark.parametrize("baseline,optional", [(0, 0), (1, 3), (7, 8), (16, 35)])
def test_layer_and_head_totals_and_bounds(baseline, optional):
    layer = layer_budgets((1.0, .4, .1, 0), baseline, optional)
    errors = torch.Generator().manual_seed(42)
    head = torch.rand((4, optional), generator=errors).sort(descending=True).values
    quota = head_budgets(head, baseline)
    for counts in (layer, quota.tolist()):
        assert sum(counts) == 4 * baseline
        assert min(counts) >= (0 if baseline <= 2 else baseline // 2)
        assert max(counts) <= min(optional, max(3, 2 * baseline))


def test_head_competition_preserves_probability_left_after_mandatory_tiles():
    masses = torch.tensor([[.006, .003, .001], [.6, .25, .05]])
    assert head_budgets(masses, 1).tolist() == [0, 2]
    assert layer_budgets((.01, .9), 1, 3) == (0, 2)


def test_zero_errors_preserve_uniform_quotas():
    assert layer_budgets((0, 0, 0, 0), 5, 12) == (5, 5, 5, 5)
    assert head_budgets(torch.zeros(4, 12), 5).tolist() == [5] * 4


@pytest.mark.parametrize("policy,delta,expected", [
    ("refresh_oneshot", None, [0]),
    ("refresh_r4", None, [0, 4]),
    ("refresh_progress", .25, [0, 3, 5]),
    ("refresh_progress", .35, [0, 5]),
])
def test_refresh_schedules_use_current_canvas(policy, delta, expected):
    clock = RefreshClock(policy, delta)
    calls = [2, 3, 8, 10, 9, 18, 19]
    assert [i for i, u in enumerate(calls) if clock.refresh(i, u, 32)] == expected
    assert clock.refresh(0, 0, 32)
