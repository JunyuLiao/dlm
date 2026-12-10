import pytest

from experiments.gate1_budget_calibration import fit_length, fit_step, fit_uniform
from experiments.gate1_bvsa_allocation import phase_budget
from experiments.gate1_work_matching import match_ratio


def test_fixed_length_points_and_97_percent_degeneracy():
    trace = [dict(optional=59, early=True, visits=30)]
    fixed, _ = fit_length(trace, "ruler4k", .95)
    assert fixed["floor"] == 2
    bound, skip = fit_length(trace, "ruler4k", .97)
    assert bound == {"floor": 1, "effective_skip": 1.0}
    assert skip == pytest.approx(58 / 60)
    code, _ = fit_length(trace, "humaneval", .50)
    assert code == {"floor": 2, "effective_skip": .78125}


def test_phase_fit_can_preserve_exact_pooled_work_at_b_one():
    trace = [dict(optional=63, early=True, visits=20), dict(optional=63, early=False, visits=20)]
    parameter, skip = fit_uniform(trace, .96875, .9805)
    assert parameter == .9805
    assert skip == pytest.approx(.96875)
    tiers, actual = fit_step(trace, parameter, skip)
    assert tiers == {"early": 1.5, "late": .5}
    assert actual == pytest.approx(skip)


def test_phase_fit_uses_native_counts_when_half_canvas_cannot_match():
    trace = [dict(optional=7, early=u < 16, unmasked=u, visits=n)
             for u, n in ((12, 20), (16, 30), (25, 50))]
    params, skip = fit_step(trace, .99, .75, extended_early_tiers=True, calibrate_threshold=True)
    assert skip == pytest.approx(.75)
    assert {phase_budget(7, 1, u, 32, **params) for u in (12, 16, 25)} == {0, 2}


def test_work_rematch_searches_distinct_integer_quota_curves():
    plan = match_ratio({3: 20, 4: 30, 6: 50}, .5, .42)
    assert plan["expected_skip"] > .45
    assert match_ratio({0: 10, 1: 10}, .5, .42)["budget_skip"] == .42
