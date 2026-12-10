import pytest

from experiments.gate1_frozen_policy import freeze_policy, operating_point


def test_freeze_uses_requested_sparsity_and_shared_policy():
    arms = [
        dict(target=target, selector="bvsa_loto_2b", alpha=0., allocation="alloc_length",
             refresh="refresh_r4", budget_skip=target,
             length=dict(floor=1 if target == .7 else 2, effective_skip=target))
        for target in (.5, .7, .95, .97)
    ]
    frozen = freeze_policy(arms)
    assert operating_point(frozen, .7)["length"]["floor"] == 1
    assert operating_point(frozen, .9)["length"] == {"floor": 2, "effective_skip": .9}
    assert frozen["operating_points"]["95"]["length"]["effective_skip"] == .95
    arms[0]["allocation"] = "uniform"
    with pytest.raises(ValueError, match="differs"):
        freeze_policy(arms)
