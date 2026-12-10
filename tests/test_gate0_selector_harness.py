from experiments.gate0_selector_harness import SelectorState, build_selector, replay_parity


def scores():
    return [
        [[9.0, 1.0], [2.0, 2.0], [1.0, 1.0], [7.0, 0.0], [3.0, 3.0]],
        [[8.0, 1.0], [1.0, 4.0], [1.0, 1.0], [6.0, 0.0], [2.0, 5.0]],
    ]


def test_control_replay_parity_and_mandatory_support():
    checks = replay_parity(scores(), [4], optional_budget=2)
    assert checks == {"dense_equals_all_kept": True, "mandatory_preserved": True, "shape_stable": True}


def test_external_plugins_share_shape_and_budget():
    for name in ("sparse_d", "mage", "risa_plan", "step_dllm"):
        result = build_selector(name, 2, grace_tiles=1).select(scores(), [4])
        assert len(result.mask) == 2
        assert all(len(row) == 5 and row[4] for row in result.mask)
        assert sum(result.mask[0]) <= 3


def test_hold_schedule_reuses_previous_map():
    plugin = build_selector("sparse_d", 2, refresh_period=4)
    first = plugin.select(scores(), [4], SelectorState(call=0))
    held = plugin.select(scores(), [4], SelectorState(call=1, previous=first.mask))
    assert first.refresh is True
    assert held.refresh is False
    assert held.mask == first.mask


def test_unknown_plugin_is_rejected():
    try:
        build_selector("unknown", 2)
    except ValueError as exc:
        assert "unsupported Gate 0 selector" in str(exc)
    else:
        raise AssertionError("unknown selector accepted")
