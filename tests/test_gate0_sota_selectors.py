from experiments.gate0_sota_selectors import SelectorState, receipt, select_cpu, select_torch


def scores():
    return [
        [[1, 1], [9, 9], [2, 2], [8, 8], [3, 3]],
        [[2, 2], [1, 1], [7, 7], [4, 4], [6, 6]],
    ]


def test_sparse_d_dense_seed_then_one_shot_hold():
    dense = select_cpu("sparse_d", scores(), [4], optional_budget=2, state=SelectorState(call=0))
    chosen = select_cpu("sparse_d", scores(), [4], optional_budget=2, state=SelectorState(call=1))
    held = select_cpu("sparse_d", scores(), [4], optional_budget=2,
                      state=SelectorState(call=2, previous=chosen))
    assert all(all(row) for row in dense)
    assert chosen == ((False, True, False, True, True), (False, False, True, True, True))
    assert held == chosen


def test_mage_selects_at_call_zero_and_risa_keeps_recent_grace():
    mage_dense = select_cpu("mage", scores(), [4], optional_budget=2, state=SelectorState(call=0))
    assert all(all(row) for row in mage_dense)
    mage_sparse = select_cpu("mage_sparse_s0", scores(), [4], optional_budget=2,
                             state=SelectorState(call=0))
    assert mage_sparse == ((False, True, False, True, True), (False, False, True, True, True))
    risa = select_cpu("risa_plan", scores(), [4], optional_budget=2, block_size=10,
                      state=SelectorState(call=0))
    assert all(row[-2] for row in risa)
    assert all(sum(row) == 3 for row in risa)


def test_step_dllm_is_global_cross_unit_budget():
    out = select_cpu("step_dllm", scores(), [4], optional_budget=1, state=SelectorState(call=0))
    assert sum(sum(row) - 1 for row in out) == 2
    assert out == ((False, True, False, False, True), (False, False, True, False, True))


def test_receipt_exposes_schedule_contract():
    assert receipt("sparse_d", 8, block_size=256)["seed_calls"] == 2
    assert receipt("mage", 8)["seed_calls"] == 1
    assert receipt("mage_sparse_s0", 8)["seed_calls"] == 0
    assert receipt("risa_plan", 8)["recoverable_full_kv"]
    assert receipt("risa_plan", 8, block_size=256)["grace_tiles"] == 0
    assert receipt("risa_plan", 64, block_size=256)["grace_tiles"] == 6
    assert receipt("step_dllm", 8)["global_cross_head_competition"]


def test_risa_small_budget_preserves_prefix_retrieval_tile():
    out = select_cpu("risa_plan", scores(), [4], optional_budget=1,
                     state=SelectorState(call=0))
    assert all(sum(row) == 2 for row in out)
    assert out == ((False, True, False, False, True), (False, False, True, False, True))


def test_step_dllm_per_head_floor_and_exact_quota():
    values = [
        [[0.1], [0.2], [0.3], [0.4], [0.5], [0.6]],
        [[0.1], [0.2], [0.3], [0.4], [0.5], [0.6]],
        [[0.1], [0.2], [0.3], [0.4], [0.5], [0.6]],
        [[0.1], [0.2], [0.3], [0.4], [0.5], [0.6]],
    ]
    out = select_cpu("step_dllm", values, [5], optional_budget=4,
                     state=SelectorState(call=0))
    assert all(sum(row) == 5 for row in out)
    assert all(sum(row[:4]) >= 1 for row in out)


def test_select_cpu_and_torch_parity():
    import torch
    values = torch.tensor(scores(), dtype=torch.float32)
    for name in ("sparse_d", "mage", "mage_sparse_s0", "risa_plan", "step_dllm"):
        call = 1 if name == "sparse_d" else 0
        expected = select_cpu(name, scores(), [4], optional_budget=2,
                              state=SelectorState(call=call))
        actual = select_torch(name, values, [4], optional_budget=2,
                              state=SelectorState(call=call)).tolist()
        assert tuple(tuple(row) for row in actual) == expected


def test_external_targets_keep_budget_within_two_percentage_points():
    values = [[[float((u + 1) * (tile + 1) + row / 10) for row in range(4)]
               for tile in range(100)] for u in range(16)]
    for name in ("sparse_d", "mage", "risa_plan", "step_dllm"):
        for target in (0.70, 0.95, 0.97):
            budget = round(100 * (1 - target)) - 1
            selected = select_cpu(name, values, [99], optional_budget=budget,
                                  state=SelectorState(call=1), block_size=32)
            achieved = 1 - (sum(sum(row) for row in selected) / (16 * 100))
            assert abs(achieved - target) <= 0.02
            assert achieved > 0.01


def test_humaneval_optional_prefix_floor():
    from experiments.gate0_llada_suite_runner import prefix_budget

    assert [prefix_budget(t, .5) for t in (1, 2, 3, 4, 8)] == [
        (0, False), (1, True), (1, False), (1, False), (3, False),
    ]
    assert [prefix_budget(t, .7) for t in (1, 2, 3, 4, 8)] == [
        (0, False), (1, True), (1, True), (1, False), (2, False),
    ]


def test_dense_anchors_cache_sparse_support_with_cpu_torch_parity():
    import torch
    from experiments.gate0_sota_selectors import config

    name = "step_dllm_dense_anchor"
    cfg = config(name, 2)
    previous_cpu = previous_torch = None
    previous_anchor = None
    for call in range(10):
        data = scores() if call < 4 or call >= 8 else [list(reversed(head)) for head in scores()]
        cpu_state, torch_state = SelectorState(call, previous_cpu), SelectorState(call, previous_torch)
        assert cfg.dense_anchor(cpu_state) == (call in (0, 4, 8))
        cpu = select_cpu(name, data, [4], optional_budget=2, state=cpu_state)
        actual = select_torch(name, torch.tensor(data), [4], optional_budget=2, state=torch_state)
        assert tuple(map(tuple, actual.tolist())) == cpu
        assert sum(sum(head) for head in cpu) == 6
        if cfg.dense_anchor(cpu_state):
            assert cpu != previous_anchor
            previous_anchor = cpu
        else:
            assert cpu == previous_anchor
        previous_cpu, previous_torch = cpu, actual
    assert not cfg.dense_anchor(SelectorState(call=1))
    assert cfg.refresh(SelectorState(call=1))


def test_step_dllm_keeps_exact_quota_with_tied_negative_infinity():
    import torch

    data = torch.full((2, 4, 1), -torch.inf)
    for name in ("step_dllm", "step_dllm_dense_anchor"):
        expected = select_cpu(name, data.tolist(), [3], optional_budget=2)
        actual = select_torch(name, data, [3], optional_budget=2)
        assert tuple(map(tuple, actual.tolist())) == expected
        assert actual.sum().item() == 6


def test_risa_and_mage_match_when_grace_is_zero():
    for budget in range(1, 10):
        assert receipt("risa_plan", budget)["grace_tiles"] == 0
        assert select_cpu("risa_plan", scores(), [4], optional_budget=budget) == select_cpu(
            "mage_sparse_s0", scores(), [4], optional_budget=budget)
