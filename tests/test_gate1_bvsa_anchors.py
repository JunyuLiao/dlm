import torch

from experiments.gate1_bvsa_anchors import anchor_indices, force_anchor


def masses():
    p = torch.full((2, 9, 2), .1)
    p[0, 0] = .2
    return p.log()


def test_anchor_gates_and_optional_floor():
    log = masses()
    assert anchor_indices("anchor_prev_even", log, 8, 2, 64).tolist() == [7, 7]
    assert anchor_indices("anchor_prev_even", log, 8, 2, 96).tolist() == [-1, -1]
    assert anchor_indices("anchor_sink0_uncond", log, 8, 1, 96).tolist() == [0, 0]
    assert anchor_indices("anchor_cond_gated", log, 8, 2, 64).tolist() == [0, 7]
    assert anchor_indices("anchor_cond_gated", log, 8, 2, 96).tolist() == [0, -1]
    assert anchor_indices("anchor_sink0_cond", log[:, :4], 3, 2, 64).tolist() == [-1, -1]
    assert anchor_indices("anchor_prev_even_cond", log, 8, 1, 64).tolist() == [-1, -1]


def test_forcing_replaces_the_last_dynamic_tile_without_changing_quota():
    candidates = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
    got = force_anchor(candidates, torch.tensor([2, 2, 3]), torch.tensor([3, 7, -1]), 8)
    assert [r.nonzero().flatten().tolist() for r in got] == [[0, 3], [1, 7], [2, 3, 4]]
