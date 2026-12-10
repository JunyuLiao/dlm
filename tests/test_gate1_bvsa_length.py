import torch

from experiments.gate1_bvsa_length import fit_length_selector
from experiments.gate1_bvsa_selectors import Selector


def test_length_fit_composes_with_control_and_exact_quota():
    policy, receipt = fit_length_selector(Selector("exact_mass_b"), {3: 20, 15: 5}, .5)
    assert receipt["status"] == "matched"
    log_mass = torch.arange(4, dtype=torch.float32)[None, :, None]
    keep = policy.select(log_mass, range(3, 4), budget=1, audit=True)
    assert keep.sum().item() == policy.quota(1, 3) + 1
    assert keep[0, 3]


def test_high_skip_infeasible_under_length_floor():
    policy, receipt = fit_length_selector(Selector("val_norm_mass"), {66: 100}, .97)
    assert policy is None
    assert receipt["status"] == "infeasible"
    assert receipt["chosen"]["floor"] == 2
