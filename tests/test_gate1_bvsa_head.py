import torch
import pytest

from experiments.gate1_bvsa_head import head_mask
from experiments.gate1_bvsa_selectors import Selector


@pytest.mark.parametrize("name", ["exact_mass_b", "val_norm_mass"])
@pytest.mark.parametrize("baseline", [0, 1, 3, 8])
def test_head_budget_is_exact_and_preserves_mandatory(name, baseline):
    rng = torch.Generator().manual_seed(581)
    logs = torch.randn((4, 9, 32), generator=rng)
    norms = torch.rand((4, 9), generator=rng)
    keep = head_mask(Selector(name), logs, range(8, 9), baseline, norms=norms, audit=True)
    assert keep[:, -1].all()
    assert keep.sum().item() == 4 * (baseline + 1)
    if baseline:
        assert keep[:, :8].sum(1).min().item() >= (0 if baseline <= 2 else baseline // 2)
        assert keep[:, :8].sum(1).max().item() <= min(8, max(3, 2 * baseline))
