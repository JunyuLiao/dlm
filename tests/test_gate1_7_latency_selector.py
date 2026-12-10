"""CPU test: the timing harness's capture-safe budget selector is bit-identical to the frozen one."""
import torch

from experiments import gate1_7_dllm_kernels as g
from experiments import gate1_7_latency as lat


def test_capture_safe_budget_select_matches_frozen():
    frozen = g.budget_select
    try:
        receipt = lat.install_capture_safe_budget_select("cpu", trials=96)
        assert receipt["bit_identical"] and g.budget_select is not frozen
        safe = g.budget_select
        gen = torch.Generator().manual_seed(3)
        for _ in range(50):
            units, tiles = 8, 130
            scores = torch.randn((units, tiles), generator=gen).exp()
            scores[0, :5] = float("nan")
            for total, cap in ((16, 3), (40, 6), (1000, 200)):
                assert torch.equal(frozen(scores, range(129, 130), total, cap), safe(scores, range(129, 130), total, cap))
    finally:
        g.budget_select = frozen
