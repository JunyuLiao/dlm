from types import SimpleNamespace

from experiments.gate1_dg_policy import GLOBAL, PagedPolicy


def state():
    return SimpleNamespace(canvas=1, current_start=256, current_end=512, bvsa_unmasked=0,
                           bvsa_clock_coordinate=None, bvsa_clock=None)


def test_paged_phase_uses_accepted_native_canvas_fraction():
    policy = PagedPolicy(dict(allocation="alloc_step", phase_or_layer={"early": 1.5, "late": .5}))
    runtime = state()
    assert policy.for_layer(runtime, 5, 4, 20, 0) == (6, True)
    runtime.bvsa_unmasked = 128
    assert policy.for_layer(runtime, 11, 4, 20, 1) == (2, False)
    assert policy.observe_sampler and policy.expected_refresh((3, 4)) is None


def test_paged_layer_transfer_preserves_exact_pooled_global_quota():
    policy = PagedPolicy(dict(allocation="alloc_layer", phase_or_layer={"layer_errors": list(range(20))}))
    runtime = state()
    quotas = [policy.for_layer(runtime, layer, 2, 20, 0)[0] for layer in GLOBAL]
    assert sum(quotas) == 10 and min(quotas) == 0 and max(quotas) <= 4
    assert policy.expected_refresh((3, 5)) == 15


def test_unified_paged_policy_uses_global_uniform_layer_quotas_without_calibration():
    policy = PagedPolicy(dict(allocation="alloc_head_p_tight",
                              phase_or_layer={"layer1": True, "layer_errors": list(range(20))}))
    runtime = state()
    assert [policy.for_layer(runtime, layer, 64, 700, 0) for layer in GLOBAL] == [(64, True)] * 5
