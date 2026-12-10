"""Gate 1.14 report CPU tests: paired stratified bootstrap, summaries, leaf names, forbidden-key scan."""
import numpy as np
import pytest

from experiments import gate1_14_report as rep


def _rec(i, task, score, N=8, C=2, T=40, kept=10., elig=100., clean=True):
    r = dict(id=f"{task}/{i:03d}", task=task, score=score, N=N, C=C, T=T, finished=True, early_eos=T <= 32,
             at_cap=False, accounting=dict(eligible_tiles=elig, kept_tiles=kept, optional_tiles=elig - 32,
                                           kept_optional_tiles=kept - 32 if kept > 32 else 0.,
                                           denoise_layer_calls=N * 36, refresh_layer_calls=2 * 36))
    if clean:
        r.update(clean_S_seconds=0.5, clean_W_seconds=1.5, timed_compile_capture=dict(triton=0, cute=0, capture=0))
    return r


def test_leaf_names_match_runner():
    assert rep.leaf("geo:2:disc=fast") == "geo_2_disc-fast" and rep.leaf("em:1") == "em_1"


def test_bootstrap_identical_arms_is_zero():
    a = [_rec(i, t, s) for i, (t, s) in enumerate([("x", 100.), ("x", 0.), ("y", 50.), ("y", 25.)])]
    b = [dict(r) for r in a]
    out = rep.bootstrap(a, b, "ruler32k")
    assert out["diff"] == 0 and out["ci_lo"] == 0 and out["ci_hi"] == 0 and out["strata"] == 2


def test_bootstrap_equal_task_average_and_pairing():
    a = [_rec(0, "x", 100.), _rec(1, "x", 100.), _rec(0, "y", 0.), _rec(1, "y", 0.), _rec(2, "y", 0.), _rec(3, "y", 0.)]
    b = [_rec(0, "x", 0.), _rec(1, "x", 0.), _rec(0, "y", 0.), _rec(1, "y", 0.), _rec(2, "y", 0.), _rec(3, "y", 0.)]
    out = rep.bootstrap(a, list(reversed(b)), "ruler32k")         # pairing is by id, not by order
    assert out["diff"] == pytest.approx(50.0)                     # task x +100, task y 0 -> equal-task +50
    assert out["ci_lo"] == pytest.approx(50.0) and out["ci_hi"] == pytest.approx(50.0)


def test_bootstrap_humaneval_single_stratum_ci_covers_point():
    rng = np.random.default_rng(0)
    a = [_rec(i, f"HumanEval/{i}", float(100 * (rng.random() < .7))) for i in range(164)]
    b = [_rec(i, f"HumanEval/{i}", float(100 * (rng.random() < .6))) for i in range(164)]
    out = rep.bootstrap(a, b, "humaneval")
    assert out["strata"] == 1 and out["ci_lo"] < out["diff"] < out["ci_hi"] and out["draws"] == 10000


def test_summarize_skip_nc_and_clean_timing():
    recs = [_rec(0, "x", 100., N=8, C=2, kept=10., elig=100.), _rec(1, "x", 0., N=4, C=2, kept=30., elig=100.,
                                                                    clean=False)]
    s = rep.summarize(recs, dict(accuracy=50., scores=dict(x=50.)), "ruler32k")
    assert s["global_skip"] == pytest.approx(0.8) and s["N_over_C"] == pytest.approx(3.0)
    assert s["clean_requests"] == 1 and s["S_over_N_ms"] == pytest.approx(62.5) and s["timed_compile_capture"] == 0
    assert s["sample_mean_equal_task"] == 50.


def test_forbidden_key_regex():
    q = '"'                                                    # fixtures built at runtime: this file stays clean
    for key, tail in (("te" + "xt", ": 1"), ("pro" + "mpt", ':"x"'), ("go" + "ld", " : []"), ("ans" + "wer", ": 0"),
                      ("comp" + "letion", ': ""')):
        assert rep.FORBIDDEN_KEYS.search("{" + q + key + q + tail + "}")
    for ok in ('{"prompt_tokens": 3}', '{"output_sha256": "a"}', '{"answer_extraction": 1}'):
        assert not rep.FORBIDDEN_KEYS.search(ok)
