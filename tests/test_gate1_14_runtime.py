"""Gate 1.14 CPU tests: native SDAR sampler logic (fake forward), arm grammar, sealing guard, Stage 0 selection and
privacy rules, prompt-length audit. No GPU, no model weights."""
import math

import pytest
import torch

from experiments import gate1_14_common as g14
from experiments import gate1_14_sdar_runtime as rt


# ----------------------------------------------------------------------------- sampler

class FakeEngine(rt.Engine):
    """``rt.Engine.generate`` driven by scripted logits (no model)."""

    def __init__(self, script, vocab=152000, capacity=4096):
        self.capacity = capacity
        self.script = script                      # call index -> (confidences [32], tokens [32])
        self.vocab = vocab
        self.calls = 0
        self.phases = []

    def prefill(self, ids, upto):
        self.phases.append(("prefill", upto))

    def forward(self, ids, start, phase, route=None, logits=True):
        self.phases.append((phase, start))
        if phase != "denoise":
            return None
        conf, tok = self.script(self.calls, ids)
        self.calls += 1
        out = torch.full((ids.shape[0], self.vocab), -1e4)
        # logit l for token tok and 0 for one competitor gives softmax prob p = 1 / (1 + exp(-l)) (others ~ 0)
        for r in range(ids.shape[0]):
            p = float(conf[r])
            out[r, int(tok[r])] = math.log(p / (1 - p))
            out[r, 0] = 0.
        return out


class NullRoute:
    def __init__(self):
        self.canvases, self.calls = [], []

    def new_canvas(self, s, e):
        self.canvases.append((s, e))

    def begin_call(self, c):
        self.calls.append(c)


def test_transfer_counts_one_per_step():
    assert rt.transfer_counts() == [1] * 32


def test_low_confidence_dynamic_commits_all_above_threshold_and_at_least_one():
    # every call: rows 0..3 at 0.95 (above 0.9), others at 0.6 -> first call commits 4, later calls commit 1 each
    def script(i, ids):
        conf = torch.full((32,), 0.6)
        conf[:4] = 0.95
        return conf, torch.full((32,), 7)
    eng = FakeEngine(script)
    prompt = torch.arange(1, 65)                 # 64 tokens: 2 full prefill blocks, first canvas fully masked
    res = eng.generate(prompt, 32, NullRoute())
    # canvas 1: call 1 commits 4 (rows 0-3 above threshold); afterwards rows 0-3 are not masked, so each call
    # commits the single most confident masked row -> 1 + 28 = 29 calls
    assert res["block_calls"] == [29] and res["N"] == 29 and res["C"] == 1
    assert eng.phases[0] == ("prefill", 64) and eng.phases[-1] == ("commit", 64)


def test_canvas_never_exceeds_32_calls_and_stops_on_stop_token():
    def script(i, ids):
        tok = torch.full((32,), 7)
        if i == 40:
            tok[:] = rt.STOP_IDS[0]
        return torch.full((32,), 0.6), tok        # nothing above threshold -> exactly one commit per call
    eng = FakeEngine(script)
    res = eng.generate(torch.arange(1, 33), 128, NullRoute())
    assert all(c <= 32 for c in res["block_calls"])
    assert res["block_calls"][0] == 32 and res["stopped"] and res["finished"]
    assert res["C"] == 2 and res["tokens"][-1] == rt.STOP_IDS[0]


def test_prompt_remainder_is_unmasked_first_canvas_prefix():
    seen = []

    def script(i, ids):
        seen.append(ids.clone())
        return torch.full((32,), 0.99), torch.full((32,), 9)
    eng = FakeEngine(script)
    prompt = torch.arange(1, 41)                 # 40 tokens: one prefill block + 8 prompt tokens in canvas 1
    res = eng.generate(prompt, 24, NullRoute())
    assert eng.phases[0] == ("prefill", 32)
    assert torch.equal(seen[0][:8], prompt[32:40]) and bool((seen[0][8:] == rt.MASK_ID).all())
    assert res["block_calls"] == [1] and len(res["tokens"]) == 24


def test_prefilled_skips_prefill():
    eng = FakeEngine(lambda i, ids: (torch.full((32,), 0.99), torch.full((32,), 9)))
    eng.generate(torch.arange(1, 65), 32, NullRoute(), prefilled=True)
    assert not any(p[0] == "prefill" for p in eng.phases)


def test_route_call_indices_restart_per_canvas():
    eng = FakeEngine(lambda i, ids: (torch.full((32,), 0.6), torch.full((32,), 9)))
    route = NullRoute()
    eng.generate(torch.arange(1, 33), 64, route)
    assert route.calls[:32] == list(range(1, 33)) and route.calls[32:] == list(range(1, 33))
    assert route.canvases == [(32, 64), (64, 96)]


# ----------------------------------------------------------------------------- arms and guards

def test_arm_grammar_and_refusals():
    from experiments import gate1_9_policy as p19
    from experiments import gate1_13_policy as p13
    from experiments.gate1_14_policy import parse_arm
    geo = parse_arm("geo:2:disc=fast")
    assert isinstance(geo, p13.Arm113) and geo.rank == "r1_geo_row" and geo.disc == "fast" and geo.cap == 2.0
    assert geo.bos and geo.floor == "0"
    assert isinstance(parse_arm("fsem:1"), p13.Arm113) and parse_arm("fsem:1").is_fsem
    em1, em2 = parse_arm("em:1"), parse_arm("em:2")
    assert isinstance(em1, p19.Arm19) and em1.select == "em" and em1.budget == 1 and em2.budget == 2
    assert em1.disc == "exact"
    for bad in ("geo:2", "geo:2:disc=afp8", "f1:2", "em:3", "native"):
        with pytest.raises(KeyError):
            parse_arm(bad)


def test_refresh_schedule_is_r4():
    from experiments.gate1_14_policy import parse_arm
    for name in ("geo:2:disc=fast", "fsem:1", "em:1"):
        arm = parse_arm(name)
        assert [c for c in range(1, 14) if arm.is_refresh(c)] == [1, 5, 9, 13]


@pytest.mark.parametrize("name", ["results/x_unseen_ruler", "longbench_v2", "AIME26", "graphwalks90k", "confirm"])
def test_sealed_guard_refuses_reserves(name):
    with pytest.raises(SystemExit):
        g14.sealed_guard(name)


def test_runner_guard_accepts_only_exposed_panels():
    import argparse
    from experiments.gate1_14_sdar_runner import guard
    ok = argparse.Namespace(panel="ruler32k", target=95, arms=["geo:2:disc=fast"], output="results/x/stage3")
    guard(ok)
    for bad in (dict(target=97), dict(panel="humaneval", target=35), dict(arms=["f1:2"]),
                dict(target=0, arms=["geo:2:disc=fast"])):
        ns = argparse.Namespace(**dict(vars(ok), **bad))
        with pytest.raises(SystemExit):
            guard(ns)


def test_frozen_hashes_and_paths():
    assert g14.assert_frozen() == g14.FROZEN
    assert g14.WORKER_CUTOFF_HOURS == 4.5 and g14.HARD_CAP_HOURS == 5.0
    assert g14.STUDY.name == "gate1_14_model3_sdar_onboard_20261209"


# ----------------------------------------------------------------------------- Stage 0 rules

def test_stage0_scanner_flags_private_and_raw_fields(tmp_path, monkeypatch):
    from experiments import gate1_14_stage0 as s0
    monkeypatch.setattr(s0, "REPO", tmp_path)
    (tmp_path / "a").mkdir()
    (tmp_path / "a/ok.json").write_text('{"score": 1, "T": 3}')
    q = '"'                                                    # fixtures built at runtime: this file stays clean
    (tmp_path / "a/bad.json").write_text("{" + q + "te" + "xt" + q + ': "hello"}')
    (tmp_path / "a/tok.json").write_text("{" + q + "tok" + "ens" + q + ": [1, 2]}")
    (tmp_path / "a/key.txt").write_text("token hf_" + "a" * 34)
    (tmp_path / "a/m.pt").write_bytes(b"x")
    found = {f["file"]: f["rule"] for f in s0.scan_paths(["a/ok.json", "a/bad.json", "a/tok.json", "a/key.txt",
                                                          "a/m.pt", "x/private/y.json"])}
    assert "a/ok.json" not in found
    assert found["a/bad.json"] == "raw_text_or_token_field" and found["a/tok.json"] == "raw_text_or_token_field"
    assert found["a/key.txt"] == "credential_pattern" and found["a/m.pt"] == "binary_tensor_or_dataset"
    assert found["x/private/y.json"] == "private_path"


def test_stage0_report_selection():
    from experiments.gate1_14_stage0 import commit1, report_file
    s = "results/gate1_13_principled_alloc_fast_lse_20261208"
    assert report_file(f"{s}/final_report/attempt001/summary.md")
    assert report_file(f"{s}/stage3_full_verify/attempt001/frozen_verification_spec.json")
    assert not report_file(f"{s}/stage3_full_verify/attempt001/llada_ruler32k_90/geo/audit.jsonl")
    assert not report_file(f"{s}/queue/run_queue.sh")
    assert not report_file(f"{s}/reservation/attempt001/lease.json")
    assert not report_file(f"{s}/final_report/attempt001/private/x.json")
    assert not report_file("results/oss_wave1_fa4_vllm_20261206/final_report/attempt001/summary.md")
    paths = ["experiments/gate1_13_kernels.py", "experiments/gate1_14_common.py", "experiments/gate1_x/y.py",
             "tests/test_gate1_13_kernels.py", "scripts/gate0_projection_audit.py", "HANDOFF.md"]
    assert commit1(paths) == ["experiments/gate1_13_kernels.py", "tests/test_gate1_13_kernels.py",
                              "scripts/gate0_projection_audit.py"]


# ----------------------------------------------------------------------------- render audit

def test_prompt_length_audit_counts_beyond_window():
    from experiments.gate1_14_render import audit
    rows = {"ruler32k": [dict(task="a", ids=[0] * 32700, budget=128), dict(task="b", ids=[0] * 100, budget=128)]}
    rep = audit(rows, {"ruler32k": {}}, {})
    p = rep["panels"]["ruler32k"]
    assert p["beyond_native_window_32768"] == 1 and p["beyond_native_window_max_excess"] == 32828 - 32768
    assert "text" not in str(rep.keys())
