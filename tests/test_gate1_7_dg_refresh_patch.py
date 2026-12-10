"""CPU test: Gate 1.7 DG refresh-accounting patch follows each arm's refresh schedule."""
import types

import pytest

from experiments import gate1_7_dg_runner as g

SRC = '''
class Worker:
    def __init__(self, arm):
        self.arm = arm

    def request(self, calls, refresh_layer_calls):
        if not self.arm.startswith("dense_"):
            refreshes = 5 * sum((n + 3) // 4 for n in calls)
            if refresh_layer_calls != refreshes:
                raise ValueError("Unexpected support dispatch or mass quota")
        return refreshes
'''


def fake_runner(tmp_path):
    path = tmp_path / "fake_runner.py"
    path.write_text(SRC)
    module = types.ModuleType("fake_runner")
    module.__file__ = str(path)
    exec(compile(SRC, str(path), "exec"), module.__dict__)
    import linecache
    linecache.updatecache(str(path), module.__dict__)
    return module


def test_patch_substitutes_one_line_and_follows_rc2(tmp_path, monkeypatch):
    runner = fake_runner(tmp_path)
    monkeypatch.setattr("inspect.getsource", lambda obj: SRC.split("    def request", 1)[1].join(["    def request", ""]))
    digest = g.patch_refresh_accounting(runner)
    assert len(digest) == 64
    worker = runner.Worker("wave:frozen:2:none:rc2")
    # calls per canvas 6 -> refreshes at 1, 2, 5 (rc2) = 3 per layer; 13 -> 1,2,5,9,13 = 5
    assert worker.request([6, 13], 5 * (3 + 5)) == 40
    with pytest.raises(ValueError):
        worker.request([6], 5 * 2)          # the inherited r=4 count is now rejected for rc2
    plain = runner.Worker("wave_static_bos0_v2")
    assert plain.request([6, 13], 5 * (2 + 4)) == 30   # unchanged for plain r=4 arms
    assert plain.request([1], 5) == 5


def test_patch_refuses_unexpected_source(tmp_path, monkeypatch):
    runner = fake_runner(tmp_path)
    monkeypatch.setattr("inspect.getsource", lambda obj: "def request(self):\n    return 0\n")
    with pytest.raises(AssertionError):
        g.patch_refresh_accounting(runner)
