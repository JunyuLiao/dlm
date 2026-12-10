"""Observe the integer native canvas state immediately before each forward."""
from __future__ import annotations

import hashlib
import inspect
import textwrap
import types


def install_progress_observer(model, observe):
    """Bind before ModelHarness.install captures the native joint method.

    The native loop has already copied the old canvas into `input_key`.
    Reading its tuple reuses native state without a second device transfer.
    """
    native = model._joint_decode_block
    target = inspect.unwrap(native.__func__)
    source = textwrap.dedent(inspect.getsource(target))
    text = "        # 1. Forward pass over the current window.\n        logits = self.forward(\n"
    if source.count(text) != 1 or "input_key = tuple(old_block.tolist())" not in source:
        raise ValueError("Pinned LLaDA native progress-observer site changed")
    bound = source.replace(text, (
        "        _gate1_observe(step_id, block_length - input_key.count(mask_id), block_length)\n" + text
    ))
    globals_ = dict(target.__globals__, _gate1_observe=observe)
    exec(compile(bound, "<gate1_llada_native_progress>", "exec"), globals_)
    patched = globals_[target.__name__]
    model._joint_decode_block = types.MethodType(patched, model)
    return dict(
        original_sha256=hashlib.sha256(source.encode()).hexdigest(),
        observed_sha256=hashlib.sha256(bound.encode()).hexdigest(),
        signal="native pre-forward unmasked count, including visible prompt positions",
        new_cuda_reads=0, extra_forwards=0,
    )
