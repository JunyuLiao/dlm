"""Gate 1.11 LLaDA2.2-mini worker: Gate 1.11 floored-R1 / floored-marginal / Sub-EM arms with single-launch
all-row native-FP8 discovery (``disc=afp8``), plus Gate 1.10 (``disc=exact|fp8``) and canonical Gate 1.8 arms,
one exposed panel per process.

The native sampler, RULER/HumanEval harnesses, accounting, mask recording and official scorers are the Gate
1.8 ones (``gate1_8_llada_runner``, imported read-only; its module globals are re-pointed at the Gate 1.11
study, lease and frozen discovery launch table at runtime). Arm names:

* Gate 1.11 (``gate1_11_policy``): ``f1:<cap>``, ``fm:<cap>``, ``sem:<b>`` with ``disc=afp8``, ``dm=lse|amax``,
  ``fl=q|m|<int>``, ``bos=``, ``b=``, ``n=`` (zero offline epsilon; budget from the panel skip target).
* Gate 1.8 (canonical, ``gate1_8_policy``): ``uniformx:<mult>`` (Exact Mass, exact discovery, pure pruning), ...

The live consumer is the Gate 1.7/1.8 one (unsplit FA4 + exact BOS-0 merge for non-``plain`` arms), so
accuracy differences come from the support policy; consumer latency is measured on recorded maps.
"""
import argparse
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
GATE111_SOURCES = ("experiments/gate1_11_llada_runner.py", "experiments/gate1_11_policy.py",
                   "experiments/gate1_11_kernels.py", "experiments/gate1_11_common.py",
                   "experiments/gate1_10_policy.py", "experiments/gate1_10_kernels.py",
                   "experiments/gate1_9_policy.py", "experiments/gate1_9_kernels.py")


def make_route(r8):
    base = r8.Route
    from experiments.gate1_10_policy import Arm110

    class Route111(base):
        """GLOBAL attention route for one Gate 1.10 / 1.11 arm (same consumer and accounting as Gate 1.8)."""

        def __init__(self, harness, runtime, arm, skip, eps, fa4, record_masks, diagnose=False):
            # bind every in-forward dependency here (the inherited harness rebinds ``experiments``)
            import llada as inherited
            from experiments.gate1_5b_jdtc_kernels import KVCache
            from experiments.gate1_8_kernels import llada_gqa_exact_discovery
            from experiments.gate1_11_policy import Policy111
            from experiments.gate1_bvsa_selectors import prefix_budget
            from collections import defaultdict
            self.KVCache, self.discovery, self.prefix_budget = KVCache, llada_gqa_exact_discovery, prefix_budget
            self.h, self.rt, self.arm, self.skip, self.eps = harness, runtime, arm, skip, None
            self.fa4, self.tail = fa4, inherited.tail
            self.policy = Policy111(arm, kv_heads=4, record_masks=record_masks)
            self.packed, self.buffers, self.events = {}, {}, defaultdict(int)
            self.launch = r8.disc_launch

        def route(self, q, k, v, layer, scale, instrument):
            qh, kh, vh = q[0], k[0], v[0]
            length = kh.shape[1]
            assert qh.shape[1] == 32 and length == self.rt.block_end
            tiles = (length + 63) // 64
            must = range(self.rt.block_start // 64, tiles)
            assert len(must) == 1
            budget = self.prefix_budget(tiles, 1, self.skip)
            cache = self.KVCache(kh, vh)
            call = self.rt.call_in_block
            kind = self.policy.event(layer, call)
            if kind is not None:
                cfg, pool_cfg = self.launch(tiles), self.launch(tiles, pool=True)
                disc = self.discovery
                discover = lambda: disc(qh, kh, scale, out=self.buffer("lm", (16, tiles, 32)), **cfg)
                pool_discover = lambda idx: disc(qh, kh, scale, pool_idx=idx,
                                                 out=self.buffer("lm_pool", (16, idx.shape[1], 32)), **pool_cfg)
                keep = self.policy.refresh19(layer, qh, kh, length, must, budget, scale, discover=discover,
                                             pool_discover=pool_discover, instrument=instrument)
                self.packed[layer] = self.fa4.block_sparse_tensors(keep[None, :, None])
                if instrument:
                    self.events[self.policy.cycle[layer]["kind"]] += 1
            keep = self.policy.cycle[layer]["keep"]
            kept = self.tail.llada_fa4(qh, kh, vh, self.packed[layer], scale, True)
            out = self.policy.merge(layer, qh, cache, kept.value, kept.log_z, scale)
            return out.transpose(0, 1)[None], kind, keep

    def factory(harness, runtime, arm, *a, **kw):
        if isinstance(arm, Arm110):
            return Route111(harness, runtime, arm, *a, **kw)
        return base(harness, runtime, arm, *a, **kw)
    return factory


def configure():
    """Re-point the read-only Gate 1.8 runner at Gate 1.11 (study, lease, cutoff, kernels, arms, sources)."""
    from experiments import gate1_11_common as c
    from experiments import gate1_8_llada_runner as r8
    from experiments import gate1_8_policy as p8
    from experiments import gate1_11_policy as p11

    r8.STUDY, r8.LEASE, r8.WORKER_CUTOFF_HOURS = c.STUDY, c.LEASE, c.WORKER_CUTOFF_HOURS
    table = sorted(c.read(c.G18_DISC_CONFIG)["llada_discovery"], key=lambda e: e["max_tiles"])
    r8.KERNELS.update(name="v2", fused=True, disc=tuple(table), disc_config_sha256=c.sha(c.G18_DISC_CONFIG))
    inherited_hashes = r8.source_hashes
    r8.source_hashes = lambda: dict(inherited_hashes(), **{s: c.sha(REPO / s) for s in GATE111_SOURCES})
    g18_parse = getattr(p8.parse_arm, "g18", p8.parse_arm)
    if not getattr(p8.parse_arm, "gate111", False):
        def parse_any(name):
            return p11.parse_arm111(name) if p11.is_gate111(name) else g18_parse(name)
        parse_any.gate111 = True
        parse_any.g18 = g18_parse
        p8.parse_arm = parse_any
    if not getattr(r8.Route, "gate111", False):
        r8.Route = make_route(r8)
        r8.Route.gate111 = True
    return r8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("ruler4k", "ruler32k", "humaneval"))
    parser.add_argument("target", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--mode", choices=("screen", "full"), default="screen")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--record-masks", type=int, default=0)
    parser.add_argument("--stop-hours", type=float, default=11.5)
    args = parser.parse_args()
    args.diagnose, args.eps_file, args.bisect_steps = False, None, 0
    from experiments import gate1_11_common as c
    os.umask(0o077)
    args.output = args.output.resolve()
    args.stop_hours = min(args.stop_hours, c.WORKER_CUTOFF_HOURS)
    c.checkpoint(args.stop_hours)
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    c.bind_caches()
    # Bind every in-forward dependency now: once the inherited harness builds its worker, ``experiments``
    # resolves against the archived execution snapshot (Gate 1.8 - 1.11 modules absent there).
    import experiments.gate1_5b_jdtc_kernels  # noqa: F401
    import experiments.gate1_7_dllm_kernels  # noqa: F401
    import experiments.gate1_8_kernels  # noqa: F401
    import experiments.gate1_8_policy  # noqa: F401
    import experiments.gate1_9_kernels  # noqa: F401
    import experiments.gate1_9_policy  # noqa: F401
    import experiments.gate1_10_kernels  # noqa: F401
    import experiments.gate1_10_policy  # noqa: F401
    import experiments.gate1_11_common  # noqa: F401
    import experiments.gate1_11_kernels  # noqa: F401
    import experiments.gate1_11_policy  # noqa: F401
    import experiments.gate1_bvsa_selectors  # noqa: F401
    import experiments.numerical_qk_reuse.v27_fa4  # noqa: F401
    import torch
    torch.set_grad_enabled(False)
    r8 = configure()
    for name in args.arms:                                   # fail fast on a bad arm name
        experiments.gate1_8_policy.parse_arm(name)
    args.output.mkdir(parents=True, exist_ok=True)
    {"humaneval": r8.humaneval}.get(args.panel, r8.ruler)(args)


if __name__ == "__main__":
    main()
