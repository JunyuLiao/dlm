"""Gate 1.13 LLaDA2.2-mini worker: principled arms (``geo|geou|rl1|rl1w|rl2|rl2w|...|gf:<cap>...``,
``gate1_13_policy``), the fast-lse Sub-EM control ``fsem:1[:n=<tiles>]`` and the Gate 1.11 grammar (the Stage 0
driver ``f1:2:fl=q:bos=1:disc=afp8:dm=lse`` and the same-discovery Sub-EM control ``sem:1:disc=afp8:dm=lse[:n=..]``),
one exposed panel per process.

The native sampler, RULER/HumanEval harnesses, accounting, ``Gate`` counters, mask recording and official scorers
are the Gate 1.8 ones (``gate1_8_llada_runner``, imported read-only; its module globals are re-pointed at the Gate
1.13 study, lease, 11.5 GPU-h cutoff and the frozen Gate 1.8 discovery launch table at runtime, as Gates 1.11-1.12
did). The GLOBAL route is the Gate 1.11 one with ``Policy113`` (same unsplit FA4 consumer and exact BOS-0 merge), so
accuracy differences come from the support policy. Every Gate 1.8-1.13 module is pre-imported before the inherited
harness is built.

Usage (host execution through ``scripts/gpu_reservation.py exec``)::

    gate1_13_llada_runner.py <ruler4k|ruler32k|humaneval> <target> <output> --arms geo:2:dm=lse ... \
        [--mode full] [--record-masks 20]

Only the exposed development panels (RULER32K-90/95/97, RULER4K-95/97, HumanEval-35/50) and whole cohorts are
accepted (no ``--limit``).
"""
import argparse
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
SOURCES = ("experiments/gate1_13_llada_runner.py", "experiments/gate1_13_policy.py", "experiments/gate1_13_kernels.py",
           "experiments/gate1_13_common.py", "experiments/gate1_12_policy.py", "experiments/gate1_12_kernels.py",
           "experiments/gate1_11_policy.py", "experiments/gate1_11_kernels.py", "experiments/gate1_11_common.py",
           "experiments/gate1_10_policy.py", "experiments/gate1_10_kernels.py", "experiments/gate1_9_policy.py",
           "experiments/gate1_9_kernels.py")
POLICY_CLASS = None          # Stage 0 snapshot capture installs a recording subclass of Policy113


def allowed_arm(name):
    from experiments import gate1_13_common as g13
    from experiments import gate1_13_policy as p13
    head = name.split(":")[0]
    if head in p13.FORM_OF:
        return True
    if name == g13.DRIVER_ARM:
        return True
    if name == "fsem:1" or (name.startswith("fsem:1:n=") and name[len("fsem:1:n="):].isdigit()):
        return True
    for ctrl in ("sem:1:disc=afp8:dm=lse",):
        if name == ctrl or (name.startswith(ctrl + ":n=") and name[len(ctrl) + 3:].isdigit()):
            return True
    return False


def guard(args):
    from experiments import gate1_13_common as g13
    if (args.panel, args.target) not in g13.LLADA_PANELS:
        raise SystemExit(f"Gate 1.13 LLaDA panels are {sorted(g13.LLADA_PANELS)}; refused {args.panel} {args.target}")
    if args.limit:
        raise SystemExit("Gate 1.13 runs whole exposed cohorts (no --limit)")
    bad = [n for n in args.arms if not allowed_arm(n)]
    if bad:
        raise SystemExit(f"Gate 1.13 LLaDA worker refused arms {bad}")


def make_route(r8, base):
    from experiments.gate1_10_policy import Arm110

    class Route113(base):
        """GLOBAL attention route for one Gate 1.13 / 1.11 arm (same consumer and accounting as Gate 1.8)."""

        def __init__(self, harness, runtime, arm, skip, eps, fa4, record_masks, diagnose=False):
            # bind every in-forward dependency here (the inherited harness rebinds ``experiments``)
            import llada as inherited
            from collections import defaultdict
            from experiments.gate1_5b_jdtc_kernels import KVCache
            from experiments.gate1_8_kernels import llada_gqa_exact_discovery
            from experiments.gate1_13_policy import Policy113
            from experiments.gate1_bvsa_selectors import prefix_budget
            self.KVCache, self.discovery, self.prefix_budget = KVCache, llada_gqa_exact_discovery, prefix_budget
            self.h, self.rt, self.arm, self.skip, self.eps = harness, runtime, arm, skip, None
            self.fa4, self.tail = fa4, inherited.tail
            self.policy = (POLICY_CLASS or Policy113)(arm, kv_heads=4, record_masks=record_masks)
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
            return Route113(harness, runtime, arm, *a, **kw)
        return base(harness, runtime, arm, *a, **kw)
    return factory


def configure():
    """Re-point the read-only Gate 1.8 runner at Gate 1.13 (study, lease, cutoff, kernels, arms, route, sources)."""
    from experiments import gate1_13_common as g13
    c = g13.configure()
    from experiments import gate1_8_llada_runner as r8
    from experiments import gate1_8_policy as p8
    from experiments import gate1_13_policy as p13

    r8.STUDY, r8.LEASE, r8.WORKER_CUTOFF_HOURS = c.STUDY, c.LEASE, c.WORKER_CUTOFF_HOURS
    table = sorted(c.read(c.G18_DISC_CONFIG)["llada_discovery"], key=lambda e: e["max_tiles"])
    r8.KERNELS.update(name="v2", fused=True, disc=tuple(table), disc_config_sha256=c.sha(c.G18_DISC_CONFIG))
    if not getattr(r8, "gate113", False):
        inherited_hashes = r8.source_hashes
        r8.source_hashes = lambda: dict(inherited_hashes(), **{s: c.sha(REPO / s) for s in SOURCES})
        g18_parse = getattr(p8.parse_arm, "g18", p8.parse_arm)

        def parse_any(name):
            return p13.parse_arm113(name) if p13.is_gate113(name) else g18_parse(name)
        parse_any.g18 = g18_parse
        p8.parse_arm = parse_any
        r8.Route = make_route(r8, r8.Route)
        r8.gate113 = True
    return r8


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("ruler4k", "ruler32k", "humaneval"))
    p.add_argument("target", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--mode", choices=("screen", "full"), default="screen")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--record-masks", type=int, default=0)
    p.add_argument("--stop-hours", type=float, default=11.5)
    return p


def run(args, rows_hook=None):
    """Shared body of the worker (also used by the Stage 0 snapshot capture with ``rows_hook``)."""
    from experiments import gate1_13_common as g13
    args.diagnose, args.eps_file, args.bisect_steps = False, None, 0
    c = g13.configure()
    os.umask(0o077)
    args.output = args.output.resolve()
    args.stop_hours = min(args.stop_hours, c.WORKER_CUTOFF_HOURS)
    c.checkpoint(args.stop_hours)
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    c.bind_caches()
    # Bind every in-forward dependency now: once the inherited harness builds its worker, ``experiments``
    # resolves against the archived execution snapshot (Gate 1.8 - 1.13 modules absent there).
    g13.preimport()
    import experiments.numerical_qk_reuse.v27_fa4  # noqa: F401
    import torch
    torch.set_grad_enabled(False)
    r8 = configure()
    import experiments.gate1_8_policy as p8
    for name in args.arms:                                   # fail fast on a bad arm name
        p8.parse_arm(name)
    if rows_hook is not None:
        rows_hook(r8)
    args.output.mkdir(parents=True, exist_ok=True)
    {"humaneval": r8.humaneval}.get(args.panel, r8.ruler)(args)


def main():
    args = parser().parse_args()
    guard(args)
    run(args)


if __name__ == "__main__":
    main()
