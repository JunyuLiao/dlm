"""Gate 1.11 DiffusionGemma worker: Gate 1.11 floored-R1 / floored-marginal / Sub-EM arms with single-launch
all-row native-FP8 discovery over contiguous FP8 keys (``disc=afp8``) plus Gate 1.10 / canonical Gate 1.8 arms
through the read-only Gate 1.8 DG worker (``gate1_8_dg_runner``).

Same archived protocol, runtime binding (``FA4_LOCAL_FIX=1``, ``FIX_51994=1``, asserted by the Gate 1.8
worker), paged sparse FA4 consumer with the exact BOS-0 merge, native sampler, Gate counters, per-arm refresh
accounting and official GraphWalks / HumanEval scoring. At runtime the worker's study / lease / cutoff globals
point at Gate 1.11, ``parse_arm`` accepts Gate 1.11 names (``f1:<cap>``, ``fm:<cap>``, ``sem:<b>`` with
``disc=afp8``) and ``Policy`` builds ``gate1_11_policy.Policy111DG`` for them. The worker's ``discovery_qk_pairs``
counter is the inherited all-row count (16 heads x rows x length), which the all-row FP8 discovery also touches.

Usage: ``gate1_11_dg_runner.py graphwalks45k <64|256> <output> --arms fm:2:fl=q:bos=1:disc=afp8:dm=amax ...``.
"""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


GATE111_SOURCES = ("experiments/gate1_11_dg_runner.py", "experiments/gate1_11_kernels.py",
                   "experiments/gate1_11_policy.py", "experiments/gate1_11_common.py",
                   "experiments/gate1_10_kernels.py", "experiments/gate1_10_policy.py",
                   "experiments/gate1_9_kernels.py", "experiments/gate1_9_policy.py")


def configure():
    from experiments import gate1_11_common as c
    from experiments import gate1_8_dg_runner as r8dg
    from experiments import gate1_8_policy as p8
    from experiments import gate1_11_policy as p11
    import experiments.gate1_9_kernels  # noqa: F401  (pre-import before the vLLM worker is built)
    import experiments.gate1_9_policy  # noqa: F401
    import experiments.gate1_10_kernels  # noqa: F401
    import experiments.gate1_10_policy  # noqa: F401
    import experiments.gate1_11_kernels  # noqa: F401

    r8dg.STUDY, r8dg.LEASE, r8dg.WORKER_CUTOFF_HOURS = c.STUDY, c.LEASE, c.WORKER_CUTOFF_HOURS
    if not getattr(r8dg.write, "gate111", False):              # Gate 1.11 source identity in the runtime receipt
        g18_write = r8dg.write
        sources = {p: c.sha(REPO / p) for p in GATE111_SOURCES}

        def write_any(path, value):
            if Path(path).name == "runtime_receipt.json":
                value = dict(value, gate111_source_sha256=sources)
            return g18_write(path, value)
        write_any.gate111 = True
        r8dg.write = write_any
    if not getattr(p8.parse_arm, "gate111", False):
        g18_parse, g18_policy = p8.parse_arm, p8.Policy

        def parse_any(name):
            return p11.parse_arm111(name) if p11.is_gate111(name) else g18_parse(name)
        parse_any.gate111 = True

        def policy_any(arm, **kw):
            if isinstance(arm, p11.p10.Arm110):
                return p11.Policy111DG(arm, **kw)
            return g18_policy(arm, **kw)
        p8.parse_arm, p8.Policy = parse_any, policy_any
    return r8dg


def main():
    from experiments import gate1_11_common as c
    r8dg = configure()
    if "--stop-hours" not in sys.argv:
        sys.argv += ["--stop-hours", str(c.WORKER_CUTOFF_HOURS)]
    if "--kernels" not in sys.argv:
        sys.argv += ["--kernels", "v2"]
    import torch
    torch.set_grad_enabled(False)
    r8dg.main()


if __name__ == "__main__":
    main()
