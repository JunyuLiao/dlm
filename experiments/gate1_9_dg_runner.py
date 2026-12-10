"""Gate 1.9 DiffusionGemma worker: Gate 1.9 residual-mass arms (exact GQA discovery) plus canonical Gate 1.8
arms through the read-only Gate 1.8 DG worker (``gate1_8_dg_runner``).

Same archived protocol, runtime binding (``FA4_LOCAL_FIX=1``, ``FIX_51994=1``, asserted by the Gate 1.8
worker), grouped exact discovery, paged sparse FA4 consumer with the exact BOS-0 merge, native sampler, Gate
counters, per-arm refresh accounting and official GraphWalks / HumanEval scoring. At runtime the worker's
study / lease / cutoff globals point at Gate 1.9, ``parse_arm`` accepts Gate 1.9 names (``r1:<cap>``,
``r2:<cap>``, ``em:<b>``) and ``Policy`` builds ``gate1_9_policy.Policy19DG`` for them.

Usage: ``gate1_9_dg_runner.py graphwalks45k <64|256> <output> --arms r1:2 uniformx:1 ...`` (Gate 1.8 CLI).
"""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def configure():
    from experiments import gate1_9_common as c
    from experiments import gate1_8_dg_runner as r8dg
    from experiments import gate1_8_policy as p8
    from experiments import gate1_9_policy as p19
    import experiments.gate1_9_kernels  # noqa: F401  (pre-import before the vLLM worker is built)

    r8dg.STUDY, r8dg.LEASE, r8dg.WORKER_CUTOFF_HOURS = c.STUDY, c.LEASE, c.WORKER_CUTOFF_HOURS
    if not getattr(p8.parse_arm, "gate19", False):
        g18_parse, g18_policy = p8.parse_arm, p8.Policy

        def parse_any(name):
            return p19.parse_arm19(name) if p19.is_gate19(name) else g18_parse(name)
        parse_any.gate19 = True

        def policy_any(arm, **kw):
            if isinstance(arm, p19.Arm19):
                return p19.Policy19DG(arm, **kw)
            return g18_policy(arm, **kw)
        p8.parse_arm, p8.Policy = parse_any, policy_any
    return r8dg


def main():
    from experiments import gate1_9_common as c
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
