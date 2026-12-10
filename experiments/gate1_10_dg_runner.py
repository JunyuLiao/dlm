"""Gate 1.10 DiffusionGemma worker: Gate 1.10 floored-R1 / Sub-EM arms (exact GQA or one-stage native-FP8
Q_probe discovery on the paged cache) plus canonical Gate 1.8 arms through the read-only Gate 1.8 DG worker
(``gate1_8_dg_runner``).

Same archived protocol, runtime binding (``FA4_LOCAL_FIX=1``, ``FIX_51994=1``, asserted by the Gate 1.8
worker), grouped exact discovery, paged sparse FA4 consumer with the exact BOS-0 merge, native sampler, Gate
counters, per-arm refresh accounting and official GraphWalks / HumanEval scoring. At runtime the worker's
study / lease / cutoff globals point at Gate 1.10, ``parse_arm`` accepts Gate 1.10 names (``f1:<cap>``,
``fm:<cap>``, ``sem:<b>``) and ``Policy`` builds ``gate1_10_policy.Policy110DG`` for them. The worker's
``discovery_qk_pairs`` counter is the inherited exact-discovery count (16 heads x rows x length) for every
refresh; FP8 Q_probe arms touch Q_probe rows per Q128 block instead.

Usage: ``gate1_10_dg_runner.py graphwalks45k <64|256> <output> --arms f1:2:disc=fp8:qp=32 ...`` (Gate 1.8 CLI).
"""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def configure():
    from experiments import gate1_10_common as c
    from experiments import gate1_8_dg_runner as r8dg
    from experiments import gate1_8_policy as p8
    from experiments import gate1_10_policy as p10
    import experiments.gate1_9_kernels  # noqa: F401  (pre-import before the vLLM worker is built)
    import experiments.gate1_9_policy  # noqa: F401
    import experiments.gate1_10_kernels  # noqa: F401

    r8dg.STUDY, r8dg.LEASE, r8dg.WORKER_CUTOFF_HOURS = c.STUDY, c.LEASE, c.WORKER_CUTOFF_HOURS
    if not getattr(p8.parse_arm, "gate110", False):
        g18_parse, g18_policy = p8.parse_arm, p8.Policy

        def parse_any(name):
            return p10.parse_arm110(name) if p10.is_gate110(name) else g18_parse(name)
        parse_any.gate110 = True

        def policy_any(arm, **kw):
            if isinstance(arm, p10.Arm110):
                return p10.Policy110DG(arm, **kw)
            return g18_policy(arm, **kw)
        p8.parse_arm, p8.Policy = parse_any, policy_any
    return r8dg


def main():
    from experiments import gate1_10_common as c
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
