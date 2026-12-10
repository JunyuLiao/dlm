"""Gate 1.13 DiffusionGemma worker: principled arms (``gate1_13_policy.Policy113DG``), the fast-lse Sub-EM control
``fsem`` and the Gate 1.11 grammar (Stage 0 driver, same-discovery Sub-EM control) through the read-only Gate 1.8 DG
worker (``gate1_8_dg_runner``).

Same archived protocol, runtime binding (``FA4_LOCAL_FIX=1``, ``FIX_51994=1``, asserted by the Gate 1.8 worker and
recorded in ``runtime_receipt.json``), paged sparse FA4 consumer with the exact BOS-0 merge, native sampler,
``Gate`` counters, per-arm refresh accounting and official GraphWalks / HumanEval scoring. At runtime the worker's
study / lease / cutoff globals point at Gate 1.13, ``parse_arm`` accepts Gate 1.13 names and ``Policy`` builds
``Policy113DG`` for them; ``runtime_receipt.json`` additionally records the Gate 1.13 source hashes.

Usage (host execution through ``scripts/gpu_reservation.py exec``)::

    gate1_13_dg_runner.py <graphwalks45k|humaneval> <64|256|50> <output> --arms geo:2:dm=lse --mode full

Only the exposed GW-45K (n = 15, B = 64 / 256) and HumanEval-50 (n = 164) cohorts, whole (no ``--ids/--limit``).
"""
import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
SOURCES = ("experiments/gate1_13_dg_runner.py", "experiments/gate1_13_policy.py", "experiments/gate1_13_kernels.py",
           "experiments/gate1_13_common.py", "experiments/gate1_12_policy.py", "experiments/gate1_12_kernels.py",
           "experiments/gate1_11_policy.py", "experiments/gate1_11_kernels.py", "experiments/gate1_10_kernels.py",
           "experiments/gate1_10_policy.py", "experiments/gate1_9_kernels.py", "experiments/gate1_9_policy.py")
POLICY_CLASS = None          # Stage 0 snapshot capture installs a recording subclass of Policy113DG


def guard(argv):
    from experiments import gate1_13_common as g13
    from experiments.gate1_13_llada_runner import allowed_arm
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("panel")
    p.add_argument("point", type=int)
    p.add_argument("output")
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--ids", nargs="*")
    p.add_argument("--limit", type=int, default=0)
    known, _ = p.parse_known_args(argv)
    if (known.panel, known.point) not in g13.DG_PANELS:
        raise SystemExit(f"Gate 1.13 DG panels are {sorted(g13.DG_PANELS)}; refused {known.panel} {known.point}")
    if known.ids or known.limit:
        raise SystemExit("Gate 1.13 runs whole exposed cohorts (no --ids / --limit)")
    bad = [n for n in known.arms if not allowed_arm(n)]
    if bad:
        raise SystemExit(f"Gate 1.13 DG worker refused arms {bad}")
    return known


def configure():
    from experiments import gate1_13_common as g13
    c = g13.configure()
    g13.preimport()                                          # before the vLLM worker is built
    from experiments import gate1_8_dg_runner as r8dg
    from experiments import gate1_8_policy as p8
    from experiments import gate1_13_policy as p13

    r8dg.STUDY, r8dg.LEASE, r8dg.WORKER_CUTOFF_HOURS = c.STUDY, c.LEASE, c.WORKER_CUTOFF_HOURS
    if not getattr(r8dg, "gate113", False):
        g18_write = r8dg.write
        sources = {p: c.sha(REPO / p) for p in SOURCES}

        def write_any(path, value):
            if Path(path).name == "runtime_receipt.json":
                value = dict(value, gate113_source_sha256=sources)
            return g18_write(path, value)
        r8dg.write = write_any
        g18_parse, g18_policy = p8.parse_arm, p8.Policy

        def parse_any(name):
            return p13.parse_arm113(name) if p13.is_gate113(name) else g18_parse(name)

        def policy_any(arm, **kw):
            if isinstance(arm, p13.p10.Arm110):
                return (POLICY_CLASS or p13.Policy113DG)(arm, **kw)
            return g18_policy(arm, **kw)
        p8.parse_arm, p8.Policy = parse_any, policy_any
        r8dg.gate113 = True
    return r8dg


def run(argv_extra=()):
    from experiments import gate1_13_common as g13
    r8dg = configure()
    if "--stop-hours" not in sys.argv:
        sys.argv += ["--stop-hours", str(g13.WORKER_CUTOFF_HOURS)]
    if "--kernels" not in sys.argv:
        sys.argv += ["--kernels", "v2"]
    sys.argv += list(argv_extra)
    import torch
    torch.set_grad_enabled(False)
    r8dg.main()


def main():
    guard(sys.argv[1:])
    run()


if __name__ == "__main__":
    main()
