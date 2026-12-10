"""Gate 1.12 Stage 4 full 20-layer CUDA-graphed batched LLaDA2.2-mini decode step: the frozen Gate 1.11 engine
(``gate1_11_batched_e2e``, imported read-only; itself on the Gate 1.10 engine) with the frozen Gate 1.12 L2-MR
winner on refresh steps.

In this process only (no file is modified):
* ``gate1_11_policy.parse_arm111`` / ``plan`` -> the Gate 1.12 grammar (``l2u|l2x|l2m``; no floor, cap 2B);
* ``gate1_11_kernels.select_floored_fast(..., rank=<l2 mode>)`` -> ``gate1_12_kernels.select_l2mr`` (every other
  rank, ``fixed`` Exact Mass and the canonical EM@2B chain are untouched);
* with ``disc=afp8t0`` only: ``gate1_10_kernels.FP8Keys`` -> ``FP8KeysNoBos`` and
  ``gate1_11_kernels.llada_fp8_allrow_discovery`` -> ``llada_fp8_allrow_discovery_t0`` (the engine's assertion
  ``disc == "afp8"`` sees the arm with ``disc`` set to ``afp8``; the receipt records the substitution).
The study / lease / cutoff globals point at Gate 1.12. ``gate112_e2e_receipt.json`` records the routing and the
Gate 1.12 source hashes next to the engine's ``batched_e2e_verify.json``.

Usage (host execution through ``scripts/gpu_reservation.py exec``)::

    gate1_12_batched_e2e.py <output> --arm l2u:2:dm=lse --skip 0.95 --winner-leaf <leaf> --skip-parity \
        --configs 1x32768 4x32768 8x32768 4x65536 8x65536 1x131072 4x131072
"""
import dataclasses
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
SOURCES = ("experiments/gate1_12_batched_e2e.py", "experiments/gate1_12_kernels.py", "experiments/gate1_12_policy.py",
           "experiments/gate1_12_common.py", "experiments/gate1_11_batched_e2e.py",
           "experiments/gate1_10_batched_e2e.py", "experiments/gate1_11_kernels.py", "experiments/gate1_10_kernels.py",
           "experiments/gate1_8_kernels.py")


def install(arm_name):
    """Route the Gate 1.11 engine's method chain to the Gate 1.12 winner (this process only)."""
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_11_policy as p11
    from experiments import gate1_12_kernels as k12
    from experiments import gate1_12_policy as p12
    arm = p12.parse_arm112(arm_name)
    if not arm.is_l2:
        raise SystemExit(f"Gate 1.12 E2E times the frozen L2-MR winner only; refused {arm_name}")
    t0 = arm.disc == "afp8t0"
    if arm.disc not in ("afp8", "afp8t0"):
        raise SystemExit("Gate 1.12 E2E needs all-row FP8 discovery")
    original_select = k11.select_floored_fast

    def select_any(log_mass, mandatory_cols, cap, total, *, rank="residual", fixed=None, floor=0, **kw):
        if rank in k12.L2_MODES and fixed is None:
            kw.pop("commit_sort", None)
            return k12.select_l2mr(log_mass, mandatory_cols, cap, total, mode=rank, floor=floor, **kw)
        return original_select(log_mass, mandatory_cols, cap, total, rank=rank, fixed=fixed, floor=floor, **kw)

    def parse_any(name):
        a = p12.parse_arm112(name)
        return dataclasses.replace(a, disc="afp8") if a.is_l2 and a.disc == "afp8t0" else a
    k11.select_floored_fast = select_any
    p11.parse_arm111 = parse_any
    p11.plan = p12.plan
    if t0:
        k10.FP8Keys = k12.FP8KeysNoBos
        k11.llada_fp8_allrow_discovery = k12.llada_fp8_allrow_discovery_t0
    return arm, dict(
        arm=arm_name, rank=arm.rank, dmode=arm.dmode, disc=arm.disc, floor=arm.floor, cap=arm.cap,
        routing={"gate1_11_policy.parse_arm111": "gate1_12_policy.parse_arm112",
                 "gate1_11_policy.plan": "gate1_12_policy.plan (= gate1_10_policy.plan)",
                 "gate1_11_kernels.select_floored_fast[rank in l2 modes, fixed is None]":
                     "gate1_12_kernels.select_l2mr",
                 **({"gate1_10_kernels.FP8Keys": "gate1_12_kernels.FP8KeysNoBos",
                     "gate1_11_kernels.llada_fp8_allrow_discovery": "gate1_12_kernels.llada_fp8_allrow_discovery_t0"}
                    if t0 else {})})


def main():
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--skip", type=float, default=0.95)
    known, _ = parser.parse_known_args(sys.argv[1:])
    if known.skip not in (0.90, 0.95):
        raise SystemExit("Gate 1.12 E2E runs at 95% and 90% physical skip")
    from experiments import gate1_12_common as g12
    c = g12.configure()
    g12.preimport()
    arm, routing = install(known.arm)
    out = known.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    receipt = dict(routing, skip=known.skip, argv=sys.argv[1:], status="started",
                   source_sha256={p: c.sha(REPO / p) for p in SOURCES})
    (out / "gate112_e2e_receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    from experiments import gate1_11_batched_e2e as e2e
    e2e.main()                                             # writes batched_e2e_verify.json and exits the process


if __name__ == "__main__":
    main()
