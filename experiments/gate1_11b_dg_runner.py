"""Gate 1.11B DiffusionGemma worker: the frozen Gate 1.11 DG worker (``gate1_11_dg_runner`` -> ``gate1_8_dg_runner``,
imported read-only) re-pointed at ``results/gate1_11b_verify_f1_lse_20261208`` (lease, 3.2 GPU-h cutoff, private
caches, private FA4 local-fix build).

Usage (host execution through ``scripts/gpu_reservation.py exec``)::

    gate1_11b_dg_runner.py <graphwalks45k|humaneval> <64|256|50> <output> \
        --arms f1:2:fl=q:bos=1:disc=afp8:dm=lse --mode full --record-masks 20

The inherited worker asserts ``FA4_LOCAL_FIX=1`` and ``FIX_51994=1`` from its runtime binding and records both in
``runtime_receipt.json``; this wrapper adds the Gate 1.11B source hashes to that receipt (through the Gate 1.11
``GATE111_SOURCES`` tuple). Only the pre-registered arm and its FP8-LSE Sub-EM control are accepted, on the exposed
GW-45K (n = 15) and HumanEval (n = 164) cohorts.
"""
import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
GATE111B_SOURCES = ("experiments/gate1_11b_common.py", "experiments/gate1_11b_dg_runner.py")


def guard(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("panel")
    parser.add_argument("point", type=int)
    parser.add_argument("output")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--limit", type=int, default=0)
    known, _ = parser.parse_known_args(argv)
    from experiments import gate1_11b_common as b
    if (known.panel, known.point) not in b.DG_PANELS:
        raise SystemExit(f"Gate 1.11B DG panels are {sorted(b.DG_PANELS)}; refused {known.panel} {known.point}")
    if known.ids or known.limit:
        raise SystemExit("Gate 1.11B runs whole exposed cohorts (no --ids / --limit)")
    b.check_arms(known.arms)
    return known


def main():
    from experiments import gate1_11b_common as b
    guard(sys.argv[1:])
    c = b.configure()
    b.preimport()
    from experiments import gate1_11_dg_runner as r11dg
    if not set(GATE111B_SOURCES) <= set(r11dg.GATE111_SOURCES):
        r11dg.GATE111_SOURCES = tuple(r11dg.GATE111_SOURCES) + GATE111B_SOURCES
    if "--stop-hours" not in sys.argv:
        sys.argv += ["--stop-hours", str(c.WORKER_CUTOFF_HOURS)]
    r11dg.main()


if __name__ == "__main__":
    main()
