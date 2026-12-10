"""Gate 1.11B LLaDA2.2-mini worker: the frozen Gate 1.11 worker (``gate1_11_llada_runner``, imported read-only)
re-pointed at ``results/gate1_11b_verify_f1_lse_20261208`` (lease, 3.2 GPU-h cutoff, private caches).

Usage (host execution through ``scripts/gpu_reservation.py exec``)::

    gate1_11b_llada_runner.py <ruler4k|ruler32k|humaneval> <target> <output> \
        --arms f1:2:fl=q:bos=1:disc=afp8:dm=lse [--mode full] [--record-masks 20]

Only the pre-registered arm and the same-discovery FP8-LSE Sub-EM control (``sem:1:disc=afp8:dm=lse[:n=<tiles>]``)
are accepted, on the exposed development panels (HumanEval-50, RULER32K-95/97, RULER4K-95/97). Native sampler,
harnesses, accounting, ``Gate`` counters and official scorers are the Gate 1.8 ones through the Gate 1.11 worker;
the per-leaf ``binding.json`` source hashes additionally cover the Gate 1.11B wrapper files.
"""
import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
GATE111B_SOURCES = ("experiments/gate1_11b_common.py", "experiments/gate1_11b_llada_runner.py")


def guard(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("panel")
    parser.add_argument("target", type=int)
    parser.add_argument("output")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=0)
    known, _ = parser.parse_known_args(argv)
    from experiments import gate1_11b_common as b
    if (known.panel, known.target) not in b.LLADA_PANELS:
        raise SystemExit(f"Gate 1.11B LLaDA panels are {sorted(b.LLADA_PANELS)}; refused {known.panel} {known.target}")
    if known.limit:
        raise SystemExit("Gate 1.11B runs whole exposed cohorts (no --limit)")
    b.check_arms(known.arms)
    return known


def main():
    from experiments import gate1_11b_common as b
    guard(sys.argv[1:])
    b.configure()
    b.preimport()
    from experiments import gate1_11_llada_runner as r11
    if not set(GATE111B_SOURCES) <= set(r11.GATE111_SOURCES):
        r11.GATE111_SOURCES = tuple(r11.GATE111_SOURCES) + GATE111B_SOURCES
    r11.main()


if __name__ == "__main__":
    main()
