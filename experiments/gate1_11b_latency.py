"""Gate 1.11B own-mask real-mask latency: the frozen Gate 1.11 two-tier latency harness (``gate1_11_latency``,
imported read-only) re-pointed at ``results/gate1_11b_verify_f1_lse_20261208``.

Usage (host execution through ``scripts/gpu_reservation.py exec``)::

    gate1_11b_latency.py <output> --plan <plan.json> --states ... --arm f1:2:fl=q:bos=1:disc=afp8:dm=lse ...

With ``--arm ...:dm=lse`` the harness's "winner" composite is the all-row FP8 ``lse`` discovery + floored R1 refresh
chain, and its same-discovery Sub-EM composites use the same ``lse`` discovery (``FP8-LSE Sub-EM``). Canonical EM@b
is the Gate 1.8 exact-BF16 chain; dense is SplitDenseFused (LLaDA) / paged split-KV FA4 (DG, asserting
``FA4_LOCAL_FIX=1`` and ``FIX_51994=1``). ``Gate()`` asserts zero timed captures / compiles.
"""
import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def main():
    from experiments import gate1_11b_common as b
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--arm", required=True)
    known, _ = parser.parse_known_args(sys.argv[1:])
    if known.arm != b.ARM:
        raise SystemExit(f"Gate 1.11B latency times only {b.ARM}; refused {known.arm}")
    b.configure()
    b.preimport()
    from experiments import gate1_11_latency as lat
    lat.main()


if __name__ == "__main__":
    main()
