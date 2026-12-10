"""Gate 1.11B full 20-layer CUDA-graphed batched LLaDA2.2-mini decode step: the frozen Gate 1.11 E2E harness
(``gate1_11_batched_e2e`` -> the Gate 1.10 engine, imported read-only) re-pointed at
``results/gate1_11b_verify_f1_lse_20261208``, run for ``f1:2:fl=q:bos=1:disc=afp8:dm=lse`` vs SplitDenseFused and
canonical EM@2B with ``--skip-parity`` (parity is model/engine level and arm independent; verified in Gate 1.11 at
cosine 0.99634 / argmax 1.000 on real exposed-dev HumanEval prompts).

Usage (host execution through ``scripts/gpu_reservation.py exec``)::

    gate1_11b_batched_e2e.py <output> --arm f1:2:fl=q:bos=1:disc=afp8:dm=lse --winner-leaf <RULER32K-95 leaf> \
        --configs 1x32768 4x32768 8x32768 4x65536 8x65536 1x131072 4x131072 --skip-parity
"""
import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
PARITY_SOURCE = ("results/gate1_11_finalize_fp8_allrow_20261207/stage3_5_e2e_verify/attempt001/parity_smoke/"
                 "e2e_parity.json")


def main():
    from experiments import gate1_11b_common as b
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--winner-leaf", required=True)
    parser.add_argument("--skip-parity", action="store_true")
    known, _ = parser.parse_known_args(sys.argv[1:])
    if known.arm != b.ARM:
        raise SystemExit(f"Gate 1.11B E2E runs only {b.ARM}; refused {known.arm}")
    if not known.skip_parity:
        raise SystemExit(f"Gate 1.11B E2E runs with --skip-parity (parity source: {PARITY_SOURCE})")
    leaf = Path(known.winner_leaf)
    leaf = leaf if leaf.is_absolute() else REPO / leaf
    if not (leaf / "final_complete.json").exists() or not leaf.resolve().is_relative_to(b.S1):
        raise SystemExit(f"--winner-leaf must be a complete Gate 1.11B Stage 1 leaf; got {known.winner_leaf}")
    b.configure()
    b.preimport()
    from experiments import gate1_11_batched_e2e as e2e
    e2e.main()


if __name__ == "__main__":
    main()
