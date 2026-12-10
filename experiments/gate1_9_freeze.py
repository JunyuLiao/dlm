"""Gate 1.9 Stage 2 freeze: write ``stage3_full_verify/attempt001/frozen_winner_spec.json`` (exclusive create).

``python -m experiments.gate1_9_freeze --arm r1:2:bos=1 --knobs bos=1 cap=2 --evidence leaf ... --note "..."``
records the frozen arm string (one rule for LLaDA and DiffusionGemma), its at most two knobs relative to the
Gate 1.9 defaults, the fixed parts of the rule, the Stage 2 evidence leaves (score, skip, N/C, f), the
selector implementation flag and SHA-256 of every Gate 1.9 source and test file at freeze time.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--knobs", nargs="+", required=True)
    parser.add_argument("--evidence", nargs="+", type=Path, required=True)
    parser.add_argument("--note", required=True)
    args = parser.parse_args()
    from experiments import gate1_9_common as c
    from experiments import gate1_9_policy as p19
    from experiments.gate1_9_screen_summary import load_leaf
    if len(args.knobs) > 2:
        raise SystemExit("At most two knobs")
    arm = p19.parse_arm19(args.arm)
    evidence = []
    for leaf in args.evidence:
        s = load_leaf(REPO / leaf)
        s.pop("items")
        evidence.append(s)
    sources = sorted([*REPO.glob("experiments/gate1_9_*.py"), *REPO.glob("tests/test_gate1_9_*.py")])
    spec = dict(
        gate="1.9", frozen_utc=datetime.now(timezone.utc).isoformat(), arm=args.arm, arm_fields=arm.describe(),
        knobs=args.knobs, fast_select=p19.FAST_SELECT,
        fixed=dict(rule="R1 residual mass: per-layer exact budget K = U * ceil(B) optional tiles, global top-K "
                        "residual R_{u,r} = max_i(1 - p_mand,i - sum_{m<r} p_{i,pi(m)}) with unique 64-bit keys",
                   offline_epsilon=None, discovery="exact (Gate 1.8 exp2 GQA kernel / DG GQA kernel)",
                   refresh="r = 4 (calls 1, 5, 9, ...), maps held between refreshes",
                   consumer="Gate 1.8 FoldLists + FoldedSparse (LLaDA) / paged FA4 (DG) with exact zero-copy BOS-0 "
                            "fold; no tail compensation"),
        note=args.note, evidence=evidence,
        source_sha256={str(p.relative_to(REPO)): c.sha(p) for p in sources})
    out = c.STUDY / "stage3_full_verify/attempt001/frozen_winner_spec.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    c.write(out, spec)
    print(out, args.arm, args.knobs, "fast_select", p19.FAST_SELECT)


if __name__ == "__main__":
    main()
