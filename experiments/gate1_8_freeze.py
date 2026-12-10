"""Gate 1.8 freezing helpers: the discovery launch table (from Stage 1 tuning) and the winner spec.

``disc  TUNE_JSON OUT_JSON`` writes the per-work-bucket discovery launch table: for each tuned state
(work = batch x tiles) the fastest configuration; bucket upper bounds are the geometric midpoints between
adjacent tuned work sizes (the last bucket is open).
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def disc(args):
    tune = json.loads(Path(args.tune).read_text())
    states = sorted(tune["states"].items(), key=lambda kv: kv[1]["batch"] * kv[1]["tiles"])
    works = [v["batch"] * v["tiles"] for _, v in states]
    table = []
    for i, (label, v) in enumerate(states):
        bound = int(math.sqrt(works[i] * works[i + 1])) if i + 1 < len(works) else 1 << 40
        best = v["disc_best_exp2"] if args.exp2 else v["disc_best_precise"]
        table.append(dict(max_tiles=bound, tpp=best["tpp"], tpi=best["tpi"], warps=best["warps"],
                          stages=best["stages"], fast=bool(best.get("fast")), tuned_state=label,
                          tuned_work=works[i], tuned_us=best["us"], stage1_default_us=v["disc_stage1_default_us"],
                          precise_best_us=v["disc_best_precise"]["us"]))
    out = dict(llada_discovery=table, source=args.tune,
               source_sha256=hashlib.sha256(Path(args.tune).read_bytes()).hexdigest(),
               rule="fastest tuned (tpp, warps, stages) of one discovery kernel (exp2 or precise, global) per work bucket; work = batch x tiles; "
                    "bucket bounds = geometric midpoints between tuned work sizes")
    Path(args.output).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    for e in table:
        print(e)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("disc")
    d.add_argument("tune")
    d.add_argument("output")
    d.add_argument("--exp2", action="store_true", help="freeze the exp2 discovery kernel at every bucket")
    args = parser.parse_args()
    disc(args)


if __name__ == "__main__":
    main()
