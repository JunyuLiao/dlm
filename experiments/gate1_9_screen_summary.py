"""Gate 1.9 screen / cell summary: accuracy, physical skip, N/C and refresh fraction per arm leaf, with paired
item-level differences against named reference leaves (Gate 1.8 or Gate 1.9).

RULER leaves (``audit.jsonl``): equal-task score (official per-task metric means; the per-request ``score``
field is the official sample score), skip = 1 - kept / eligible denoising tiles (GLOBAL layers), N/C =
denoising forwards / canvases, f = refresh layer calls / denoise layer calls. HumanEval leaves
(``records.jsonl``): pass@1 and the same counts. DG leaves (``*_audit.json`` + ``official_scores.json``).

Paired differences: per-request (RULER: per-request official sample score, aggregated with equal task
weights; HumanEval: pass) stratified bootstrap over tasks (10,000 draws, seed 1729), 95% percentile CI.
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def load_leaf(leaf):
    leaf = Path(leaf)
    if (leaf / "audit.jsonl").exists():
        rows = [json.loads(x) for x in (leaf / "audit.jsonl").read_text().splitlines()]
        items = {r["id"]: (r["task"], float(r["score"])) for r in rows}
        counts = [r["counts"] for r in rows]
        score = json.loads((leaf / "score.json").read_text())["equal_task_score"] if (leaf / "score.json").exists() \
            else None
        kind = "ruler"
    elif (leaf / "records.jsonl").exists():
        rows = [json.loads(x) for x in (leaf / "records.jsonl").read_text().splitlines()]
        items = {r["id"]: ("humaneval", 100. * float(r["passed"])) for r in rows}
        counts = [r["counts"] for r in rows]
        score = 100. * np.mean([r["passed"] for r in rows])
        kind = "humaneval"
    else:
        audits = sorted(leaf.glob("*_audit.json"))
        rows = [json.loads(p.read_text()) for p in audits]
        counts = [r["counts"] for r in rows]
        off = json.loads((leaf / "official_scores.json").read_text()) if (leaf / "official_scores.json").exists() \
            else {}
        per = off.get("rows") or []
        items = {}
        for r in per:
            val = r["f1"] if "f1" in r else float(bool(r.get("correct")))
            items[r["id"]] = ("dg", 100. * float(val))
        score = float(np.mean([v for _, v in items.values()])) if items else None
        kind = "dg"
    kept = sum(c.get("kept_tiles", c.get("global_kept", 0)) for c in counts)
    elig = sum(c.get("eligible_tiles", c.get("global_eligible", 0)) for c in counts)
    n = sum(c.get("denoising_forwards", c.get("N", 0)) for c in counts)
    canv = sum(c.get("canvases", c.get("C", 0)) for c in counts)
    ref = sum(c.get("refresh_layer_calls", 0) for c in counts)
    den = sum(c.get("denoise_layer_calls", c.get("refresh_layer_calls", 0) + c.get("held_layer_calls", 0))
              for c in counts)
    return dict(leaf=str(leaf.relative_to(REPO)) if leaf.is_absolute() else str(leaf), kind=kind, n=len(rows),
                score=score, skip=1 - kept / elig if elig else None, n_over_c=n / canv if canv else None,
                refresh_fraction=ref / den if den else None, items=items)


def equal_task(items, ids):
    tasks = {}
    for i in ids:
        t, v = items[i]
        tasks.setdefault(t, []).append(v)
    return float(np.mean([np.mean(v) for v in tasks.values()]))


def paired(a, b, draws=10000, seed=1729):
    """a - b over shared ids: equal-task mean difference with a task-stratified bootstrap CI."""
    ids = sorted(set(a["items"]) & set(b["items"]))
    if not ids:
        return None
    by_task = {}
    for i in ids:
        by_task.setdefault(a["items"][i][0], []).append(i)
    diff = equal_task(a["items"], ids) - equal_task(b["items"], ids)
    rng = np.random.default_rng(seed)
    tasks = sorted(by_task)
    da = {t: np.array([a["items"][i][1] - b["items"][i][1] for i in by_task[t]]) for t in tasks}
    boot = np.empty(draws)
    for k in range(draws):
        boot[k] = np.mean([rng.choice(da[t], len(da[t])).mean() for t in tasks])
    lo, hi = np.quantile(boot, (.025, .975))
    return dict(diff=diff, ci_lo=float(lo), ci_hi=float(hi), n=len(ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("leaves", nargs="+", type=Path)
    parser.add_argument("--ref", nargs="*", type=Path, default=[])
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    refs = [load_leaf(r) for r in args.ref]
    out = []
    for leaf in args.leaves:
        s = load_leaf(leaf)
        s["paired"] = {r["leaf"]: paired(s, r) for r in refs}
        out.append(s)
        fmt = lambda x: "-" if x is None else f"{x:.4f}" if x < 2 else f"{x:.2f}"
        line = (f"{s['leaf'].split('attempt001/')[-1]:58s} n={s['n']:3d} score={fmt(s['score'])} "
                f"skip={fmt(s['skip'])} N/C={fmt(s['n_over_c'])} f={fmt(s['refresh_fraction'])}")
        for name, p in s["paired"].items():
            if p:
                line += f" | vs {Path(name).name}: {p['diff']:+.2f} [{p['ci_lo']:+.2f},{p['ci_hi']:+.2f}]"
        print(line)
    if args.json:
        for s in out:
            s.pop("items")
        args.json.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
