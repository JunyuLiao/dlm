"""Gate 1.8 analysis: Stage 2A commit-sync diagnostics and per-panel paired comparisons.

Reads only public per-item records (scores, counts, hashes, timings, policy
diagnostics) of completed arm directories; never prompts, gold answers or
generations. Item loading, summaries and the 10,000-draw paired stratified
bootstrap are the Gate 1.7 ones (``gate1_7_analysis``, imported read-only).

  diag   OUT.json  LLaDA_ARM_DIR... --dg DG_ARM_DIR...
  panel  OUT.json  KIND  name=dir ...  [--ref name]  [--archive name=spec ...]
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def _records_llada(directory):
    for line in (Path(directory) / "policy.jsonl").read_text().splitlines():
        yield from json.loads(line).get("diag", [])


def _records_dg(directory):
    for f in sorted(Path(directory).glob("*_audit.json")):
        yield from json.loads(f.read_text()).get("policy", {}).get("diag", [])


def diag_summary(records, kv_heads):
    """Aggregate Call-1 -> Call-2 pool recall, per-head drift and carry overlap records."""
    c2 = [r for r in records if r.get("call") == 2]
    c1 = [r for r in records if r.get("call") == 1 and "carry" in r]
    out = dict(call2_events=len(c2), carry_events=len(c1))
    if c2:
        kept = sum(r["kept_optional"] for r in c2)
        out["call2_kept_optional_total"] = kept
        out["call1_support_recall_of_call2"] = sum(r["c1_support_recall"] for r in c2) / max(kept, 1)
        out["call1_support_mass_on_call2_mean"] = float(np.mean([r["c1_support_mass_mean"] for r in c2]))
        out["call1_support_mass_on_call2_worst_mean"] = float(np.mean([r["c1_support_mass_worst"] for r in c2]))
        pools = {}
        for mult in sorted({m for r in c2 for m in r["pools"]}, key=float):
            rs = [r["pools"][mult] for r in c2 if mult in r["pools"]]
            kept_m = sum(r["kept_optional"] for r in c2 if mult in r["pools"])
            pw = sum(p["pool_wave_optional"] for p in rs)
            pools[mult] = dict(
                size_mean=float(np.mean([p["size"] for p in rs])),
                size_over_optional_mean=float(np.mean([p["size"] / max(r["optional"], 1)
                                                       for p, r in zip(rs, [r for r in c2 if mult in r["pools"]])])),
                tile_recall=sum(p["tile_recall"] for p in rs) / max(kept_m, 1),
                mass_recall_mean=float(np.mean([p["mass_mean"] for p in rs])),
                mass_recall_worst_row_mean=float(np.mean([p["mass_worst"] for p in rs])),
                mass_recall_worst_row_p10=float(np.quantile([p["mass_worst"] for p in rs], .1)),
                pool_wave_recall_of_full=sum(p["pool_wave_overlap"] for p in rs) / max(kept_m, 1),
                pool_wave_precision=sum(p["pool_wave_overlap"] for p in rs) / max(pw, 1),
                pool_wave_optional_over_full=pw / max(kept_m, 1),
                pool_wave_retained_mass_mean=float(np.mean([p["pool_wave_mass_mean"] for p in rs])),
                full_wave_retained_mass_mean=float(np.mean([p["full_wave_mass_mean"] for p in rs])))
        out["pools"] = pools
        # per-head drift
        by_layer_head = defaultdict(list)
        events = []
        for r in c2:
            d = np.asarray(r["drift"])
            events.append(d)
            for h, x in enumerate(d):
                by_layer_head[(r["layer"], h)].append(x)
        all_d = np.concatenate(events)
        heads = len(events[0])
        cv = [float(e.std() / max(e.mean(), 1e-9)) for e in events]
        top = [float(np.sort(e)[::-1][:max(1, heads // 4)].sum() / max(e.sum(), 1e-9)) for e in events]
        group = [e.reshape(kv_heads, -1).mean(1) for e in events]
        gspread = [float((g.max() - g.min()) / max(g.mean(), 1e-9)) for g in group]
        per_lh = {k: float(np.mean(v)) for k, v in by_layer_head.items()}
        layers = sorted({k[0] for k in per_lh})
        layer_mean = {l: float(np.mean([per_lh[(l, h)] for h in range(heads)])) for l in layers}
        # stability: does the same KV group rank first across events of the same layer?
        stable = []
        for l in layers:
            firsts = [int(np.argmax(g)) for g, r in zip(group, c2) if r["layer"] == l]
            if firsts:
                stable.append(max(np.bincount(firsts)) / len(firsts))
        out["drift"] = dict(
            mean=float(all_d.mean()), p10=float(np.quantile(all_d, .1)), p50=float(np.median(all_d)),
            p90=float(np.quantile(all_d, .9)), within_event_cv_mean=float(np.mean(cv)),
            top_quarter_heads_share_mean=float(np.mean(top)), uniform_top_quarter_share=1 / 4,
            kv_group_relative_spread_mean=float(np.mean(gspread)),
            layer_mean_min=min(layer_mean.values()), layer_mean_max=max(layer_mean.values()),
            layer_mean=layer_mean, most_drifted_group_same_across_events=float(np.mean(stable)) if stable else None)
    if c1:
        kept = sum(r["carry"]["kept_optional"] for r in c1)
        out["carry"] = dict(
            call1_kept_optional_total=kept,
            carried_optional_over_kept=sum(r["carry"]["carried_optional"] for r in c1) / max(kept, 1),
            call1_support_covered_by_carry=sum(r["carry"]["overlap"] for r in c1) / max(kept, 1),
            carried_mass_mean=float(np.mean([r["carry"]["carried_mass_mean"] for r in c1])),
            carried_mass_worst_row_mean=float(np.mean([r["carry"]["carried_mass_worst"] for r in c1])),
            fresh_wave_mass_mean=float(np.mean([r["carry"]["wave_mass_mean"] for r in c1])))
    return out


def diag(args):
    result = dict(llada={}, dg={})
    for d in args.llada:
        result["llada"][Path(d).parent.name] = diag_summary(list(_records_llada(d)), 4)
    for d in args.dg or ():
        result["dg"][Path(d).parent.name] = diag_summary(list(_records_dg(d)), 2)
    result["sources"] = {d: hashlib.sha256((Path(d) / "final_complete.json").read_bytes()).hexdigest()
                         for d in list(args.llada) + list(args.dg or ())}
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=1, sort_keys=True)[:6000])


def identity(a_dir, b_dir, kind):
    """Output-hash identity of two arms on shared items (public hashes only)."""
    def hashes(d):
        d = Path(d)
        if kind == "ruler":
            return {json.loads(x)["id"]: json.loads(x)["output_sha256"] for x in (d / "audit.jsonl").read_text().splitlines()}
        if kind == "humaneval":
            return {json.loads(x)["id"]: json.loads(x)["output_sha256"] for x in (d / "records.jsonl").read_text().splitlines()}
        return {json.loads(f.read_text())["id"]: json.loads(f.read_text())["output_sha256"] for f in d.glob("*_audit.json")}
    a, b = hashes(a_dir), hashes(b_dir)
    shared = sorted(set(a) & set(b))
    return dict(shared=len(shared), identical=sum(a[i] == b[i] for i in shared))


def panel(args):
    from experiments import gate1_7_analysis as a17
    from experiments import gate1_7_report as r17  # DG HumanEval leaves write `correct`
    arms, sources = {}, {}
    for spec in args.arms:
        name, d = spec.split("=", 1)
        arms[name] = r17.load(args.kind, d)
        sources[name] = dict(dir=d, final_complete_sha256=hashlib.sha256((Path(d) / "final_complete.json")
                                                                         .read_bytes()).hexdigest())
    for spec in args.archive or ():
        name, s = spec.split("=", 1)
        arms[name], sources[name] = a17.load_archive(s)
    summaries = {n: a17.summarize(v) for n, v in arms.items()}
    comps = {}
    for ref in args.ref or ():
        for n in arms:
            if n != ref:
                try:
                    comps[f"{n} - {ref}"] = a17.paired_bootstrap(arms[n], arms[ref])
                except ValueError as exc:
                    comps[f"{n} - {ref}"] = dict(error=str(exc))
    ident = {}
    for spec in args.identity or ():
        x, y = spec.split(",")
        ident[f"{x} vs {y}"] = identity(sources[x]["dir"], sources[y]["dir"], args.kind)
    out = dict(kind=args.kind, summaries=summaries, comparisons=comps, identity=ident, sources=sources,
               bootstrap="10000-draw paired stratified (RULER strata = task), seed 1729")
    Path(args.output).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    for n, s in summaries.items():
        print(f"{n:42s} acc {s['accuracy']:6.2f} skip {100 * s['skip']:6.2f} N/C {s['N_over_C']:.3f} n {s['n']}")
    for k, c in comps.items():
        if "diff" in c:
            print(f"{k:60s} {c['diff']:+6.2f} [{c['ci_lo']:+6.2f}, {c['ci_hi']:+6.2f}] N/C x{c['nc_ratio']:.3f}")
    for k, v in ident.items():
        print(k, v)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diag")
    d.add_argument("output")
    d.add_argument("llada", nargs="+")
    d.add_argument("--dg", nargs="*")
    p = sub.add_parser("panel")
    p.add_argument("output")
    p.add_argument("kind", choices=("ruler", "humaneval", "graphwalks", "dg_humaneval"))
    p.add_argument("arms", nargs="*")
    p.add_argument("--ref", nargs="*")
    p.add_argument("--archive", nargs="*")
    p.add_argument("--identity", nargs="*")
    args = parser.parse_args()
    diag(args) if args.cmd == "diag" else panel(args)


if __name__ == "__main__":
    main()
