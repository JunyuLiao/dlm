"""Gate 1.7 panel analysis: per-arm metrics and paired stratified bootstrap comparisons.

Reads only public per-item records (scores, counts, hashes, timings) of
completed arm directories; never prompts, gold answers or generations.

Metrics per arm: accuracy (RULER equal-task official score, GraphWalks mean
official F1, HumanEval sandboxed pass@1), physical GLOBAL skip
1 - sum(kept)/sum(eligible), N (denoising forwards), C (canvases), N/C,
T (output tokens), S and S/N (generation seconds; clean when available),
W (request seconds; clean when available).
"""
import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def _counts(c):
    return ast.literal_eval(c) if isinstance(c, str) else c


def load(kind, directory):
    d = Path(directory)
    marker = json.loads((d / "final_complete.json").read_text())
    if marker.get("status") != "complete":
        raise ValueError(f"Incomplete arm {d}")
    items = {}
    if kind == "ruler":
        clean = {}
        if (d / "clean.jsonl").exists():
            for line in (d / "clean.jsonl").read_text().splitlines():
                r = json.loads(line)
                clean[r["id"]] = r
        for line in (d / "audit.jsonl").read_text().splitlines():
            r = json.loads(line)
            c = _counts(r["counts"])
            cl = clean.get(r["id"])
            items[r["id"]] = dict(stratum=r["task"], score=float(r["score"]), N=c["denoising_forwards"],
                                  C=c["canvases"], T=r["T"], kept=c["kept_tiles"], eligible=c["eligible_tiles"],
                                  S=(cl or r)["generation_seconds"], W=(cl or r)["seconds"], clean=cl is not None)
    elif kind == "humaneval":
        for line in (d / "records.jsonl").read_text().splitlines():
            r = json.loads(line)
            c = _counts(r["counts"])
            items[r["id"]] = dict(stratum="all", score=100. * bool(r["passed"]), N=c["denoising_forwards"],
                                  C=c.get("canvases", c.get("blocks")), T=r["T"], kept=c["kept_tiles"],
                                  eligible=c["eligible_tiles"], S=r.get("clean_S_seconds"),
                                  W=r.get("clean_W_seconds"), clean="clean_W_seconds" in r)
    elif kind in ("graphwalks", "dg_humaneval"):
        scores = json.loads((d / "official_scores.json").read_text())
        rows = scores["rows"]
        rows = ast.literal_eval(rows) if isinstance(rows, str) else rows
        per = {}
        for row in rows:
            per[row["id"]] = 100. * float(row["f1"]) if kind == "graphwalks" else 100. * bool(row["passed"])
        for f in sorted(d.glob("*_audit.json")):
            r = json.loads(f.read_text())
            qid = r["id"]
            c = _counts(r["counts"])
            cf = d / f"{qid}_clean.json"
            cl = json.loads(cf.read_text()) if cf.exists() else None
            items[qid] = dict(stratum="all", score=per[qid], N=c["N"], C=c["C"], T=r["T"],
                              kept=c["global_kept"], eligible=c["global_eligible"],
                              S=cl.get("clean_S_seconds") if cl else None,
                              W=cl.get("clean_W_seconds") if cl else None, clean=cl is not None)
    else:
        raise ValueError(kind)
    return items


G16B = Path(__file__).resolve().parents[1] / "results/gate1_6b_wave_jtc_freeze_20261204"
_ARCHIVE_MODULE = None


def _closeout():
    """Gate 1.6B closeout (and through it the Gate 1.6/1.5B verified loaders), imported read-only."""
    global _ARCHIVE_MODULE
    if _ARCHIVE_MODULE is None:
        import importlib.util
        import sys
        sys.dont_write_bytecode = True
        spec = importlib.util.spec_from_file_location("gate16b_closeout_ro", G16B / "final_report/attempt001/closeout.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _ARCHIVE_MODULE = module
    return _ARCHIVE_MODULE


def load_archive(spec):
    """``model/panel/point/arm`` -> verified archived cell items (Gate 1.6B matrix sources).

    Archived controls come from the Gate 1.6 attempt002 ``archives`` verifier; Wave-JTC
    (``wave_static_bos0``) from the Gate 1.6B cells; ``wave_jdtc``/``wave_qk_prune`` from
    the Gate 1.6 attempt002 live cells. Every loader re-verifies markers and file hashes.
    """
    model, panel, point, arm = spec.split("/")
    point = int(point)
    m = _closeout()
    if arm == "wave_static_bos0":
        path = m.new_leaf(model, panel, point, arm) or (m.FROZEN / "stage3_exposed_dev/attempt002" /
                                                        f"{model}_{panel}_{point}_{arm}")
        cell = m.cell(model, panel, point, arm, path)
    elif arm in m.LIVE2:
        cell = m.cell(model, panel, point, arm, m.c.leaf(m.c.DEV, (model, panel, point, arm)))
    else:
        cell = m.c.archives(model, panel, point)[arm]
    items = {}
    for qid, r in cell.rows.items():
        items[qid] = dict(stratum=r["strata"] if panel.startswith("ruler") else "all", score=float(r["score"]),
                          N=r["N"], C=r["C"], T=r["T"], kept=r["kept"], eligible=r["eligible"],
                          S=r.get("S"), W=r.get("W"), clean=r.get("W") is not None)
    marker = Path(cell.marker)
    return items, dict(kind="archive", spec=spec, marker=str(marker), evidence=getattr(cell, "evidence", None),
                       final_complete_sha256=hashlib.sha256(marker.read_bytes()).hexdigest())


def accuracy(items, ids=None):
    ids = list(items) if ids is None else ids
    groups = defaultdict(list)
    for i in ids:
        groups[items[i]["stratum"]].append(items[i]["score"])
    return float(np.mean([np.mean(v) for v in groups.values()]))


def summarize(items):
    v = list(items.values())
    total = lambda k: sum(x[k] for x in v)
    out = dict(n=len(v), accuracy=accuracy(items), skip=1 - total("kept") / total("eligible"),
               N=total("N") / len(v), C=total("C") / len(v), N_over_C=total("N") / total("C"),
               T=total("T") / len(v), clean_timing=all(x["clean"] for x in v))
    if all(x["S"] is not None for x in v):
        out.update(S=total("S") / len(v), S_over_N=total("S") / total("N"))
    if all(x["W"] is not None for x in v):
        out.update(W=total("W") / len(v))
    return out


def paired_bootstrap(a, b, draws=10000, seed=1729):
    """A - B accuracy with items resampled within strata (paired by id)."""
    ids = sorted(set(a) & set(b))
    if len(ids) != len(a) or len(ids) != len(b):
        raise ValueError("Arms do not share the same item set")
    strata = defaultdict(list)
    for i in ids:
        strata[a[i]["stratum"]].append(i)
    rng = np.random.default_rng(seed)
    keys = sorted(strata)
    da = {k: np.array([a[i]["score"] for i in strata[k]]) for k in keys}
    db = {k: np.array([b[i]["score"] for i in strata[k]]) for k in keys}
    point = accuracy(a, ids) - accuracy(b, ids)
    boot = np.zeros(draws)
    for k in keys:
        n = len(strata[k])
        idx = rng.integers(0, n, (draws, n))
        boot += (da[k][idx].mean(1) - db[k][idx].mean(1))
    boot /= len(keys)
    lo, hi = np.quantile(boot, (.025, .975))
    nc_a = sum(a[i]["N"] for i in ids) / sum(a[i]["C"] for i in ids)
    nc_b = sum(b[i]["N"] for i in ids) / sum(b[i]["C"] for i in ids)
    return dict(diff=point, ci_lo=float(lo), ci_hi=float(hi), p_le_0=float((boot <= 0).mean()),
                nc_ratio=nc_a / nc_b, n=len(ids), strata=len(keys))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", action="append", required=True,
                        help="label=kind:directory, or label=archive:model/panel/point/arm")
    parser.add_argument("--ref", action="append", default=[], help="label to compare every arm against")
    args = parser.parse_args()
    arms, sources = {}, {}
    for spec in args.arm:
        label, rest = spec.split("=", 1)
        kind, directory = rest.split(":", 1)
        if kind == "archive":
            arms[label], sources[label] = load_archive(directory)
            continue
        arms[label] = load(kind, directory)
        marker = Path(directory) / "final_complete.json"
        sources[label] = dict(kind=kind, directory=directory,
                              final_complete_sha256=hashlib.sha256(marker.read_bytes()).hexdigest())
    result = dict(arms={k: summarize(v) for k, v in arms.items()}, sources=sources, comparisons={})
    for ref in args.ref:
        for label in arms:
            if label != ref:
                result["comparisons"][f"{label} - {ref}"] = paired_bootstrap(arms[label], arms[ref])
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for k, s in result["arms"].items():
        print(f"{k:42s} acc {s['accuracy']:6.2f} skip {100 * s['skip']:6.2f} N/C {s['N_over_C']:.3f} "
              f"T {s['T']:.1f}" + (f" S/N {1000 * s['S_over_N']:.2f}ms" if "S_over_N" in s else ""))
    for k, c in result["comparisons"].items():
        print(f"{k:60s} {c['diff']:+6.2f} [{c['ci_lo']:+6.2f}, {c['ci_hi']:+6.2f}] N/C x{c['nc_ratio']:.3f}")


if __name__ == "__main__":
    main()
