"""Gate 1.14 SDAR-8B-Chat-b32 worker: several arms on one exposed development panel per process (Stages 2-3).

Usage (host execution through ``scripts/gpu_reservation.py exec``)::

    gate1_14_sdar_runner.py <ruler32k|ruler4k|humaneval> <target> <output> --arms A [B ...] [--mode audit|full]
        [--clean-limit N] [--parity N]

``target`` is the panel's budget point (``ruler32k`` 90 / 95, ``ruler4k`` 97, ``humaneval`` 50) or 0 for the Stage 2
dense controls (``native_dense`` / ``allkept_fa4`` only). Only the exposed cohorts rendered by ``gate1_14_render`` are
accepted, always whole (no subsetting); Gate 2 reserves are never opened.

Requests run item-major: each prompt is prefilled once (dense, arm-independent, clean-timed) and every arm then
decodes it from that shared committed prefix with its own route, so all arms of a cell share the prompt K/V
bit-for-bit. ``--mode full`` adds an uninstrumented clean replay per arm and request (no accounting syncs, policy
instrumentation off) inside ``Gate()``: it must reproduce the audit tokens with 0 Triton / CuTe compiles and 0 CUDA
graph captures, otherwise it is retried (at most 3 times). ``S`` is the clean decode time (denoising + commit
forwards), ``W = prefill + S``. ``--clean-limit N`` restricts clean replays to the first ``N`` requests (pre-registered
in the frozen Stage 3 spec). ``--parity N`` measures native_dense vs allkept_fa4 logits on the first canvas of the first
``N`` requests (identical inputs) before the runs.

Public per-arm outputs: ``binding.json``, ``records.jsonl`` (counts, accounting, timings, sample scores, output
SHA-256), ``score.json``, ``final_complete.json``. Token IDs and decoded outputs stay in mode-0700 ``private/``.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
SKIP = {("ruler32k", 90): 0.90, ("ruler32k", 95): 0.95, ("ruler4k", 97): 0.9805, ("humaneval", 50): 0.50}
SKIP_SOURCE = ("ruler: B_ref_skip of results/gate1_6_wave_jdtc_20261203/stage2_calibration/attempt002/"
               "frozen_wave_jdtc_spec.json (llada_ruler32k 90/95, llada_ruler4k 97, as Gates 1.9-1.13); "
               "humaneval: target / 100")
SOURCES = ("experiments/gate1_14_sdar_runner.py", "experiments/gate1_14_sdar_runtime.py",
           "experiments/gate1_14_policy.py", "experiments/gate1_14_common.py", "experiments/gate1_14_render.py",
           "experiments/gate1_13_kernels.py", "experiments/gate1_13_policy.py", "experiments/gate1_12_policy.py",
           "experiments/gate1_11_kernels.py", "experiments/gate1_11_policy.py", "experiments/gate1_10_kernels.py",
           "experiments/gate1_10_policy.py", "experiments/gate1_9_kernels.py", "experiments/gate1_9_policy.py",
           "experiments/gate1_8_kernels.py", "experiments/gate1_8_policy.py", "experiments/gate1_bvsa_selectors.py")


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def guard(args):
    from experiments import gate1_14_common as g
    from experiments.gate1_14_policy import ALLOWED, CONTROL_ARMS
    g.sealed_guard(args.panel, args.output)
    if args.target == 0:
        if args.panel not in g.DENSE_PANELS or set(args.arms) - set(CONTROL_ARMS):
            raise SystemExit("target 0 runs only native_dense / allkept_fa4 on an exposed panel")
    elif (args.panel, args.target) not in g.PANELS:
        raise SystemExit(f"Gate 1.14 panels are {sorted(g.PANELS)}; refused {args.panel} {args.target}")
    bad = [a for a in args.arms if a not in ALLOWED]
    if bad:
        raise SystemExit(f"Gate 1.14 refuses arms {bad}")


def load_rows(panel):
    from experiments import gate1_14_common as g
    path = g.PRIVATE / "rendered" / f"{panel}.json"
    audit = g.read(g.S2 / "prompt_length_audit.json")
    assert g.sha(path) == audit["rendered_private_sha256"][panel], "rendered cohort drifted from the audit"
    rows = g.read(path)
    assert len(rows) == g.DENSE_PANELS[panel]
    return rows, g.sha(path)


class Scorer:
    def __init__(self, panel):
        self.panel = panel
        if panel == "humaneval":
            from scripts.v27_humaneval import sandbox_preflight
            sandbox_preflight()
        else:
            from scripts.ruler.global70.cohort import METRICS, RULER, scorer_identity
            self.metrics = runpy.run_path(str(RULER / METRICS))["TASKS"]
            self.identity = scorer_identity()

    def sample(self, row, text):
        if self.panel == "humaneval":
            from experiments.gate0_llada_suite_runner import score_humaneval
            s = score_humaneval(text, row["problem"])
            return dict(score=100. * s["passed"], passed=s["passed"], extraction=s["extraction"], stub=s["stub"],
                        parse_fail=s["extraction"] != "parsed")
        from scripts.v31_official import ruler_postprocess, ruler_sample_score
        metric = self.metrics[row["task_base"]]["metric_fn"]
        pred = ruler_postprocess(text)
        return dict(score=ruler_sample_score(metric, pred, row["outputs"]), _pred=pred)

    def aggregate(self, rows, preds):
        if self.panel == "humaneval":
            passed = [p["passed"] for p in preds]
            return dict(requests=len(passed), pass_at_1=100. * sum(passed) / len(passed), accuracy=100. * sum(
                passed) / len(passed))
        groups = defaultdict(list)
        for row, p in zip(rows, preds):
            groups[row["task"]].append((self.metrics[row["task_base"]]["metric_fn"], p["_pred"], row["outputs"]))
        scores = {}
        for task, group in groups.items():
            metric, predictions, references = zip(*group)
            scores[task] = metric[0](list(predictions), list(references))
        equal = sum(scores.values()) / len(scores)
        return dict(requests=len(rows), scores=scores, equal_task_score=equal, accuracy=equal)


def parity(engine, rows, count, skip):
    """native_dense vs allkept_fa4 logits on the first canvas (identical inputs) of the first ``count`` requests."""
    import torch
    from experiments import gate1_14_sdar_runtime as rt
    from experiments.gate1_14_policy import make_route
    out = []
    for row in rows[:count]:
        ids = torch.tensor(row["ids"], device="cuda")
        p = ids.shape[0]
        first = p // rt.BLOCK
        if first:
            engine.prefill(ids, first * rt.BLOCK)
        s, e = first * rt.BLOCK, (first + 1) * rt.BLOCK
        cur = torch.full((rt.BLOCK,), rt.MASK_ID, device="cuda", dtype=torch.long)
        cur[:p - s] = ids[s:]
        logits = {}
        for name in ("native_dense", "allkept_fa4"):
            route = make_route(name, skip, audit=False)
            route.new_request()
            route.new_canvas(s, e)
            route.begin_call(1)
            logits[name] = engine.forward(cur, s, "denoise", route)
        a, b = logits["native_dense"], logits["allkept_fa4"]
        masked = cur == rt.MASK_ID
        cos = torch.nn.functional.cosine_similarity(a[masked], b[masked], dim=-1)
        out.append(dict(id=row["id"], prompt_tokens=p, rows=int(masked.sum()), cosine_min=float(cos.min()),
                        cosine_mean=float(cos.mean()),
                        argmax_agreement=float((a[masked].argmax(-1) == b[masked].argmax(-1)).float().mean()),
                        max_abs_logit_diff=float((a[masked] - b[masked]).abs().max())))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel", choices=("ruler32k", "ruler4k", "humaneval"))
    ap.add_argument("target", type=int)
    ap.add_argument("output", type=Path)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--mode", choices=("audit", "full"), default="full")
    ap.add_argument("--clean-limit", type=int, default=0, help="clean replays only for the first N requests (0 = all)")
    ap.add_argument("--parity", type=int, default=0)
    ap.add_argument("--stop-hours", type=float, default=4.5)
    args = ap.parse_args()
    guard(args)
    from experiments import gate1_14_common as g
    c = g.configure()                                   # asserts both frozen kernels, installs fast-lse adoption
    os.umask(0o077)
    args.output = args.output.resolve()
    g.checkpoint(args.stop_hours)
    from scripts.gpu_reservation import environment
    os.environ.update(environment(g.LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    g.bind_caches()
    import torch
    torch.set_grad_enabled(False)
    from experiments import gate1_14_sdar_runtime as rt
    from experiments.gate1_14_policy import describe, make_route
    from scripts.llada_value_compile_gate import Gate
    rows, input_sha = load_rows(args.panel)
    skip = SKIP.get((args.panel, args.target), 0.)
    scorer = Scorer(args.panel)
    args.output.mkdir(parents=True, exist_ok=False)
    g.private_dir(args.output / "private")
    model, tok = rt.load_model(str(g.SDAR_DIR))
    capacity = max(((len(r["ids"]) + r["budget"] + rt.BLOCK - 1) // rt.BLOCK) * rt.BLOCK for r in rows)
    engine = rt.Engine(model, capacity)
    source = {s: g.sha(REPO / s) for s in SOURCES}
    common = dict(panel=args.panel, target=args.target, budget_skip=skip, skip_source=SKIP_SOURCE, mode=args.mode,
                  clean_limit=args.clean_limit, requests=len(rows), input_sha256=input_sha,
                  sampler=g.read(g.S1 / "sampler_protocol.json"), model_identity_sha256=g.sha(
                      g.S1 / "model_identity.json"), source_sha256=source, frozen_kernels=g.assert_frozen(),
                  lease_sha256=g.sha(g.LEASE / "lease.json"), runtime="direct HF submodules + static K/V; MPS lease",
                  scorer=getattr(scorer, "identity", "scripts/v27_humaneval sandbox (score_humaneval)"))
    if args.parity:
        par = parity(engine, rows, args.parity, skip)
        g.write(args.output / "parity.json", dict(common, requests_measured=len(par), items=par,
                                                  cosine_min=min(p["cosine_min"] for p in par),
                                                  argmax_agreement_min=min(p["argmax_agreement"] for p in par)))
        print("parity cosine_min", min(p["cosine_min"] for p in par), flush=True)
    arms = {}
    for name in args.arms:
        d = args.output / name.replace(":", "_").replace("=", "-")
        d.mkdir()
        g.private_dir(d / "private")
        g.write(d / "binding.json", dict(common, arm=describe(name)))
        arms[name] = dict(dir=d, audit=make_route(name, skip, audit=True),
                          clean=make_route(name, skip, audit=False) if args.mode == "full" else None,
                          pub=(d / "records.jsonl").open("x"), priv=(d / "private/predictions.jsonl").open("x"),
                          preds=[], started=time.time())
    with Gate() as gate:
        for index, row in enumerate(rows):
            g.checkpoint(args.stop_hours)
            ids = torch.tensor(row["ids"], device="cuda")
            first = ids.shape[0] // rt.BLOCK
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if first:
                engine.prefill(ids, first * rt.BLOCK)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t0
            for name, a in arms.items():
                route = a["audit"]
                route.new_request()
                res, wall = rt.timed(engine.generate, ids, row["budget"], route, prefilled=True)
                acc = route.acc.summary()
                text = tok.decode(res["tokens"], skip_special_tokens=True)
                sc = scorer.sample(row, text)
                a["preds"].append(sc)
                rec = dict(id=row["id"], task=row["task"], arm=name, seed=row["seed"], cap=row["budget"],
                           prompt_tokens=res["prompt_tokens"], T=len(res["tokens"]), N=res["N"], C=res["C"],
                           N_over_C=res["N"] / max(res["C"], 1), block_calls=res["block_calls"],
                           finished=res["finished"], early_eos=bool(res["finished"] and len(res["tokens"]) <= 32),
                           at_cap=len(res["tokens"]) >= row["budget"] and not res["finished"],
                           output_sha256=digest(res["tokens"]), accounting=acc,
                           policy=route.policy_summary() if hasattr(route, "policy_summary") else {},
                           audit_seconds=wall, prefill_seconds=prefill_s,
                           **{k: v for k, v in sc.items() if not k.startswith("_")})
                if a["clean"] is not None and (not args.clean_limit or index < args.clean_limit):
                    for attempt in range(3):
                        before = gate.snapshot()
                        a["clean"].new_request()
                        cres, span = rt.timed(engine.generate, ids, row["budget"], a["clean"], prefilled=True)
                        after = gate.snapshot()
                        assert cres["tokens"] == res["tokens"], f"clean replay diverged on {row['id']} {name}"
                        if before == after:
                            break
                    else:
                        raise RuntimeError("repeated compile or capture during clean replay")
                    rec.update(clean_S_seconds=span, clean_W_seconds=prefill_s + span,
                               S_over_N_ms=1000 * span / max(res["N"], 1),
                               timed_compile_capture={k: after[k] - before[k] for k in after},
                               discarded_compiling_replays=attempt)
                a["priv"].write(json.dumps(dict(id=row["id"], tokens=res["tokens"], text=text)) + "\n")
                a["pub"].write(json.dumps(rec) + "\n")
                a["pub"].flush()
                a["priv"].flush()
            print(index, row["id"], {n: round(a["preds"][-1]["score"], 1) for n, a in arms.items()},
                  "prefill", round(prefill_s, 2), flush=True)
        for name, a in arms.items():
            a["pub"].close()
            a["priv"].close()
            score = scorer.aggregate(rows, a["preds"])
            g.write(a["dir"] / "score.json", score)
            files = ("binding.json", "records.jsonl", "score.json", "private/predictions.jsonl")
            g.write(a["dir"] / "final_complete.json", dict(status="complete", requests=len(rows), mode=args.mode,
                                                           seconds=time.time() - a["started"],
                                                           gate_cumulative=gate.snapshot(),
                                                           files={f: g.sha(a["dir"] / f) for f in files}))
            print(name, args.panel, args.target, "accuracy", round(score["accuracy"], 2), flush=True)


if __name__ == "__main__":
    main()
