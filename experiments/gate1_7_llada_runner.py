"""Gate 1.7 LLaDA2.2-mini worker: run several arms on one exposed panel in one process.

The native sampler, RULER/HumanEval harnesses, accounting and official
scorers are the inherited Gate 1.5B/1.6 ones, imported read-only. Only the
GLOBAL attention route changes: it delegates support selection, the static
tail and the BOS-0 merge to ``experiments.gate1_7_policy``.

Modes: ``screen`` runs one instrumented (audit) pass per request, which
yields score, physical skip, N, C and T. ``full`` adds the warm-up and a
clean timed replay that must not compile or capture (Gate), which yields
clean W and S.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate1_7_dllm_native_alg_20261205"
LEASE = STUDY / "reservation/attempt001"
ARCHIVE = REPO / "results/gate1_5b_jdtc_val_20261203/step2_exposed_dev/attempt001"
FROZEN_SPEC = REPO / "results/gate1_6_wave_jdtc_20261203/stage2_calibration/attempt002/frozen_wave_jdtc_spec.json"
HE_LOCK = REPO / "results/gate1_6b_wave_jtc_freeze_20261204/cells/attempt001/llada_humaneval_skip_lock/lock.json"
WORKER_CUTOFF_HOURS = 13.0
MASK_ID = 156895
sys.dont_write_bytecode = True
if str(ARCHIVE) not in sys.path:
    sys.path.append(str(ARCHIVE))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def lease_hours():
    started = datetime.fromisoformat(read(LEASE / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours):
    if lease_hours() >= min(stop_hours, WORKER_CUTOFF_HOURS) or (LEASE / "release_requested.json").exists():
        raise TimeoutError("Gate 1.7 worker cutoff reached")


def source_hashes():
    files = [Path(__file__), REPO / "experiments/gate1_7_policy.py", REPO / "experiments/gate1_7_dllm_kernels.py",
             ARCHIVE / "llada.py", ARCHIVE / "live_common.py", REPO / "experiments/gate1_bvsa_selectors.py",
             REPO / "scripts/ruler/llada4k.py", REPO / "scripts/ruler/llada4k_runtime.py"]
    return {str(p.relative_to(REPO)): sha(p) for p in files}


def frozen_point(panel, target):
    spec = read(FROZEN_SPEC)
    if panel == "humaneval":
        return dict(epsilon=read(HE_LOCK)["epsilon"], skip=target / 100)
    point = spec["llada_" + panel][str(target)]
    return dict(epsilon=point["epsilon"], skip=point["B_ref_skip"])


class Route:
    """GLOBAL attention route for one arm."""

    def __init__(self, harness, runtime, arm, skip, eps, kernels, workspace, fa4, capacity, record_masks):
        import llada as inherited
        from experiments.gate1_7_policy import Policy
        self.h, self.rt, self.arm, self.skip, self.eps = harness, runtime, arm, skip, eps
        self.kernels, self.workspace, self.fa4, self.tail = kernels, workspace, fa4, inherited.tail
        self.policy = Policy(arm, kv_heads=4, capacity_tiles=(capacity + 63) // 64, record_masks=record_masks)
        self.packed = {}
        self.diagnose_rows = arm.committed_weight is not None
        self.diagnose = False          # Idea B diagnostic: held-call query drift by [MASK] state
        self.q0 = {}
        self.drift = []

    def committed_rows(self):
        x = getattr(self.h, "current_x", None)
        if x is None:
            return None
        return x[0, self.rt.block_start:self.rt.block_end] != MASK_ID

    def route(self, q, k, v, layer, scale, instrument):
        from experiments.gate1_5b_jdtc_kernels import KVCache
        from experiments.gate1_bvsa_selectors import prefix_budget
        qh, kh, vh = q[0], k[0], v[0]
        length = kh.shape[1]
        assert qh.shape[1] == 32 and length == self.rt.block_end
        tiles = (length + 63) // 64
        must = range(self.rt.block_start // 64, tiles)
        assert len(must) == 1
        budget = prefix_budget(tiles, 1, self.skip)
        cache = KVCache(kh, vh)
        refresh = self.arm.is_refresh(self.rt.call_in_block)
        if refresh:
            rows = self.committed_rows() if (self.diagnose_rows or instrument) else None
            keep, entry = self.policy.refresh(
                layer, qh, cache, length, must, budget, scale,
                lambda: self.kernels.summaries(q, k, None, scale, self.workspace).log_mass,
                eps=self.eps, committed_rows=rows, call_in_canvas=self.rt.call_in_block, instrument=instrument)
            self.packed[layer] = self.fa4.block_sparse_tensors(keep[None, :, None])
        if self.diagnose and instrument:
            if refresh:
                self.q0[layer] = qh.float().clone()
            elif layer in self.q0:
                q0 = self.q0[layer]
                rel = ((qh.float() - q0).norm(dim=-1) / q0.norm(dim=-1).clamp_min(1e-6)).mean(0)   # [rows]
                committed = self.committed_rows()
                masked = ~committed
                self.drift.append((self.rt.call_in_block, float(rel[masked].sum()), int(masked.sum()),
                                   float(rel[committed].sum()), int(committed.sum())))
        entry = self.policy.cycle[layer]
        if self.arm.tail == "plain":
            out = self.tail.llada_fa4(qh, kh, vh, self.packed[layer], scale, False)
        else:
            kept = self.tail.llada_fa4(qh, kh, vh, self.packed[layer], scale, True)
            out = self.policy.merge(layer, qh, cache, kept.value, kept.log_z, scale)
        return out.transpose(0, 1)[None], refresh, entry["keep"]


def drift_summary(records):
    """Mean relative held-call query drift ||q_t - q_0|| / ||q_0|| on [MASK] vs committed rows, by call."""
    by_call = defaultdict(lambda: [0., 0, 0., 0])
    for call, ms, mn, cs, cn in records:
        b = by_call[call]
        b[0] += ms; b[1] += mn; b[2] += cs; b[3] += cn
    return {str(c): dict(masked=(b[0] / b[1]) if b[1] else None, masked_rows=b[1],
                         committed=(b[2] / b[3]) if b[3] else None, committed_rows=b[3])
            for c, b in sorted(by_call.items())}


def install(adapter, harness, route, originals):
    """Bind one arm's route to the RULER adapter (fresh hooks per arm)."""
    r = adapter.rt
    adapter.route = originals["route"]
    r.reset, r.block = originals["reset"], originals["block"]
    reset, block = r.reset, r.block

    def reset_request():
        route.policy.reset_request()
        route.packed.clear()
        return reset()

    def new_canvas(start, end):
        route.policy.new_canvas()
        route.packed.clear()
        return block(start, end)

    r.reset, r.block = reset_request, new_canvas
    original = originals["route"]
    active = {}

    def dispatch(q, k, v, layer, scale, *, offset=0, block_size=0):
        if r.phase != "denoise":
            return original(q, k, v, layer, scale, offset=offset, block_size=block_size)
        out, is_refresh, keep = route.route(q, k, v, layer, scale, adapter.audit)
        if adapter.audit:
            a = adapter.phases
            a["eligible_tiles"] += keep.numel()
            a["eligible_pairs"] += q.shape[1] * q.shape[2] * k.shape[2]
            a["denoise_layer_calls"] += 1
            if is_refresh:
                a["selection_layer_calls"] += 1
                a["discovery_qk_pairs"] += q.shape[1] * q.shape[2] * k.shape[2]
                entry = dict(keep=keep, held=0, bad=None, mismatch=None)
                adapter.entries.append(entry)
                active[layer] = entry
            else:
                active[layer]["held"] += 1
        return out

    adapter.route = dispatch
    adapter.arm = route.arm.name


def ruler_rows(panel):
    import llada as inherited
    from scripts.ruler import llada4k as base
    from scripts.ruler.global70.cohort import cohort
    if panel == "ruler4k":
        rows = base.inputs(inherited.RULER4K_INPUT, "final")
        gold = {r["id"]: r for r in cohort("final")}
        return rows, gold, 8192, sha(inherited.RULER4K_INPUT / "receipt.json"), 130
    frozen = read(inherited.ARCHIVE / "ruler32k_capacity_receipt.json")
    path = inherited.ARCHIVE / "private/ruler32k_rendered.json"
    assert sha(path) == frozen["rendered_sha256"]
    rows = read(path)
    for row in rows:
        assert len(row["ids"]) + row["budget"] + 32 <= frozen["kv_staging_capacity"]
        row["input_sha256"] = base.digest(json.dumps(row["ids"]).encode())
    return rows, {r["id"]: r for r in rows}, frozen["kv_staging_capacity"], sha(path), 26


def ruler(args):
    from experiments.gate1_7_policy import parse_arm
    from scripts.llada_value_compile_gate import Gate
    from scripts.ruler import llada4k as base
    from scripts.ruler import llada4k_runtime as rt
    from scripts.ruler.global70.cohort import METRICS, RULER, scorer_identity
    from scripts.v31_official import ruler_postprocess, ruler_sample_score
    import torch

    base.LEASE = LEASE
    rows, gold, capacity, input_sha, expected = ruler_rows(args.panel)
    assert len(rows) == expected
    if args.limit:
        rows = rows[:args.limit]
    metrics = runpy.run_path(str(RULER / METRICS))["TASKS"]
    work_dir = args.output / "worker"
    work_dir.mkdir(parents=True)
    harness, adapter = base.worker(work_dir, stage_kv=args.panel == "ruler4k")
    if args.panel == "ruler32k":
        adapter.pool = rt.local("llada_value_kv_pool").install(harness, capacity=capacity)
    originals = dict(route=adapter.route, reset=adapter.rt.reset, block=adapter.rt.block)
    orig_generate = harness.generate
    point = frozen_point(args.panel, args.target)
    with Gate() as gate:
        for name in args.arms:
            checkpoint(args.stop_hours)
            arm = parse_arm(name)
            out = args.output / name.replace(":", "_")
            out.mkdir()
            (out / "private").mkdir(mode=0o700)
            eps = point["epsilon"] if arm.eps is None else arm.eps
            route = Route(harness, adapter.rt, arm, point["skip"], eps, adapter.kernels, adapter.workspace,
                          adapter.base.v27_fa4, capacity, args.record_masks)
            route.diagnose = args.diagnose
            install(adapter, harness, route, originals)
            write(out / "binding.json", dict(panel=args.panel, target=args.target, arm=arm.describe(),
                                            epsilon=eps, budget_skip=point["skip"], mode=args.mode,
                                            requests=len(rows), input_sha256=input_sha, scorer=scorer_identity(),
                                            refresh=4, source_sha256=source_hashes(),
                                            lease_sha256=sha(LEASE / "lease.json")))
            groups = defaultdict(list)
            started = time.time()
            with (out / "audit.jsonl").open("x") as audit_f, (out / "private/predictions.jsonl").open("x") as raw_f, \
                    (out / "policy.jsonl").open("x") as pol_f, (out / "clean.jsonl").open("x") as clean_f:
                for index, row in enumerate(rows):
                    checkpoint(args.stop_hours)
                    if args.panel == "ruler32k":
                        harness.generate = functools.partial(orig_generate, answer_prefix=row["answer_prefix"])
                    if args.mode == "full":
                        a, c, raw = base.audit_pair(harness, adapter, row, gate, warmup=index == 0)
                        clean_f.write(json.dumps(c) + "\n")
                    else:
                        a, raw = base.request(harness, adapter, row, "audit")
                    pol = dict(id=row["id"], **route.policy.stats.summary())
                    if route.diagnose:
                        pol["drift"] = drift_summary(route.drift)
                        route.drift.clear()
                        route.q0.clear()
                    assert a["counts"]["refresh_layer_calls"] == 20 * sum(
                        sum(arm.is_refresh(c) for c in range(1, n + 1)) for n in a["block_calls"])
                    r = gold[row["id"]]
                    metric = metrics[r["task_base"]]["metric_fn"]
                    pred = ruler_postprocess(raw["prediction"])
                    a["score"] = ruler_sample_score(metric, pred, r["outputs"])
                    groups[row["task"]].append((metric, pred, r["outputs"]))
                    for f, rec in ((audit_f, a), (raw_f, raw), (pol_f, pol)):
                        f.write(json.dumps(rec) + "\n")
                        f.flush()
                    if route.policy.masks:
                        torch.save(route.policy.masks, out / "private" / f"masks_{index:03d}.pt")
            scores = {}
            for task, group in groups.items():
                metric, predictions, references = zip(*group)
                scores[task] = metric[0](predictions, references)
            equal = sum(scores.values()) / len(scores)
            write(out / "score.json", dict(requests=len(rows), scores=scores, equal_task_score=equal))
            files = ("binding.json", "audit.jsonl", "clean.jsonl", "policy.jsonl", "score.json",
                     "private/predictions.jsonl")
            write(out / "final_complete.json", dict(status="complete", requests=len(rows), mode=args.mode,
                                                    seconds=time.time() - started, gate_cumulative=gate.snapshot(),
                                                    files={f: sha(out / f) for f in files}))
            print(name, args.panel, args.target, "score", round(equal, 2), "s", round(time.time() - started),
                  flush=True)


def humaneval(args):
    from experiments.gate0_llada_suite_runner import DATA_ROOT, digest, score_humaneval, setup
    from experiments.gate1_7_policy import parse_arm
    from experiments.llada22_ruler4k_20261120 import kernels
    from experiments.numerical_qk_reuse import v27_fa4
    from experiments.numerical_qk_reuse.multi_model_runtime import ModelHarness
    from scripts.llada_value_compile_gate import Gate
    from scripts.v27_humaneval import sandbox_preflight
    import torch

    work_dir = args.output / "worker"
    work_dir.mkdir(parents=True)
    setup(work_dir)
    file = DATA_ROOT / "humaneval.json"
    rows = read(file)
    assert len(rows) == len({r["id"] for r in rows}) == 164
    if args.limit:
        rows = rows[:args.limit]
    harness = ModelHarness(work_dir, "llada22").load()
    original_generate = harness.model.generate

    def generate(*a, **kw):
        start = time.perf_counter()
        result = original_generate(*a, **kw)
        torch.cuda.synchronize()
        harness.gate17_generation_seconds = time.perf_counter() - start
        return result
    harness.model.generate = generate
    rt = harness.runtime
    base_attention, base_reset, base_block = rt.attention, rt.reset, rt.block
    sandbox_preflight()
    point = frozen_point("humaneval", args.target)
    with Gate() as gate:
        for name in args.arms:
            checkpoint(args.stop_hours)
            arm = parse_arm(name)
            out = args.output / name.replace(":", "_")
            out.mkdir()
            (out / "private").mkdir(mode=0o700)
            eps = point["epsilon"] if arm.eps is None else arm.eps
            rt.attention, rt.reset, rt.block = base_attention, base_reset, base_block
            route = Route(harness, rt, arm, point["skip"], eps, kernels, kernels.Workspace(), v27_fa4, 8192,
                          args.record_masks)
            reset, block = rt.reset, rt.block

            def reset_request(reset=reset, route=route):
                route.policy.reset_request()
                route.packed.clear()
                return reset()

            def new_canvas(start, end, block=block, route=route):
                route.policy.new_canvas()
                route.packed.clear()
                return block(start, end)
            rt.reset, rt.block = reset_request, new_canvas
            masks, active = [], {}

            def attention(q, k, v, layer, scale, *, offset=0, block_size=0, route=route, masks=masks, active=active):
                if rt.phase != "denoise":
                    return base_attention(q, k, v, layer, scale, offset=offset, block_size=block_size)
                out_, refresh, keep = route.route(q, k, v, layer, scale, rt.external_audit)
                if rt.external_audit:
                    rt.counts["eligible_tiles"] += keep.numel()
                    rt.counts["refresh_layer_calls"] += int(refresh)
                    rt.counts["held_layer_calls"] += int(not refresh)
                    if refresh:
                        active[layer] = [keep.sum(), 0]
                        masks.append(active[layer])
                    active[layer][1] += 1
                return out_
            rt.attention = attention

            def request(row, audit):
                masks.clear()
                active.clear()
                rt.external_audit = audit
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = harness.generate(row["prompt"], 1024, 42)
                torch.cuda.synchronize()
                wall = time.perf_counter() - start
                if audit:
                    counts = result["counts"]
                    counts["kept_tiles"] = int(sum(int(v) * calls for v, calls in masks))
                    assert counts["refresh_layer_calls"] + counts["held_layer_calls"] == 20 * counts["denoising_forwards"]
                return result, wall, harness.gate17_generation_seconds

            write(out / "binding.json", dict(panel="humaneval", target=args.target, arm=arm.describe(), epsilon=eps,
                                            budget_skip=point["skip"], mode=args.mode, requests=len(rows),
                                            input_sha256=sha(file), refresh=4, source_sha256=source_hashes(),
                                            lease_sha256=sha(LEASE / "lease.json")))
            started = time.time()
            with (out / "records.jsonl").open("x") as pub, (out / "private/predictions.jsonl").open("x") as priv, \
                    (out / "policy.jsonl").open("x") as pol_f:
                for index, row in enumerate(rows):
                    checkpoint(args.stop_hours)
                    a, _, _ = request(row, True)
                    record = dict(id=row["id"], arm=name, seed=42, T=len(a["tokens"]), counts=a["counts"],
                                  eos=a["finished"], output_sha256=digest(a["tokens"]),
                                  prompt_sha256=hashlib.sha256(row["prompt"].encode()).hexdigest())
                    if args.mode == "full":
                        for attempt in range(3):
                            before = gate.snapshot()
                            c, wall, span = request(row, False)
                            after = gate.snapshot()
                            assert a["tokens"] == c["tokens"]
                            if before == after:
                                break
                        else:
                            raise RuntimeError("Repeated compile or capture during clean replay")
                        record.update(clean_W_seconds=wall, clean_S_seconds=span,
                                      timed_compile_capture={k: after[k] - before[k] for k in after},
                                      discarded_compiling_replays=attempt)
                    record.update(score_humaneval(a["text"], row["gold"]))
                    priv.write(json.dumps(dict(id=row["id"], tokens=a["tokens"], text=a["text"])) + "\n")
                    pub.write(json.dumps(record) + "\n")
                    pol_f.write(json.dumps(dict(id=row["id"], **route.policy.stats.summary())) + "\n")
                    for f in (priv, pub, pol_f):
                        f.flush()
            passed = [json.loads(x)["passed"] for x in (out / "records.jsonl").read_text().splitlines()]
            write(out / "score.json", dict(requests=len(rows), pass_at_1=sum(passed) / len(passed)))
            files = ("binding.json", "records.jsonl", "policy.jsonl", "score.json", "private/predictions.jsonl")
            write(out / "final_complete.json", dict(status="complete", requests=len(rows), mode=args.mode,
                                                    seconds=time.time() - started, gate_cumulative=gate.snapshot(),
                                                    files={f: sha(out / f) for f in files}))
            print(name, "humaneval", "pass@1", round(100 * sum(passed) / len(passed), 2), "s",
                  round(time.time() - started), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("ruler4k", "ruler32k", "humaneval"))
    parser.add_argument("target", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--mode", choices=("screen", "full"), default="screen")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--record-masks", type=int, default=0)
    parser.add_argument("--diagnose", action="store_true", help="Idea B held-call drift diagnostic (audit only)")
    parser.add_argument("--stop-hours", type=float, default=WORKER_CUTOFF_HOURS)
    args = parser.parse_args()
    os.umask(0o077)
    args.output = args.output.resolve()
    checkpoint(args.stop_hours)
    from scripts.gpu_reservation import environment
    os.environ.update(environment(LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    private = STUDY / "private_cache"
    for name, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                       ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules")):
        os.environ[name] = str(private / leaf)
    (humaneval if args.panel == "humaneval" else ruler)(args)


if __name__ == "__main__":
    main()
