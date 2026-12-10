"""Gate 1.8 LLaDA2.2-mini worker: several commit-synchronized arms on one exposed panel per process.

Adapted from ``gate1_7_llada_runner`` (frozen, read-only). The native
sampler, RULER/HumanEval harnesses, accounting and official scorers are the
inherited Gate 1.5B-1.7 ones. Only the GLOBAL attention route changes:

* exact discovery is ``gate1_8_kernels.llada_gqa_exact_discovery`` (4:1
  GQA-grouped; parity with the legacy ``_summaries`` is a unit test), with
  the candidate-pool and KV-group-subset variants for ``rc2=pool`` / ``rc2=drift``;
* the support and event schedule come from ``gate1_8_policy`` (no tail,
  exact BOS-0 fold, ``rc2`` in {off, full, pool, drift, carry});
* the sparse consumer and BOS-0 merge are the Gate 1.7 live ones (unsplit
  FA4 + ``bos_merge_v2``), so accuracy differences come from the policy.
  Consumer latency is measured separately on recorded maps
  (``gate1_8_latency``).

Panels: ``ruler4k``, ``ruler32k``, ``humaneval`` and ``calibrate`` (skip-only
epsilon bisection on the disjoint code calibration pools, no gold, no score).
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
STUDY = REPO / "results/gate1_8_commit_sync_fast_20261205"
LEASE = STUDY / "reservation/attempt001"
ARCHIVE = REPO / "results/gate1_5b_jdtc_val_20261203/step2_exposed_dev/attempt001"
FROZEN_SPEC = REPO / "results/gate1_6_wave_jdtc_20261203/stage2_calibration/attempt002/frozen_wave_jdtc_spec.json"
HE_LOCK = REPO / "results/gate1_6b_wave_jtc_freeze_20261204/cells/attempt001/llada_humaneval_skip_lock/lock.json"
CALIBRATION_POOLS = ("calibration_code.json", "calibration_code_contextmatched001.json")
WORKER_CUTOFF_HOURS = 6.0
MASK_ID = 156895
# --kernels stage2 (default): legacy Wave selection, discovery tpp=4/tpi=1/4 warps/2 stages (Stage 2 screens).
# --kernels v2: fused selection (bit-identical Wave keep maps) and the tuned per-length discovery launch
# configuration of --disc-config (a frozen JSON list of {"max_tiles", "tpp", "tpi", "warps", "stages"}).
KERNELS = dict(name="stage2", fused=False, disc=())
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
        raise TimeoutError("Gate 1.8 worker cutoff reached")


def source_hashes():
    files = [Path(__file__), REPO / "experiments/gate1_8_policy.py", REPO / "experiments/gate1_8_kernels.py",
             REPO / "experiments/gate1_7_dllm_kernels.py", ARCHIVE / "llada.py", ARCHIVE / "live_common.py",
             REPO / "experiments/gate1_bvsa_selectors.py", REPO / "scripts/ruler/llada4k.py",
             REPO / "scripts/ruler/llada4k_runtime.py"]
    return {str(p.relative_to(REPO)): sha(p) for p in files}


def panel_point(panel, target, eps_file=None):
    """Epsilon and budget skip for a panel. ``eps_file`` overrides epsilon (non-transductive calibration)."""
    if panel in ("humaneval", "calibrate"):
        point = dict(epsilon=read(HE_LOCK)["epsilon"], skip=target / 100, epsilon_source=str(HE_LOCK.relative_to(REPO)))
    else:
        p = read(FROZEN_SPEC)["llada_" + panel][str(target)]
        point = dict(epsilon=p["epsilon"], skip=p["B_ref_skip"], epsilon_source=str(FROZEN_SPEC.relative_to(REPO)))
    if eps_file:
        point.update(epsilon=read(eps_file)["epsilon"], epsilon_source=str(Path(eps_file).resolve().relative_to(REPO)),
                     epsilon_file_sha256=sha(eps_file))
    return point


class Route:
    """GLOBAL attention route for one Gate 1.8 arm."""

    def __init__(self, harness, runtime, arm, skip, eps, fa4, record_masks, diagnose=False):
        # Every module the route needs is bound here: during the model forward the inherited
        # harness resolves ``experiments`` against its archived execution snapshot.
        import llada as inherited
        from experiments.gate1_5b_jdtc_kernels import KVCache
        from experiments.gate1_8_kernels import llada_gqa_exact_discovery
        from experiments.gate1_8_policy import Policy
        from experiments.gate1_bvsa_selectors import prefix_budget
        self.KVCache, self.discovery, self.prefix_budget = KVCache, llada_gqa_exact_discovery, prefix_budget
        self.h, self.rt, self.arm, self.skip, self.eps = harness, runtime, arm, skip, eps
        self.fa4, self.tail = fa4, inherited.tail
        self.policy = Policy(arm, kv_heads=4, record_masks=record_masks, diagnose=diagnose,
                             fused=KERNELS["fused"])
        self.packed = {}
        self.buffers = {}
        self.events = defaultdict(int)

    def buffer(self, name, shape):
        import torch
        size = math.prod(shape)
        storage = self.buffers.get(name)
        if storage is None or storage.numel() < size:
            storage = self.buffers[name] = torch.empty(size, device="cuda", dtype=torch.float32)
        return storage[:size].view(shape)

    def route(self, q, k, v, layer, scale, instrument):
        KVCache, llada_gqa_exact_discovery, prefix_budget = self.KVCache, self.discovery, self.prefix_budget
        qh, kh, vh = q[0], k[0], v[0]
        length = kh.shape[1]
        assert qh.shape[1] == 32 and length == self.rt.block_end
        tiles = (length + 63) // 64
        must = range(self.rt.block_start // 64, tiles)
        assert len(must) == 1
        budget = prefix_budget(tiles, 1, self.skip)
        cache = KVCache(kh, vh)
        call = self.rt.call_in_block
        kind = self.policy.event(layer, call)
        if kind is not None:
            cfg, pool_cfg = disc_launch(tiles), disc_launch(tiles, pool=True)
            discover = lambda: llada_gqa_exact_discovery(qh, kh, scale, out=self.buffer("lm", (16, tiles, 32)),
                                                         **cfg)
            pool_discover = lambda idx: llada_gqa_exact_discovery(
                qh, kh, scale, pool_idx=idx, out=self.buffer("lm_pool", (16, idx.shape[1], 32)), **pool_cfg)
            group_discover = lambda groups: llada_gqa_exact_discovery(
                qh, kh, scale, groups=groups, out=self.buffer("lm", (16, tiles, 32)), **cfg)
            keep = self.policy.refresh(layer, qh, length, must, budget, kind=kind, call=call, eps=self.eps,
                                       discover=discover, pool_discover=pool_discover,
                                       group_discover=group_discover, instrument=instrument)
            self.packed[layer] = self.fa4.block_sparse_tensors(keep[None, :, None])
            if instrument:
                self.events[self.policy.cycle[layer]["kind"]] += 1
        keep = self.policy.cycle[layer]["keep"]
        if self.arm.tail == "plain":
            out = self.tail.llada_fa4(qh, kh, vh, self.packed[layer], scale, False)
        else:
            kept = self.tail.llada_fa4(qh, kh, vh, self.packed[layer], scale, True)
            out = self.policy.merge(layer, qh, cache, kept.value, kept.log_z, scale)
        return out.transpose(0, 1)[None], kind, keep


def disc_launch(tiles, pool=False):
    """Discovery launch keywords for ``tiles`` under the active kernel configuration."""
    from experiments.gate1_8_kernels import discovery_launch
    return discovery_launch(KERNELS["disc"], tiles, pool)


def install(adapter, route, originals):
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
        out, kind, keep = route.route(q, k, v, layer, scale, adapter.audit)
        if adapter.audit:
            a = adapter.phases
            a["eligible_tiles"] += keep.numel()
            a["eligible_pairs"] += q.shape[1] * q.shape[2] * k.shape[2]
            a["denoise_layer_calls"] += 1
            if kind is not None:
                a["selection_layer_calls"] += 1
                if kind == "full":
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


def dump_policy(route, row_id):
    pol = dict(id=row_id, **route.policy.stats.summary())
    if route.policy.diagnose:
        pol["diag"] = route.policy.stats.diag
    return pol


def ruler(args):
    from experiments.gate1_8_policy import parse_arm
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
    point = panel_point(args.panel, args.target, args.eps_file)
    with Gate() as gate:
        for name in args.arms:
            checkpoint(args.stop_hours)
            arm = parse_arm(name)
            out = args.output / name.replace(":", "_").replace("=", "-")
            out.mkdir()
            (out / "private").mkdir(mode=0o700)
            eps = point["epsilon"] if arm.eps is None else arm.eps
            route = Route(harness, adapter.rt, arm, point["skip"], eps, adapter.base.v27_fa4, args.record_masks,
                          diagnose=args.diagnose)
            install(adapter, route, originals)
            write(out / "binding.json", dict(panel=args.panel, target=args.target, arm=arm.describe(),
                                            epsilon=eps, epsilon_source=point["epsilon_source"],
                                            budget_skip=point["skip"], mode=args.mode, requests=len(rows),
                                            input_sha256=input_sha, scorer=scorer_identity(),
                                            source_sha256=source_hashes(), lease_sha256=sha(LEASE / "lease.json"),
                                            diagnose=args.diagnose, kernels=dict(KERNELS)))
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
                    pol = dump_policy(route, row["id"])
                    assert a["counts"]["refresh_layer_calls"] == 20 * sum(
                        sum(arm.is_refresh(c) for c in range(1, n + 1)) for n in a["block_calls"])
                    r = gold[row["id"]]
                    metric = metrics[r["task_base"]]["metric_fn"]
                    pred = ruler_postprocess(raw["prediction"])
                    a["score"] = ruler_sample_score(metric, pred, r["outputs"])
                    a["events"] = pol["events"]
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


class HumanEvalHarness:
    """Inherited Gate 0 LLaDA HumanEval generation with a Gate 1.8 GLOBAL route per arm."""

    def __init__(self, work_dir):
        from experiments.gate0_llada_suite_runner import setup
        from experiments.numerical_qk_reuse.multi_model_runtime import ModelHarness
        import torch
        setup(work_dir)
        self.harness = ModelHarness(work_dir, "llada22").load()
        original_generate = self.harness.model.generate

        def generate(*a, **kw):
            start = time.perf_counter()
            result = original_generate(*a, **kw)
            torch.cuda.synchronize()
            self.harness.gate18_generation_seconds = time.perf_counter() - start
            return result
        self.harness.model.generate = generate
        rt = self.rt = self.harness.runtime
        self.base = (rt.attention, rt.reset, rt.block)

    def bind(self, arm, skip, eps, record_masks):
        from experiments.numerical_qk_reuse import v27_fa4
        rt = self.rt
        base_attention, base_reset, base_block = self.base
        rt.attention, rt.reset, rt.block = self.base
        route = Route(self.harness, rt, arm, skip, eps, v27_fa4, record_masks)

        def reset_request():
            route.policy.reset_request()
            route.packed.clear()
            return base_reset()

        def new_canvas(start, end):
            route.policy.new_canvas()
            route.packed.clear()
            return base_block(start, end)
        rt.reset, rt.block = reset_request, new_canvas
        masks, active = [], {}

        def attention(q, k, v, layer, scale, *, offset=0, block_size=0):
            if rt.phase != "denoise":
                return base_attention(q, k, v, layer, scale, offset=offset, block_size=block_size)
            out_, kind, keep = route.route(q, k, v, layer, scale, rt.external_audit)
            if rt.external_audit:
                rt.counts["eligible_tiles"] += keep.numel()
                rt.counts["refresh_layer_calls"] += int(kind is not None)
                rt.counts["held_layer_calls"] += int(kind is None)
                if kind is not None:
                    active[layer] = [keep.sum(), 0]
                    masks.append(active[layer])
                active[layer][1] += 1
            return out_
        rt.attention = attention
        self.route, self.masks, self.active = route, masks, active
        return route

    def request(self, prompt, audit):
        import torch
        self.masks.clear()
        self.active.clear()
        self.rt.external_audit = audit
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = self.harness.generate(prompt, 1024, 42)
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
        if audit:
            counts = result["counts"]
            counts["kept_tiles"] = int(sum(int(v) * calls for v, calls in self.masks))
            assert counts["refresh_layer_calls"] + counts["held_layer_calls"] == 20 * counts["denoising_forwards"]
        return result, wall, self.harness.gate18_generation_seconds


def humaneval(args):
    from experiments.gate0_llada_suite_runner import DATA_ROOT, digest, score_humaneval
    from experiments.gate1_8_policy import parse_arm
    from scripts.llada_value_compile_gate import Gate
    from scripts.v27_humaneval import sandbox_preflight

    work_dir = args.output / "worker"
    work_dir.mkdir(parents=True)
    he = HumanEvalHarness(work_dir)
    file = DATA_ROOT / "humaneval.json"
    rows = read(file)
    assert len(rows) == len({r["id"] for r in rows}) == 164
    if args.limit:
        rows = rows[:args.limit]
    sandbox_preflight()
    point = panel_point("humaneval", args.target, args.eps_file)
    with Gate() as gate:
        for name in args.arms:
            checkpoint(args.stop_hours)
            arm = parse_arm(name)
            out = args.output / name.replace(":", "_").replace("=", "-")
            out.mkdir()
            (out / "private").mkdir(mode=0o700)
            eps = point["epsilon"] if arm.eps is None else arm.eps
            route = he.bind(arm, point["skip"], eps, args.record_masks)
            write(out / "binding.json", dict(panel="humaneval", target=args.target, arm=arm.describe(), epsilon=eps,
                                            epsilon_source=point["epsilon_source"], budget_skip=point["skip"],
                                            mode=args.mode, requests=len(rows), input_sha256=sha(file),
                                            source_sha256=source_hashes(), lease_sha256=sha(LEASE / "lease.json"),
                                            kernels=dict(KERNELS)))
            started = time.time()
            with (out / "records.jsonl").open("x") as pub, (out / "private/predictions.jsonl").open("x") as priv, \
                    (out / "policy.jsonl").open("x") as pol_f:
                for row in rows:
                    checkpoint(args.stop_hours)
                    a, _, _ = he.request(row["prompt"], True)
                    record = dict(id=row["id"], arm=name, seed=42, T=len(a["tokens"]), counts=a["counts"],
                                  eos=a["finished"], output_sha256=digest(a["tokens"]),
                                  prompt_sha256=hashlib.sha256(row["prompt"].encode()).hexdigest())
                    if args.mode == "full":
                        for attempt in range(3):
                            before = gate.snapshot()
                            c, wall, span = he.request(row["prompt"], False)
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
                    pol = dump_policy(route, row["id"])
                    record["events"] = pol["events"]
                    priv.write(json.dumps(dict(id=row["id"], tokens=a["tokens"], text=a["text"])) + "\n")
                    pub.write(json.dumps(record) + "\n")
                    pol_f.write(json.dumps(pol) + "\n")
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


def calibrate(args):
    """Skip-only epsilon bisection on the disjoint code calibration pools (no gold, no score).

    Each trial generates every calibration prompt with the HumanEval protocol
    under one epsilon and measures physical GLOBAL skip; the bisection keeps
    the largest epsilon whose skip does not exceed the target (skip-only, as the
    Gate 1.6 calibrations). Outputs stay in memory; only skip counts are written.
    """
    from experiments.gate0_llada_suite_runner import DATA_ROOT
    from experiments.gate1_8_policy import parse_arm

    work_dir = args.output / "worker"
    work_dir.mkdir(parents=True)
    he = HumanEvalHarness(work_dir)
    prompts, sources = [], {}
    for name in CALIBRATION_POOLS:
        path = DATA_ROOT / name
        rows = read(path)
        sources[name] = dict(sha256=sha(path), rows=len(rows))
        prompts += [r["prompt"] for r in rows]
    eval_prompts = {hashlib.sha256(r["prompt"].encode()).hexdigest() for r in read(DATA_ROOT / "humaneval.json")}
    overlap = sum(hashlib.sha256(p.encode()).hexdigest() in eval_prompts for p in prompts)
    assert overlap == 0, "calibration pool overlaps the HumanEval evaluation prompts"
    target = args.target / 100
    arm = parse_arm(args.arms[0])
    lo, hi = 0., 1.
    trials = []
    for step in range(args.bisect_steps):
        checkpoint(args.stop_hours)
        eps = (lo + hi) / 2
        he.bind(arm, target, eps, 0)
        kept = eligible = 0
        for prompt in prompts:
            a, _, _ = he.request(prompt, True)
            kept += a["counts"]["kept_tiles"]
            eligible += a["counts"]["eligible_tiles"]
        skip = 1 - kept / eligible
        trials.append(dict(step=step, epsilon=eps, skip=skip, kept_tiles=kept, eligible_tiles=eligible))
        print("calibrate", step, "eps", eps, "skip", round(skip, 4), flush=True)
        lo, hi = (eps, hi) if skip <= target else (lo, eps)
    best = min(trials, key=lambda t: abs(t["skip"] - target))
    write(args.output / "calibration.json", dict(
        status="complete", target_skip=target, arm=arm.describe(), pools=sources, eval_prompt_overlap=overlap,
        prompts=len(prompts), trials=trials, epsilon=best["epsilon"], achieved_skip=best["skip"],
        rule="skip-only bisection on disjoint non-eval code calibration prompts; nearest achieved skip",
        source_sha256=source_hashes(), lease_sha256=sha(LEASE / "lease.json"), kernels=dict(KERNELS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("ruler4k", "ruler32k", "humaneval", "calibrate"))
    parser.add_argument("target", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--mode", choices=("screen", "full"), default="screen")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--record-masks", type=int, default=0)
    parser.add_argument("--diagnose", action="store_true", help="Stage 2A recall / drift / carry diagnostic (audit)")
    parser.add_argument("--eps-file", help="JSON with an 'epsilon' (non-transductive calibration result)")
    parser.add_argument("--bisect-steps", type=int, default=6)
    parser.add_argument("--stop-hours", type=float, default=WORKER_CUTOFF_HOURS)
    parser.add_argument("--kernels", choices=("stage2", "v2"), default="stage2")
    parser.add_argument("--disc-config", help="frozen discovery launch table (required with --kernels v2)")
    args = parser.parse_args()
    if args.kernels == "v2":
        if not args.disc_config:
            parser.error("--kernels v2 requires --disc-config")
        table = sorted(read(args.disc_config)["llada_discovery"], key=lambda e: e["max_tiles"])
        KERNELS.update(name="v2", fused=True, disc=tuple(table), disc_config_sha256=sha(args.disc_config))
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
    # Bind every in-forward dependency now: once the inherited harness builds its worker,
    # ``experiments`` resolves against the archived execution snapshot (Gate 1.8 modules absent).
    import experiments.gate1_5b_jdtc_kernels  # noqa: F401
    import experiments.gate1_8_kernels  # noqa: F401
    import experiments.gate1_8_policy  # noqa: F401
    import experiments.gate1_bvsa_selectors  # noqa: F401
    import experiments.numerical_qk_reuse.v27_fa4  # noqa: F401
    {"humaneval": humaneval, "calibrate": calibrate}.get(args.panel, ruler)(args)


if __name__ == "__main__":
    main()
