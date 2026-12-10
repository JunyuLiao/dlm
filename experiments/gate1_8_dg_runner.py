"""Gate 1.8 DiffusionGemma worker: several commit-synchronized arms on one exposed panel per vLLM process.

Adapted from ``gate1_7_dg_runner`` (frozen, read-only): same archived
protocol, runtime binding (FA4_LOCAL_FIX=1, FIX_51994=1), grouped exact
discovery, paged sparse FA4 consumer, native sampler, Gate counters and
official GraphWalks/HumanEval scoring. The GLOBAL-layer policy is
``gate1_8_policy`` (no tail, exact BOS-0, ``rc2`` in {off, full, pool, carry});
``rc2=pool`` uses ``gate1_8_kernels.dg_pool_exact_discovery``.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate1_8_commit_sync_fast_20261205"
LEASE = STUDY / "reservation/attempt001"
GATE16 = REPO / "results/gate1_6_wave_jdtc_20261203"
REF15B = REPO / "results/gate1_5b_jdtc_val_20261203/step2_exposed_dev/attempt001"
OPERATOR = GATE16 / "stage1_kernels_r4/attempt001"
FROZEN_SPEC = GATE16 / "stage2_calibration/attempt002/frozen_wave_jdtc_spec.json"
WORKER_CUTOFF_HOURS = 6.0
sys.dont_write_bytecode = True
if str(REF15B) not in sys.path:
    sys.path.append(str(REF15B))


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


def checkpoint(stop_hours=WORKER_CUTOFF_HOURS):
    if lease_hours() >= min(stop_hours, WORKER_CUTOFF_HOURS) or (LEASE / "release_requested.json").exists():
        raise TimeoutError("Gate 1.8 worker cutoff reached")


REFRESH_LINE = "refreshes = 5 * sum((n + 3) // 4 for n in calls)"


def patch_refresh_accounting(runner):
    """Make the inherited Worker.request refresh-count check follow each Gate 1.8 arm's schedule.

    Source-level substitution of exactly one line (as ``gate1_7_dg_runner``):
    the expected count becomes ``5 * sum_c arm.is_refresh(c)``.
    """
    import inspect
    import textwrap
    from experiments.gate1_8_policy import parse_arm
    src = textwrap.dedent(inspect.getsource(runner.Worker.request))
    assert src.count(REFRESH_LINE) == 1 and src.startswith("def request(")
    src = src.replace(REFRESH_LINE, "refreshes = 5 * sum(_g18_refreshes(self.arm, n) for n in calls)")
    src = src.replace("def request(", "def _g18_request(", 1)

    def refreshes(arm_name, n):
        arm = parse_arm(arm_name)
        return sum(1 for c in range(1, n + 1) if arm.is_refresh(c))
    runner.__dict__["_g18_refreshes"] = refreshes
    exec(compile(src, f"{runner.__file__}#gate1_8_request", "exec"), runner.__dict__)
    runner.Worker.request = runner.__dict__["_g18_request"]
    return hashlib.sha256(src.encode()).hexdigest()


def install_runtime(skip, gqa):
    """Register the Gate 1.8 GLOBAL policy runtime; returns the GraphWalks runner module."""
    import torch
    from experiments.diffusiongemma_graphwalks_20261121 import runner
    from experiments.diffusiongemma_longbench_20261117 import kernels, runtime
    from experiments.gate1_5b_jdtc_kernels import KVCache
    from experiments.gate1_6_dg_gqa_discovery import dg_gqa_exact_discovery
    from experiments.gate1_8_kernels import dg_pool_exact_discovery
    from experiments.gate1_bvsa_selectors import prefix_budget
    from live_common import tail

    class G18Runtime(runtime.Runtime):
        policy = None
        epsilon = None

        def reset(self, prompt_length):
            if self.policy is not None:
                self.policy.reset_request()
            self.denoise_begin = None
            super().reset(prompt_length)

        def retire_maps(self):
            if self.policy is not None:
                self.policy.new_canvas()
            super().retire_maps()

        def before(self, phase, length, query_start, nquery):
            if phase == "denoise" and self.denoise_begin is None:
                self.denoise_begin = time.perf_counter()
            super().before(phase, length, query_start, nquery)

        def attention(self, impl, layer, query, key, value, cache, md, output, *args, **kwargs):
            index = int(re.search(r"layers\.(\d+)\.", layer.layer_name).group(1))
            if self.phase != "denoise" or index not in runtime.GLOBAL:
                return None
            n, length = md.num_actual_tokens, self.length
            q = query[:n].transpose(0, 1)
            assert q.shape[0] == 16 and q.shape[-1] == 512 and impl.scale == 1.
            assert impl.logits_soft_cap in (None, 0.)
            mandatory = range(self.current_start // 64, math.ceil(self.current_end / 64))
            tiles = math.ceil(length / 64)
            assert mandatory.stop == tiles
            table = md.block_table[0]
            pages = cache.transpose(1, 2)
            kv = KVCache(pages[..., :512], pages[..., 512:], table)
            sig = (index, length, n, self.current_start, self.current_end)
            policy = self.policy
            kind = policy.event(index, self.call)
            if kind is None and sig not in self.maps:
                kind = "full"
            if kind is not None:
                budget = (min(int(self.mass_optional_budget), tiles - len(mandatory)) if skip is None
                          else prefix_budget(tiles, len(mandatory), skip))
                work = self.workspace(query, rank=0, with_value=False, allocate_kv=False)
                shape = (16 * ((n + 127) // 128), tiles, 128)
                out = work["stats"]["lm"][:math.prod(shape)].view(shape)
                discover = lambda: dg_gqa_exact_discovery(query[:n], cache, table, length, 1., out=out, **gqa)
                pool_discover = lambda idx: dg_pool_exact_discovery(query[:n], cache, table, length, idx, 1., **gqa)
                if self.audit and kind == "full":
                    self.counts["discovery_qk_pairs"] += 16 * n * length
                    self.counts["discovery_qk_passes"] += 1
                keep = policy.refresh(index, q, length, mandatory, budget, kind=kind, call=self.call,
                                      eps=self.epsilon, discover=discover, pool_discover=pool_discover,
                                      instrument=self.audit)
                layout = kernels.fa4_layout(cache, table, length, kernels.make_lists(keep), n, 16)
                packed_units = layout[2].numel() - 1
                flag_key = (q.device, packed_units)
                if flag_key not in self.denoising_flags:
                    self.denoising_flags[flag_key] = torch.zeros(packed_units, device=q.device, dtype=torch.int32)
                entry = dict(keep=keep, layer=index, length=length, nquery=n, current_start=self.current_start,
                             current_end=self.current_end, canvas=self.canvas, first=0, history=0, held=0,
                             fa4_layout=layout, num_splits=self.consumer_splits(impl, query, md),
                             flags=self.denoising_flags[flag_key])
                if self.audit:
                    mapping = torch.arange(tiles, device=q.device)
                    entry["mandatory"] = (mapping >= mandatory.start) & (mapping < mandatory.stop)
                    self.entries.append({k: entry[k] for k in (
                        "keep", "layer", "length", "nquery", "current_start", "current_end",
                        "canvas", "first", "history", "held", "mandatory")})
                    entry["audit"] = self.entries[-1]
                    self.counts["refresh_layer_calls"] += 1
                self.maps[sig] = entry
            else:
                entry = self.maps[sig]
                if self.audit:
                    self.counts["held_layer_calls"] += 1
            if self.audit:
                entry["audit"]["first" if kind is not None and self.call == 1 else
                               "history" if kind is not None else "held"] += 1
                self.counts["consumer_paged_calls"] += 1
                self.counts["consumer_fa4_launches"] += 1 if entry["fa4_layout"][3] else 2
            compensate = policy.arm.needs_tail
            kept = tail.paged_fa4(q, cache, entry["fa4_layout"], length, 1., entry["num_splits"], entry["flags"],
                                  compensate)
            result = policy.merge(index, q, kv, kept.value, kept.log_z, 1.) if compensate else kept
            output[:n].copy_(result.transpose(0, 1))
            return output

    runtime.Runtime = G18Runtime
    return runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("graphwalks45k", "humaneval"))
    parser.add_argument("point", type=int, help="GraphWalks uniform B (64/256) or HumanEval target skip %%")
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--mode", choices=("screen", "full"), default="screen")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--record-masks", type=int, default=0)
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--kernels", choices=("stage2", "v2"), default="stage2",
                        help="v2: fused selection (Wave keep maps bit identical to wave_select_v2)")
    parser.add_argument("--eps-file", help="JSON with an 'epsilon' (non-transductive calibration result)")
    parser.add_argument("--stop-hours", type=float, default=WORKER_CUTOFF_HOURS)
    args = parser.parse_args()
    os.umask(0o077)
    output = args.output.resolve()
    checkpoint(args.stop_hours)
    import torch
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes, save
    from experiments.gate0_diffusiongemma_runner import bind_runtime
    from experiments.gate1_8_policy import Policy, parse_arm
    from experiments.gate1_diffusiongemma_cell import CARD, humaneval_scores, verify_generation
    from scripts.gpu_reservation import environment
    from scripts.llada_value_compile_gate import Gate
    from live_common import ARCHIVE

    gqa = read(OPERATOR / "gqa_binding.json")
    assert gqa["qualified"] and gqa["source_sha256"] == sha(REPO / "experiments/gate1_6_dg_gqa_discovery.py")
    spec = read(FROZEN_SPEC)
    graph = args.panel == "graphwalks45k"
    source_label = "dg_graphwalks45k_exposed_b64" if graph else "dg_humaneval_s50"
    archived = ARCHIVE / "protocols" / f"{source_label}_{'exact_mass_b' if graph else 'exact_mass_2b'}.json"
    base_cfg = read(archived)
    assert len(base_cfg["ids"]) == (15 if graph else 164) and base_cfg["split"] == "evaluation"
    ids = list(base_cfg["ids"])
    if args.ids:
        assert set(args.ids) <= set(ids)
        ids = [i for i in ids if i in args.ids]
    if args.limit:
        ids = ids[:args.limit]
    epsilon = spec["dg_graphwalks45k" if graph else "dg_humaneval"][str(args.point)]["epsilon"]
    epsilon_source = str(FROZEN_SPEC.relative_to(REPO))
    if args.eps_file:
        epsilon, epsilon_source = read(args.eps_file)["epsilon"], str(Path(args.eps_file).resolve().relative_to(REPO))
    output.mkdir(parents=True)
    private = output / "private"
    private.mkdir(mode=0o700)
    os.environ.update(environment(LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for name, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                       ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules"), ("VLLM_CACHE_ROOT", "vllm")):
        os.environ[name] = str(STUDY / "private_cache" / ("dg_" + leaf))
    binding = bind_runtime(STUDY / "private_cache/fa4_local_fix")
    assert binding["FIX_51994"] == "1" and binding["FA4_LOCAL_FIX"] == "1"
    if not graph:
        os.environ["GATE0_SEED_CONTEXT"] = "humaneval"
    runner = install_runtime(None if graph else args.point / 100, gqa["config"])
    patched_request_sha256 = patch_refresh_accounting(runner)
    first = parse_arm(args.arms[0])
    runner.ARMS[first.name] = first.name
    sources = {str(p.relative_to(REPO)): sha(p) for p in (
        Path(__file__), REPO / "experiments/gate1_8_policy.py", REPO / "experiments/gate1_8_kernels.py",
        REPO / "experiments/gate1_7_dllm_kernels.py", REF15B / "live_common.py",
        REPO / "experiments/gate1_6_dg_gqa_discovery.py")}
    cfg0 = dict(base_cfg, ids=ids)
    cfg0.update(reservation=str(LEASE), lease_sha256=sha(LEASE / "lease.json"),
                source_hashes={**base_cfg["source_hashes"], **sources},
                budget=args.point if graph else 1)
    runner.verify_sources(cfg0)
    prepared = Path(base_cfg["prepared"])
    manifest = read(prepared / "private/evaluation.json")
    assert digest(json_bytes(manifest)) == base_cfg["manifest_sha256"]
    if graph:
        assert sha(prepared / "private/gold.json") == base_cfg["graphwalks_gold_sha256"]
    selected = {row["id"]: row for row in manifest}
    with Gate() as gate:
        worker = runner.Worker(LEASE, first.name, 0., cfg0["budget"])
        generate = worker.model.generate

        def generation(*a, **kw):
            result = generate(*a, **kw)
            worker.generation_span = time.perf_counter() - worker.rt.denoise_begin
            return result
        worker.model.generate = generation
        write(output / "runtime_receipt.json", dict(
            **worker.receipt, fix51994=binding["FIX_51994"], fa4_local_fix=binding["FA4_LOCAL_FIX"],
            flash_fwd_sm90_sha256=sha(Path(binding["flash_fwd_sm90_file"])), refresh_period=4, kernels=args.kernels,
            refresh_accounting="per-arm Gate 1.8 schedule; inherited Worker.request with one line substituted",
            patched_request_sha256=patched_request_sha256, gqa=gqa["config"], epsilon=epsilon,
            epsilon_source=epsilon_source, sources=sources))
        for name in args.arms:
            checkpoint(args.stop_hours)
            arm = parse_arm(name)
            runner.ARMS[arm.name] = arm.name
            worker.arm = arm.name
            worker.rt.policy = Policy(arm, kv_heads=2, record_masks=args.record_masks, diagnose=args.diagnose,
                                      fused=args.kernels == "v2")
            worker.rt.epsilon = epsilon if arm.eps is None else arm.eps
            leaf = output / name.replace(":", "_").replace("=", "-")
            (leaf / "private").mkdir(parents=True, mode=0o700)
            cfg = dict(cfg0, arm=arm.name, gate18_arm=arm.describe(), epsilon=worker.rt.epsilon,
                       epsilon_source=epsilon_source, mode=args.mode)
            protocol = leaf.with_suffix(".json")
            write(protocol, cfg)
            save(leaf / "config_binding.json", dict(sha256=sha(protocol), expected_requests=len(ids)))
            started = time.time()
            progress = leaf / "progress.jsonl"
            for qid in ids:
                checkpoint(args.stop_hours)
                row = selected[qid]
                tokens = read(prepared / "private" / f"{qid}.json")
                assert digest(json_bytes(tokens)) == row["input_sha256"]
                audit, output_ids = runner.request_phase(worker, row, tokens, "audit", progress)
                if audit["allocation_retries"]:
                    raise ValueError("Audit allocation retry")
                audit["policy"] = worker.rt.policy.stats.summary()
                if args.diagnose:
                    audit["policy"]["diag"] = worker.rt.policy.stats.diag
                save(leaf / "private" / f"{qid}.json", output_ids)
                save(leaf / f"{qid}_audit.json", audit)
                if worker.rt.policy.masks:
                    torch.save(worker.rt.policy.masks, leaf / "private" / f"masks_{qid}.pt")
                if args.mode == "full":
                    if qid == ids[0]:
                        warm, _ = runner.request_phase(worker, row, tokens, "warmup", progress)
                        assert runner.replay_key(warm) == runner.replay_key(audit)
                    for attempt in range(2):
                        before = gate.snapshot()
                        clean, _ = runner.request_phase(worker, row, tokens, "clean", progress)
                        after = gate.snapshot()
                        assert runner.replay_key(audit) == runner.replay_key(clean)
                        if before == after and not any(clean[key] for key in (
                                "captures_inside", "compiles_inside", "dynamo_stat_delta", "allocation_retries")):
                            break
                    else:
                        raise ValueError("Clean timing repeatedly captured or compiled")
                    runner.assert_clean(clean)
                    save(leaf / f"{qid}_clean.json", dict(
                        **clean, clean_S_seconds=worker.generation_span,
                        timed_compile_capture={k: after[k] - before[k] for k in before},
                        discarded_compiling_replays=attempt))
                print(name, qid, "N", audit["counts"]["N"], "C", audit["counts"]["C"], flush=True)
            save(leaf / "final_complete.json", dict(
                status="complete", requests=len(ids), mode=args.mode, seconds=time.time() - started,
                gate_cumulative=gate.snapshot(),
                files={p.name: sha(p) for p in sorted(leaf.glob("*.json"))}))
            if graph:
                from experiments.diffusiongemma_graphwalks_20261121.rescore import rescore
                rescore(protocol, leaf, CARD, leaf / "official_scores.json")
                scores = read(leaf / "official_scores.json")
                print(name, "graphwalks", {k: v for k, v in scores.items() if not isinstance(v, (list, dict))},
                      "s", round(time.time() - started), flush=True)
            else:
                expected, _, _ = verify_generation(cfg, protocol, leaf)
                write(leaf / "official_scores.json", dict(status="independently_decoded",
                                                         rows=humaneval_scores(cfg, leaf, expected)))
                print(name, "humaneval done s", round(time.time() - started), flush=True)


if __name__ == "__main__":
    main()
