"""Bind optimized all-layer sparse attention to the pinned LLaDA sampler."""
from collections import Counter
from pathlib import Path
import math
import time
import types

from scripts.llada_online_study import local, modules
from scripts.longbench_multimodel import BASE, PINS

DENSE, FA4, ALL, MASS = ("dense_flash", "dense_fa4", "allkept_fa4", "mass_top30_r4")
BLASST, V2, BOUND = ("blasst_cti_r4", "v2_cti_r4", "cumulative_d128_r4")
REFERENCE = (DENSE, FA4, ALL, MASS)
ADAPTIVE = (BLASST, V2, BOUND)
ARMS = REFERENCE + ADAPTIVE
MODEL = BASE / "private/models/llada22"
SNAPSHOT = BASE / "private/execution" / PINS["llada22"]


def load_kernels():
    import importlib.util
    filename = Path(__file__).resolve().parents[2] / "experiments/llada22_ruler4k_20261120/kernels.py"
    spec = importlib.util.spec_from_file_location("llada_ruler_kernels", filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def native_counts(harness):
    return {k: int(harness.runtime.counts[k])
            for k in ("denoising_forwards", "canvases", "structural_edit_events",
                      "prefill_model_forwards", "commit_model_forwards", "total_model_forwards")}


class Adapter:
    def __init__(self, harness, attention, cti, fast, kernels, stage_kv=True):
        self.h, self.base, self.fast, self.kernels = harness, attention, fast, kernels
        self.torch = torch = __import__("torch")
        self.blasst = local("multi_model_followup_selectors").blasst_cti_select
        self.cti = cti
        self.d128 = local("llada_online_investigation")
        self.rt = r = harness.runtime
        self.workspace = kernels.Workspace()
        self.projectors = {}
        self.projections = {}
        self.arm, self.parameter, self.audit, self.profile = DENSE, 0., False, False
        self.optimized = True
        self.check_support = False
        # Model inputs are at most ~5K in this pinned RULER cohort.
        self.pool = local("llada_value_kv_pool").install(harness, capacity=8192) if stage_kv else None
        reset, block, edit = r.reset, r.block, r.invalidate

        def request():
            reset()
            self.entries = []
            self.phases = Counter()
            self.events = []
            self.block_calls = []
            self.reset_generation = 0
            self.block_generation = 0
            self.calls_at_edit = 0
            for p in self.projectors.values():
                p.reset()

        def canvas(start, end):
            if r.call_in_block:
                self.block_calls.append(r.call_in_block)
            block(start, end)
            self.block_generation += 1
            self.calls_at_edit = 0

        def invalidate():
            edit()
            self.reset_generation += 1
            self.calls_at_edit = r.call_in_block

        def route(runtime, q, k, v, layer, scale, **kwargs):
            return self.route(q, k, v, layer, scale, **kwargs)

        r.reset, r.block, r.invalidate = request, canvas, invalidate
        r.attention = types.MethodType(route, r)
        # The frozen adapter has two diagnostic-only device-to-host syncs on
        # each forward. Preserve all logits/positions and remove those reads
        # from both dense and sparse timed paths.
        import inspect
        import textwrap
        before = textwrap.dedent(inspect.getsource(harness._llada_forward.__func__))
        self.original_forward = harness._llada_forward
        needle = ('        self.runtime.counts["masked_tokens_before_calls"] += int((ids == 156895).sum())\n'
                  '        if not bool((ids == 156895).any()):\n'
                  '            self.runtime.counts["fully_unmasked_refinement_calls"] += 1\n')
        assert before.count(needle) == 1
        namespace = dict(harness._llada_forward.__func__.__globals__)
        exec(compile(before.replace(needle, ''), "<llada_ruler_audit_free_forward>", "exec"), namespace)
        harness._llada_forward = types.MethodType(namespace["_llada_forward"], harness)
        self.fast_forward = harness._llada_forward
        generate, decode = harness.model.generate, harness.tokenizer.decode

        def generate_start(*args, **kwargs):
            self.generation_start = time.perf_counter()
            return generate(*args, **kwargs)

        def decode_finish(*args, **kwargs):
            self.generation_seconds = time.perf_counter() - self.generation_start
            return decode(*args, **kwargs)

        harness.model.generate = generate_start
        harness.tokenizer.decode = decode_finish
        request()

    def event(self, label, fn, *args, **kwargs):
        if not self.profile:
            return fn(*args, **kwargs)
        start, end = (self.torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = fn(*args, **kwargs)
        end.record()
        self.events.append((label, start, end))
        return result

    def project(self, v, layer):
        torch = self.torch
        if layer not in self.projections:
            rng = torch.Generator(device="cpu").manual_seed(1729 + layer)
            self.projections[layer] = (torch.randn((4, 128, 32), generator=rng) / math.sqrt(32)).to(v.device)
        if not self.optimized:
            sketch, norm = self.rt.project(v, layer)
            return sketch, norm, v.shape[2] * 4
        if layer not in self.projectors:
            self.projectors[layer] = self.fast.PrefixProjection(v, capacity=8192)
        return self.projectors[layer](v, self.projections[layer], self.rt.block_start)

    def select(self, q, k, v, layer, scale):
        torch = self.torch
        a = self.arm
        tiles = (k.shape[2]+63)//64
        projected_tokens = 0
        if a == V2:
            sketch, norm, projected_tokens = self.event("projection", self.project, v, layer)
            if not self.optimized:
                stat = self.base.statistics_cuda(q, k, sketch, norm, scale, tiles)
                must = torch.zeros_like(stat.log_mass[:, :, 0], dtype=torch.bool)
                must[:, -1] = True
                keep = self.cti.current_tile_cuda(stat, self.parameter, True, must, torch.zeros_like(must), 0.)[0]
                return keep, stat.invalid.any((1, 2)), projected_tokens
            stat = self.event("discovery_qk_pv32", self.kernels.summaries, q, k, sketch, scale, self.workspace)
            keep, bad = self.event("selection", self.kernels.v2_mask, stat, norm, self.parameter)
            return keep, bad, projected_tokens
        if a == BOUND:
            if not self.optimized:
                stat = self.d128.statistics(q, k, v, scale)
                return self.d128.cumulative(stat, self.parameter)[0], stat.invalid.any((1, 2)), 0
            stat = self.event("discovery_qk_pv128", self.kernels.summaries, q, k, v, scale, self.workspace)
            norm = v[0].float().square().sum(-1).mean(-1).sqrt()
            keep, bad = self.event("selection", self.kernels.cumulative_mask, stat, norm, self.parameter)
            return keep, bad, 0
        if a == BLASST:
            stat = self.event("discovery_qk", self.kernels.summaries, q, k, None, scale, self.workspace, maximum=True)
            threshold = self.parameter-math.log(k.shape[2])
            if self.optimized:
                keep, bad = self.event("selection", self.kernels.blasst_mask, stat, threshold)
                return keep, bad, 0
            must = torch.zeros_like(stat.maxima[:, :, 0], dtype=torch.bool)
            must[:, -1] = True
            keep = self.event("selection", self.blasst, stat.maxima, threshold, must)
        elif a == MASS:
            stat = self.event("discovery_qk", self.kernels.summaries, q, k, None, scale, self.workspace)
            keep = self.event("selection", self.kernels.mass_mask, stat.log_mass)
        else:
            raise ValueError(a)
        bad = stat.invalid.any((1, 2))
        return keep | bad[:, None], bad, 0

    def route(self, q, k, v, layer, scale, *, offset=0, block_size=0):
        torch, r = self.torch, self.rt
        nq, nk = q.shape[2], k.shape[2]
        qt, kt = (nq+127)//128, (nk+63)//64
        if r.phase != "denoise":
            if self.audit:
                # Count a logical physical tile when any valid row sees it.
                self.phases[r.phase+"_eligible_tiles"] += 16 * sum(
                    (min(offset + j + 128, offset+nq)+63)//64 for j in range(0, nq, 128))
            return self.event(r.phase+"_attention", self.base.dense_block, q, k, v, offset, block_size, scale)
        if self.audit:
            self.phases["eligible_tiles"] += 16 * qt * kt
            self.phases["eligible_pairs"] += 16 * nq * nk
            self.phases["denoise_layer_calls"] += 1
        if self.arm in (DENSE, FA4):
            if self.arm == DENSE:
                def dense():
                    return torch.nn.functional.scaled_dot_product_attention(
                        q, k, v, scale=scale, enable_gqa=True).transpose(1, 2)
            else:
                def dense():
                    return self.base.v27_fa4.dense_plain(q, k, v, scale)
            if self.audit:
                self.phases["kept_tiles"] += 16 * qt * kt
            return self.event("dense_denoise_attention", dense)
        assert nq == 32 and nk == r.block_end and r.block_start % 32 == 0
        assert r.block_start//64 == (r.block_end-1)//64
        age = r.call_in_block - self.calls_at_edit
        key = (layer, nq, nk)
        refresh = key not in r.maps or (age - 1) % 4 == 0
        if refresh:
            if self.arm == ALL:
                keep = torch.ones((16, kt), device=q.device, dtype=torch.bool)
                bad, projected = None, 0
            else:
                keep, bad, projected = self.event("complete_discovery", self.select, q, k, v, layer, scale)
            if self.audit:
                torch._assert_async(keep[:, -1].all(), "mandatory current tile was dropped")
                self.phases["selection_layer_calls"] += int(self.arm != ALL)
                self.phases["discovery_qk_pairs"] += 16*nq*nk if self.arm != ALL else 0
                self.phases["discovery_pv_pairs"] += 16*nq*nk if self.arm in (V2, BOUND) else 0
                self.phases["projected_value_tokens"] += projected
            mismatch = None
            if self.check_support and self.arm in ADAPTIVE:
                self.optimized = False
                try:
                    expected, _, _ = self.event("reference_discovery", self.select, q, k, v, layer, scale)
                finally:
                    self.optimized = True
                mismatch = (keep != expected).sum()
            lists = self.event("support_compaction", self.base.v27_fa4.block_sparse_tensors, keep[None, :, None])
            entry = {"keep": keep, "bad": bad, "held": 0, "lists": lists, "mismatch": mismatch}
            r.maps[key] = entry
            if self.audit:
                self.entries.append(entry)
        else:
            entry = r.maps[key]
            if self.audit:
                entry["held"] += 1
        out = self.event("consumer_refresh" if refresh else "consumer_held",
                         self.base.v27_fa4.sparse_lists, q, k, v, entry["lists"], scale)
        return out

    def finish(self):
        counts = native_counts(self.h)
        if self.rt.call_in_block:
            self.block_calls.append(self.rt.call_in_block)
        assert sum(self.block_calls) == counts["denoising_forwards"]
        assert len(self.block_calls) == counts["canvases"]
        counts.update(self.phases)
        if self.entries:
            torch = self.torch
            masks = torch.cat([e["keep"].flatten() for e in self.entries]).cpu()
            failures = [e["bad"].sum() for e in self.entries if e["bad"] is not None]
            counts["fallback_head_units"] = int(torch.stack(failures).sum()) if failures else 0
            if counts["fallback_head_units"]:
                raise RuntimeError("nonfinite native selector statistics")
            if self.check_support:
                mismatches = [e["mismatch"] for e in self.entries if e["mismatch"] is not None]
                counts["different_reference_support_tiles"] = int(torch.stack(mismatches).sum()) if mismatches else 0
            counts["refresh_layer_calls"] = len(self.entries)
            counts["held_layer_calls"] = sum(e["held"] for e in self.entries)
            counts["kept_tiles"] = 0
            offset = 0
            for e in self.entries:
                size = e["keep"].numel()
                retained = int(masks[offset:offset+size].sum())
                if self.arm == MASS:
                    per_head = masks[offset:offset+size].reshape(16, -1).sum(1)
                    assert bool((per_head == (3 * e["keep"].shape[1] + 9)//10).all())
                counts["kept_tiles"] += retained*(1+e["held"])
                counts["refresh_kept_tiles"] = counts.get("refresh_kept_tiles", 0) + retained
                counts["held_kept_tiles"] = counts.get("held_kept_tiles", 0) + retained*e["held"]
                counts["refresh_eligible_tiles"] = counts.get("refresh_eligible_tiles", 0) + size
                counts["held_eligible_tiles"] = counts.get("held_eligible_tiles", 0) + size*e["held"]
                offset += size
        if self.audit:
            assert counts["denoise_layer_calls"] == 20*counts["denoising_forwards"]
            # Mandatory retention of the terminal tile means all skipped
            # tiles have 64 valid keys, including on a partial final tile.
            counts["kept_pairs"] = counts["eligible_pairs"] - (counts["eligible_tiles"] - counts["kept_tiles"]) * 32 * 64
            if self.entries:
                assert counts["refresh_layer_calls"] + counts["held_layer_calls"] == counts["denoise_layer_calls"]
                assert counts["refresh_eligible_tiles"] + counts["held_eligible_tiles"] == counts["eligible_tiles"]
        return counts, list(self.block_calls)


def build(root, *, stage_kv=True):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    attention, worker, cti = modules("llada22")
    kernels = load_kernels()
    fast = local("llada_value_online")
    harness = worker.ModelHarness(root, "llada22").load()
    adapter = Adapter(harness, attention, cti, fast, kernels, stage_kv=stage_kv)
    return harness, adapter
