"""Gate 1.9 Stage 1A: real exposed (Q, K) snapshots for the sub-linear discovery screen.

LLaDA2.2-mini (RULER4K 97 / RULER32K 95): the Gate 1.8 frozen-winner route
(``wave:frozen:2:rc2=full``, v2 kernels, read-only import of
``gate1_8_llada_runner``) runs the native sampler in screen mode; at canvas
calls 1, 2 and 5 of the first ``--canvases`` canvases of each request, for the
layers in ``--layers``, the hook stores

* ``q``: the GLOBAL-layer query ``[16, 32, 128]`` (BF16), and
* ``k``: the KV-cache keys, delta-coded per layer: the committed prefix
  ``K[:, lo:64*m0]`` that is new since the previous stored canvas, plus the
  mandatory (current-block) region ``K[:, 64*m0:L]`` of every call.

Values are not stored: the Stage 1 recall screen depends only on Q and K
(exact log-masses are recomputed from them), and Q/K/V-valued latency uses
random tensors of the recorded geometry. Snapshots go to ``0700`` ``private/``
directories, are never committed, and are deleted after Stage 1 (their
SHA-256 hashes are kept in the Stage 1 receipt).
"""
import argparse
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True

LLADA_4K_PICK = (("niah_single_3", 3), ("niah_multikey_2", 2), ("niah_multikey_3", 3), ("niah_single_1", 1),
                 ("cwe", 2), ("vt", 2), ("fwe", 2), ("qa_1", 1))
LLADA_32K_PICK = (("niah_single_3", 2), ("niah_multikey_2", 1), ("niah_multikey_3", 2), ("cwe", 1), ("vt", 2),
                  ("fwe", 1), ("qa_1", 1))
CALLS = (1, 2, 5)


def pick(rows, plan):
    chosen = []
    for task, n in plan:
        chosen += [r for r in rows if r["task"] == task][:n]
    return chosen


def llada(args):
    from experiments import gate1_9_common as c
    from experiments import gate1_8_llada_runner as r8
    import torch

    r8.STUDY, r8.LEASE, r8.WORKER_CUTOFF_HOURS = c.STUDY, c.LEASE, c.WORKER_CUTOFF_HOURS
    table = sorted(c.read(c.G18_DISC_CONFIG)["llada_discovery"], key=lambda e: e["max_tiles"])
    r8.KERNELS.update(name="v2", fused=True, disc=tuple(table), disc_config_sha256=c.sha(c.G18_DISC_CONFIG))
    plan = LLADA_4K_PICK if args.panel == "ruler4k" else LLADA_32K_PICK
    original_rows = r8.ruler_rows

    def rows_subset(panel):
        rows, gold, capacity, input_sha, expected = original_rows(panel)
        assert len(rows) == expected
        chosen = pick(rows, plan)
        return chosen, gold, capacity, input_sha, len(chosen)
    r8.ruler_rows = rows_subset
    layers, canvases = set(args.layers), args.canvases

    class SnapRoute(r8.Route):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            policy = self.policy
            state = self.snap = dict(canvas=0, lo={})
            reset, new = policy.reset_request, policy.new_canvas

            def reset_request():
                reset()
                state.update(canvas=0, lo={})

            def new_canvas():
                new()
                state["canvas"] += 1
            policy.reset_request, policy.new_canvas = reset_request, new_canvas

        def route(self, q, k, v, layer, scale, instrument):
            st, call = self.snap, self.rt.call_in_block
            if instrument and layer in layers and 1 <= st["canvas"] <= canvases and call in CALLS:
                length = k.shape[2]
                m0 = self.rt.block_start // 64
                lo = st["lo"].get(layer, 0)
                record = dict(kind="snapshot", layer=layer, canvas=st["canvas"], call=call, length=length, m0=m0,
                              block_start=self.rt.block_start, q=q[0].detach().to("cpu", copy=True),
                              k_tail=k[0, :, 64 * m0:].detach().to("cpu", copy=True), k_lo=lo,
                              k_new=k[0, :, lo:64 * m0].detach().to("cpu", copy=True) if lo < 64 * m0 else None)
                st["lo"][layer] = max(lo, 64 * m0)
                self.policy.masks.append(record)
            return super().route(q, k, v, layer, scale, instrument)
    r8.Route = SnapRoute
    args.arms = ["wave:frozen:2:rc2=full"]
    args.mode, args.limit, args.record_masks, args.diagnose, args.eps_file = "screen", 0, 0, False, None
    args.stop_hours = c.WORKER_CUTOFF_HOURS
    os.umask(0o077)
    args.output = args.output.resolve()
    c.checkpoint()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    c.bind_caches()
    import experiments.gate1_5b_jdtc_kernels  # noqa: F401
    import experiments.gate1_8_kernels  # noqa: F401
    import experiments.gate1_8_policy  # noqa: F401
    import experiments.gate1_bvsa_selectors  # noqa: F401
    import experiments.numerical_qk_reuse.v27_fa4  # noqa: F401
    torch.set_grad_enabled(False)
    r8.ruler(args)


def dg(args):
    """DiffusionGemma GW-45K B = 64 snapshots through the Gate 1.8 DG worker (read-only import).

    Per GLOBAL layer, canvas calls 1, 2, 5 of the first ``--canvases`` canvases:
    ``q`` = query ``[n, 16, 512]`` and delta-coded keys ``[L', 2, 512]`` gathered
    from the paged cache (prefix new since the previous stored canvas, plus the
    mandatory canvas region of every call).
    """
    from experiments import gate1_9_common as c
    from experiments import gate1_8_dg_runner as r8dg
    import torch

    r8dg.STUDY, r8dg.LEASE, r8dg.WORKER_CUTOFF_HOURS = c.STUDY, c.LEASE, c.WORKER_CUTOFF_HOURS
    original_install = r8dg.install_runtime
    canvases = args.canvases

    def install_runtime(skip, gqa):
        runner = original_install(skip, gqa)
        from experiments.diffusiongemma_longbench_20261117 import runtime
        base = runtime.Runtime

        class SnapRuntime(base):
            def reset(self, prompt_length):
                self.snap_lo = {}
                super().reset(prompt_length)

            def attention(self, impl, layer, query, key, value, cache, md, output, *a, **kw):
                import re
                index = int(re.search(r"layers\.(\d+)\.", layer.layer_name).group(1))
                if (self.phase == "denoise" and index in runtime.GLOBAL and self.audit and self.policy is not None
                        and 1 <= self.canvas <= canvases and self.call in CALLS):
                    n, length = md.num_actual_tokens, self.length
                    table = md.block_table[0]
                    pages = cache.transpose(1, 2)
                    page = pages.shape[1]
                    used = (length + page - 1) // page
                    keys = pages[table[:used].long(), :, :, :512].reshape(-1, pages.shape[2], 512)[:length]
                    m0 = self.current_start // 64
                    lo = self.snap_lo.get(index, 0)
                    self.policy.masks.append(dict(
                        kind="snapshot", layer=index, canvas=self.canvas, call=self.call, length=length, m0=m0,
                        current_start=self.current_start, current_end=self.current_end,
                        q=query[:n].detach().to("cpu", copy=True), k_lo=lo,
                        k_tail=keys[64 * m0:].detach().to("cpu", copy=True),
                        k_new=keys[lo:64 * m0].detach().to("cpu", copy=True) if lo < 64 * m0 else None))
                    self.snap_lo[index] = max(lo, 64 * m0)
                return super().attention(impl, layer, query, key, value, cache, md, output, *a, **kw)
        runtime.Runtime = SnapRuntime
        return runner
    r8dg.install_runtime = install_runtime
    sys.argv = [sys.argv[0], "graphwalks45k", "64", str(args.output), "--arms", "wave:frozen:2:rc2=full",
                "--kernels", "v2", "--limit", str(args.limit), "--mode", "screen"]
    torch.set_grad_enabled(False)
    r8dg.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("ruler4k", "ruler32k", "dg_gw45k"))
    parser.add_argument("target", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, default=[0, 5, 10, 15, 19])
    parser.add_argument("--canvases", type=int, default=2)
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if args.panel == "dg_gw45k":
        dg(args)
    else:
        llada(args)


if __name__ == "__main__":
    main()
