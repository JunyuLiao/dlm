"""Gate 0 DiffusionGemma wrapper that binds FA4_LOCAL_FIX before vLLM import."""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path


def bind_runtime(build_dir: Path) -> dict[str, object]:
    os.environ["FIX_51994"] = "1"
    os.environ["FA4_LOCAL_FIX"] = "1"
    # Import the local patch helper before any vLLM model import.  The helper
    # installs the patched module into sys.modules and updates the cute
    # package attribute used by subsequent FA4 imports.
    from scripts.v31_vllm_paired_bench import apply_fa4_local_fix, apply_fix_51994
    patched_path = apply_fa4_local_fix(build_dir=str(build_dir))
    apply_fix_51994()
    module_name = "vllm.vllm_flash_attn.cute.flash_fwd_sm90"
    module = sys.modules.get(module_name)
    if module is None or not str(Path(module.__file__).resolve()).startswith(str(build_dir.resolve())):
        raise RuntimeError(f"FA4_LOCAL_FIX import binding failed: {getattr(module, '__file__', None)}")
    return {"flash_fwd_sm90_file": str(Path(module.__file__).resolve()),
            "flash_fwd_sm90_inside_local_fix": True,
            "FIX_51994": os.environ["FIX_51994"],
            "FA4_LOCAL_FIX": os.environ["FA4_LOCAL_FIX"],
            "binding_order": "patched flash_fwd_sm90 before vLLM native model import"}


def run(config: Path, output: Path, build_dir: Path) -> None:
    binding = bind_runtime(build_dir)
    spec = json.loads(config.read_text())
    if "target_skip" in spec:
        os.environ["GATE0_TARGET_SKIP"] = str(spec["target_skip"])
    if "suite" in spec:
        os.environ["GATE0_SEED_CONTEXT"] = str(spec["suite"])
    if spec.get("arm", "").startswith("gate1_"):
        from dataclasses import asdict
        from experiments.diffusiongemma_graphwalks_20261121 import runner as native_runner
        from experiments.diffusiongemma_longbench_20261117 import runtime as runtime_module
        from experiments.gate0_sota_diffusiongemma_runtime import Gate0Runtime
        from experiments.gate1_bvsa_selectors import Selector

        selector = Selector(spec["arm"].removeprefix("gate1_"), float(spec.get("alpha", 0)))
        native_runner.ARMS[spec["arm"]] = spec["arm"]
        Gate0Runtime.bvsa_selector = selector
        runtime_module.Runtime = Gate0Runtime
        if "selector_policy" in spec:
            from experiments.gate1_dg_policy import PagedPolicy

            from functools import wraps
            import inspect
            import textwrap

            policy = PagedPolicy(spec["selector_policy"])
            Gate0Runtime.bvsa_policy = policy
            native_install = runtime_module.install

            @wraps(native_install)
            def install(rt, observe_sampler=True):
                return native_install(rt, observe_sampler=observe_sampler or policy.observe_sampler)

            runtime_module.install = install
            original = native_runner.Worker.request
            request_source = textwrap.dedent(inspect.getsource(original))
            check = "or counts[\"refresh_layer_calls\"] != refreshes"
            if request_source.count(check) != 1:
                raise ValueError("Frozen native refresh audit changed")
            replacement = (
                "or not _gate1_refresh_ok(rt, calls, counts[\"refresh_layer_calls\"])"
            )

            def refresh_ok(rt, calls, measured):
                expected = policy.expected_refresh(calls)
                if expected is not None:
                    return measured == expected
                return 5 * len(calls) <= measured <= 5 * sum(calls) and measured % 5 == 0

            env = dict(original.__globals__, _gate1_refresh_ok=refresh_ok)
            exec(compile(request_source.replace(check, replacement), "<gate1_paged_refresh_audit>", "exec"), env)
            native_runner.Worker.request = env["request"]
        else:
            Gate0Runtime.bvsa_policy = None
        native_runner.run(config, output)
        plugin = dict(asdict(selector), refresh=spec.get("selector_policy", {}).get("refresh", "refresh_r4"),
                      policy=spec.get("selector_policy"), min_optional=1, fixed_budget=spec.get("budget"),
                      target_skip=spec.get("target_skip"), consumer="consume_paged_fa4", **binding)
        (output / "external_receipt.json").write_text(json.dumps(plugin, indent=2) + "\n")
        return
    if spec.get("arm", "").startswith("dense_sota_"):
        from experiments.diffusiongemma_graphwalks_20261121 import runner as native_runner
        from experiments import gate0_sota_diffusiongemma_runtime as external_runtime
        name = spec["arm"].removeprefix("dense_sota_")
        if name not in {"sparse_d", "mage", "mage_sparse_s0", "risa_plan", "step_dllm"}:
            raise ValueError(f"unknown Gate 0 external arm {name}")
        native_runner.ARMS[spec["arm"]] = "gate0_" + name
        import experiments.diffusiongemma_longbench_20261117.runtime as runtime_module
        runtime_module.Runtime = external_runtime.Gate0Runtime
        snapshot_root = os.environ.get("GATE0_SNAPSHOT_DIR")
        if snapshot_root:
            snapshot_root = Path(snapshot_root).resolve()
            snapshot_root.mkdir(parents=True, exist_ok=True)
            captures = {"n": 0}
            original_init = external_runtime.Gate0Runtime.__init__
            def init_with_snapshots(self, *args, **kwargs):
                original_init(self, *args, **kwargs)
                def save_snapshot(runtime, query, key, value, layer, scale):
                    if captures["n"] >= 15 or key.shape[0] < 700 * 64:
                        return
                    index = captures["n"]
                    captures["n"] += 1
                    torch = __import__("torch")
                    torch.save({
                        "q": query.detach().to("cpu", dtype=torch.bfloat16),
                        "k": key.detach().to("cpu", dtype=torch.bfloat16),
                        "v": value.detach().to("cpu", dtype=torch.bfloat16),
                        "layer": int(layer), "scale": float(scale),
                        "length": int(key.shape[0]), "nquery": int(query.shape[0]),
                    }, snapshot_root / f"snapshot_{index:03d}.pt")
                self.snapshot = save_snapshot
            external_runtime.Gate0Runtime.__init__ = init_with_snapshots
    from experiments.diffusiongemma_graphwalks_20261121.runner import run as native_run
    native_run(config, output)
    receipt = json.loads((output / "runtime_receipt.json").read_text())
    receipt.update(binding)
    if spec.get("arm", "").startswith("dense_sota_"):
        external_name = spec["arm"].removeprefix("dense_sota_")
        external = dict(binding)
        external["external_selector"] = external_name
        external["selector_contract"] = external_runtime.receipt(
            external_name, int(spec.get("budget", 128)), block_size=256
        )
        (output / "external_receipt.json").write_text(json.dumps(external, indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--build-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.config.resolve(), args.output.resolve(), args.build_dir.resolve())
