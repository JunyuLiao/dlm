"""Fresh native-GW-45K operator controls for Gate 1.5 Filter 2."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import torch


@torch.inference_mode()
def run(output: Path):
    output.mkdir(parents=True, exist_ok=False)
    from experiments.gate0_diffusiongemma_runner import bind_runtime
    bind_runtime(output / "private/fa4_local_fix")
    from scripts.gate0_full_layer_microbench import GEOMETRIES, _load_fa4, _tensors
    from scripts.gate1_selfref_microbench import measure, paged_operations

    fa4 = _load_fa4()
    geometry = GEOMETRIES["diffusiongemma"]
    rows = []
    for length, budget in ((46080, 64), (131072, 102)):
        q, k, v = _tensors(geometry, length, "cuda")
        dense_us = measure(lambda: fa4.dense(q, k, v, 1.0))
        rows.append(dict(model="diffusiongemma", length=length, arm="dense_fa4",
                         optional_B=budget, r4_total_us=dense_us, component="complete_call",
                         timed_captures=0, timed_compiles=0, status="measured"))
        for arm, arm_budget in (("exact_mass_b", budget), ("exact_mass_2b", min(2 * budget, length // 64 - 4))):
            # The operation factory's mass selector is exact QK mass with the
            # arm's requested quota.
            selector, consumer, splits = paged_operations(q, k, v, arm_budget, range(0, 4))
            mask = selector("mass_2b", True)
            refresh_us = measure(lambda s=selector, c=consumer: c(s("mass_2b", False))())
            held_us = measure(consumer(mask))
            rows.append(dict(model="diffusiongemma", length=length, arm=arm,
                             optional_B=arm_budget, r4_total_us=round(refresh_us + 3 * held_us, 3),
                             refresh_us=refresh_us, held_us=held_us, native_splits=splits,
                             timed_captures=0, timed_compiles=0, status="measured"))
        del q, k, v
        torch.cuda.empty_cache()
    with (output / "gw45k_control_operator.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)
    (output / "receipt.json").write_text(json.dumps({
        "status": "complete", "device": torch.cuda.get_device_name(), "rows": len(rows),
        "geometry": "DiffusionGemma D512 Q256 H16 HKV2 L46080/B64 and L131072/B102",
        "timed_captures": 0, "timed_compiles": 0,
    }, indent=2) + "\n")


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]).resolve())
