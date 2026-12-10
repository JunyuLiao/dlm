"""Gate 1.8 Stage 1 kernel tuning: LLaDA exact discovery launch space and fused vs legacy selection.

Host GPU only (``gpu_reservation.py exec``). For each state (length, batch) on
random BF16 tensors of the LLaDA geometry (16 query / 4 KV heads per request,
32 rows, D = 128; batched requests flattened into heads):

* exact discovery ``llada_gqa_exact_discovery`` over tiles-per-iteration
  ``tpi`` in {1, 2, 4}, tiles-per-program ``tpp``, warps and pipeline stages;
* Wave selection: legacy ``wave_select_v2`` vs ``select_fused`` (bit identical,
  unit-tested) at the frozen cap, and Exact Mass: the Gate 1 ``Selector`` vs
  ``select_fused(fixed=B)``.

Each op is a CUDA graph timed in randomized interleaved rounds (``gate1_7_latency.time_graphs``)
with the compile/capture Gate; medians are reported. Outputs ``tune.csv`` and ``tune.json``
(per state: best discovery configuration, selection medians).
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

REPO = Path(__file__).resolve().parents[1]
STATES = {"4k": (3968, 1, 1), "32k": (33856, 1, 26), "128k": (131072, 1, 102),
          "32k_b8": (33856, 8, 26), "128k_b4": (131072, 4, 102)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--states", nargs="+", default=list(STATES))
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--multi", action="store_true", help="include tpi 2/4 multi-tile discovery")
    parser.add_argument("--exp2", action="store_true", help="include the exp2 discovery kernel")
    args = parser.parse_args()
    import torch
    from experiments import gate1_7_dllm_kernels as g7
    from experiments import gate1_8_kernels as k8
    from experiments.gate1_7_latency import time_graphs
    from experiments.gate1_bvsa_selectors import Selector
    from scripts.llada_value_compile_gate import Gate

    args.output.mkdir(parents=True, exist_ok=False)
    assert torch.cuda.get_device_capability() == (9, 0)
    rows, summary = [], {}
    with torch.inference_mode(), Gate() as gate:
        for label in args.states:
            length, batch, B = STATES[label]
            started = time.time()
            gen = torch.Generator(device="cuda").manual_seed(1729)
            units, kv, tiles = 16 * batch, 4 * batch, math.ceil(length / 64)
            q = torch.randn(units, 32, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
            k = torch.randn(kv, length, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
            scale = 128 ** -.5
            ops, configs = {}, {}
            tpis = (1, 2, 4) if args.multi else (1,)
            for fast in ((False, True) if args.exp2 else (False,)):
                for tpi in tpis:
                    for tpp in (1, 2, 4, 8, 16, 32):
                        if tpp % tpi or (fast and tpi != 1):
                            continue
                        for warps in (4, 8):
                            for stages in (2, 3, 4):
                                name = f"disc_{'x' if fast else 'p'}_i{tpi}_p{tpp}_w{warps}_s{stages}"
                                out = torch.empty((units, tiles, 32), device="cuda")
                                configs[name] = dict(tpi=tpi, tpp=tpp, warps=warps, stages=stages, fast=fast)
                                ops[name] = (lambda out=out, c=configs[name]: k8.llada_gqa_exact_discovery(
                                    q, k, scale, out=out, tpp=c["tpp"], tpi=c["tpi"], warps=c["warps"],
                                    stages=c["stages"], fast=c["fast"]))
            lm = k8.llada_gqa_exact_discovery(q, k, scale)
            must = range(tiles - 1, tiles)
            cap = min(tiles - 1, max(3, math.ceil(2 * B)))
            eps = 0.125
            ww = g7.WaveWorkspaceV2.allocate(lm, cap)
            ops["select_wave_legacy"] = lambda: g7.wave_select_v2(lm, must, eps, cap, workspace=ww)
            for warps in (4, 8):
                sw = k8.SelectWorkspace(lm, cap)
                ops[f"select_wave_fused_w{warps}"] = (lambda sw=sw, w=warps: k8.select_fused(
                    lm, must, eps, cap, workspace=sw, warps=w))
            selector = Selector("exact_mass_b")
            for b in sorted({B, min(tiles - 1, 2 * B)}):
                ops[f"select_em{b}_legacy"] = (lambda b=b: selector.select(lm, must, b))
                swe = k8.SelectWorkspace(lm, b)
                ops[f"select_em{b}_fused"] = (lambda b=b, swe=swe: k8.select_fused(lm, must, 0., b, fixed=b,
                                                                                   workspace=swe))
            # identity on this state's real discovery output
            legacy_keep = g7.wave_select_v2(lm, must, eps, cap, workspace=ww).clone()
            fused_keep = k8.select_fused(lm, must, eps, cap, workspace=k8.SelectWorkspace(lm, cap)).clone()
            samples, graphs, untimed = time_graphs(ops, args.rounds, args.repeats, gate)
            del graphs
            med = {key: sorted(v)[len(v) // 2] for key, v in samples.items()}
            for key, v in med.items():
                rows.append(dict(state=label, length=length, batch=batch, op=key, us=v))
            disc = {key: v for key, v in med.items() if key.startswith("disc_")}
            best = min(disc, key=disc.get)
            best_i1 = min((key for key in disc if configs[key]["tpi"] == 1 and not configs[key]["fast"]),
                          key=disc.get)
            fast_keys = [key for key in disc if configs[key]["fast"]]
            best_fast = min(fast_keys, key=disc.get) if fast_keys else None
            summary[label] = dict(
                length=length, batch=batch, tiles=tiles, budget=B, cap=cap,
                disc_best=dict(configs[best], us=disc[best]),
                disc_best_tpi1=dict(configs[best_i1], us=disc[best_i1]),
                disc_best_precise=dict(configs[best_i1], us=disc[best_i1]),
                disc_best_exp2=dict(configs[best_fast], us=disc[best_fast]) if best_fast else None,
                disc_stage1_default_us=med.get("disc_p_i1_p4_w4_s2"),
                select={key: v for key, v in med.items() if key.startswith("select_")},
                fused_equals_legacy_on_discovery_output=bool(torch.equal(legacy_keep, fused_keep)),
                untimed=untimed, seconds=time.time() - started)
            print(label, "disc best", summary[label]["disc_best"], "precise best", summary[label]["disc_best_precise"],
                  "exp2 best", summary[label]["disc_best_exp2"],
                  "select", {key: round(v, 1) for key, v in summary[label]["select"].items()},
                  "identical", summary[label]["fused_equals_legacy_on_discovery_output"], flush=True)
            del ops, q, k, lm
            torch.cuda.empty_cache()
        final = gate.snapshot()
    with (args.output / "tune.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["state", "length", "batch", "op", "us"])
        w.writeheader()
        w.writerows(rows)
    (args.output / "tune.json").write_text(json.dumps(dict(
        states=summary, gate_final=final, rounds=args.rounds, repeats=args.repeats,
        device=torch.cuda.get_device_name(), torch=torch.__version__,
        source_sha256={str(p.relative_to(REPO)): sha(p) for p in (
            Path(__file__), REPO / "experiments/gate1_8_kernels.py", REPO / "experiments/gate1_7_dllm_kernels.py",
            REPO / "experiments/gate1_7_latency.py")},
        method="CUDA graph per op, randomized interleaved rounds, medians; random BF16 tensors"),
        indent=2, sort_keys=True, default=str) + "\n")


if __name__ == "__main__":
    os.umask(0o077)
    main()
