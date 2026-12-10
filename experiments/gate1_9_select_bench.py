"""Gate 1.9 selector micro-benchmark: R1 / Exact Mass selection with the one-program ranking kernel
(``fast=False``) vs the parallel normalise / rank + sort tail (``fast=True``, sort or binary-search commit), and
the Gate 1.8 fused fixed-count selector, on exact-discovery log masses of LLaDA states (CUDA graphs, interleaved
rounds, ``Gate`` asserts 0 timed captures / compiles). Writes ``select_bench.json``.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
STATES = {"4k": (4064, 0.9805), "32k": (32736, 0.95), "128k": (131040, 0.95)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--states", nargs="+", default=["4k:1", "32k:1,8", "128k:1,8"])
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    from experiments import gate1_9_common as c
    from experiments import gate1_9_kernels as k9
    os.umask(0o077)
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE))
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    c.bind_caches()
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments.gate1_8_latency import Llada, graph_rounds, med, free
    from scripts.llada_value_compile_gate import Gate
    disc_table = tuple(json.loads(Path(c.G18_DISC_CONFIG).read_text())["llada_discovery"])
    out = {}
    with torch.inference_mode(), Gate() as gate:
        for spec in args.states:
            name, batches = spec.split(":")
            length, skip = STATES[name]
            for batch in map(int, batches.split(",")):
                G = Llada(length, batch)
                T, U = G.tiles, G.units
                m0 = T - 1
                must = range(m0, T)
                B = max(1, math.ceil((1 - skip) * m0))
                cap = min(m0, max(3, 2 * B))
                cfg = k8.discovery_launch(disc_table, T * batch)
                lm = k8.llada_gqa_exact_discovery(G.q, G.k, G.scale, out=G.lm, **cfg)
                wss = {key: k9.ResidualWorkspace(U, T, 32, cap, T, "cuda") for key in
                       ("slow", "fast_sort", "fast_bs", "slow_em", "fast_em")}
                kw = dict(tiles=T, mandatory_tiles=must, batch=batch, q=G.q, k=G.k, scale=G.scale)
                ops = {
                    "r1bos_slow": lambda: k9.residual_select(lm, must, cap, 16 * B, bos=True, workspace=wss["slow"],
                                                             **kw),
                    "r1bos_fast_sort": lambda: k9.residual_select(lm, must, cap, 16 * B, bos=True, fast=True,
                                                                  commit_sort=True, workspace=wss["fast_sort"], **kw),
                    "r1bos_fast_bsearch": lambda: k9.residual_select(lm, must, cap, 16 * B, bos=True, fast=True,
                                                                     commit_sort=False, workspace=wss["fast_bs"],
                                                                     **kw),
                    "em_slow": lambda: k9.residual_select(lm, must, B, 0, fixed=B, workspace=wss["slow_em"], **kw),
                    "em_fast": lambda: k9.residual_select(lm, must, B, 0, fixed=B, fast=True,
                                                          workspace=wss["fast_em"], **kw),
                }
                sw = k8.SelectWorkspace(lm, B)
                ops["em_fused_g18"] = lambda: k8.select_fused(lm, must, 0., B, fixed=B, workspace=sw)
                ref = ops["r1bos_slow"]().clone()
                agree = {key: int((ops[key]() != ref).sum()) for key in ("r1bos_fast_sort", "r1bos_fast_bsearch")}
                samples, untimed = graph_rounds(ops, args.rounds, args.repeats, gate)
                out[f"{name}_b{batch}"] = dict(length=length, batch=batch, tiles=T, budget=B, cap=cap,
                                               us={key: med(v) for key, v in samples.items()},
                                               keep_mismatch_vs_slow=agree, untimed=untimed)
                print(name, batch, {key: round(med(v), 1) for key, v in samples.items()}, agree, flush=True)
                del G, ops, wss
                free()
    args.output.mkdir(parents=True, exist_ok=True)
    c.write(args.output / "select_bench.json", dict(states=out, gate_final=gate.snapshot(), timed_captures=0,
                                                    timed_compiles=0, method=__doc__.strip().splitlines()[0],
                                                    source_sha256={p: c.sha(Path(p)) for p in (
                                                        "experiments/gate1_9_kernels.py",
                                                        "experiments/gate1_9_select_bench.py")}))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
