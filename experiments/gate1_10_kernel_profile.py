"""Gate 1.10 Stage 1 per-kernel attribution of the refresh chain (FP8 Q_probe discovery, floored-R1 select,
FoldLists pack) on random LLaDA geometries: torch.profiler CUDA kernel times, median over replays of a captured
CUDA graph (no Python in the timed region)."""
import json
import math
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def main():
    out = Path(sys.argv[1]).resolve()
    from experiments import gate1_10_common as c
    os.umask(0o077)
    c.checkpoint()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE))
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    c.bind_caches()
    import torch
    from collections import defaultdict
    from torch.profiler import ProfilerActivity, profile
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_10_kernels as k10
    from experiments.gate1_8_latency import Llada
    table = tuple(json.loads(Path(c.G18_DISC_CONFIG).read_text())["llada_discovery"])
    rows = []
    with torch.inference_mode():
        for length, batch, B in ((4096, 1, 2), (32768, 1, 26), (32768, 4, 26), (32768, 8, 26), (131072, 1, 102),
                                 (131072, 8, 102)):
            G = Llada(length, batch)
            T, U, KV, scale = G.tiles, G.units, G.kv, G.scale
            m0 = T - 1
            must = range(m0, T)
            cap, floor = min(m0, max(3, 2 * B)), B // 4
            f8 = k10.FP8Keys(KV, length + 64, 128, "cuda").extend(G.k, 64 * m0)
            idx = k10.probe_index(32, 8)
            qsel = G.q[:, idx[0]::idx[1] - idx[0]]
            works = {m: k10.QProbeWork(KV, 4, idx, 1, 8, T, 128, "cuda") for m in ("lse", "amax")}
            fw = k10.FloorWorkspace(U, T, 8, cap, T, "cuda")
            fl = k8.FoldLists(1, U, T, 2, "cuda")
            cfg = k8.discovery_launch(table, T * batch)
            ops = {}
            for mode in ("lse", "amax"):
                ops[f"disc_fp8_{mode}"] = lambda mode=mode: k10.fp8_qprobe_discovery(
                    G.q, G.k, f8.buf, f8.chan, scale, m0, length, work=works[mode], group=4, mode=mode)
            ops["disc_exact"] = lambda: k8.llada_gqa_exact_discovery(G.q, G.k, scale, out=G.lm, **cfg)
            lm8 = ops["disc_fp8_lse"]().clone()
            ops["select"] = lambda: k10.select_floored_r1(lm8, must, cap, U * B, floor=floor, tiles=T,
                                                          mandatory_tiles=must, batch=batch, bos=True, q=qsel,
                                                          k=G.k, scale=scale, workspace=fw)
            keep = ops["select"]().clone()
            ops["pack"] = lambda: fl.pack(keep).full_block_cnt
            for name, op in ops.items():
                for _ in range(3):
                    op()
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    op()
                for _ in range(5):
                    g.replay()
                torch.cuda.synchronize()
                reps = 50
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    for _ in range(reps):
                        g.replay()
                    torch.cuda.synchronize()
                per = defaultdict(float)
                for e in prof.events():
                    if e.device_type.name == "CUDA":
                        per[e.name.split("(")[0][:60]] += e.device_time / reps if hasattr(e, "device_time") else e.cuda_time / reps
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(200):
                    g.replay()
                end.record()
                torch.cuda.synchronize()
                wall = start.elapsed_time(end) * 1000 / 200
                for kname, us in sorted(per.items(), key=lambda x: -x[1]):
                    rows.append(dict(length=length, batch=batch, budget=B, op=name, kernel=kname, us=round(us, 2)))
                rows.append(dict(length=length, batch=batch, budget=B, op=name, kernel="__graph_replay_wall__",
                                 us=round(wall, 2)))
                print(length, batch, name, round(wall, 1), {k: round(v, 1) for k, v in per.items()}, flush=True)
                del g
            del G, f8, works, fw, fl
            torch.cuda.empty_cache()
    out.mkdir(parents=True, exist_ok=True)
    import csv
    with (out / "kernel_attribution.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    c.write(out / "receipt.json", dict(status="complete", method=__doc__.splitlines()[0], torch=torch.__version__,
                                       device=torch.cuda.get_device_name(), files={"kernel_attribution.csv": c.sha(
                                           out / "kernel_attribution.csv")},
                                       source_sha256={p: c.sha(REPO / p) for p in (
                                           "experiments/gate1_10_kernel_profile.py",
                                           "experiments/gate1_10_kernels.py")}))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
