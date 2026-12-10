"""Gate 1.14 pre-Stage-2 engine smoke (not a result): load SDAR, decode one HumanEval and one RULER 32K exposed-dev
request with ``native_dense`` / ``allkept_fa4`` / ``geo:2:disc=fast`` and print counts only (no text, no token ids).
Checks that the routes run end to end, that allkept and native_dense agree on tokens, and the first-canvas logit
cosine. Writes nothing under results/ except the queue log line counts."""
import os
import sys

sys.dont_write_bytecode = True


def main():
    from experiments import gate1_14_common as g
    g.configure()
    os.umask(0o077)
    g.checkpoint()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(g.LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    g.bind_caches()
    import torch
    torch.set_grad_enabled(False)
    from experiments import gate1_14_sdar_runtime as rt
    from experiments.gate1_14_policy import make_route
    from experiments.gate1_14_sdar_runner import parity
    model, tok = rt.load_model(str(g.SDAR_DIR))
    he = g.read(g.PRIVATE / "rendered" / "humaneval.json")[:1]
    r32 = g.read(g.PRIVATE / "rendered" / "ruler32k.json")[:1]
    engine = rt.Engine(model, 32768 + 256)
    for name, rows, cap, skip in (("humaneval", he, 96, 0.5), ("ruler32k", r32, 64, 0.95)):
        par = parity(engine, rows, 1, skip)[0]
        print(name, "parity cos_min", round(par["cosine_min"], 6), "argmax", par["argmax_agreement"], flush=True)
        ids = torch.tensor(rows[0]["ids"], device="cuda")
        first = ids.shape[0] // rt.BLOCK
        res = {}
        for arm in ("native_dense", "allkept_fa4", "geo:2:disc=fast"):
            route = make_route(arm, skip, audit=True)
            route.new_request()
            engine.prefill(ids, first * rt.BLOCK)
            out, sec = rt.timed(engine.generate, ids, cap, route, prefilled=True)
            res[arm] = out
            print(name, arm, "T", len(out["tokens"]), "N", out["N"], "C", out["C"], "calls", out["block_calls"],
                  "finished", out["finished"], "sec", round(sec, 2), "acc", route.acc.summary() if hasattr(
                      route, "acc") else {}, flush=True)
        print(name, "allkept==native tokens", res["allkept_fa4"]["tokens"] == res["native_dense"]["tokens"],
              "geo==allkept", res["geo:2:disc=fast"]["tokens"] == res["allkept_fa4"]["tokens"], flush=True)


if __name__ == "__main__":
    main()
