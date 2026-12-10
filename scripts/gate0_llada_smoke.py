"""Small sanitized native LLaDA2.2 control smoke for Gate 0A."""
import argparse, hashlib, json, time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(); p.add_argument("--base", type=Path); p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path); p.add_argument("--cap", type=int, default=64)
    a = p.parse_args()
    import torch
    from experiments.numerical_qk_reuse.multi_model_runtime import ModelHarness
    rows = json.loads(a.data.read_text())
    row = rows[0]
    prompt = row.get("prompt") or row.get("text") or row.get("question")
    if not isinstance(prompt, str):
        raise ValueError("input row has no text field")
    harness = ModelHarness(a.base.resolve(), "llada22", arm="dense_native").load(install=False)
    start = time.perf_counter()
    result = harness.generate(prompt, a.cap, 42)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    output = {"status": "complete", "model": "llada22", "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
              "prompt_tokens": result["prompt_tokens"], "output_tokens": len(result["tokens"]),
              "finished": result["finished"], "wall_seconds": elapsed, "counts": result["counts"],
              "cuda_available": bool(torch.cuda.is_available()), "device": torch.cuda.get_device_name(0),
              "raw_generation_published": False}
    a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
