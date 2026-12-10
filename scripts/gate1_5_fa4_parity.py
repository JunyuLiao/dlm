"""Numeric FA4 LSE parity for the Gate 1.5 Stage 0 host check."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import torch


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@torch.inference_mode()
def run(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    from experiments.gate0_diffusiongemma_runner import bind_runtime

    binding = bind_runtime(output / "private/fa4_local_fix")
    os.environ.setdefault("V27_FA4_OVERLAY", "/home/exouser/dyh/v31_env_20261005/lib/python3.12/site-packages")
    from experiments.numerical_qk_reuse import v27_fa4
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("Expected an H100 SM90 CUDA device")
    torch.manual_seed(1729)
    cases = [
        dict(model="llada22_mini", d=128, heads=16, kv_heads=4, rows=32, length=4096,
             scale=128 ** -0.5, num_splits=0),
        dict(model="diffusiongemma", d=512, heads=16, kv_heads=2, rows=256, length=4096,
             scale=1.0, num_splits=0),
    ]
    rows = []
    for case in cases:
        q_model = torch.randn((1, case["heads"], case["rows"], case["d"]), device="cuda", dtype=torch.bfloat16)
        k_model = torch.randn((1, case["kv_heads"], case["length"], case["d"]), device="cuda", dtype=torch.bfloat16)
        v_model = torch.randn_like(k_model)
        # RMS-normalized synthetic states keep logits in the model's ordinary
        # numerical range and make BF16 LSE comparison sensitive to the
        # convention rather than extreme-dot saturation.
        q_model = q_model / case["d"]
        k_model = k_model / case["d"]
        q = q_model.transpose(1, 2)
        k = k_model.transpose(1, 2)
        v = v_model.transpose(1, 2)
        # Load and execute the audited wrapper once so FA4's dtype shims and
        # module binding are identical to the repository's normal entry point.
        wrapper_out = v27_fa4.dense_plain(q_model, k_model, v_model, case["scale"])
        torch.cuda.synchronize()
        fa4_out, fa4_lse, _, _ = _flash_attn_fwd(
            q, k, v, softmax_scale=case["scale"], causal=False,
            num_splits=case["num_splits"], pack_gqa=False, _arch=90, return_lse=True,
        )
        torch.cuda.synchronize()
        q_heads = q_model.float()
        kv_index = torch.arange(case["heads"], device="cuda") // (case["heads"] // case["kv_heads"])
        k_heads = k_model.index_select(1, kv_index).float()
        v_heads = v_model.index_select(1, kv_index).float()
        logits = torch.matmul(q_heads, k_heads.transpose(-1, -2)) * case["scale"]
        expected_lse = torch.logsumexp(logits, dim=-1)
        expected_out = torch.matmul(expected_lse.unsqueeze(-1).sub(logits).exp(), v_heads).permute(0, 2, 1, 3)
        lse = fa4_lse
        if lse.shape != expected_lse.shape:
            raise RuntimeError(f"Unexpected FA4 LSE shape {tuple(fa4_lse.shape)} expected {tuple(expected_lse.shape)}")
        lse_err = (lse.float() - expected_lse).abs()
        # Compare output layout against the audited wrapper. The LSE check
        # below is the requested numeric parity against an explicit FP32 ref.
        out_err = (fa4_out.float() - wrapper_out.float()).abs()
        # A second FA4 call probes whether the supplied scale is absorbed.
        raw_lse = torch.logsumexp(torch.matmul(q_heads, k_heads.transpose(-1, -2)), dim=-1)
        probe_scale = float(case["d"] ** 1.5)
        _, probe_lse, _, _ = _flash_attn_fwd(
            q, k, v, softmax_scale=probe_scale, causal=False,
            num_splits=case["num_splits"], pack_gqa=False, _arch=90, return_lse=True,
        )
        probe_expected = torch.logsumexp(torch.matmul(q_heads, k_heads.transpose(-1, -2)) * probe_scale, dim=-1)
        probe_err = (probe_lse.float() - probe_expected).abs()
        rows.append({
            **case,
            "fa4_lse_shape": list(fa4_lse.shape),
            "lse_max_abs_err_ln_scaled": float(lse_err.max()),
            "lse_p99_abs_err_ln_scaled": float(torch.quantile(lse_err.flatten(), .99)),
            "out_max_abs_err": float(out_err.max()),
            "raw_scale_change_max": float((expected_lse - raw_lse).abs().max()),
            "probe_scale": probe_scale,
            "probe_lse_max_abs_err": float(probe_err.max()),
            "probe_scaled_vs_raw_max": float((probe_expected - raw_lse).abs().max()),
            "lse_convention": "natural_log_forward",
            "softmax_scale_absorbed": bool(float(probe_err.max()) < 1e-3 and (probe_expected - raw_lse).abs().max() > 1e-2),
            "status": "passed" if float(lse_err.max()) < 1e-3 else "failed",
        })
        del q, k, v, q_model, k_model, v_model, wrapper_out, q_heads, k_heads, v_heads, logits, expected_lse, expected_out, fa4_out, fa4_lse, probe_lse, probe_expected
        torch.cuda.empty_cache()
    with (output / "fa4_lse_parity.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "receipt.json").write_text(json.dumps({
        "status": "complete", "device": torch.cuda.get_device_name(),
        "binding": binding, "rows": rows, "source_sha256": sha(Path(__file__)),
        "timed_cuda_captures": 0, "timed_cuda_compiles": 0,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output.resolve())
