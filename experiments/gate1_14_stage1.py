"""Gate 1.14 Stage 1 (CPU part): model identity pin, architecture audit and the locked native sampler protocol.

``python -m experiments.gate1_14_stage1 [--model-dir DIR] [--repo REPO] [--revision SHA] [--tag sdar]``
    writes ``stage1_model_pin/attempt001/{model_identity,architecture_audit,sampler_protocol}.json`` (public metadata
    only: sizes, hashes, config values; no prompt or generated text).
"""
import argparse
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True

EXPECTED = dict(num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8, head_dim=128, hidden_size=4096,
                intermediate_size=12288, max_position_embeddings=32768, rope_theta=1000000, rope_scaling=None,
                vocab_size=151936, tie_word_embeddings=False, hidden_act="silu", rms_norm_eps=1e-6)


def identity(model_dir, repo, revision):
    from experiments.gate1_14_common import sha
    files = {}
    for p in sorted(Path(model_dir).iterdir()):
        if p.name.startswith(".") or p.is_dir():
            continue
        real = p.resolve()
        files[p.name] = dict(bytes=real.stat().st_size, sha256=sha(real), symlink=p.is_symlink(),
                             storage="secondary_volume" if p.is_symlink() else "results_private")
    weights = {k: v for k, v in files.items() if k.endswith(".safetensors")}
    return dict(repo=repo, revision=revision, files=files, weight_bytes=sum(v["bytes"] for v in weights.values()),
                weight_shards=len(weights),
                storage_note=("Weight shards are SHA-256-verified against the Hub LFS hashes. The root filesystem had "
                              "12 GB free (< 16.4 GB), so the shard bytes sit on the user-owned secondary volume "
                              "that already holds the user's HF cache. They are symlinked into the canonical "
                              "mode-0700 private/models/<model>/ path. Small files are stored in place."),
                canonical_dir="results/gate1_14_model3_sdar_onboard_20261209/private/models/" + Path(model_dir).name)


def architecture(model_dir):
    d = Path(model_dir)
    cfg = json.loads((d / "config.json").read_text())
    gen = json.loads((d / "generation_config.json").read_text())
    tokc = json.loads((d / "tokenizer_config.json").read_text())
    added = json.loads((d / "added_tokens.json").read_text())
    src = (d / "modeling_sdar.py").read_text()
    readme = (d / "README.md").read_text()
    checks = {k: dict(expected=v, found=cfg.get(k), ok=cfg.get(k) == v) for k, v in EXPECTED.items()}
    mask_id = added.get("<MASK>", added.get("<|MASK|>"))
    special = dict(mask_token_id=mask_id, mask_ok=mask_id == 151669, eos_token_id=cfg.get("eos_token_id"),
                   generation_eos_token_ids=gen.get("eos_token_id"),
                   im_end_id=added.get("<|im_end|>"), endoftext_id=added.get("<|endoftext|>"),
                   tokenizer_eos=tokc.get("eos_token"), tokenizer_mask_token_field=tokc.get("mask_token"),
                   bos_token_id=cfg.get("bos_token_id"), add_bos_token=tokc.get("add_bos_token"))
    code = dict(
        q_norm_k_norm=("self.q_norm = SDARRMSNorm(self.head_dim" in src and "self.k_norm = SDARRMSNorm" in src),
        rmsnorm_impl="flash_attn.ops.triton.layer_norm.rms_norm_fn" if "flash_rms_norm(" in src else "torch",
        mlp="SwiGLU gate/up/down" if all(s in src for s in ("gate_proj", "up_proj", "down_proj")) else "?",
        rope="full head_dim rotate_half" if "def rotate_half" in src else "?",
        decode_branch="flash_attn_func(causal=False) when the mask is all True (canvas sees prefix + itself)",
        prefill_branch="F.scaled_dot_product_attention(attn_mask=block-causal bool, enable_gqa=True)",
        store_kv_protocol="past_key_value.update when store_kv else concatenate cached K/V without storing",
        config_attn_implementation=cfg.get("attn_implementation"),
        flex_attention_imported="flex_attention" in src,
        sdpa_supported="_supports_sdpa = True" in src)
    readme_facts = dict(
        greedy_decoding="greedy decoding" in readme,
        example_block_length_4=bool(re.search(r"block_length\s*=\s*4", readme)),
        statement=("README: SDAR inference hyperparameters 'block_length = 4, denoising_steps = 4, greedy "
                   "decoding' for the SDAR-vs-Qwen table; the b32 checkpoint is trained for block length 32."))
    return dict(model="JetLM/SDAR-8B-Chat-b32", architectures=cfg.get("architectures"), config_checks=checks,
                all_config_checks_ok=all(c["ok"] for c in checks.values()), special_tokens=special,
                generation_config={k: gen.get(k) for k in ("do_sample", "temperature", "top_k", "top_p",
                                                           "eos_token_id", "pad_token_id")},
                modeling=code, readme=readme_facts,
                kernel_geometry=dict(q_heads=32, kv_heads=8, gqa_group=4, head_dim=128, canvas_rows=32,
                                     same_as_llada22_mini_kernel_geometry=True, triton_kernel_rewrite=False),
                parity_plan=("Official HF forward (attn_implementation='sdpa', bf16) vs the Gate 1.14 engine and "
                             "the standalone E2E engine: cosine >= 0.999 and argmax >= 0.99 (Stage 4)."))


def protocol():
    from experiments import gate1_14_sdar_runtime as rt
    return dict(
        locked_before_stage2=True, model="JetLM/SDAR-8B-Chat-b32",
        sampler="publisher block_diffusion_generate (SDAR generate.py), greedy",
        block_length=rt.BLOCK, denoising_steps=rt.STEPS, num_transfer_tokens_per_step=rt.transfer_counts()[0],
        remasking_strategy="low_confidence_dynamic", confidence_threshold=rt.THRESHOLD,
        decoding="greedy: x0 = argmax(logits); confidence = full-vocabulary FP32 softmax probability of x0",
        temperature="greedy (README: greedy decoding); publisher top_k/top_p filters off",
        progress_guarantee=("if no masked position exceeds the threshold, the single most confident masked position "
                            "is committed (num_transfer_tokens = 1), so every call commits >= 1 token and a "
                            "canvas takes at most 32 calls (never hangs)"),
        stopping=dict(stop_token_ids=list(rt.STOP_IDS),
                      rule="stop after the canvas whose committed tokens contain a stop id (publisher rule)"),
        mask_token_id=rt.MASK_ID, chat_template="official chat_template.jinja, add_generation_prompt=True, default "
        "thinking setting (no forced think block)", seeded=True, seed=42,
        caps=dict(ruler32k=128, ruler4k="per-row cohort caps (30-128)", humaneval=1024),
        prefill=("floor(P / 32) * 32 prompt tokens with the publisher's block-causal mask; the remainder of the "
                 "prompt is the first canvas's unmasked prefix"),
        commit_forward="one store_kv forward per finished canvas (publisher); not a denoising call",
        accounting=dict(N="denoising forwards (calls)", C="canvases decoded", N_over_C="N / C",
                        T="generated tokens up to and incl. the first stop id"),
        threshold_audit_rule=("official 0.9 is reported first; 0.95 is run only as an explicit labelled audit if "
                              "N/C < 4.0 on RULER 32K and < 5.0 on HumanEval at 0.9"),
        fallback_model="Dream-org/DreamReasoner-8B (only if Stage 2 qualification fails)")


def main():
    from experiments import gate1_14_common as g
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default=str(g.SDAR_DIR))
    ap.add_argument("--repo", default=g.SDAR_REPO)
    ap.add_argument("--revision", default=g.SDAR_REVISION)
    args = ap.parse_args()
    frozen = g.assert_frozen()
    g.S1.mkdir(parents=True, exist_ok=True)
    ident = identity(args.model_dir, args.repo, args.revision)
    ident["frozen_kernels"] = frozen
    g.write(g.S1 / "model_identity.json", ident, exist_ok=True)
    arch = architecture(args.model_dir)
    g.write(g.S1 / "architecture_audit.json", arch, exist_ok=True)
    g.write(g.S1 / "sampler_protocol.json", protocol(), exist_ok=True)
    print(json.dumps(dict(weight_bytes=ident["weight_bytes"], shards=ident["weight_shards"],
                          config_ok=arch["all_config_checks_ok"], special=arch["special_tokens"]), indent=1))


if __name__ == "__main__":
    main()
