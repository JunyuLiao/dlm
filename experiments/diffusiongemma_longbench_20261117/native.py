"""128K native runtime; shared persistent mask fix and native phase observer."""
from experiments.diffusiongemma_fresh_20261113.native import STATE, install

MODEL='/home/exouser/.cache/huggingface/hub/models--google--diffusiongemma-26B-A4B-it/snapshots/f7f5b7f5fa82ffc52addd066915886d497f5517b'


def build(mode='PIECEWISE'):
    from vllm import LLM
    return LLM(model=MODEL,tokenizer=MODEL,dtype='bfloat16',max_model_len=131072,max_num_seqs=1,
        max_num_batched_tokens=2048,gpu_memory_utilization=.90,kv_cache_memory_bytes=6*1024**3,
        enable_prefix_caching=False,enforce_eager=False,
        compilation_config={'mode':3,'cudagraph_mode':mode,'cudagraph_capture_sizes':[256],
                            'backend':'eager','custom_ops':['all']},
        attention_config={'backend':'FLASH_ATTN','flash_attn_version':4},
        diffusion_config={'canvas_length':256,'max_denoising_steps':48},seed=42)
