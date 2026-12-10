"""Resolve the pinned SM90 native GLOBAL kernel's reduction geometry."""


def native_global_splits(impl, q, metadata):
    from vllm.vllm_flash_attn.cute.interface import _get_fwd_config

    if (impl.head_size, impl.num_heads, impl.num_kv_heads) != (512, 16, 2):
        raise ValueError("Unexpected DiffusionGemma GLOBAL geometry")
    config = _get_fwd_config(
        arch=90, head_dim=512, head_dim_v=512,
        max_seqlen_q=metadata.max_query_len, max_seqlen_k=metadata.max_seq_len,
        num_head_kv=2, qhead_per_kvhead=8, pack_gqa=True,
        batch_size=metadata.query_start_loc.numel() - 1, causal=True, local=False,
        window_size_left=None, window_size_right=None,
        num_splits=metadata.max_num_splits, device=q.device,
    )
    return max(1, config.num_splits)
