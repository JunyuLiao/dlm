"""Neutral native integration. Imports no previous project sparse modules."""
import os,json,hashlib,inspect,types
from pathlib import Path
import torch

STATE={'phase':'warmup','calls':[], 'capture':False,'private':None}


def install(probe=False):
    from vllm.model_executor.models import diffusion_gemma as dg
    original_init=dg.DiffusionGemmaModelState.__init__
    def init(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        self._causal_buf=torch.zeros_like(self._causal_buf,dtype=torch.int32)
        assert self._causal_buf.dtype==torch.int32
    dg.DiffusionGemmaModelState.__init__=init
    original_inputs=dg.DiffusionGemmaModelState.prepare_inputs
    def inputs(self,batch,req):
        phase='prefill'
        if batch.num_draft_tokens>0:
            slots=batch.idx_mapping_np[:batch.num_reqs]
            phase='commit' if bool(self.diffusion_states.is_encoder_phase[int(slots[0])]) else 'denoise'
        STATE['phase']=phase
        result=original_inputs(self,batch,req)
        if STATE.get('active'):STATE['calls'].append(dict(phase=phase,tokens=int(batch.num_tokens)))
        return result
    dg.DiffusionGemmaModelState.prepare_inputs=inputs
    if probe:
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        forward=FlashAttentionImpl.forward
        def attention(self,layer,query,key,value,kv_cache,metadata,output,*args,**kwargs):
            if STATE.get('active') and metadata is not None and self.head_size==512 and STATE['phase']=='denoise' and not STATE['capture']:
                STATE['capture']=True
                snapshot=dict(q=query.detach().cpu(),k=key.detach().cpu(),v=value.detach().cpu(),
                    cache=kv_cache.detach().cpu(),block_table=metadata.block_table.detach().cpu(),
                    seq_lens=metadata.seq_lens.detach().cpu(),query_start_loc=metadata.query_start_loc.detach().cpu(),
                    causal=metadata.causal.detach().cpu(),scale=self.scale,softcap=self.logits_soft_cap,
                    layer=layer.layer_name)
                torch.save(snapshot,STATE['private']/'native_state.pt')
                STATE['geometry']=dict(q=list(query.shape),k=list(key.shape),v=list(value.shape),cache=list(kv_cache.shape),
                    scale=self.scale,softcap=self.logits_soft_cap,causal_dtype=str(metadata.causal.dtype),layer=layer.layer_name,
                    K_equals_V=bool(torch.equal(key,value)))
            return forward(self,layer,query,key,value,kv_cache,metadata,output,*args,**kwargs)
        FlashAttentionImpl.forward=attention
    return dict(mask_fix='persistent int32 causal buffer; native in-place update',
        native_model_sha256=hashlib.sha256(Path(dg.__file__).read_bytes()).hexdigest(),
        init_original_sha256=hashlib.sha256(inspect.getsource(original_init).encode()).hexdigest())


def build(mode='PIECEWISE',eager_diagnostic=False):
    from vllm import LLM
    model='/home/exouser/.cache/huggingface/hub/models--google--diffusiongemma-26B-A4B-it/snapshots/f7f5b7f5fa82ffc52addd066915886d497f5517b'
    return LLM(model=model,tokenizer=model,dtype='bfloat16',max_model_len=12288,max_num_seqs=1,
        max_num_batched_tokens=2048,gpu_memory_utilization=.90,kv_cache_memory_bytes=6*1024**3,enable_prefix_caching=False,
        enforce_eager=eager_diagnostic,
        compilation_config={'mode':0 if eager_diagnostic else 3,'cudagraph_mode':'NONE' if eager_diagnostic else mode,'cudagraph_capture_sizes':[256],
            'backend':'eager',
            'custom_ops':['all']},
        attention_config={'backend':'FLASH_ATTN','flash_attn_version':4},
        diffusion_config={'canvas_length':256,'max_denoising_steps':48},seed=42)
