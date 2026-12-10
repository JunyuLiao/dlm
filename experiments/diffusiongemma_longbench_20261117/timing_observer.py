"""Audit-only CUDA spans. Clean wall timing never enables these events."""
from collections import defaultdict
import torch


def install(runtime,native_state):
    from vllm.model_executor.models import diffusion_gemma as dg
    prepare=dg.DiffusionGemmaModelState.prepare_inputs
    sample=dg.DiffusionSampler.__call__
    def inputs(self,*args,**kwargs):
        enabled=native_state.get('active') and runtime.audit
        start=torch.cuda.Event(enable_timing=True) if enabled else None
        if start is not None:start.record()
        result=prepare(self,*args,**kwargs)
        runtime._audit_span=(runtime.phase,start) if enabled else None
        return result
    def sampler(self,*args,**kwargs):
        result=sample(self,*args,**kwargs)
        if native_state.get('active') and runtime.audit:
            current=getattr(runtime,'_audit_span',None)
            if current is not None:
                phase,start=current;end=torch.cuda.Event(enable_timing=True);end.record()
                if not hasattr(runtime,'timing_spans'):runtime.timing_spans=[]
                runtime.timing_spans.append((phase,start,end))
                runtime._audit_span=None
        return result
    dg.DiffusionGemmaModelState.prepare_inputs=inputs
    dg.DiffusionSampler.__call__=sampler
    return dict(enabled='audit only',definition='CUDA request-step span from prepare_inputs through native DiffusionSampler return; includes scheduling gaps, not GPU busy time',
        native_model_sampler_arithmetic_unchanged=True,clean_events=False)


def finish(runtime):
    totals=defaultdict(float);counts=defaultdict(int)
    for phase,start,end in getattr(runtime,'timing_spans',[]):
        totals[phase]+=start.elapsed_time(end)/1000
        counts[phase]+=1
    runtime.timing_spans=[]
    return dict(audit_step_cuda_seconds=dict(totals),audit_step_span_calls=dict(counts),
        S_seconds=totals.get('denoise',0.),
        S_definition='sum of denoising prepare-through-sampler CUDA spans in instrumented audit; scheduling gaps included, not clean W or GPU busy time')
