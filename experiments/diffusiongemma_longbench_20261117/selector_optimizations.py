"""Development candidates preserving the reference selector mathematics."""
import torch


def mass_exact_top128(stats,mandatory):
    return mass_exact_prefix(stats, mandatory, 128)


def mass_exact_prefix(stats, mandatory, budget):
    if type(budget) is not int or budget < 0:
        raise ValueError("Optional tile budget must be a nonnegative integer")
    if stats.lm.dtype!=torch.float32:raise ValueError('production summaries must be FP32')
    finite=torch.isfinite(stats.lm);eligible=finite.any(-1);must=mandatory[None,:]&eligible
    p=(stats.lm-torch.logsumexp(stats.lm,1,keepdim=True)).exp().masked_fill(~finite,0.)
    score=p.amax(-1).masked_fill(~eligible|must,-torch.inf)
    # A unique integer key orders nonnegative FP32 masses exactly and uses
    # ascending tile index for equal scores. Membership requires only the selected prefix.
    jt=score.shape[1];index=torch.arange(jt,device=score.device,dtype=torch.int64)
    key=(score.view(torch.int32).to(torch.int64)<<32)|(2**32-1-index)[None,:]
    chosen=key.topk(min(budget,jt),dim=-1,sorted=False).indices
    keep=torch.zeros_like(eligible);keep.scatter_(1,chosen,True)
    keep=(keep&eligible&~must)|must
    stats.fallback_units=(torch.isnan(stats.lm)|torch.isposinf(stats.lm)).any((1,2))
    keep[stats.fallback_units]=eligible[stats.fallback_units]
    return keep
