"""Exact quota/tie membership independently checked before GPU profiling."""
from types import SimpleNamespace
import math
import pytest
import torch
from experiments.diffusiongemma_longbench_20261117.selector_optimizations import mass_exact_prefix, mass_exact_top128


@pytest.mark.parametrize('jt',[1,127,128,129,140,2048])
@pytest.mark.parametrize('kind',['ties','random','invalid'])
@pytest.mark.parametrize('budget',[0,32,64,128,256,512])
def test_stable_optional_membership(jt,kind,budget):
    gen=torch.Generator().manual_seed(287)
    lm=torch.zeros(3,jt,7) if kind=='ties' else torch.randn(3,jt,7,generator=gen)
    lm[1,:,4:]=-math.inf;lm[2,:]=-math.inf
    if kind=='invalid':lm[0,0,0]=math.nan
    mandatory=torch.zeros(jt,dtype=torch.bool);mandatory[max(0,jt-5):]=True
    got=mass_exact_prefix(SimpleNamespace(lm=lm),mandatory,budget)
    if budget==128:assert torch.equal(got,mass_exact_top128(SimpleNamespace(lm=lm),mandatory))
    p=(lm-torch.logsumexp(lm,1,keepdim=True)).exp().masked_fill(~torch.isfinite(lm),0.)
    score=p.amax(-1);expected=torch.zeros_like(got)
    for h in range(3):
        eligible=[j for j in range(jt) if torch.isfinite(lm[h,j]).any()]
        if (torch.isnan(lm[h])|torch.isposinf(lm[h])).any():expected[h,eligible]=True;continue
        must=[j for j in eligible if mandatory[j]]
        optional=sorted([j for j in eligible if not mandatory[j]],key=lambda j:(-score[h,j].item(),j))
        expected[h,must+optional[:budget]]=True
    assert torch.equal(got,expected)
