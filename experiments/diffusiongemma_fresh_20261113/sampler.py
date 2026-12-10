"""Observe exact native sampler decisions through extra return values only."""
import ast,copy,hashlib,inspect,textwrap,torch


class Gate:
    def __init__(self):self.clear()
    def clear(self):self.q=self.r=self.u=self.top=None;self.accepted=0;self.renoised=0;self.flips=0
    def weights(self,n,device):
        if self.q is None:return torch.full((n,),4.,device=device)
        assert self.q.numel()==n
        return 1+3*(1-(1-torch.exp(-self.r/2.5))*(1-self.q)*(1-self.u))
    def observe(self,accepted,top,prob):
        accepted,top,prob=accepted.reshape(-1),top.reshape(-1),prob.reshape(-1)
        q=torch.ones_like(prob) if self.q is None else self.q;r=torch.zeros_like(prob) if self.r is None else self.r
        flip=torch.zeros_like(accepted) if self.top is None else top!=self.top
        self.q=.65*q+.35*(~accepted).float();self.r=torch.where(flip,0.,(r+1)*accepted)
        self.u=(1-prob).clamp_min(0).sqrt();self.top=top.clone()
        return dict(accepted=accepted.sum(),renoised=(~accepted).sum(),top1_flips=flip.sum())


def install(callback):
    from vllm.model_executor.models import diffusion_gemma as dg
    from vllm.platforms import current_platform
    native=dg._compiled_sample_step
    original=inspect.unwrap(native);source=textwrap.dedent(inspect.getsource(original));tree=ast.parse(source)
    tree.body[0].decorator_list=[];unwrapped=copy.deepcopy(tree)
    returns=[n for n in ast.walk(tree) if isinstance(n,ast.Return)];assert len(returns)==1
    ret=returns[0];original_value=copy.deepcopy(ret.value)
    ret.value=ast.Tuple(elts=[original_value,ast.Name(id='eb_mask',ctx=ast.Load()),ast.Name(id='argmax_tokens',ctx=ast.Load()),
                              ast.parse('probs.amax(dim=-1)',mode='eval').body],ctx=ast.Load())
    undo=copy.deepcopy(tree);[n for n in ast.walk(undo) if isinstance(n,ast.Return)][0].value=original_value
    assert ast.dump(undo,include_attributes=False)==ast.dump(unwrapped,include_attributes=False)
    ast.fix_missing_locations(tree);scope=dict(original.__globals__);exec(compile(tree,'<fresh_native_observation>','exec'),scope)
    observed=torch.compile(scope[original.__name__],dynamic=True,backend=current_platform.simple_compile_backend)
    def wrapped(*args,**kwargs):
        result,accepted,top,prob=observed(*args,**kwargs)
        callback(accepted,top,prob)
        return result
    dg._compiled_sample_step=wrapped
    return dict(original_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        observed_ast_sha256=hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest(),
        stripped_return_ast_identical=True,no_rng_added=True,probability='native temperature-scaled, top-k/top-p filtered, softcapped model logits distribution',acceptance='native eb_mask returned directly')
