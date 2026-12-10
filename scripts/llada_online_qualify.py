"""Full128 numerical masks/consumer and native observation qualification."""
import math
from types import SimpleNamespace
from scripts import llada_online_study as c


def run(root):
    import torch
    p=c.verify(root);leaf=root/'qualification/attempt001';leaf.mkdir(parents=True,exist_ok=False)
    attention,worker,cti=c.modules('llada22');kernel=c.local('llada_online_investigation')
    from experiments.numerical_qk_reuse.v31_value_selectors import statistics_reference
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    g=torch.Generator(device='cuda').manual_seed(20261110);records=[]
    for nk in (64,193,511,4096,8193):
        q=torch.randn(1,4,5,128,device='cuda',dtype=torch.bfloat16,generator=g)
        k=torch.randn(1,1,nk,128,device='cuda',dtype=q.dtype,generator=g);v=torch.randn(k.shape,device='cuda',dtype=q.dtype,generator=g)
        score=q[0].cpu().float()@k[0,0].cpu().float().T*128**-.5;nu=v[0].float().square().sum(-1).mean(-1).sqrt()
        s=kernel.statistics(q,k,v.float(),128**-.5);ref=statistics_reference(score,v[0].cpu().float(),nu.cpu(),(nk+63)//64)
        torch.testing.assert_close(s.log_mass.cpu()[ref.valid],ref.log_mass[ref.valid],rtol=1e-4,atol=2e-5)
        torch.testing.assert_close(s.mean.cpu()[ref.valid],ref.mean[ref.valid],rtol=1e-3,atol=2e-5)
        for method in ('online','cumulative'):
            for tau in (.01,.2,1.,2.):
                if method=='online':actual=kernel.online(s,tau)[0];expected=kernel.online_reference(ref,tau)[0]
                else:actual=kernel.cumulative(s,tau)[0];expected=kernel.cumulative_reference(ref,tau)[0]
                assert torch.equal(actual.cpu(),expected),(method,nk,tau,'mask')
                out=attention.v27_fa4.sparse_lists(q,k,v,attention.v27_fa4.block_sparse_tensors(actual.reshape(1,4,1,-1)),128**-.5)
                legal=actual.cpu().repeat_interleave(64,-1)[:,:nk]
                exact=(score.masked_fill(~legal[:,None],-math.inf).softmax(-1)@v[0,0].cpu().float()).transpose(0,1)[None]
                absolute=float((out.cpu().float()-exact).abs().max());relative=float((out.cpu().float()-exact).norm()/exact.norm().clamp_min(1e-12))
                assert torch.isfinite(out).all() and relative<.004
                records.append(dict(method=method,keys=nk,threshold=tau,mask_mismatches=0,error_l2=relative,max_abs=absolute))
    c.write(leaf/'kernel_receipt.json',dict(status='pass',cases=records,D128_statistics_and_state=True,CPU_FP32_independent=True))
    # Same observer installed on dense and sparse trajectories, exact historical gate.
    historic=c.rows(c.REVIEW/'scored_records.jsonl');replays=[]
    cases=[('aime26','aime26/02'),('aime26','aime26/04'),('aime26','aime26/16'),('humaneval','humaneval/0'),('humaneval','humaneval/99')]
    h,worker,a,obs,receipt,_=c.harness(root,'cgate_v2_cti',True)
    c.write(leaf/'observer_AST_receipt.json',receipt)
    for arm in c.CONTROLS:
        # Use one loaded model, swap runtime policy and gate participation;
        # observer remains read-only even when legacy gate is irrelevant.
        a.arm=arm;a.method_name=arm
        a.rt.arm='dense_native' if arm=='dense_flash' else 'allkept_fa4' if arm=='allkept_fa4' else 'value_v2_gaussian32_reuse_r4'
        a.gate=obs.gate if 'cgate' in arm else None
        for suite,id_ in cases:
            a.parameter=p['thresholds'][suite+'/'+arm]
            row=next(r for r in c.read(root/'private/data/llada22'/f'{suite}.json') if r['id']==id_)
            pub,priv=c.generate(h,worker,a,obs,row,suite,42)
            old=next(r for r in historic if (r['suite'],r['arm'],r['id'],r['seed'])==(suite,arm,id_,42))
            keys=('output_sha256','output_tokens','finished','prompt_tokens');matches={k:pub[k]==old[k] for k in keys}
            for f in ('denoising_forwards','canvases','eligible_tiles','kept_tiles'):matches[f]=pub['counts'][f]==old['counts'][f]
            rec=dict(suite=suite,id=id_,arm=arm,matches=matches,observer_counts=pub['observer_counts'])
            c.append(leaf/'replay_records.jsonl',rec);c.append(leaf/'private/generation.private.jsonl',priv)
            assert all(matches.values()),rec
            replays.append(rec);print({'replayed':arm,'id':id_},flush=True)
    c.write(leaf/'final_complete.json',dict(status='complete',numerical_cases=len(records),native_replays=len(replays),
        all_replays_exact=True,observer_AST_unchanged=True,root_protocol_sha256=c.sha(root/'protocol.json')))
