"""Same-state online diagnostics on native sparse and dense trajectories."""
import math
from types import SimpleNamespace
import torch
from scripts import llada_online_study as c


class Diagnostics:
    def __init__(self,root,leaf,h,adapter,observer,kernels):
        self.root,self.leaf,self.h,self.a,self.obs,self.kernels=root,leaf,h,adapter,observer,kernels
        self.projections={m.layer_idx:m.dense for m in h.model.modules() if hasattr(m,'query_key_value') and hasattr(m,'layer_idx')}
        self.reset('')

    def reset(self,id):
        self.id=id;self.crossed=set();self.scheduled=set();self.states=0

    def capture(self,a,q,k,v,layer,scale,actual,refresh,consumed):
        r=a.rt;n=q.shape[2];nk=k.shape[2];call=r.call_in_block;canvas=r.counts['canvases']
        event=None
        if layer==0:
            if canvas==1 and call<=4:event='first_canvas_age'+str(call-1)
            else:
                for boundary in (1024,4096,8192):
                    if nk>=boundary and boundary not in self.crossed:
                        self.crossed.add(boundary);event='cross'+str(boundary);break
            self.event=event
        event=self.event
        if event is None:return
        self.states+=1;self.scheduled.add(event)
        h=q.shape[1];jt=(nk+63)//64;mandatory=torch.zeros(h,jt,device=q.device,dtype=torch.bool);mandatory[:,-1]=True
        full=self.kernels.statistics(q,k,v.float(),scale)
        gen=torch.Generator().manual_seed(1729+layer);matrix=(torch.randn(v.shape[1],128,32,generator=gen)/32**.5).to(v.device)
        z=(v[0].float()@matrix)[None];nu=v[0].float().square().sum(-1).mean(-1).sqrt()
        sketch=a.attention.statistics_cuda(q,k,z,nu,scale,jt)
        t=c.read(self.root/'protocol.json')['thresholds'];suite=self.leaf.parts[-3]
        tau=t[suite+'/v2_cti'];length=t[suite+'/v2_cti_length']*256/nk;cg=t[suite+'/cgate_v2_cti']
        bm=a.blasst.block_maxima(q,k,scale)
        b=a.selectors.blasst_cti_select(bm,t[suite+'/blasst_cti']-math.log(nk),mandatory)
        w=torch.ones_like(full.nu)
        if self.obs.gate is not None:w[:,:n]=self.obs.gate.weights
        choices={'blasst':b,'v2':a.cti.current_tile_cuda(sketch,tau,True,mandatory,torch.zeros_like(mandatory),0.)[0],
            'length':a.cti.current_tile_cuda(sketch,length,True,mandatory,torch.zeros_like(mandatory),0.)[0],
            'full128':self.kernels.online(full,tau)[0],
            'full128_length':self.kernels.online(full,length)[0],
            'length_retained':a.refine.retained_cuda(sketch,length,mandatory)[0]}
        if actual is not None:choices['actual_held' if not refresh else 'actual_refresh']=actual
        if self.obs.gate is not None:
            for label,weight in [('gate_true',w),('gate_scalar',w[:,:n].mean(-1,keepdim=True).expand_as(w).contiguous()),('gate_permuted',torch.cat((w[:,:n].roll(1,-1),w[:,n:]),-1))]:
                choices[label]=a.selectors.current_tile_cgate_cuda(sketch,cg,mandatory,torch.zeros_like(mandatory),weight)[0]
        centered=v[0].float()-v[0].float().mean(1,keepdim=True)
        center_nu=centered.square().sum(-1).mean(-1).sqrt().clamp_min(1e-12)
        kv=torch.arange(h,device=q.device)//(h//v.shape[1])
        center_stats=SimpleNamespace(**vars(sketch));center_stats.nu=center_nu[kv,None].expand(h,128).contiguous()
        choices['centered_length']=a.cti.current_tile_cuda(center_stats,length,True,mandatory,torch.zeros_like(mandatory),0.)[0]
        probability=(full.log_mass-torch.logsumexp(full.log_mass,1,keepdim=True)).exp().masked_fill(~full.valid,0.)
        dense=(probability[...,None]*full.mean).sum(1)
        for label,mask in choices.items():
            selected=probability*mask[...,None];mass=selected.sum(1)
            output=(selected[...,None]*full.mean).sum(1)/mass.clamp_min(1e-30)[...,None]
            diff=output[:,:n]-dense[:,:n];err=diff.norm(dim=-1)/full.nu[:,:n].clamp_min(1e-12)
            flat=diff.transpose(0,1).reshape(n,-1)
            projected=flat@self.projections[layer].weight.float().T
            critical=w[:,:n].argmax(-1);criticalerr=err[torch.arange(h,device=q.device),critical]
            omission=(probability[...,None]*(full.mean-dense[:,None]))*~mask[...,None,None]
            coherence=omission.sum(1).norm(dim=-1)/(omission.norm(dim=-1).sum(1).clamp_min(1e-30))
            union=mask|b;nontrivial=(b.sum(-1)>1)&(b.sum(-1)<jt)
            rec=dict(id=self.id,event=event,arm=a.method_name,layer=layer,nk=nk,queries=n,canvas=canvas,call=call,
                refresh=refresh,method=label,eligible=mask.numel(),kept=int(mask.sum()),
                retained_mass=float(mass[:,:n].mean()),error_value_rms=float(err.mean()),error_p95=float(err.quantile(.95)),
                error_max=float(err.max()),critical_row_error=float(criticalerr.mean()),output_projected_l2=float(projected.norm()),
                iou_blasst=float((mask&b).sum()/union.sum()),nontrivial_heads=int(nontrivial.sum()),
                nontrivial_iou=float(((mask&b).sum(-1)[nontrivial]/union.sum(-1)[nontrivial]).mean()) if nontrivial.any() else None,
                residual_coherence=float(coherence[:,:n].mean()),raw_centered_scale_ratio=float((nu/center_nu).mean()),
                mandatory_kept=h,optional_kept=int(mask.sum())-h)
            c.append(self.leaf/'diagnostic.jsonl',rec)
        if layer in (0,9,19):
            # Exact per-head count matching uses only counts, not error, with
            # deployed threshold as tie reference; report unreachable counts.
            targets=b.sum(-1);candidates=[]
            for factor in (.125,.25,.5,1.,2.,4.,8.):
                candidates.append(a.cti.current_tile_cuda(sketch,length*factor,True,mandatory,torch.zeros_like(mandatory),0.)[0])
            counts=torch.stack([m.sum(-1) for m in candidates]);distance=(counts-targets).abs()
            best=distance.argmin(0);keep=torch.stack([candidates[int(best[head])][head] for head in range(h)])
            matched=keep.sum(-1)==targets;nontrivial=matched&(targets>1)&(targets<jt)
            union=keep|b
            c.append(self.leaf/'count_matching.jsonl',dict(id=self.id,event=event,arm=a.method_name,layer=layer,nk=nk,call=call,
                heads=h,matched_heads=int(matched.sum()),nontrivial_matched_heads=int(nontrivial.sum()),
                nontrivial_iou=float(((keep&b).sum(-1)[nontrivial]/union.sum(-1)[nontrivial]).mean()) if nontrivial.any() else None,
                count_only=True,scope='actual lengthV2 threshold sweep, matched to BLASST per-head; limited grid'))

    def finish(self):
        c.append(self.leaf/'capture_coverage.jsonl',dict(id=self.id,states=self.states,events=sorted(self.scheduled),
            missing_crossings=[x for x in (1024,4096,8192) if x not in self.crossed],
            QKV_persisted=False,all20layers=True,reference_path=self.a.method_name))
