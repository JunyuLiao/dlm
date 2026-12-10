"""Fresh GLOBAL-only native routing and uniform four-call mask lifecycle."""
import math,re
from collections import Counter,defaultdict
import torch
from . import native,kernels
from .sampler import Gate

GLOBAL=(5,11,17,23,29)


class Runtime:
    def __init__(self,arm,parameter=0.):
        self.arm,self.parameter=arm,parameter;self.gate=Gate();self.bank={};self.snapshot=None;self.audit=True;self.reset(0)
    def reset(self,prompt_length):
        self.prompt_length=prompt_length;self.call=0;self.canvas=0;self.phase=None;self.maps={};self.entries=[];self.counts=Counter();self.events=[];self.tensor_counts=[];self.gate.clear();self.canvas_calls=[]
    def before(self,phase,length,query_start,nquery):
        if phase=='denoise':
            if self.phase!='denoise':
                if self.call:self.canvas_calls.append(self.call)
                self.canvas+=1;self.call=0;self.maps.clear();self.gate.clear()
            self.call+=1;self.counts['N']+=1
            self.length,self.current_start,self.current_end=length,query_start,query_start+nquery
            self.counts['global_eligible']+=5*16*math.ceil(nquery/128)*math.ceil(length/64)
            self.counts['global_mandatory']+=5*16*math.ceil(nquery/128)*(math.ceil((query_start+nquery)/64)-query_start//64)
            # LOCAL native window (-1023,+1023), valid context capped at sequence end.
            for a in range(0,nquery,128):
                low=max(0,query_start+a-1023);high=min(length,query_start+min(nquery,a+128)+1023)
                self.counts['local_eligible']+=25*16*(math.ceil(high/64)-low//64)
            self.counts['global_dense_fallback']+=0
            self.counts['global_eligible_pairs']+=5*16*nquery*length
            self.counts['native_denoising_cap_canvases']+=int(self.call==48)
        else:
            for a in range(0,nquery,128):
                end=min(query_start+min(nquery,a+128),length)
                self.counts[phase+'_global_eligible']+=5*16*math.ceil(end/64)
                low=max(0,query_start+a-1023)
                self.counts[phase+'_local_eligible']+=25*16*(math.ceil(end/64)-low//64)
        self.phase=phase;self.counts[phase+'_forwards']+=1
    def after_sampler(self,accepted,top,prob):
        if not native.STATE.get('active') or self.phase!='denoise':return
        data=self.gate.observe(accepted,top,prob)
        if self.audit:self.tensor_counts.append(torch.stack(list(data.values())))
    def project(self,v,layer):
        if layer not in self.bank:
            gen=torch.Generator(device='cpu').manual_seed(1729+layer)
            self.bank[layer]=(torch.randn((2,512,32),generator=gen)/math.sqrt(32)).to(v.device)
        return torch.einsum('khd,hdr->khr',v.float(),self.bank[layer])
    def attention(self,impl,layer,q,key,value,cache,metadata,output,*args,**kwargs):
        n=metadata.num_actual_tokens;index=int(re.search(r'layers\.(\d+)\.',layer.layer_name).group(1))
        if self.phase!='denoise' or index not in GLOBAL or self.arm.startswith('dense_'):return None
        assert impl.head_size==512 and impl.num_heads==16 and impl.num_kv_heads==2
        assert impl.scale==1. and impl.logits_soft_cap in (None,0.,0)
        length=self.length;qb=math.ceil(n/128);jt=math.ceil(length/64);u=16*qb
        k,v=kernels.gather(cache,metadata.block_table[0],length,512)
        if self.snapshot is not None:self.snapshot(self,q[:n],k,v,index,impl.scale)
        mapping=(torch.arange(jt,device=q.device)*64<self.current_end)&((torch.arange(jt,device=q.device)+1)*64>self.current_start)
        signature=(index,length,n,self.current_start,self.current_end)
        refresh=(self.call-1)%4==0 or signature not in self.maps
        if refresh:
            if self.arm=='allkept_global_sparse_consumer':keep=torch.ones((u,jt),device=q.device,dtype=torch.bool)
            else:
                values=None if self.arm in ('mass_top_half_r4','blasst_cti_r4') else v.float() if self.arm=='cumulative_d512_r4' else self.project(v,index)
                stats=kernels.statistics(q[:n],k,values,impl.scale)
                nu=v.float().square().sum(-1).mean(0).sqrt();nu=nu[torch.arange(16,device=q.device)//8].repeat_interleave(qb)
                self.counts['discovery_qk_pairs']+=16*n*length
                if values is not None:self.counts['full_pv_tokens' if self.arm=='cumulative_d512_r4' else 'projected_value_tokens']+=length*2
                if self.arm=='mass_top_half_r4':keep=kernels.mass_rank(stats,mapping)
                elif self.arm=='cumulative_d512_r4':keep=kernels.cumulative(stats,nu,mapping,self.parameter)
                elif self.arm=='blasst_cti_r4':keep=kernels.online(stats,nu,mapping,self.parameter-math.log(length),value=False)
                else:
                    tau=self.parameter*256/length if self.arm=='v2_cti_length_r4' else self.parameter
                    w=None
                    if self.arm=='v2_cti_cgate_r4':
                        live=self.gate.weights(n,q.device);w=torch.ones((16,qb*128),device=q.device);w[:,:n]=live
                        w=w.reshape(u,128).contiguous()
                    keep=kernels.online(stats,nu,mapping,tau,w)
            torch._assert_async(keep[:,mapping].all(),'mandatory current support missing')
            entry=dict(keep=keep,layer=index,length=length,nquery=n,current_start=self.current_start,current_end=self.current_end,
                first=0,history=0,held=0,mandatory=mapping,lists=kernels.make_lists(keep))
            if self.arm!='allkept_global_sparse_consumer':entry['fallback_units']=stats.fallback_units
            if self.arm=='v2_cti_cgate_r4':
                entry['voters']=stats.voters
                entry['weights']=torch.stack((live.min(),live.max(),live.mean()))
            if self.arm=='allkept_global_sparse_consumer':self.counts['discovery_qk_passes']+=0
            else:self.counts['discovery_qk_passes']+=1
            self.entries.append(entry);self.maps[signature]=entry
            self.counts['refresh_layer_calls']+=1
        else:entry=self.maps[signature];self.counts['held_layer_calls']+=1
        entry['first' if refresh and self.call==1 else 'history' if refresh else 'held']+=1
        result=kernels.consume_lists(q[:n],k,v,entry['lists'],impl.scale)
        output[:n].copy_(result);return output
    def finish(self):
        allocation=defaultdict(lambda:dict(eligible=0,kept=0,calls=0));kept=0;kept_pairs=0
        def add(label,eligible,retained,calls):
            x=allocation[label];x['eligible']+=eligible*calls;x['kept']+=retained*calls;x['calls']+=calls
        for e in self.entries:
            mask=e['keep'].reshape(16,math.ceil(e['nquery']/128),-1).cpu();jt=mask.shape[-1]
            must=e['mandatory'].cpu();total=int(mask.sum());opportunities=mask.numel()
            head_counts=mask.sum((1,2)).tolist();block_counts=mask.sum((0,2)).tolist()
            positions=defaultdict(list)
            rowcounts=torch.tensor([min(128,e['nquery']-b*128) for b in range(mask.shape[1])])
            keycounts=torch.tensor([min(64,e['length']-j*64) for j in range(jt)])
            entrypairs=int((mask*rowcounts[None,:,None]*keycounts[None,None,:]).sum())
            for j in range(jt):
                pos=('current' if must[j] else 'prompt_only' if min((j+1)*64,e['length'])<=self.prompt_length
                     else 'mixed_prompt_generated' if j*64<self.prompt_length else 'generated_prefix')
                positions[pos].append(j)
            length=next((f'lt{x}' for x in (256,512,1024,2048,4096,8192,16384) if e['length']<x),'ge16384')
            for phase in ('first','history','held'):
                calls=e[phase]
                if not calls:continue
                kept+=total*calls
                kept_pairs+=entrypairs*calls
                for label in (f'layer/{e["layer"]:02}',f'phase/{phase}',f'length/{length}'):
                    add(label,opportunities,total,calls)
                for h,take in enumerate(head_counts):add(f'head/{h:02}',mask.shape[1]*jt,take,calls)
                for b,take in enumerate(block_counts):add(f'qblock/{b}',16*jt,take,calls)
                for label,columns in positions.items():add(f'position/{label}',16*mask.shape[1]*len(columns),int(mask[:,:,columns].sum()),calls)
                add('support/mandatory',16*mask.shape[1]*int(must.sum()),int(mask[:,:,must].sum()),calls)
                add('support/optional',16*mask.shape[1]*int((~must).sum()),int(mask[:,:,~must].sum()),calls)
        self.counts['global_kept']=kept if self.entries else self.counts['global_eligible']
        self.counts['local_kept']=self.counts['local_eligible'];self.counts['C']=self.canvas
        self.counts['global_skipped']=self.counts['global_eligible']-self.counts['global_kept']
        self.counts['global_optional_eligible']=self.counts['global_eligible']-self.counts['global_mandatory']
        self.counts['global_optional_kept']=self.counts['global_kept']-self.counts['global_mandatory']
        self.counts['global_kept_pairs']=kept_pairs if self.entries else self.counts['global_eligible_pairs']
        self.counts['committed_canvases']=self.counts['commit_forwards']
        fallback=[e['fallback_units'].sum()*(e['first']+e['history']+e['held']) for e in self.entries if 'fallback_units' in e]
        self.counts['global_invalid_full_support_units']=int(torch.stack(fallback).sum()) if fallback else 0
        gate_entries=[e for e in self.entries if 'voters' in e]
        if gate_entries:
            voters=torch.cat([e['voters'].flatten() for e in gate_entries]);valid=voters>=0
            self.gate_voting_histogram=torch.bincount(voters[valid].long(),minlength=128).cpu().tolist()
            weights=torch.stack([e['weights'] for e in gate_entries]).cpu()
            self.counts['gate_uniform_four_refresh_layers']=int(((weights[:,0]==4)&(weights[:,1]==4)).sum())
            self.counts['gate_history_refresh_layers']=len(gate_entries)-self.counts['gate_uniform_four_refresh_layers']
        if self.tensor_counts:
            vals=torch.stack(self.tensor_counts).sum(0).tolist()
            self.counts.update(dict(zip(['accepted','renoised','top1_flips'],map(int,vals))))
        result=dict(counts=dict(self.counts),allocation=dict(allocation),canvas_call_histogram=dict(Counter(self.canvas_calls+([self.call] if self.call else []))))
        if self.entries:
            lengths=[e['length'] for e in self.entries]
            if self.arm=='blasst_cti_r4':result['lambda_range']=[math.exp(self.parameter)/max(lengths),math.exp(self.parameter)/min(lengths)]
            if self.arm=='v2_cti_length_r4':result['threshold_range']=[self.parameter*256/max(lengths),self.parameter*256/min(lengths)]
        if gate_entries:result.update(gate_actual_risk_voting_rows=self.gate_voting_histogram,
            gate_weights=dict(min=float(weights[:,0].min()),max=float(weights[:,1].max()),mean_of_refresh_means=float(weights[:,2].mean())))
        return result


def install(runtime):
    from vllm.model_executor.models import diffusion_gemma as dg
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    from . import sampler
    receipt=native.install(False);original=dg.DiffusionGemmaModelState.prepare_inputs
    def inputs(self,batch,req):
        result=original(self,batch,req)
        if native.STATE.get('active'):
            n=int(batch.num_tokens);length=int(batch.seq_lens[0]);start=int(batch.positions[0])
            runtime.before(native.STATE['phase'],length,start,n)
        return result
    dg.DiffusionGemmaModelState.prepare_inputs=inputs
    forward=FlashAttentionImpl.forward
    def attention(self,layer,q,k,v,cache,metadata,output,*args,**kwargs):
        if native.STATE.get('active') and metadata is not None:
            selected=runtime.attention(self,layer,q,k,v,cache,metadata,output,*args,**kwargs)
            if selected is not None:return selected
        return forward(self,layer,q,k,v,cache,metadata,output,*args,**kwargs)
    FlashAttentionImpl.forward=attention
    receipt['sampler_observer']=sampler.install(runtime.after_sampler)
    return receipt
