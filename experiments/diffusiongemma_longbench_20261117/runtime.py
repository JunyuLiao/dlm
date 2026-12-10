"""Fresh GLOBAL-only native routing and uniform four-call mask lifecycle."""
import math,re,hashlib
from collections import Counter,defaultdict
import torch
from experiments.diffusiongemma_fresh_20261113 import native
from . import kernels
from .sampler import Gate
from .selector_optimizations import mass_exact_prefix

GLOBAL=(5,11,17,23,29)


class Runtime:
    def __init__(self,arm,parameter=0.,*,mass_optional_budget=128,consumer_splits=None,page_native_refresh=False,cache_gate_weights=False):
        if page_native_refresh and arm=='cumulative_d512_r4':
            raise ValueError("Cumulative D512 needs the contiguous keys")
        self.mass_optional_budget=mass_optional_budget
        self.consumer_splits=consumer_splits
        self.denoising_flags={}
        self.page_native_refresh=page_native_refresh
        self.cache_gate_weights=cache_gate_weights
        self.arm,self.parameter=arm,parameter;self.gate=Gate();self.bank={};self.workspaces={};self.derived_caches={};self.snapshot=None;self.audit=True;self.reset(0)
    def reset(self,prompt_length):
        for cache in self.derived_caches.values():cache.invalidate()
        self.cached_gate_weights=None
        self.geometry=[];self.prompt_length=prompt_length;self.call=0;self.canvas=0;self.phase=None;self.maps={};self.entries=[];self.counts=Counter();self.events=[];self.tensor_counts=[];self.gate.clear();self.canvas_calls=[]
    def retire_maps(self):
        for entry in self.maps.values():
            entry.pop('fa4_layout',None);entry.pop('lists',None)
        self.maps.clear()
    def derived(self,layer,q,needs_value,rank):
        from .derived_cache import LayerCache
        if layer not in self.derived_caches:
            self.derived_caches[layer]=LayerCache(q.device,q.dtype,needs_value,rank==32)
        cache=self.derived_caches[layer]
        if needs_value and cache.v is None:
            cache.v=torch.empty_like(cache.k);cache.squares=torch.empty((131072,2),device=q.device)
            cache.invalidate()
        if rank==32 and cache.projected is None:
            cache.projected=torch.empty((131072,2,32),device=q.device);cache.invalidate()
        if rank==32 and layer not in self.bank:
            gen=torch.Generator(device='cpu').manual_seed(1729+layer)
            self.bank[layer]=(torch.randn((2,512,32),generator=gen)/math.sqrt(32)).to(q.device)
        return cache
    def before(self,phase,length,query_start,nquery):
        if not self.audit:
            if phase=='denoise':
                if self.phase!='denoise':
                    if self.call:self.canvas_calls.append(self.call)
                    self.canvas+=1;self.call=0;self.retire_maps();self.gate.clear()
                self.call+=1;self.counts['N']+=1
                self.length,self.current_start,self.current_end=length,query_start,query_start+nquery
                self.gate.bind(query_start,nquery)
            else:self.counts[phase+'_forwards']+=1
            self.phase=phase
            return
        self.geometry.append((phase,length,query_start,nquery))
        if phase=='denoise':
            if self.phase!='denoise':
                if self.call:self.canvas_calls.append(self.call)
                self.canvas+=1;self.call=0;self.retire_maps();self.gate.clear()
            self.call+=1;self.counts['N']+=1
            self.length,self.current_start,self.current_end=length,query_start,query_start+nquery
            self.gate.bind(query_start,nquery)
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
        data=self.gate.observe(accepted,top,prob,count=self.audit)
        if self.audit:self.tensor_counts.append(torch.stack(list(data.values())))
    def project(self,v,layer):
        if layer not in self.bank:
            gen=torch.Generator(device='cpu').manual_seed(1729+layer)
            self.bank[layer]=(torch.randn((2,512,32),generator=gen)/math.sqrt(32)).to(v.device)
        return kernels.project(v,self.bank[layer],self.workspace(v)['projected'])
    def workspace(self,q,rank=0,with_value=True,allocate_kv=True):
        key=(str(q.device),torch.cuda.current_stream(q.device).cuda_stream)
        if key not in self.workspaces:self.workspaces[key]={}
        w=self.workspaces[key];units=32;tiles=2048;scalars=units*tiles*128
        if allocate_kv and 'kv' not in w:
            w['kv']=[torch.empty((131072,2,512),device=q.device,dtype=q.dtype),None]
        if allocate_kv and with_value and w['kv'][1] is None:w['kv'][1]=torch.empty_like(w['kv'][0])
        if 'stats' not in w:w['stats']=dict(lm=torch.empty(scalars,device=q.device),mx=torch.empty(scalars,device=q.device),mean=torch.empty(1,device=q.device))
        if rank==32 and w['stats']['mean'].numel()<scalars*32:
            w['stats']['mean']=torch.empty(scalars*32,device=q.device)
        if allocate_kv and rank==32 and 'projected' not in w:w['projected']=torch.empty((131072,2,32),device=q.device)
        return w
    def gate_weights(self,n,qb,device):
        coordinate=(self.canvas,self.call,n,device)
        entry=self.cached_gate_weights
        if self.cache_gate_weights and entry is not None and coordinate==entry[0]:
            return entry[1],entry[2]
        live=self.gate.weights(n,device)
        weights=torch.ones((16,qb*128),device=device)
        weights[:,:n]=live
        weights=weights.reshape(16*qb,128).contiguous()
        if self.cache_gate_weights:self.cached_gate_weights=(coordinate,live,weights)
        return live,weights

    def attention(self,impl,layer,q,key,value,cache,metadata,output,*args,**kwargs):
        n=metadata.num_actual_tokens;index=int(re.search(r'layers\.(\d+)\.',layer.layer_name).group(1))
        if self.phase!='denoise' or index not in GLOBAL or self.arm.startswith('dense_'):return None
        assert impl.head_size==512 and impl.num_heads==16 and impl.num_kv_heads==2
        assert impl.scale==1. and impl.logits_soft_cap in (None,0.,0)
        length=self.length;qb=math.ceil(n/128);jt=math.ceil(length/64);u=16*qb
        k=v=None
        if self.snapshot is not None:
            k,v=kernels.gather(cache,metadata.block_table[0],length,512)
            self.snapshot(self,q[:n],k,v,index,impl.scale)
        signature=(index,length,n,self.current_start,self.current_end)
        refresh=(self.call-1)%4==0 or signature not in self.maps
        if refresh:
            mapping=(torch.arange(jt,device=q.device)*64<self.current_end)&((torch.arange(jt,device=q.device)+1)*64>self.current_start)
            if self.arm=='allkept_global_sparse_consumer':keep=torch.ones((u,jt),device=q.device,dtype=torch.bool)
            else:
                needs_value=self.arm not in ('mass_prefix_k8192_r4','blasst_cti_r4')
                rank=0 if self.arm in ('mass_prefix_k8192_r4','blasst_cti_r4','cumulative_d512_r4') else 32
                workspace=self.workspace(q,rank,needs_value,allocate_kv=False)
                derived=self.derived(index,q,needs_value,rank)
                table=metadata.block_table[0]
                k,v,cached_nu,changed_start=derived.update(cache,table,length,self.current_start,
                    self.canvas,self.bank.get(index),copy_keys=not self.page_native_refresh)
                values=derived.projected[:length] if rank==32 else None
                discovery_rows=128 if rank==32 else 32
                stats=kernels.statistics(q[:n],cache if self.page_native_refresh else k,values,impl.scale,
                    rows=discovery_rows,buffers=workspace['stats'],
                    page_table=table if self.page_native_refresh else None,length=length)
                nu=torch.ones(u,device=q.device)
                if self.arm not in ('mass_prefix_k8192_r4','blasst_cti_r4'):
                    nu=cached_nu;nu=nu[torch.arange(16,device=q.device)//8].repeat_interleave(qb)
                if self.audit:
                    self.counts['discovery_qk_pairs']+=16*n*length
                    self.counts['discovery_qk_tile_iterations']+=u*jt*(128//discovery_rows)
                    self.counts['discovery_qk_ctas']+=u*jt*(128//discovery_rows)
                    self.counts['discovery_k_read_token_requests']+=u*(128//discovery_rows)*length
                if self.audit and values is not None:self.counts['projected_value_tokens']+=(length-changed_start)*2
                if self.arm=='mass_prefix_k8192_r4':keep=mass_exact_prefix(stats,mapping,self.mass_optional_budget)
                elif self.arm=='cumulative_d512_r4':keep=kernels.cumulative_fused(q[:n],k,v,stats,nu,mapping,self.parameter,impl.scale,rows_full=32,rows_cost=32)
                elif self.arm=='blasst_cti_r4':keep=kernels.online(stats,nu,mapping,self.parameter-math.log(length),value=False,mandatory_interval=(self.current_start//64,math.ceil(self.current_end/64)),audit=self.audit)
                else:
                    tau=self.parameter*256/length if self.arm=='v2_cti_length_r4' else self.parameter
                    w=None
                    if self.arm=='v2_cti_cgate_r4':
                        live,w=self.gate_weights(n,qb,q.device)
                    keep=kernels.online(stats,nu,mapping,tau,w,mandatory_interval=(self.current_start//64,math.ceil(self.current_end/64)),audit=self.audit)
            if self.audit:torch._assert_async((keep|~mapping[None,:]).all(),'mandatory current support missing')
            entry=dict(keep=keep,layer=index,length=length,nquery=n,current_start=self.current_start,current_end=self.current_end,
                canvas=self.canvas,first=0,history=0,held=0,mandatory=mapping,lists=kernels.make_lists(keep))
            entry['fa4_layout']=kernels.fa4_layout(cache,metadata.block_table[0],length,entry['lists'],n,16)
            entry['num_splits']=self.consumer_splits(impl,q,metadata) if self.consumer_splits else 1
            if self.arm!='allkept_global_sparse_consumer':entry['fallback_units']=stats.fallback_units
            if self.audit and self.arm=='v2_cti_cgate_r4':
                entry['voters']=stats.voters
                entry['weights']=torch.stack((live.min(),live.max(),live.mean()))
            if self.audit:
                self.counts['discovery_qk_passes']+=int(self.arm!='allkept_global_sparse_consumer')
                self.entries.append(entry);self.counts['refresh_layer_calls']+=1
            if signature in self.maps:
                self.maps[signature].pop('fa4_layout',None);self.maps[signature].pop('lists',None)
            self.maps[signature]=entry
        else:
            entry=self.maps[signature]
            if self.audit:self.counts['held_layer_calls']+=1
        if self.audit:entry['first' if refresh and self.call==1 else 'history' if refresh else 'held']+=1
        flags=None
        if self.consumer_splits:
            units=entry['fa4_layout'][2].numel()-1
            flag_key=(q.device,units)
            if flag_key not in self.denoising_flags:
                self.denoising_flags[flag_key]=torch.zeros(units,device=q.device,dtype=torch.int32)
            flags=self.denoising_flags[flag_key]
        result=kernels.consume_paged_fa4(q[:n],cache,entry['fa4_layout'],length,impl.scale,
            num_splits=entry['num_splits'],bidirectional_flags=flags)
        if self.audit:
            if self.consumer_splits:self.counts[f"consumer_splits_{entry['num_splits']}_layer_calls"]+=1
            self.counts['consumer_paged_calls']+=1
            self.counts['consumer_full_kv_gathers']+=0
            self.counts['consumer_fa4_launches']+=1 if entry['fa4_layout'][3] else 2
        if self.audit and refresh and self.arm!='allkept_global_sparse_consumer':
            self.counts['discovery_gather_kv_bytes']+=(length-changed_start)*2*512*2*(int(not self.page_native_refresh)+int(derived.v is not None))
            self.counts['derived_cache_updated_keys']+=length-changed_start
            self.counts['derived_cache_reused_prefix_keys']+=changed_start
            self.counts['derived_projection_updated_tokens']+=(length-changed_start)*2 if rank==32 else 0
            if self.arm=='cumulative_d512_r4':
                self.counts['discovery_qk_pairs']+=2*16*n*length
                self.counts['discovery_qk_passes']+=2
                self.counts['full_pv_tokens']+=2*length*2
                self.counts['discovery_qk_tile_iterations']+=2*u*jt*4
                self.counts['discovery_qk_ctas']+=u*math.ceil(jt/64)*4+u*jt*4
                self.counts['discovery_k_read_token_requests']+=2*u*4*length
                self.counts['discovery_full_v_read_token_requests']+=2*u*4*length
        output[:n].copy_(result);return output
    def finish(self):
        if not self.audit:
            return dict(counts=dict(N=self.counts['N'],C=self.canvas,committed_canvases=self.counts['commit_forwards']),
                canvas_call_histogram=dict(Counter(self.canvas_calls+([self.call] if self.call else []))))
        support_hash=hashlib.sha256()
        allocation=defaultdict(lambda:dict(eligible=0,kept=0,calls=0));kept=0;kept_pairs=0
        def add(label,eligible,retained,calls):
            x=allocation[label];x['eligible']+=eligible*calls;x['kept']+=retained*calls;x['calls']+=calls
        for e in self.entries:
            mask=e['keep'].reshape(16,math.ceil(e['nquery']/128),-1).cpu();jt=mask.shape[-1]
            support_hash.update(mask.numpy().tobytes())
            support_hash.update(str((e['layer'],e['length'],e['current_start'],e['first'],e['history'],e['held'])).encode())
            must=e['mandatory'].cpu();total=int(mask.sum());opportunities=mask.numel()
            if self.arm=='mass_prefix_k8192_r4':
                expected=int(must.sum())+min(self.mass_optional_budget,int((~must).sum()))
                exceptional=e.get('fallback_units',torch.zeros(16*mask.shape[1],dtype=torch.bool)).cpu().view(16,mask.shape[1])
                self.counts['mass_quota_violations']+=int(((mask.sum(-1)!=expected)&~exceptional).sum())
                self.counts['mass_fallback_quota_exception_units']+=int(((mask.sum(-1)!=expected)&exceptional).sum())
            head_counts=mask.sum((1,2)).tolist();block_counts=mask.sum((0,2)).tolist()
            positions=defaultdict(list)
            rowcounts=torch.tensor([min(128,e['nquery']-b*128) for b in range(mask.shape[1])])
            keycounts=torch.tensor([min(64,e['length']-j*64) for j in range(jt)])
            entrypairs=int((mask*rowcounts[None,:,None]*keycounts[None,None,:]).sum())
            for j in range(jt):
                pos=('current' if must[j] else 'prompt_only' if min((j+1)*64,e['length'])<=self.prompt_length
                     else 'mixed_prompt_generated' if j*64<self.prompt_length else 'generated_prefix')
                positions[pos].append(j)
            length=next((f'lt{x}' for x in (256,512,1024,2048,4096,8192,16384,32768,65536,98304,131072) if e['length']<x),'ge131072')
            for phase in ('first','history','held'):
                calls=e[phase]
                if not calls:continue
                kept+=total*calls
                kept_pairs+=entrypairs*calls
                for label in (f'layer/{e["layer"]:02}',f'phase/{phase}',f'length/{length}',
                              'canvas/first' if e['canvas']==1 else 'canvas/later'):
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
        from .work_accounting import aggregate
        self.counts.update(aggregate(self.geometry))
        self.counts['consumer_padded_qk_pairs' if self.entries else 'native_mapped_Q128_KV64_pairs']=kept*128*64 if self.entries else self.counts['global_eligible']*128*64
        if self.entries:self.counts['consumer_selected_tile_iterations']=kept*2
        result=dict(support_sequence_sha256=support_hash.hexdigest(),counts=dict(self.counts),allocation=dict(allocation),canvas_call_histogram=dict(Counter(self.canvas_calls+([self.call] if self.call else []))))
        if self.entries:
            lengths=[e['length'] for e in self.entries]
            if self.arm=='blasst_cti_r4':result['lambda_range']=[math.exp(self.parameter)/max(lengths),math.exp(self.parameter)/min(lengths)]
            if self.arm=='v2_cti_length_r4':result['threshold_range']=[self.parameter*256/max(lengths),self.parameter*256/min(lengths)]
        if gate_entries:result.update(gate_actual_risk_voting_rows=self.gate_voting_histogram,
            gate_weights=dict(min=float(weights[:,0].min()),max=float(weights[:,1].max()),mean_of_refresh_means=float(weights[:,2].mean())))
        return result


def install(runtime,observe_sampler=True):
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
    receipt['sampler_observer']=sampler.install(runtime.after_sampler) if observe_sampler else {'enabled':False,'native_sampler_unchanged':True}
    return receipt
