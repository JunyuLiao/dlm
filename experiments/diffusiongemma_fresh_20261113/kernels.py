"""Fresh Triton discovery, ordered routing, paging and list compaction kernels."""
import math
from types import SimpleNamespace
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice


@tr.jit(do_not_specialize=["L"])
def _gather(CACHE,TABLE,K,V,L,PS:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,
            CS0:tl.constexpr,CS1:tl.constexpr,CS2:tl.constexpr,CS3:tl.constexpr,B:tl.constexpr):
    x=tl.program_id(0)*B+tl.arange(0,B);dim=x%D;head=(x//D)%HK;pos=x//(D*HK)
    page=tl.load(TABLE+pos//PS,pos<L,0);off=page*CS0+head*CS1+(pos%PS)*CS2+dim*CS3
    tl.store(K+x,tl.load(CACHE+off,pos<L,0),pos<L)
    tl.store(V+x,tl.load(CACHE+off+D*CS3,pos<L,0),pos<L)


def gather(cache,table,length,dimension):
    # Native [page,KV-head,page-position,2D]; current KV already updated upstream.
    ps,hk=cache.shape[2],cache.shape[1]
    k=torch.empty((length,hk,dimension),device=cache.device,dtype=cache.dtype);v=torch.empty_like(k)
    _gather[(tr.cdiv(k.numel(),1024),)](cache,table,k,v,length,ps,hk,dimension,*cache.stride(),1024)
    return k,v


@tr.jit(do_not_specialize=["L","JT"])
def _stats(Q,K,V,LM,MEAN,MAX,N:tl.constexpr,L,H:tl.constexpr,HK:tl.constexpr,
           D:tl.constexpr,R:tl.constexpr,JT,QB:tl.constexpr,SCALE:tl.constexpr,
           QS0:tl.constexpr,QS1:tl.constexpr,KS0:tl.constexpr,KS1:tl.constexpr,VS0:tl.constexpr,VS1:tl.constexpr,
           ROWS:tl.constexpr,WITH_VALUE:tl.constexpr):
    u=tl.program_id(0);j=tl.program_id(1);r0=tl.program_id(2)*ROWS
    h=u//QB;row=r0+tl.arange(0,ROWS);qr=(u%QB)*128+row;key=j*64+tl.arange(0,64);d=tl.arange(0,D)
    q=tl.load(Q+qr[:,None]*QS0+h*QS1+d[None,:],qr[:,None]<N,0.)
    k=tl.load(K+key[None,:]*KS0+(h//(H//HK))*KS1+d[:,None],key[None,:]<L,0.)
    s=tl.dot(q,k)*SCALE;s=tl.where((qr[:,None]<N)&(key[None,:]<L),s,-float('inf'))
    mx=tl.max(s,1);safe=tl.where(mx>-float('inf'),mx,0.);e=libdevice.exp(s-safe[:,None]);z=tl.sum(e,1)
    ix=(u*JT+j)*128+row
    tl.store(LM+ix,tl.where(z>0,safe+libdevice.log(tl.maximum(z,1.e-30)),-float('inf')))
    tl.store(MAX+ix,mx)
    if WITH_VALUE:
        rd=tl.arange(0,R);v=tl.load(V+key[:,None]*VS0+(h//(H//HK))*VS1+rd[None,:],key[:,None]<L,0.).to(tl.float32)
        mu=tl.dot(e/tl.maximum(z,1.e-30)[:,None],v,input_precision='tf32x3')
        tl.store(MEAN+ix[:,None]*R+rd[None,:],mu)


def statistics(q,k,values,scale,rows=16):
    n,h,d=q.shape;length,hk=k.shape[:2];jt=tr.cdiv(length,64);qb=tr.cdiv(n,128);u=h*qb
    rank=0 if values is None else values.shape[-1]
    lm=torch.empty((u,jt,128),device=q.device,dtype=torch.float32);mx=torch.empty_like(lm)
    mean=torch.empty((u,jt,128,max(rank,1)),device=q.device,dtype=torch.float32) if rank else torch.empty(1,device=q.device)
    source=k if values is None else values
    _stats[(u,jt,tr.cdiv(128,rows))](q,k,source,lm,mean,mx,n,length,h,hk,d,max(rank,1),jt,qb,scale,
        q.stride(0),q.stride(1),k.stride(0),k.stride(1),source.stride(0),source.stride(1),rows,bool(rank),num_warps=4 if rank<512 else 8)
    return SimpleNamespace(lm=lm,mean=mean,maximum=mx,query_blocks=qb,rank=rank)


@tr.jit(do_not_specialize=["JT","THRESHOLD"])
def _online(LM,MU,MAX,NU,MANDATORY,W,KEEP,VOTER,BADUNITS,JT,R:tl.constexpr,THRESHOLD,VALUE:tl.constexpr):
    u=tl.program_id(0);row=tl.arange(0,128);dim=tl.arange(0,R)
    mass=tl.full((128,),-float('inf'),tl.float32);seen=mass
    state=tl.full((128,R),0.,tl.float32);support=tl.full((128,),False,tl.int1);bad=False
    # Mandatory ascending reduction, then optional ascending scan.
    for j in range(JT):
        must=tl.load(MANDATORY+j)
        if must:
            lm=tl.load(LM+(u*JT+j)*128+row);valid=lm>-float('inf')
            bad|=tl.sum(((lm!=lm)|(lm==float('inf'))).to(tl.int32))>0
            mx=tl.maximum(mass,lm);safe=tl.where(mx>-float('inf'),mx,0.)
            combined=safe+libdevice.log(libdevice.exp(mass-safe)+libdevice.exp(lm-safe))
            eta=tl.where(valid,libdevice.exp(lm-tl.where(combined>-float('inf'),combined,0.)),0.)
            if VALUE:
                mu=tl.load(MU+((u*JT+j)*128+row[:,None])*R+dim[None,:])
                bad|=tl.sum((valid[:,None]&((mu!=mu)|(tl.abs(mu)==float('inf')))).to(tl.int32))>0
                state=(1-eta[:,None])*state+eta[:,None]*tl.where(valid[:,None],mu,0.)
            mass=tl.where(valid,combined,mass);seen=tl.maximum(seen,tl.load(MAX+(u*JT+j)*128+row));support|=valid
            tl.store(KEEP+u*JT+j,tl.sum(valid.to(tl.int32))>0)
            tl.store(VOTER+u*JT+j,-1)
    for j in range(JT):
        must=tl.load(MANDATORY+j)
        if not must:
            lm=tl.load(LM+(u*JT+j)*128+row);valid=lm>-float('inf');tilemax=tl.load(MAX+(u*JT+j)*128+row)
            bad|=tl.sum(((lm!=lm)|(lm==float('inf'))).to(tl.int32))>0
            mx=tl.maximum(mass,lm);safe=tl.where(mx>-float('inf'),mx,0.)
            combined=safe+libdevice.log(libdevice.exp(mass-safe)+libdevice.exp(lm-safe))
            eta=tl.where(valid,libdevice.exp(lm-tl.where(combined>-float('inf'),combined,0.)),0.)
            if VALUE:
                mu=tl.load(MU+((u*JT+j)*128+row[:,None])*R+dim[None,:])
                bad|=tl.sum((valid[:,None]&((mu!=mu)|(tl.abs(mu)==float('inf')))).to(tl.int32))>0
                delta=mu-state;nu=tl.maximum(tl.load(NU+u),1.e-12);w=tl.load(W+u*128+row)
                risk=eta*tl.sqrt(tl.sum(delta*delta,1))/nu*w
                take=tl.max(tl.where(valid,risk,0.),0)>=THRESHOLD
                voter=tl.argmax(tl.where(valid,risk,-float('inf')),0)
            else:
                take=tl.sum((valid&(tilemax-seen>=THRESHOLD)).to(tl.int32),0)>0
                voter=tl.argmax(tl.where(valid,tilemax-seen,-float('inf')),0)
            tl.store(VOTER+u*JT+j,voter)
            take=(take|(tl.sum((valid&~support).to(tl.int32),0)>0)|bad)&(tl.sum(valid.to(tl.int32))>0)
            tl.store(KEEP+u*JT+j,take)
            if VALUE:state=tl.where(take&valid[:,None],(1-eta[:,None])*state+eta[:,None]*mu,state)
            mass=tl.where(valid,combined,mass);seen=tl.maximum(seen,tilemax);support|=take&valid
    if bad:
        for j in range(JT):
            lm=tl.load(LM+(u*JT+j)*128+row)
            tl.store(KEEP+u*JT+j,tl.sum((lm>-float('inf')).to(tl.int32))>0)
    tl.store(BADUNITS+u,bad)


def online(stats,nu,mandatory,threshold,weights=None,value=True):
    u,jt,_=stats.lm.shape
    w=torch.ones((u,128),device=stats.lm.device) if weights is None else weights.contiguous()
    keep=torch.zeros((u,jt),device=stats.lm.device,dtype=torch.bool)
    stats.voters=torch.empty((u,jt),device=stats.lm.device,dtype=torch.int32)
    stats.fallback_units=torch.empty((u,),device=stats.lm.device,dtype=torch.bool)
    _online[(u,)](stats.lm,stats.mean,stats.maximum,nu,mandatory,w,keep,stats.voters,stats.fallback_units,jt,max(stats.rank,1),threshold,value,num_warps=8)
    return keep


@tr.jit(do_not_specialize=["JT","EPS"])
def _bound(P,COST,ORDER,M,KEEP,JT,EPS):
    u=tl.program_id(0);r=tl.arange(0,128);mass=tl.full((128,),0.,tl.float32);error=mass
    for index in range(JT):
        j=tl.load(ORDER+u*JT+index);must=tl.load(M+j);p=tl.load(P+(u*JT+j)*128+r);cost=tl.load(COST+(u*JT+j)*128+r)
        nm=mass+p;ne=error+cost
        safe=(nm<1.-1.e-6)&(ne/tl.maximum(1.-nm,1.e-30)<EPS)
        skip=(~must)&(tl.sum((~safe).to(tl.int32))==0)
        tl.store(KEEP+u*JT+j,~skip);mass=tl.where(skip,nm,mass);error=tl.where(skip,ne,error)


def cumulative(stats,nu,mandatory,epsilon):
    p=(stats.lm-torch.logsumexp(stats.lm,1,keepdim=True)).exp();p=torch.nan_to_num(p,nan=0.)
    full=(p[...,None]*stats.mean).sum(1)
    cost=p*(stats.mean-full[:,None]).norm(dim=-1)/nu[:,None,None].clamp_min(1e-12)
    score=cost.amax(-1);score[:,mandatory]=math.inf;order=score.argsort(dim=-1,stable=True).to(torch.int32)
    u,jt,_=p.shape;keep=torch.empty((u,jt),device=p.device,dtype=torch.bool)
    _bound[(u,)](p,cost,order,mandatory,keep,jt,epsilon,num_warps=4)
    bad=(~torch.isfinite(cost)).any((1,2))|(torch.isnan(stats.lm)|torch.isposinf(stats.lm)).any((1,2))|~torch.isfinite(nu)
    keep[bad]=True;keep&=torch.isfinite(stats.lm).any(-1);stats.fallback_units=bad
    return keep


def mass_rank(stats,mandatory):
    p=(stats.lm-torch.logsumexp(stats.lm,1,keepdim=True)).exp().masked_fill(~torch.isfinite(stats.lm),0.);score=p.amax(-1)
    eligible=torch.isfinite(stats.lm).any(-1);must=mandatory[None,:]&eligible
    score=score.masked_fill(~eligible,-math.inf).masked_fill(must,math.inf)
    order=score.argsort(dim=-1,descending=True,stable=True);u,jt=order.shape
    target=torch.maximum(must.sum(-1),(eligible.sum(-1)+1)//2)
    selected=torch.arange(jt,device=score.device)[None,:]<target[:,None]
    keep=torch.zeros_like(score,dtype=torch.bool);keep.scatter_(1,order,selected);keep&=eligible
    stats.fallback_units=(~torch.isfinite(stats.lm)&~torch.isneginf(stats.lm)).any((1,2));keep[stats.fallback_units]=eligible[stats.fallback_units]
    return keep


@tr.jit
def _compact(KEEP,COUNTS,INDICES,J:tl.constexpr,B:tl.constexpr):
    u=tl.program_id(0);j=tl.arange(0,B);live=tl.load(KEEP+u*J+j,j<J,False)
    offsets=tl.cumsum(live.to(tl.int32),0)-1
    tl.store(INDICES+u*J+offsets,j,live);tl.store(COUNTS+u,tl.sum(live.to(tl.int32),0))


def consume_fa4(q,k,v,keep,scale=1.):
    from vllm.vllm_flash_attn.cute.interface import flash_attn_func
    from vllm.vllm_flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
    # keep [H*Qblocks,J], physical masks remain per-query-head.
    h=q.shape[1];qb=tr.cdiv(q.shape[0],128);jt=keep.shape[1]
    counts=torch.empty((1,h,qb),device=q.device,dtype=torch.int32)
    indices=torch.zeros((1,h,qb,jt),device=q.device,dtype=torch.int32)
    _compact[(h*qb,)](keep,counts,indices,jt,tr.next_power_of_2(jt),num_warps=4)
    sparse=BlockSparseTensorsTorch(counts,indices,torch.zeros_like(counts),torch.zeros_like(indices),block_size=(128,64))
    return flash_attn_func(q[None],k[None],v[None],softmax_scale=scale,causal=False,
                           pack_gqa=False,block_sparse_tensors=sparse)[0]


@tr.jit(do_not_specialize=["L","JT"])
def _consume(Q,K,V,CNT,IDX,OUT,N:tl.constexpr,L,H:tl.constexpr,HK:tl.constexpr,
             QB:tl.constexpr,JT,D:tl.constexpr,SCALE:tl.constexpr,
             QS0:tl.constexpr,QS1:tl.constexpr,KS0:tl.constexpr,KS1:tl.constexpr,
             VS0:tl.constexpr,VS1:tl.constexpr,ROWS:tl.constexpr):
    head=tl.program_id(0);block=tl.program_id(1);row=block*ROWS+tl.arange(0,ROWS);d=tl.arange(0,D)
    q=tl.load(Q+row[:,None]*QS0+head*QS1+d[None,:],row[:,None]<N,0.)
    unit=head*QB+(block*ROWS)//128;count=tl.load(CNT+unit)
    maximum=tl.full((ROWS,),-float('inf'),tl.float32);denom=tl.full((ROWS,),0.,tl.float32)
    accum=tl.full((ROWS,D),0.,tl.float32);col=tl.arange(0,64)
    for index in range(count):
        j=tl.load(IDX+unit*JT+index);pos=j*64+col
        key=tl.load(K+pos[None,:]*KS0+(head//(H//HK))*KS1+d[:,None],pos[None,:]<L,0.)
        scores=tl.dot(q,key)*SCALE
        scores=tl.where((row[:,None]<N)&(pos[None,:]<L),scores,-float('inf'))
        newmax=tl.maximum(maximum,tl.max(scores,1));safe=tl.where(newmax>-float('inf'),newmax,0.)
        correction=libdevice.exp(maximum-safe);p=libdevice.exp(scores-safe[:,None])
        value=tl.load(V+pos[:,None]*VS0+(head//(H//HK))*VS1+d[None,:],pos[:,None]<L,0.)
        accum=accum*correction[:,None]+tl.dot(p.to(value.dtype),value)
        denom=denom*correction+tl.sum(p,1);maximum=newmax
    result=accum/tl.maximum(denom,1.e-30)[:,None]
    tl.store(OUT+(row[:,None]*H+head)*D+d[None,:],result,row[:,None]<N)


def make_lists(keep):
    u,jt=keep.shape
    counts=torch.empty((u,),device=keep.device,dtype=torch.int32)
    indices=torch.zeros((u,jt),device=keep.device,dtype=torch.int32)
    _compact[(u,)](keep,counts,indices,jt,tr.next_power_of_2(jt),num_warps=4)
    return counts,indices


def consume_lists(q,k,v,lists,scale=1.,rows=32):
    n,h,d=q.shape;length,hk=k.shape[:2];qb=tr.cdiv(n,128);counts,indices=lists;jt=indices.shape[1]
    out=torch.empty_like(q)
    _consume[(h,tr.cdiv(n,rows))](q,k,v,counts,indices,out,n,length,h,hk,qb,jt,d,scale,
        q.stride(0),q.stride(1),k.stride(0),k.stride(1),v.stride(0),v.stride(1),rows,num_warps=8,num_stages=1)
    return out


def consume(q,k,v,keep,scale=1.,rows=32):
    return consume_lists(q,k,v,make_lists(keep),scale,rows)
