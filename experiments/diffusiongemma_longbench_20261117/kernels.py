"""LongBench development kernels, derived only from audited fresh November 13 code."""
import math
from types import SimpleNamespace
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice


@tr.jit(do_not_specialize=["L"])
def _gather(CACHE,TABLE,K,V,L,PS:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,
            CS0:tl.constexpr,CS1:tl.constexpr,CS2:tl.constexpr,CS3:tl.constexpr,B:tl.constexpr,WITH_VALUE:tl.constexpr):
    x=tl.program_id(0)*B+tl.arange(0,B);dim=x%D;head=(x//D)%HK;pos=x//(D*HK)
    page=tl.load(TABLE+pos//PS,pos<L,0);off=page*CS0+head*CS1+(pos%PS)*CS2+dim*CS3
    tl.store(K+x,tl.load(CACHE+off,pos<L,0),pos<L)
    if WITH_VALUE:tl.store(V+x,tl.load(CACHE+off+D*CS3,pos<L,0),pos<L)


def gather(cache,table,length,dimension,with_value=True,buffers=None):
    # Native [page,KV-head,page-position,2D]; current KV already updated upstream.
    ps,hk=cache.shape[2],cache.shape[1]
    k=torch.empty((length,hk,dimension),device=cache.device,dtype=cache.dtype) if buffers is None else buffers[0][:length]
    v=(torch.empty_like(k) if buffers is None else buffers[1][:length]) if with_value else torch.empty(1,device=cache.device,dtype=cache.dtype)
    _gather[(tr.cdiv(k.numel(),1024),)](cache,table,k,v,length,ps,hk,dimension,*cache.stride(),1024,with_value)
    return k,v


@tr.jit(do_not_specialize=["L","JT"])
def _stats(Q,K,V,LM,MEAN,MAX,PAGES,N:tl.constexpr,L,H:tl.constexpr,HK:tl.constexpr,
           D:tl.constexpr,R:tl.constexpr,JT,QB:tl.constexpr,SCALE:tl.constexpr,
           QS0:tl.constexpr,QS1:tl.constexpr,KS0:tl.constexpr,KS1:tl.constexpr,VS0:tl.constexpr,VS1:tl.constexpr,
           ROWS:tl.constexpr,WITH_VALUE:tl.constexpr,J0,PAGED:tl.constexpr,
           PS:tl.constexpr,CS0:tl.constexpr,CS1:tl.constexpr,CS2:tl.constexpr,CS3:tl.constexpr):
    u=tl.program_id(0);j=tl.program_id(1);r0=tl.program_id(2)*ROWS
    h=u//QB;row=r0+tl.arange(0,ROWS);qr=(u%QB)*128+row;key=(j+J0)*64+tl.arange(0,64);d=tl.arange(0,D)
    q=tl.load(Q+qr[:,None]*QS0+h*QS1+d[None,:],qr[:,None]<N,0.)
    if PAGED:
        page=tl.load(PAGES+key//PS,key<L,0)
        offset=page*CS0+(h//(H//HK))*CS1+(key%PS)*CS2
        k=tl.load(K+offset[None,:]+d[:,None]*CS3,key[None,:]<L,0.)
    else:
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


def statistics(q,k,values,scale,rows=16,tile_start=0,tile_count=None,buffers=None,*,page_table=None,length=None):
    n,h,d=q.shape
    paged=page_table is not None
    if paged and (length is None or k.ndim!=4):
        raise ValueError("Paged statistics require a native cache and a logical KV length")
    if not paged:
        length=k.shape[0]
    hk=k.shape[1]
    jt=tr.cdiv(length,64)-tile_start if tile_count is None else tile_count;qb=tr.cdiv(n,128);u=h*qb
    rank=0 if values is None else values.shape[-1]
    if buffers is None:
        lm=torch.empty((u,jt,128),device=q.device,dtype=torch.float32);mx=torch.empty_like(lm)
        mean=torch.empty((u,jt,128,max(rank,1)),device=q.device,dtype=torch.float32) if rank else torch.empty(1,device=q.device)
    else:
        count=u*jt*128
        lm=buffers['lm'][:count].view(u,jt,128);mx=buffers['mx'][:count].view(u,jt,128)
        mean=buffers['mean'][:count*rank].view(u,jt,128,rank) if rank else buffers['mean'][:1]
    source=k if values is None else values
    _stats[(u,jt,tr.cdiv(128,rows))](q,k,source,lm,mean,mx,k if not paged else page_table,n,length,h,hk,d,max(rank,1),jt,qb,scale,
        q.stride(0),q.stride(1),k.stride(0),k.stride(1),source.stride(0),source.stride(1),rows,bool(rank),tile_start,paged,k.shape[2] if paged else 0,
        *(k.stride() if paged else (0,0,0,0)),
        num_warps=8 if rows>=64 or rank==512 else 4,num_stages=1)
    return SimpleNamespace(lm=lm,mean=mean,maximum=mx,query_blocks=qb,rank=rank)


@tr.jit(do_not_specialize=["JT","THRESHOLD","MSTART","MEND"])
def _online(LM,MU,MAX,NU,MANDATORY,W,KEEP,VOTER,BADUNITS,JT,R:tl.constexpr,THRESHOLD,VALUE:tl.constexpr,
            MSTART,MEND,WEIGHTED:tl.constexpr,WRITE_VOTERS:tl.constexpr):
    u=tl.program_id(0);row=tl.arange(0,128);dim=tl.arange(0,R)
    mass=tl.full((128,),-float('inf'),tl.float32);seen=mass
    state=tl.full((128,R),0.,tl.float32);support=tl.full((128,),False,tl.int1);bad=False
    # Mandatory ascending reduction, then optional ascending scan.
    for j in range(MSTART,MEND):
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
            if WRITE_VOTERS:tl.store(VOTER+u*JT+j,-1)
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
                delta=mu-state;nu=tl.maximum(tl.load(NU+u),1.e-12)
                if WEIGHTED:w=tl.load(W+u*128+row)
                else:w=1.
                risk=eta*tl.sqrt(tl.sum(delta*delta,1))/nu*w
                take=tl.max(tl.where(valid,risk,0.),0)>=THRESHOLD
                if WRITE_VOTERS:voter=tl.argmax(tl.where(valid,risk,-float('inf')),0)
            else:
                take=tl.sum((valid&(tilemax-seen>=THRESHOLD)).to(tl.int32),0)>0
                if WRITE_VOTERS:voter=tl.argmax(tl.where(valid,tilemax-seen,-float('inf')),0)
            if WRITE_VOTERS:tl.store(VOTER+u*JT+j,voter)
            take=(take|(tl.sum((valid&~support).to(tl.int32),0)>0)|bad)&(tl.sum(valid.to(tl.int32))>0)
            tl.store(KEEP+u*JT+j,take)
            if VALUE:state=tl.where(take&valid[:,None],(1-eta[:,None])*state+eta[:,None]*mu,state)
            mass=tl.where(valid,combined,mass);seen=tl.maximum(seen,tilemax);support|=take&valid
    if bad:
        for j in range(JT):
            lm=tl.load(LM+(u*JT+j)*128+row)
            tl.store(KEEP+u*JT+j,tl.sum((lm>-float('inf')).to(tl.int32))>0)
    tl.store(BADUNITS+u,bad)


def online(stats,nu,mandatory,threshold,weights=None,value=True,mandatory_interval=None,audit=True):
    u,jt,_=stats.lm.shape
    w=torch.empty(1,device=stats.lm.device) if weights is None else weights.contiguous()
    keep=torch.zeros((u,jt),device=stats.lm.device,dtype=torch.bool)
    stats.voters=torch.empty((u,jt) if audit else (1,),device=stats.lm.device,dtype=torch.int32)
    stats.fallback_units=torch.empty((u,),device=stats.lm.device,dtype=torch.bool)
    first,last=(0,jt) if mandatory_interval is None else mandatory_interval
    _online[(u,)](stats.lm,stats.mean,stats.maximum,nu,mandatory,w,keep,stats.voters,stats.fallback_units,jt,max(stats.rank,1),threshold,value,
        first,last,weights is not None,audit,num_warps=8)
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



def mass_rank(stats,mandatory,optional_tiles=128):
    p=(stats.lm-torch.logsumexp(stats.lm,1,keepdim=True)).exp().masked_fill(~torch.isfinite(stats.lm),0.)
    eligible=torch.isfinite(stats.lm).any(-1);must=mandatory[None,:]&eligible
    score=p.amax(-1).masked_fill(~eligible|must,-math.inf)
    # Stable tile-index ties; final optimization may replace this exact sort
    # only after independently qualifying the same selected support.
    order=score.argsort(dim=-1,descending=True,stable=True)
    count=(eligible&~must).sum(-1).clamp_max(optional_tiles)
    selected=torch.arange(score.shape[1],device=score.device)[None,:]<count[:,None]
    keep=must.clone();keep.scatter_(1,order,keep.gather(1,order)|selected);keep&=eligible
    stats.fallback_units=(torch.isnan(stats.lm)|torch.isposinf(stats.lm)).any((1,2))
    keep[stats.fallback_units]=eligible[stats.fallback_units]
    return keep


@tr.jit(do_not_specialize=['J'])
def _compact(KEEP,COUNTS,INDICES,J,B:tl.constexpr):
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


@tr.jit(do_not_specialize=['L','JT'])
def _consume_paged(Q,CACHE,TABLE,CNT,IDX,OUT,N:tl.constexpr,L,H:tl.constexpr,HK:tl.constexpr,
                   QB:tl.constexpr,JT,D:tl.constexpr,SCALE:tl.constexpr,
                   QS0:tl.constexpr,QS1:tl.constexpr,PS:tl.constexpr,
                   CS0:tl.constexpr,CS1:tl.constexpr,CS2:tl.constexpr,CS3:tl.constexpr,ROWS:tl.constexpr):
    head=tl.program_id(0);block=tl.program_id(1);row=block*ROWS+tl.arange(0,ROWS);d=tl.arange(0,D)
    q=tl.load(Q+row[:,None]*QS0+head*QS1+d[None,:],row[:,None]<N,0.)
    unit=head*QB+(block*ROWS)//128;count=tl.load(CNT+unit)
    maximum=tl.full((ROWS,),-float('inf'),tl.float32);denom=tl.full((ROWS,),0.,tl.float32)
    accum=tl.full((ROWS,D),0.,tl.float32);col=tl.arange(0,64)
    for index in range(count):
        j=tl.load(IDX+unit*JT+index);pos=j*64+col
        page=tl.load(TABLE+pos//PS,pos<L,0)
        off=page*CS0+(head//(H//HK))*CS1+(pos%PS)*CS2
        key=tl.load(CACHE+off[None,:]+d[:,None]*CS3,pos[None,:]<L,0.)
        scores=tl.dot(q,key)*SCALE
        scores=tl.where((row[:,None]<N)&(pos[None,:]<L),scores,-float('inf'))
        newmax=tl.maximum(maximum,tl.max(scores,1));safe=tl.where(newmax>-float('inf'),newmax,0.)
        correction=libdevice.exp(maximum-safe);p=libdevice.exp(scores-safe[:,None])
        value=tl.load(CACHE+off[:,None]+(D+d[None,:])*CS3,pos[:,None]<L,0.)
        accum=accum*correction[:,None]+tl.dot(p.to(value.dtype),value)
        denom=denom*correction+tl.sum(p,1);maximum=newmax
    tl.store(OUT+(row[:,None]*H+head)*D+d[None,:],accum/tl.maximum(denom,1.e-30)[:,None],row[:,None]<N)


def consume_paged(q,cache,table,length,lists,scale=1.,rows=32):
    n,h,d=q.shape;counts,indices=lists
    out=torch.empty_like(q)
    _consume_paged[(h,tr.cdiv(n,rows))](q,cache,table,counts,indices,out,n,length,h,cache.shape[1],
        tr.cdiv(n,128),indices.shape[1],d,scale,q.stride(0),q.stride(1),cache.shape[2],
        *cache.stride(),rows,num_warps=16 if rows==128 else 8,num_stages=1)
    return out


@tr.jit(do_not_specialize=['L','JT'])
def _consume_paged_split(Q,CACHE,TABLE,CNT,IDX,PART,LOGZ,N:tl.constexpr,L,H:tl.constexpr,HK:tl.constexpr,
                   QB:tl.constexpr,JT,D:tl.constexpr,SCALE:tl.constexpr,
                   QS0:tl.constexpr,QS1:tl.constexpr,PS:tl.constexpr,
                   CS0:tl.constexpr,CS1:tl.constexpr,CS2:tl.constexpr,CS3:tl.constexpr,ROWS:tl.constexpr,SPLITS:tl.constexpr):
    head=tl.program_id(0);block=tl.program_id(1);split=tl.program_id(2)
    row=block*ROWS+tl.arange(0,ROWS);d=tl.arange(0,D)
    q=tl.load(Q+row[:,None]*QS0+head*QS1+d[None,:],row[:,None]<N,0.)
    unit=head*QB+(block*ROWS)//128;count=tl.load(CNT+unit);chunk=tl.cdiv(count,SPLITS)
    maximum=tl.full((ROWS,),-float('inf'),tl.float32);denom=tl.full((ROWS,),0.,tl.float32)
    accum=tl.full((ROWS,D),0.,tl.float32);col=tl.arange(0,64)
    for index in range(split*chunk,tl.minimum(count,(split+1)*chunk)):
        j=tl.load(IDX+unit*JT+index);pos=j*64+col;page=tl.load(TABLE+pos//PS,pos<L,0)
        off=page*CS0+(head//(H//HK))*CS1+(pos%PS)*CS2
        key=tl.load(CACHE+off[None,:]+d[:,None]*CS3,pos[None,:]<L,0.)
        scores=tl.dot(q,key)*SCALE
        scores=tl.where((row[:,None]<N)&(pos[None,:]<L),scores,-float('inf'))
        newmax=tl.maximum(maximum,tl.max(scores,1));safe=tl.where(newmax>-float('inf'),newmax,0.)
        correction=libdevice.exp(maximum-safe);p=libdevice.exp(scores-safe[:,None])
        value=tl.load(CACHE+off[:,None]+(D+d[None,:])*CS3,pos[:,None]<L,0.)
        accum=accum*correction[:,None]+tl.dot(p.to(value.dtype),value)
        denom=denom*correction+tl.sum(p,1);maximum=newmax
    base=((split*N+row)*H+head)
    tl.store(PART+base[:,None]*D+d[None,:],accum/tl.maximum(denom,1.e-30)[:,None],row[:,None]<N)
    tl.store(LOGZ+base,tl.where(denom>0,maximum+libdevice.log(tl.maximum(denom,1.e-30)),-float('inf')),row<N)


@tr.jit
def _merge_split(PART,LOGZ,OUT,N:tl.constexpr,H:tl.constexpr,D:tl.constexpr,SPLITS:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);d=tl.arange(0,B);s=tl.arange(0,SPLITS)
    z=tl.load(LOGZ+s*N*H+row);mx=tl.max(z,0);safe=tl.where(mx>-float('inf'),mx,0.)
    weight=libdevice.exp(z-safe);denom=tl.sum(weight,0)
    value=tl.load(PART+(s[:,None]*N*H+row)*D+d[None,:],d[None,:]<D,0.)
    result=tl.sum(weight[:,None]*value,0)/tl.maximum(denom,1.e-30)
    tl.store(OUT+row*D+d,result,d<D)


def consume_paged_split(q,cache,table,length,lists,scale=1.,rows=32,splits=8):
    n,h,d=q.shape;counts,indices=lists
    out=torch.empty_like(q)
    partial=torch.empty((splits,n,h,d),device=q.device,dtype=torch.float32)
    logz=torch.empty((splits,n,h),device=q.device,dtype=torch.float32)
    _consume_paged_split[(h,tr.cdiv(n,rows),splits)](q,cache,table,counts,indices,partial,logz,n,length,h,cache.shape[1],
        tr.cdiv(n,128),indices.shape[1],d,scale,q.stride(0),q.stride(1),cache.shape[2],
        *cache.stride(),rows,splits,num_warps=8,num_stages=1)
    _merge_split[(n*h,)](partial,logz,out,n,h,d,splits,tr.next_power_of_2(d),num_warps=4)
    return out


@tr.jit(do_not_specialize=['J','L','WIDTH'])
def _page_lists(CNT,IDX,TABLE,PAGES,LENS,H:tl.constexpr,QB:tl.constexpr,J,
                HK:tl.constexpr,PS:tl.constexpr,SUBPS:tl.constexpr,L,WIDTH,B:tl.constexpr,COMBINED:tl.constexpr):
    u=tl.program_id(0);x=tl.program_id(1)*B+tl.arange(0,B);count=tl.load(CNT+u)
    logical=x//(64//SUBPS);within=x%(64//SUBPS)
    tile=tl.load(IDX+u*J+logical,(logical<count)&(x<WIDTH),0)
    pos=tile*64+within*SUBPS;physical=tl.load(TABLE+pos//PS,(logical<count)&(pos<L)&(x<WIDTH),0)
    kvhead=(u//QB)//(H//HK)
    if COMBINED:mapped=(physical*HK+kvhead)*(PS//SUBPS)+(pos%PS)//SUBPS
    else:mapped=physical*(PS//SUBPS)+(pos%PS)//SUBPS
    tl.store(PAGES+u*WIDTH+x,mapped,x<WIDTH)
    if tl.program_id(1)==0:
        last=tl.load(IDX+u*J+tl.maximum(count-1,0),count>0,0)
        length=count*64-tl.where((last==tl.cdiv(L,64)-1)&(L%64!=0)&(count>0),64-L%64,0)
        tl.store(LENS+u,length)


def fa4_layout(cache,table,length,lists,n,h):
    counts,indices=lists;u,jt=indices.shape;ps=cache.shape[2];subps=min(ps,64)
    if 64%subps or ps%subps:raise ValueError('unsupported native page alignment')
    width=jt*(64//subps)
    pages=torch.empty((u,width),device=cache.device,dtype=torch.int32)
    lengths=torch.empty(u,device=cache.device,dtype=torch.int32)
    combined=cache.stride(1)==ps*cache.stride(2)
    if not combined and cache.stride(2)!=cache.shape[1]*cache.stride(1):
        raise ValueError('unsupported native cache strides')
    _page_lists[(u,tr.cdiv(width,256))](counts,indices,table,pages,lengths,h,tr.cdiv(n,128),jt,
        cache.shape[1],ps,subps,length,width,256,combined,num_warps=4)
    groups=1 if combined else cache.shape[1]
    cuq=torch.arange(u//groups+1,device=cache.device,dtype=torch.int32)*128
    return pages,lengths,cuq,combined


def consume_paged_fa4(q,cache,layout,length,scale=1.,*,num_splits=1,bidirectional_flags=None):
    """FA4 ordinary dense attention on a per-head selected page table.

    Selected pages alias the live native cache. No KV packing/gathering and
    no block-sparse D512 interface (whose previous partial gate failed).
    """
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd, flash_attn_varlen_func
    n,h,d=q.shape;qb=tr.cdiv(n,128);pages,lengths,cuq,combined=layout
    # Each head/Q128 is one independent one-head attention sequence.
    packed=q.transpose(0,1).contiguous() if n==qb*128 else torch.zeros((h,qb*128,d),device=q.device,dtype=q.dtype)
    if n!=qb*128:packed[:,:n]=q.transpose(0,1)
    packed=packed.reshape(-1,1,d)
    subps=min(cache.shape[2],64)
    results=[];hk=cache.shape[1];groups=1 if combined else hk;units=h*qb//groups
    alias=cache.view(-1,subps,1,2*d) if combined else cache.permute(0,2,1,3).view(-1,subps,hk,2*d)
    # LBNHC keeps KV heads interleaved within each native page. Select each
    # KV head through a strided view in its own call; no KV materialization.
    for group in range(groups):
        current=alias if combined else alias[:,:,group:group+1]
        query=packed[group*units*128:(group+1)*units*128]
        options=dict(cu_seqlens_q=cuq,seqused_k=lengths[group*units:(group+1)*units],
            max_seqlen_q=128,max_seqlen_k=length,page_table=pages[group*units:(group+1)*units],
            softmax_scale=scale,pack_gqa=False,num_splits=num_splits)
        if bidirectional_flags is None:
            result=flash_attn_varlen_func(query,current[...,:d],current[...,d:],causal=False,**options)
        else:
            # The pinned native SM90 kernel partitions the full logical KV range
            # in its dynamic bidirectional branch. Use that branch on each
            # selected sequence with its own true retained length.
            if bidirectional_flags.shape != (units,):
                raise ValueError("Expected one native denoising flag per packed sequence")
            result=_flash_attn_fwd(query,current[...,:d],current[...,d:],
                causal=True,dynamic_causal=bidirectional_flags,**options)
        results.append(result[0] if isinstance(result,tuple) else result)
    result=torch.cat(results,0) if len(results)>1 else results[0]
    return result.reshape(h,qb*128,d)[:,:n].transpose(0,1).contiguous()


@tr.jit
def _cost(P,MU,FULL,NU,COST,U:tl.constexpr,J:tl.constexpr,R:tl.constexpr):
    u=tl.program_id(0);j=tl.program_id(1);row=tl.arange(0,128);d=tl.arange(0,R)
    mu=tl.load(MU+((u*J+j)*128+row[:,None])*R+d[None,:])
    full=tl.load(FULL+(u*128+row[:,None])*R+d[None,:])
    diff=mu-full
    cost=tl.load(P+(u*J+j)*128+row)*tl.sqrt(tl.sum(diff*diff,1))/tl.maximum(tl.load(NU+u),1.e-12)
    tl.store(COST+(u*J+j)*128+row,cost)


def cumulative_streamed(q,k,v,stats,nu,mandatory,epsilon,scale=1.,chunk_tiles=16):
    """Three QK passes, two D512 PV passes; no persistent per-tile D512 means.

    First pass is supplied in stats. Two bounded passes reconstruct the full
    output then per-row omission costs. All values retain full dimension512.
    """
    p=(stats.lm-torch.logsumexp(stats.lm,1,keepdim=True)).exp()
    p=torch.nan_to_num(p,nan=0.)
    u,jt,_=p.shape
    full=torch.zeros((u,128,512),device=q.device,dtype=torch.float32)
    cost=torch.empty_like(p)
    bad=(torch.isnan(stats.lm)|torch.isposinf(stats.lm)).any((1,2))|~torch.isfinite(nu)
    for start in range(0,jt,chunk_tiles):
        count=min(chunk_tiles,jt-start)
        chunk=statistics(q,k,v,scale,tile_start=start,tile_count=count)
        full.add_(torch.einsum('ujr,ujrd->urd',p[:,start:start+count],chunk.mean))
        bad|=(~torch.isfinite(chunk.mean)&torch.isfinite(chunk.lm)[...,None]).any((1,2,3))
        del chunk
    for start in range(0,jt,chunk_tiles):
        count=min(chunk_tiles,jt-start)
        chunk=statistics(q,k,v,scale,tile_start=start,tile_count=count)
        pc=p[:,start:start+count].contiguous();cc=torch.empty_like(pc)
        _cost[(u,count)](pc,chunk.mean,full,nu,cc,u,count,512,num_warps=8)
        cost[:,start:start+count]=cc
        del chunk,pc,cc
    score=cost.amax(-1);score[:,mandatory]=math.inf
    order=score.argsort(dim=-1,stable=True).to(torch.int32)
    keep=torch.empty((u,jt),device=q.device,dtype=torch.bool)
    _bound[(u,)](p,cost,order,mandatory,keep,jt,epsilon,num_warps=4)
    bad|=(~torch.isfinite(cost)).any((1,2))
    keep[bad]=True;keep&=torch.isfinite(stats.lm).any(-1)
    stats.fallback_units=bad
    return keep


@tr.jit(do_not_specialize=['L','JT'])
def _full_parts(Q,K,V,LM,P,PART,N:tl.constexpr,L,H:tl.constexpr,HK:tl.constexpr,QB:tl.constexpr,JT,
                PARTS:tl.constexpr,CHUNK:tl.constexpr,SCALE:tl.constexpr,
                QS0:tl.constexpr,QS1:tl.constexpr,KS0:tl.constexpr,KS1:tl.constexpr,
                VS0:tl.constexpr,VS1:tl.constexpr,ROWS:tl.constexpr):
    u=tl.program_id(0);part=tl.program_id(1);r=tl.program_id(2)*ROWS+tl.arange(0,ROWS)
    head=u//QB;qr=(u%QB)*128+r;d=tl.arange(0,512);col=tl.arange(0,64)
    query=tl.load(Q+qr[:,None]*QS0+head*QS1+d[None,:],qr[:,None]<N,0.)
    out=tl.full((ROWS,512),0.,tl.float32)
    for j in range(part*CHUNK,tl.minimum(JT,(part+1)*CHUNK)):
        pos=j*64+col
        key=tl.load(K+pos[None,:]*KS0+(head//(H//HK))*KS1+d[:,None],pos[None,:]<L,0.)
        score=tl.dot(query,key)*SCALE
        lm=tl.load(LM+(u*JT+j)*128+r)
        e=libdevice.exp(score-tl.where(lm>-float('inf'),lm,0.)[:,None])
        e=tl.where((pos[None,:]<L)&(qr[:,None]<N),e,0.)
        value=tl.load(V+pos[:,None]*VS0+(head//(H//HK))*VS1+d[None,:],pos[:,None]<L,0.).to(tl.float32)
        mean=tl.dot(e,value,input_precision='tf32x3')
        p=tl.load(P+(u*JT+j)*128+r)
        out+=p[:,None]*mean
    tl.store(PART+((u*PARTS+part)*128+r[:,None])*512+d[None,:],out)


@tr.jit(do_not_specialize=['L','JT'])
def _direct_cost(Q,K,V,LM,P,FULL,NU,COST,N:tl.constexpr,L,H:tl.constexpr,HK:tl.constexpr,QB:tl.constexpr,JT,
                SCALE:tl.constexpr,QS0:tl.constexpr,QS1:tl.constexpr,KS0:tl.constexpr,KS1:tl.constexpr,
                VS0:tl.constexpr,VS1:tl.constexpr,ROWS:tl.constexpr):
    u=tl.program_id(0);j=tl.program_id(1);r=tl.program_id(2)*ROWS+tl.arange(0,ROWS)
    head=u//QB;qr=(u%QB)*128+r;d=tl.arange(0,512);pos=j*64+tl.arange(0,64)
    query=tl.load(Q+qr[:,None]*QS0+head*QS1+d[None,:],qr[:,None]<N,0.)
    key=tl.load(K+pos[None,:]*KS0+(head//(H//HK))*KS1+d[:,None],pos[None,:]<L,0.)
    score=tl.dot(query,key)*SCALE;lm=tl.load(LM+(u*JT+j)*128+r)
    e=libdevice.exp(score-tl.where(lm>-float('inf'),lm,0.)[:,None])
    e=tl.where((pos[None,:]<L)&(qr[:,None]<N),e,0.)
    value=tl.load(V+pos[:,None]*VS0+(head//(H//HK))*VS1+d[None,:],pos[:,None]<L,0.).to(tl.float32)
    mean=tl.dot(e,value,input_precision='tf32x3')
    full=tl.load(FULL+(u*128+r[:,None])*512+d[None,:]);diff=mean-full
    cost=tl.load(P+(u*JT+j)*128+r)*tl.sqrt(tl.sum(diff*diff,1))/tl.maximum(tl.load(NU+u),1.e-12)
    tl.store(COST+(u*JT+j)*128+r,cost)


def cumulative_fused(q,k,v,stats,nu,mandatory,epsilon,scale=1.,chunk_tiles=64,rows_full=16,rows_cost=16):
    """Bounded partial full-output sums, fused full-D512 per-tile costs."""
    p=torch.nan_to_num((stats.lm-torch.logsumexp(stats.lm,1,keepdim=True)).exp(),nan=0.)
    u,jt,_=p.shape;n,h,_=q.shape;hk=k.shape[1];qb=tr.cdiv(n,128);parts=tr.cdiv(jt,chunk_tiles)
    partial=torch.empty((u,parts,128,512),device=q.device,dtype=torch.float32)
    _full_parts[(u,parts,tr.cdiv(128,rows_full))](q,k,v,stats.lm,p,partial,n,k.shape[0],h,hk,qb,jt,parts,chunk_tiles,scale,
        q.stride(0),q.stride(1),k.stride(0),k.stride(1),v.stride(0),v.stride(1),rows_full,num_warps=8,num_stages=1)
    full=partial.sum(1);del partial
    cost=torch.empty_like(p)
    _direct_cost[(u,jt,tr.cdiv(128,rows_cost))](q,k,v,stats.lm,p,full,nu,cost,n,k.shape[0],h,hk,qb,jt,scale,
        q.stride(0),q.stride(1),k.stride(0),k.stride(1),v.stride(0),v.stride(1),rows_cost,num_warps=8,num_stages=1)
    score=cost.amax(-1);score[:,mandatory]=math.inf
    order=score.argsort(dim=-1,stable=True).to(torch.int32)
    keep=torch.empty((u,jt),device=q.device,dtype=torch.bool)
    _bound[(u,)](p,cost,order,mandatory,keep,jt,epsilon,num_warps=4)
    bad=(~torch.isfinite(cost)).any((1,2))|(torch.isnan(stats.lm)|torch.isposinf(stats.lm)).any((1,2))|~torch.isfinite(nu)
    keep[bad]=True;keep&=torch.isfinite(stats.lm).any(-1);stats.fallback_units=bad
    return keep


@tr.jit(do_not_specialize=['L'])
def _project(V,BANK,OUT,L,VS0:tl.constexpr,VS1:tl.constexpr,B:tl.constexpr):
    h=tl.program_id(0);row=tl.program_id(1)*B+tl.arange(0,B);d=tl.arange(0,512);r=tl.arange(0,32)
    value=tl.load(V+row[:,None]*VS0+h*VS1+d[None,:],row[:,None]<L,0.).to(tl.float32)
    bank=tl.load(BANK+h*512*32+d[:,None]*32+r[None,:])
    projected=tl.dot(value,bank,input_precision='tf32x3')
    tl.store(OUT+(row[:,None]*2+h)*32+r[None,:],projected,row[:,None]<L)


def project(v,bank,out):
    _project[(2,tr.cdiv(v.shape[0],32))](v,bank,out,v.shape[0],v.stride(0),v.stride(1),32,num_warps=4,num_stages=1)
    return out[:v.shape[0]]


@tr.jit(do_not_specialize=['L','PARTS'])
def _nu_partial(V,PART,L,VS0:tl.constexpr,VS1:tl.constexpr,PARTS,B:tl.constexpr):
    h=tl.program_id(0);part=tl.program_id(1);x=part*B+tl.arange(0,B)
    pos=x//512;d=x%512
    v=tl.load(V+pos*VS0+h*VS1+d,pos<L,0.).to(tl.float32)
    tl.store(PART+h*PARTS+part,tl.sum(v*v,0))


def value_norm(v):
    parts=tr.cdiv(v.shape[0]*512,4096)
    partial=torch.empty((2,parts),device=v.device,dtype=torch.float32)
    _nu_partial[(2,parts)](v,partial,v.shape[0],v.stride(0),v.stride(1),parts,4096,num_warps=4)
    return (partial.sum(1)/v.shape[0]).sqrt()
