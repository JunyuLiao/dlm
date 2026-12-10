"""Development cache of exact prefix-derived tensors, never sparse mask carry.

Committed prefix is immutable within a canvas. The previous current interval
is recopied after commit. Every request invalidates all cache histories; native
paging is consulted for all recopied positions so page reuse cannot alias data.
"""
import math
import torch
import triton as tr
import triton.language as tl


@tr.jit(do_not_specialize=['L','START'])
def _copy(CACHE,TABLE,K,V,L,START,PS:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,
          C0:tl.constexpr,C1:tl.constexpr,C2:tl.constexpr,C3:tl.constexpr,VALUE:tl.constexpr,B:tl.constexpr,KEY:tl.constexpr):
    x=tl.program_id(0)*B+tl.arange(0,B);pos=START+x//(HK*D);h=(x//D)%HK;d=x%D
    page=tl.load(TABLE+pos//PS,pos<L,0);off=page*C0+h*C1+(pos%PS)*C2+d*C3
    ix=(pos*HK+h)*D+d
    if KEY:tl.store(K+ix,tl.load(CACHE+off,pos<L,0),pos<L)
    if VALUE:tl.store(V+ix,tl.load(CACHE+off+D*C3,pos<L,0),pos<L)


@tr.jit(do_not_specialize=['L','START'])
def _squares(V,SQUARES,L,START,V0:tl.constexpr,V1:tl.constexpr):
    h=tl.program_id(0);pos=START+tl.program_id(1)*16+tl.arange(0,16);d=tl.arange(0,512)
    v=tl.load(V+pos[:,None]*V0+h*V1+d[None,:],pos[:,None]<L,0.).to(tl.float32)
    tl.store(SQUARES+pos*2+h,tl.sum(v*v,1),pos<L)


class LayerCache:
    def __init__(self,device,dtype,values,projection):
        self.k=torch.empty((131072,2,512),device=device,dtype=dtype)
        self.v=torch.empty_like(self.k) if values else None
        self.projected=torch.empty((131072,2,32),device=device) if projection else None
        self.squares=torch.empty((131072,2),device=device) if values else None
        self.invalidate()

    def invalidate(self):self.canvas=None;self.previous_start=None;self.length=0

    def update(self,cache,table,length,current_start,canvas,bank=None,*,copy_keys=True):
        if not 0<=current_start<=length<=131072:raise ValueError('invalid cache coordinates')
        if self.canvas is None:start=0
        elif self.canvas==canvas:
            start=current_start if current_start==self.previous_start and length==self.length else 0
        else:
            if canvas!=self.canvas+1 or current_start<self.previous_start:raise ValueError('invalid canvas transition')
            start=self.previous_start
        source=self.k if self.v is None else self.v
        if copy_keys or self.v is not None:
            _copy[(tr.cdiv((length-start)*2*512,1024),)](cache,table,self.k,source,length,start,
                cache.shape[2],2,512,*cache.stride(),self.v is not None,1024,copy_keys,num_warps=4)
        if self.v is not None:
            _squares[(2,tr.cdiv(length-start,16))](self.v,self.squares,length,start,self.v.stride(0),self.v.stride(1),num_warps=4)
        if self.projected is not None:
            from .kernels import project
            # Views start at the same native key coordinate; prefix storage
            # stays fixed and only current/changed values are recomputed.
            project(self.v[start:length],bank,self.projected[start:length])
        self.canvas=canvas;self.previous_start=current_start;self.length=length
        nu=None if self.squares is None else self.squares[:length].mean(0).sqrt()
        return self.k[:length],None if self.v is None else self.v[:length],nu,start
