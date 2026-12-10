"""Count actual Triton/CuTe compilation entry and CUDA graph capture."""
class Gate:
    def __init__(self):self.triton=0;self.cute=0;self.capture=0
    def snapshot(self):return {'triton':self.triton,'cute':self.cute,'capture':self.capture}
    def __enter__(self):
        import torch,triton.runtime.jit as jit
        import cutlass.cute as cute
        self.jit=jit;self.cute_module=cute;self.torch=torch
        self.old_jit=jit.JITFunction._do_compile;self.old_cute=cute.compile;self.old_capture=torch.cuda.CUDAGraph.capture_begin
        gate=self
        def compiled(instance,*a,**kw):gate.triton+=1;return gate.old_jit(instance,*a,**kw)
        def cute_compile(*a,**kw):gate.cute+=1;return gate.old_cute(*a,**kw)
        def captured(instance,*a,**kw):gate.capture+=1;return gate.old_capture(instance,*a,**kw)
        jit.JITFunction._do_compile=compiled;cute.compile=cute_compile;torch.cuda.CUDAGraph.capture_begin=captured
        return self
    def __exit__(self,*args):
        self.jit.JITFunction._do_compile=self.old_jit;self.cute_module.compile=self.old_cute;self.torch.cuda.CUDAGraph.capture_begin=self.old_capture
