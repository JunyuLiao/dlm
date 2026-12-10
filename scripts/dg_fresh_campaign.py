"""Fresh source-bound, count-only calibrated native panels. No old sparse imports."""
import os
os.environ.update(VLLM_USE_V2_MODEL_RUNNER='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_WORKER_MULTIPROC_METHOD='fork',TOKENIZERS_PARALLELISM='false')
import argparse,datetime,hashlib,json,math,random,sys,time,subprocess,importlib.metadata
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment,start_ticks

ARMS=('dense_full_native_fix51994','dense_piecewise_native','allkept_global_sparse_consumer','mass_top_half_r4','v2_cti_r4','blasst_cti_r4','v2_cti_length_r4','v2_cti_cgate_r4','cumulative_d512_r4')
POOLS=ROOT/'results/current_tile_multimodel_20261103/attempt001/private/pools/diffusiongemma'
MODEL=Path('/home/exouser/.cache/huggingface/hub/models--google--diffusiongemma-26B-A4B-it/snapshots/f7f5b7f5fa82ffc52addd066915886d497f5517b')
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for data in iter(lambda:f.read(8*1024**2),b''):h.update(data)
 return h.hexdigest()
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')
def append(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:f.write(json.dumps(x)+'\n')
def state(p,x):
 temp=p.with_suffix('.tmp');temp.write_text(json.dumps(x,indent=2)+'\n');temp.replace(p)
def sources():
 paths=[*(ROOT/'experiments/diffusiongemma_fresh_20261113').glob('*.py'),Path(__file__),ROOT/'scripts/gpu_reservation.py',ROOT/'scripts/v31_official.py',ROOT/'scripts/v27_humaneval.py',
        ROOT/'scripts/dg_fresh_queue.py',ROOT/'scripts/dg_fresh_score.py',ROOT/'scripts/dg_fresh_clean_timing.py',ROOT/'scripts/dg_fresh_operator_diagnostic.py']
 return {str(p.relative_to(ROOT)):sha(p) for p in paths}
def actual_seed(suite,id_,seed):return int.from_bytes(hashlib.sha256(f'dg_fresh|{suite}|{id_}|{seed}'.encode()).digest()[:4],'big')%(2**31)
def verify(root):
 p=read(root/'protocol.json');assert p['sources']==sources(),'source drift'
 for suite,d in p['inputs'].items():assert sha(root/'private/pools'/suite/(suite+'_generation_manifest.json'))==d
 for f,d in p['model_files'].items():
  st=(MODEL/f).stat();assert [st.st_size,st.st_mtime_ns]==d['stat']
 environment(ROOT/p['reservation']);return p


def prepare(root,development,decision):
 assert read(decision)['status']=='qualified_final_source'
 assert read(ROOT/read(decision)['full_qualification']/'final_complete.json')['status']=='pass'
 root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir();(root/'private/pools').symlink_to(POOLS,target_is_directory=True)
 model={}
 for f in MODEL.iterdir():
  if f.is_file() and f.suffix in ('.json','.safetensors','.model'):
   st=f.stat();model[f.name]=dict(sha256=sha(f),stat=[st.st_size,st.st_mtime_ns])
 inputs={s:sha(POOLS/s/(s+'_generation_manifest.json')) for s in ('aime26','humaneval')}
 manifests=read(development/'development_manifest.json')
 import torch
 bank_hashes={}
 for layer in (5,11,17,23,29):
  generator=torch.Generator(device='cpu').manual_seed(1729+layer)
  bank=torch.randn((2,512,32),generator=generator)/math.sqrt(32)
  bank_hashes[str(layer)]=hashlib.sha256(bank.numpy().tobytes()).hexdigest()
 packages={name:importlib.metadata.version(name) for name in ('torch','vllm','triton','transformers')}
 site=Path(__import__('importlib.util',fromlist=['find_spec']).find_spec('vllm').origin).parent
 upstream_files=['model_executor/models/diffusion_gemma.py','model_executor/models/gemma4.py','v1/attention/backends/flash_attn.py','vllm_flash_attn/cute/interface.py','vllm_flash_attn/cute/flash_fwd_sm90.py']
 write(root/'protocol.json',dict(status='frozen_before_calibration',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sources=sources(),
    model_revision=MODEL.name,model_files=model,inputs=inputs,packages=packages,upstream_sources={name:sha(site/name) for name in upstream_files},
    gaussian_bank_sha256=bank_hashes,bank_construction='CPU torch.Generator seed1729+layer, shape[2,512,32], float32 Normal(0,1)/sqrt32; copied to device; sampler RNG untouched',
    scorers={s:sha(ROOT/'scripts'/f) for s,f in [('aime26','v31_official.py'),('humaneval','v27_humaneval.py')]},
    reservation=str((development.parent/'reservation/attempt001').relative_to(ROOT)),development=str(development.relative_to(ROOT)),qualified_decision_sha256=sha(decision),
    arms=ARMS,expected_full_requests=2286,cap=8192,thinking=True,canvas=256,Q=128,KV=64,global_layers=[5,11,17,23,29],dimension=512,
    numerical_runtime=dict(mode_sparse='PIECEWISE',dense_full='FULL',compiler_backend='eager',custom_ops=['all'],
       runtime_amendment='Default Inductor failed native cross-process logits gate; graph-preserving eager backend qualified separately.',
       max_model_len=12288,kv_cache_bytes=6*1024**3,batch=1,seed_law='int(sha256(dg_fresh|suite|id|seed) first4 bytes big) %2**31',reuse='calls1/5/9 resetcanvas/request, no sticky/carry'),
    calibration=dict(manifests=manifests,target=[.48,.52],max_candidates=10,accuracy_used=False,full_retry=False,
      search='initial log parameter, bounds initial±12; bounded count-only bisection proposals; retain all trials, closest measured pooled count selected',
      initial={'v2_cti_r4':.003,'v2_cti_length_r4':.03,'v2_cti_cgate_r4':.01,'blasst_cti_r4':6.,'cumulative_d512_r4':.05}),
    exploratory_previously_examined=True,independence='All sparse sources freshly derived in new namespace; native/runtime/FA primitives/scorers/pools/reservation reused only'))
 print('protocol frozen',sha(root/'protocol.json'),flush=True)


def panel(root,arm,suite):
 import torch
 from experiments.diffusiongemma_fresh_20261113 import native,runtime
 from vllm import SamplingParams
 p=verify(root);leaf=root/'panels'/suite/arm/'attempt001';leaf.mkdir(parents=True,exist_ok=False);(leaf/'private').mkdir()
 write(leaf/'protocol.json',dict(status='frozen',root_protocol_sha256=sha(root/'protocol.json'),arm=arm,suite=suite,cap=8192,seeds=[42,43,44] if suite=='aime26' else [42]))
 os.environ.update(environment(ROOT/p['reservation']));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 rt=runtime.Runtime(arm);integration=runtime.install(rt);captures=[0];capture_begin=torch.cuda.CUDAGraph.capture_begin
 def capture(self,*a,**kw):captures[0]+=1;return capture_begin(self,*a,**kw)
 torch.cuda.CUDAGraph.capture_begin=capture
 llm=native.build('FULL' if arm=='dense_full_native_fix51994' else 'PIECEWISE')
 rows=read(root/'private/pools'/suite/(suite+'_generation_manifest.json'));by={r['id']:r for r in rows}
 assert len(rows)==len(by)==(30 if suite=='aime26' else 164)
 forbidden=[n for n in sys.modules if n.startswith('experiments.') and not n.startswith('experiments.diffusiongemma_fresh_20261113')]
 assert not forbidden,('nonallowlisted sparse import',forbidden)
 write(leaf/'import_receipt.json',dict(integration=integration,project_modules=sorted(n for n in sys.modules if n.startswith(('experiments.','scripts.'))),sources=p['sources']))
 diagnostic={'enabled':False,'seen':set(),'states':[]}
 def snapshot(state,q,k,v,layer,scale):
  if not diagnostic['enabled'] or layer!=5:return
  event='first_canvas_call'+str(state.call) if state.canvas==1 and state.call<=5 else 'later_canvas' if state.canvas==2 and state.call==1 else None
  for edge in (1024,4096,8192):
   if k.shape[0]>=edge and 'cross'+str(edge) not in diagnostic['seen']:event='cross'+str(edge);break
  if event is None or event in diagnostic['seen']:return
  diagnostic['seen'].add(event);name=f'state{len(diagnostic["states"]):03}.pt';target=leaf/'private/diagnostics'/name;target.parent.mkdir(parents=True,exist_ok=True)
  signature=(layer,k.shape[0],q.shape[0],state.current_start,state.current_end);entry=state.maps.get(signature)
  torch.save(dict(q=q.detach().cpu(),k=k.detach().cpu(),v=v.detach().cpu(),scale=scale,
    current_start=state.current_start,current_end=state.current_end,call=state.call,canvas=state.canvas,
    weights=state.gate.weights(q.shape[0],q.device).detach().cpu(),held_mask=entry['keep'].detach().cpu() if entry else None,
    current_is_refresh=(state.call-1)%4==0 or entry is None,mask_age=(state.call-1)%4),target)
  diagnostic['states'].append(dict(event=event,layer=layer,length=k.shape[0],call=state.call,canvas=state.canvas,file=name))
 rt.snapshot=snapshot
 def generate(row,seed,parameter,phase):
  rng=actual_seed(suite,row['id'],seed);random.seed(rng);np.random.seed(rng);torch.manual_seed(rng);torch.cuda.manual_seed_all(rng)
  rt.parameter=parameter;rt.reset(len(row['prompt_tokens']));native.STATE.update(active=True,calls=[]);before=captures[0]
  diagnostic['enabled']=phase=='full' and row['id']==rows[0]['id'] and seed==42
  torch.cuda.reset_peak_memory_stats();gpu_start=torch.cuda.Event(enable_timing=True);gpu_end=torch.cuda.Event(enable_timing=True)
  gpu_start.record();start=time.time()
  response=llm.generate([{'prompt_token_ids':row['prompt_tokens']}],SamplingParams(max_tokens=8192,temperature=1.),use_tqdm=False)[0].outputs[0]
  gpu_end.record();torch.cuda.synchronize();seconds=time.time()-start;native.STATE['active']=False
  metrics=rt.finish();counts=metrics['counts'];assert counts['N']==sum(int(k)*v for k,v in metrics['canvas_call_histogram'].items())
  assert counts['C']==sum(metrics['canvas_call_histogram'].values())
  for prefix in ['layer/','head/','qblock/','phase/','length/','position/','support/']:
   if metrics['allocation']:
    a=[v for k,v in metrics['allocation'].items() if k.startswith(prefix)]
    assert sum(x['eligible'] for x in a)==counts['global_eligible'] and sum(x['kept'] for x in a)==counts['global_kept']
  tokens=list(response.token_ids);record=dict(id=row['id'],seed=seed,rng_seed=rng,arm=arm,suite=suite,phase=phase,parameter=parameter,
    prompt_sha256=hashlib.sha256(json.dumps(row['prompt_tokens']).encode()).hexdigest(),prompt_tokens=len(row['prompt_tokens']),
    output_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),T=len(tokens),finish_reason=response.finish_reason,cap=8192,
    instrumented_generation_seconds=seconds,cuda_request_span_seconds=gpu_start.elapsed_time(gpu_end)/1000,
    gpu_span_definition='CUDA event request span includes scheduling gaps; not GPU busy time or isolated denoising span',
    peak_allocated_bytes=torch.cuda.max_memory_allocated(),captures_inside=captures[0]-before,
    protocol_sha256=sha(root/'protocol.json'),panel_protocol_sha256=sha(leaf/'protocol.json'),**metrics)
  record['diagnostic_capture_enabled']=diagnostic['enabled']
  return record,dict(record,text=response.text,tokens=tokens)
 # Fixed unscored warmup; its duplicate qualifies same-arm native reproducibility.
 warm=rows[0];a,raw=generate(warm,42,0.,'warmup');b,raw=generate(warm,42,0.,'warmup')
 assert a['output_sha256']==b['output_sha256'] and a['counts']==b['counts']
 write(leaf/'warmup_receipt.json',dict(output_sha256=b['output_sha256'],counts=b['counts'],replay_exact=True,captures_inside_second=b['captures_inside']))
 threshold_arm=arm in p['calibration']['initial'];trials=[]
 if threshold_arm:
  initial=p['calibration']['initial'][arm];logparam=initial if arm=='blasst_cti_r4' else math.log(initial);low,high=logparam-12,logparam+12
  for trial in range(10):
   parameter=logparam if arm=='blasst_cti_r4' else math.exp(logparam);rs=[]
   for id_ in p['calibration']['manifests'][suite]['calibration_ids']:
    r,raw=generate(by[id_],42,parameter,'calibration');append(leaf/'calibration/records.jsonl',dict(r,candidate=trial));append(leaf/'calibration/private/generation.private.jsonl',dict(raw,candidate=trial));rs.append(r)
   eligible=sum(r['counts']['global_eligible'] for r in rs);kept=sum(r['counts']['global_kept'] for r in rs);sp=1-kept/eligible
   point=dict(candidate=trial,parameter=parameter,log_parameter=logparam,eligible=eligible,kept=kept,sparsity=sp);trials.append(point)
   state(root/'private/progress.json',dict(arm=arm,suite=suite,phase='calibration',trial=trial,sparsity=sp))
   if .48<=sp<=.52:break
   if sp<.5:low=logparam
   else:high=logparam
   logparam=(low+high)/2
  chosen=min(trials,key=lambda r:abs(r['sparsity']-.5))
 else:chosen=dict(parameter=0.,sparsity=None)
 write(leaf/'calibration.json',dict(accuracy_used=False,full_retry=False,trials=trials,chosen=chosen,selection='closest pooled GLOBAL actual sparsity, mandatory included'))
 cells=[(row,s) for row in rows for s in ([42,43,44] if suite=='aime26' else [42])]
 for shard in range(8):
  d=leaf/'runs'/f'shard{shard:03}'/'attempt001';d.mkdir(parents=True,exist_ok=False)
  write(d/'config.json',dict(panel_protocol_sha256=sha(leaf/'protocol.json'),input_sha256=p['inputs'][suite],parameter=chosen['parameter'],requests=sum(i%8==shard for i in range(len(cells)))))
  for i,(row,seed) in enumerate(cells):
   if i%8!=shard:continue
   r,raw=generate(row,seed,chosen['parameter'],'full');append(d/'records.jsonl',r);append(d/'private/generation.private.jsonl',raw)
   state(root/'private/progress.json',dict(arm=arm,suite=suite,phase='full',shard=shard,completed_in_shard=sum(1 for _ in (d/'records.jsonl').open()),id=row['id'],seed=seed))
  write(d/'receipt.json',dict(status='complete',records_sha256=sha(d/'records.jsonl'),private_sha256=sha(d/'private/generation.private.jsonl'),config_sha256=sha(d/'config.json')))
  write(d/'final_complete.json',dict(status='complete',receipt_sha256=sha(d/'receipt.json')))
 write(leaf/'diagnostic_capture_manifest.json',dict(states=diagnostic['states'],scope='first full request seed42, GLOBAL5 only; common-state/held diagnostic, not an accuracy-selected subset'))
 verify(root);write(leaf/'final_complete.json',dict(status='complete',requests=len(cells),panel_protocol_sha256=sha(leaf/'protocol.json'),calibration_sha256=sha(leaf/'calibration.json'),source_verified=True))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','panel']);a.add_argument('root',type=Path);a.add_argument('--development',type=Path);a.add_argument('--decision',type=Path);a.add_argument('--arm',choices=ARMS);a.add_argument('--suite',choices=['aime26','humaneval']);x=a.parse_args()
 if x.mode=='prepare':prepare(x.root.resolve(),x.development.resolve(),x.decision.resolve())
 else:panel(x.root.resolve(),x.arm,x.suite)
