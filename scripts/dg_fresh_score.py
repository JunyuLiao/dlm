"""Official functional/numeric scoring and independent source/count joins."""
import argparse,ast,hashlib,json,math,statistics,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c


def code_quality(code,entry):
 result=dict(extracted=bool(code),syntax=False,syntax_error=False,no_code=not bool(code),entry_point=False,substantive=False,docstring_only=False,stub_only=False)
 if not code:return result
 try:tree=ast.parse(code)
 except SyntaxError:result['syntax_error']=True;return result
 result['syntax']=True
 fn=next((n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==entry),None)
 if fn is None:return result
 result['entry_point']=True;body=list(fn.body)
 if body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str):body=body[1:]
 result['docstring_only']=not body
 stub=bool(body) and all(isinstance(x,ast.Pass) or isinstance(x,ast.Expr) and isinstance(x.value,ast.Constant) and x.value.value is Ellipsis or isinstance(x,ast.Raise) and 'NotImplementedError' in ast.unparse(x) for x in body)
 result['stub_only']=stub;result['substantive']=bool(body) and not stub
 return result


def paired(a,b):
 ref={(r['id'],r['seed']):r for r in b};assert len(ref)==len(a)
 clusters=defaultdict(list);gains=losses=0
 for r in a:
  s=ref[r['id'],r['seed']];assert r['prompt_sha256']==s['prompt_sha256'] and r['rng_seed']==s['rng_seed'] and r['cap']==s['cap']
  clusters[r['id']].append(r['correct']-s['correct']);gains+=r['correct']>s['correct'];losses+=r['correct']<s['correct']
 x=np.array([statistics.mean(v) for _,v in sorted(clusters.items())]);rng=np.random.default_rng(738)
 boot=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
 return dict(delta=float(x.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),gains=int(gains),losses=int(losses),question_clusters=len(x))


def score(root,out):
 from scripts import v31_official as official,v27_humaneval as he
 # CPU scorer imports expose no old sparse execution modules.
 numeric,identity=official.aime_numeric_score();he.sandbox_preflight();protocol=c.read(root/'protocol.json')
 for f,d in protocol['sources'].items():assert c.sha(ROOT/f)==d
 out.mkdir(parents=True,exist_ok=False);groups={};audits=[]
 for suite in ['aime26','humaneval']:
  rows=c.read(root/'private/pools'/suite/(suite+'_generation_manifest.json'));data={r['id']:r for r in rows}
  gold=c.read(root/'private/pools/humaneval/gold.json') if suite=='humaneval' else None
  expected={(r['id'],s) for r in rows for s in ([42,43,44] if suite=='aime26' else [42])}
  for arm in c.ARMS:
   leaf=root/'panels'/suite/arm/'attempt001';done=c.read(leaf/'final_complete.json');cal=c.read(leaf/'calibration.json')
   assert done['status']=='complete' and done['panel_protocol_sha256']==c.sha(leaf/'protocol.json')
   assert not cal['accuracy_used'] and not cal['full_retry']
   if cal['trials']:
    assert cal['chosen']==min(cal['trials'],key=lambda t:abs(t['sparsity']-.5));cr=[json.loads(l) for l in (leaf/'calibration/records.jsonl').read_text().splitlines()]
    for t in cal['trials']:
     rr=[r for r in cr if r['candidate']==t['candidate']]
     assert len(rr)==6 and {r['id'] for r in rr}==set(protocol['calibration']['manifests'][suite]['calibration_ids'])
     e=sum(r['counts']['global_eligible'] for r in rr);k=sum(r['counts']['global_kept'] for r in rr)
     assert t['eligible']==e and t['kept']==k and t['sparsity']==1-k/e
   rs=[]
   for shard in range(8):
    d=leaf/'runs'/f'shard{shard:03}'/'attempt001';receipt=c.read(d/'receipt.json');cfg=c.read(d/'config.json')
    assert c.read(d/'final_complete.json')['receipt_sha256']==c.sha(d/'receipt.json')
    assert receipt['records_sha256']==c.sha(d/'records.jsonl') and receipt['private_sha256']==c.sha(d/'private/generation.private.jsonl')
    pub=[json.loads(l) for l in (d/'records.jsonl').read_text().splitlines()];private=[json.loads(l) for l in (d/'private/generation.private.jsonl').read_text().splitlines()]
    assert len(pub)==len(private)==cfg['requests']
    for r,raw in zip(pub,private):
     assert all(r[k]==raw[k] for k in r)
     assert hashlib.sha256(json.dumps(raw['tokens']).encode()).hexdigest()==r['output_sha256']
     row=data[r['id']];assert hashlib.sha256(json.dumps(row['prompt_tokens']).encode()).hexdigest()==r['prompt_sha256']
     assert r['parameter']==cal['chosen']['parameter'] and r['cap']==8192 and r['rng_seed']==c.actual_seed(suite,r['id'],r['seed'])
     counts=r['counts'];assert counts['N']==sum(int(k)*v for k,v in r['canvas_call_histogram'].items())
     assert counts['C']==sum(r['canvas_call_histogram'].values());assert counts['local_kept']==counts['local_eligible']
     assert counts['global_kept']+counts['global_skipped']==counts['global_eligible']
     if arm.startswith('dense_') or arm=='allkept_global_sparse_consumer':assert counts['global_skipped']==0
     if r['allocation']:
      for prefix in ['layer/','head/','qblock/','phase/','length/','position/','support/']:
       values=[v for k,v in r['allocation'].items() if k.startswith(prefix)]
       assert sum(x['eligible'] for x in values)==counts['global_eligible'] and sum(x['kept'] for x in values)==counts['global_kept']
      assert set(k for k in r['allocation'] if k.startswith('layer/'))=={'layer/05','layer/11','layer/17','layer/23','layer/29'}
     if suite=='aime26':correct=float(numeric(he.final_text(raw['text']),row['expected'])['correct']);extra={}
     else:
      problem=gold[r['id']];code,detail=he.extract_code(raw['text'],problem['entry_point']);correct=float(he.run_test(he.program_for(problem,code))[0]) if code else 0.
      extra=dict(code_diagnostics=code_quality(code,problem['entry_point']))
     scored=dict(r,correct=correct,scorer_sha256=protocol['scorers'][suite],**extra);rs.append(scored);c.append(out/'scored_records.jsonl',scored)
    audits.append(dict(suite=suite,arm=arm,shard=shard,records_sha256=receipt['records_sha256']))
   assert len(rs)==len(expected)==done['requests'] and {(r['id'],r['seed']) for r in rs}==expected
   groups[suite,arm]=rs
 summary={};contrasts={}
 for (suite,arm),rs in groups.items():
  n=len(rs);counts=Counter()
  for r in rs:counts.update(r['counts'])
  N,C,T=counts['N'],counts['C'],sum(r['T'] for r in rs);e,k=counts['global_eligible'],counts['global_kept'];local=counts['local_eligible']
  s=dict(requests=n,correct=sum(r['correct'] for r in rs),accuracy=statistics.mean(r['correct'] for r in rs),N=N,C=C,T=T,N_per_request=N/n,C_per_request=C/n,T_per_request=T/n,N_per_C=N/C,
      global_sparsity=1-k/e,overall_denoising_tile_sparsity=(e-k)/(e+local),mean_request_sparsity=statistics.mean(1-r['counts']['global_kept']/r['counts']['global_eligible'] for r in rs),
      EOS=sum(r['finish_reason'] in ('stop','eos') for r in rs),caps=sum(r['finish_reason']=='length' for r in rs),counts=dict(counts),
      calibration= c.read(root/'panels'/suite/arm/'attempt001/calibration.json'),instrumented_seconds=sum(r['instrumented_generation_seconds'] for r in rs),
      per_seed_correct={str(seed):sum(r['correct'] for r in rs if r['seed']==seed) for seed in sorted({r['seed'] for r in rs})})
  if suite=='humaneval':s['code_diagnostics']={k:sum(r['code_diagnostics'][k] for r in rs) for k in rs[0]['code_diagnostics']}
  summary[suite+'/'+arm]=s
  if arm not in c.ARMS[:3]:
   for ref in c.ARMS[:4]:
    if arm!=ref:contrasts[suite+'/'+arm+'/'+ref]=paired(rs,groups[suite,ref])
 c.write(out/'summary.json',summary);c.write(out/'paired.json',contrasts)
 c.write(out/'audit.json',dict(status='pass',shards=audits,requests=sum(map(len,groups.values())),scorer_identity=identity,source_sha256=c.sha(Path(__file__)),
     source_protocol_sha256=c.sha(root/'protocol.json'),private_hash_count_joins=True,accuracy_used_for_calibration=False))
 c.write(out/'final_complete.json',dict(status='complete_official_scoring',records_sha256=c.sha(out/'scored_records.jsonl'),summary_sha256=c.sha(out/'summary.json')))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('out',type=Path);x=a.parse_args();score(x.root.resolve(),x.out.resolve())
