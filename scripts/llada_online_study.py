"""New immutable online investigation. Old campaigns are read-only dependencies."""
import argparse,hashlib,importlib.util,json,math,os,subprocess,sys,time,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.longbench_multimodel import BASE,PINS,modules,read,rows,write,append,sha,state
from scripts.gpu_reservation import environment
OLD=ROOT/'results/llada_value_refinement_20261108/attempt002'
REVIEW=ROOT/'results/llada_value_refinement_20261108/final_review_20261110/attempt002'
CAPS={'humaneval':1024,'aime26':32768}
CONTROLS=('dense_flash','allkept_fa4','blasst_cti','v2_cti','v2_cti_length','cgate_v2_cti')
IDS={'aime26':['aime26/'+f'{i:02}' for i in (1,2,3,4,6,8,12,13,16,19,24)],
     'humaneval':['humaneval/'+str(i) for i in (0,27,64,68,99,110)]}


def local(name):
    path=ROOT/'experiments/numerical_qk_reuse'/f'{name}.py'
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


def sources():
    paths={n:ROOT/'experiments/numerical_qk_reuse'/f'{n}.py' for n in (
        'llada_online_investigation','llada_online_observer','llada_refinement_runtime','llada_refinement_selectors',
        'llada_refinement_hybrid_kernel','v2_current_tile_init','multi_model_followup_runtime','multi_model_followup_selectors','multi_model_blasst')}
    paths.update(runner=Path(__file__),diagnostic=ROOT/'scripts/llada_online_diagnostic.py',qualification=ROOT/'scripts/llada_online_qualify.py',
        tests=ROOT/'tests/test_llada_online_investigation.py',spec=ROOT/'docs/LLADA_ONLINE_INVESTIGATION_20261110.md',
        scorer=ROOT/'scripts/v31_official.py',he_scorer=ROOT/'scripts/v27_humaneval.py',extraction=ROOT/'scripts/multi_model_score.py',
        loader=ROOT/'scripts/longbench_multimodel.py',reservation=ROOT/'scripts/gpu_reservation.py')
    for n in ('multi_model_attention','multi_model_runtime','v31_value_kernels','v31_value_selectors','v27_fa4'):
        paths['pinned_'+n]=BASE/'private/execution'/PINS['llada22']/'experiments/numerical_qk_reuse'/f'{n}.py'
    paths['sampler']=BASE/'private/models/llada22/modeling_llada2_moe.py'
    return paths


def verify(root):
    p=read(root/'protocol.json');assert p['sources']=={k:sha(v) for k,v in sources().items()},'source drift'
    for suite,d in p['inputs'].items():assert sha(root/'private/data/llada22'/f'{suite}.json')==d
    for n,d in p['model_files'].items():
        st=(root/'private/models/llada22'/n).stat();assert [st.st_size,st.st_mtime_ns]==d['stat']
    environment(ROOT/p['reservation'])
    return p


def prepare(root,lease):
    assert not (root/'protocol.json').exists();(root/'private/data/llada22').mkdir(parents=True)
    for n in ('models','source','compat'):(root/'private'/n).symlink_to((BASE/'private'/n).resolve(),target_is_directory=True)
    for suite in CAPS:(root/'private/data/llada22'/f'{suite}.json').symlink_to((OLD/'private/data/llada22'/f'{suite}.json').resolve())
    old=read(OLD/'protocol.json');models={}
    for n,d in old['model_files'].items():
        f=root/'private/models/llada22'/n;h=hashlib.sha256()
        with f.open('rb') as s:
            for block in iter(lambda:s.read(8*1024*1024),b''):h.update(block)
        assert h.hexdigest()==d['sha256'];models[n]=d
    inventory=read(OLD/'historical_inventory.json')
    for folder in (REVIEW,ROOT/'results/llada_aime_failure_analysis_20261110/attempt001',ROOT/'results/llada_value_causal_proposal_20261110/attempt001'):
        for f in folder.rglob('*'):
            if f.is_file() and 'private' not in f.parts:inventory[str(f.relative_to(ROOT))]=sha(f)
    for key,d in inventory.items():assert sha(ROOT/key)==d
    write(root/'historical_inventory.json',inventory)
    write(root/'protocol.json',dict(status='frozen',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        sources={k:sha(v) for k,v in sources().items()},model_revision=old['model_revision'],model_files=models,
        inputs=old['inputs'],reservation=str(lease.relative_to(ROOT)),selection=old['selection'],focused_ids=IDS,
        thresholds={k:v['parameter'] for k,v in read(REVIEW/'summary.json').items()},caps=CAPS,
        old_protocol_sha256=sha(OLD/'protocol.json'),review_sha256=sha(REVIEW/'final_complete.json'),
        batch_size=1,all_layers=20,query_tile=128,kv_tile=64,reuse=4,carry=False,consumer='unchanged pinned FA4',
        explicit_sdpa='FLASH_ATTENTION',sampler_unchanged=True,calibration_max=8,target=[.48,.52],
        count_only=True,full_panel_retuning=False,first_gate_weight=4,stage='qualified traces and diagnostics',
        selected_capture_rules='first canvas calls1..4 plus first1K/4K/8K crossed, all20layers, summaries only',
        causal_sites='first proposal divergence and first4K if reached, single layer9, sham and reverse',
        monitor_seconds=900))
    verify(root)


def harness(root,arm,trace=False):
    p=verify(root);os.environ.update(HF_MODULES_CACHE=str(root/'private/hf_modules'),TRITON_CACHE_DIR=str(root/'private/triton_cache'))
    attention,worker,cti=modules('llada22');import torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    kernels=local('llada_online_investigation');observer=local('llada_online_observer')
    followup=local('multi_model_followup_runtime');sel=local('multi_model_followup_selectors')
    blasst=local('multi_model_blasst');refine=local('llada_refinement_selectors');rtmod=local('llada_refinement_runtime')
    h=worker.ModelHarness(root,'llada22').load(install=False)
    gate=followup.NativeCgate() if 'cgate' in arm else None
    obs,receipt=observer.install(h,followup,gate,execution_reset='execution' in arm);obs.enabled=trace
    if gate is not None and ('scalar' in arm or 'permute' in arm):
        begin=gate.begin
        def changed(length,device):
            w=begin(length,device)
            gate.weights=w.mean(-1,keepdim=True).expand_as(w).contiguous() if 'scalar' in arm else w.roll(1,-1)
            return gate.weights
        gate.begin=changed
    mapped=arm if arm in CONTROLS else 'v2_cti_length' if 'length' in arm else 'v2_cti'
    if gate is not None:mapped='cgate_v2_cti'
    h.runtime.arm='dense_native' if arm=='dense_flash' else 'allkept_fa4' if arm=='allkept_fa4' else 'value_v2_gaussian32_reuse_r4'
    if 'full128' in arm:
        def fullproject(v,layer):
            h.runtime.counts['full_value_statistic_tokens']+=v.shape[1]*v.shape[2]
            return v.float(),v[0].float().square().sum(-1).mean(-1).sqrt().clamp_min(1e-12)
        h.runtime.project=fullproject
        original_stats=attention.statistics_cuda
        def stats(q,k,z,nu,scale,jt):return kernels.statistics(q,k,z,scale) if z.shape[-1]==128 else original_stats(q,k,z,nu,scale,jt)
        attention.statistics_cuda=stats
        def online(s,tau,preserve,mandatory,held,sticky):
            if arm=='value_full128_cumulative_bound_r4':return (kernels.cumulative(s,tau)[0],None,None,None)
            return kernels.online(s,tau,preserve)
        cti=types.SimpleNamespace(current_tile_cuda=online)
    if arm=='v2_cti_length_retained_r4':
        def retained(s,tau,preserve,mandatory,held,sticky):return refine.retained_cuda(s,tau,mandatory)
        cti=types.SimpleNamespace(current_tile_cuda=retained)
    adapter=rtmod.Adapter(h,attention,cti,sel,blasst,refine,mapped,gate,h.runtime.attention)
    adapter.method_name=arm
    return h,worker,adapter,obs,receipt,kernels


def generate(h,worker,a,obs,row,suite,seed):
    from torch.nn.attention import sdpa_kernel,SDPBackend
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):pub,priv=worker.run_cell(h,row,CAPS[suite],seed)
    pub['counts']=dict(h.runtime.counts);audit=a.finish();pub['counts']=dict(h.runtime.counts)
    pub.update(audit,model='llada22',suite=suite,arm=a.method_name,parameter=a.parameter,
               observer_counts=dict(obs.counts));priv.update(pub)
    return pub,priv


def trace(root,arm,suite):
    p=verify(root);leaf=root/'traces'/suite/arm/'attempt001';leaf.mkdir(parents=True,exist_ok=False)
    write(leaf/'protocol.json',dict(status='frozen',root_protocol_sha256=sha(root/'protocol.json'),arm=arm,suite=suite,
        ids=p['focused_ids'][suite],seeds=[42],threshold=p['thresholds'][suite+'/'+arm],no_sampler_writes=True))
    h,worker,a,obs,receipt,kernels=harness(root,arm,True)
    write(leaf/'observer_AST_receipt.json',receipt)
    data={r['id']:r for r in read(root/'private/data/llada22'/f'{suite}.json')};historic=rows(REVIEW/'scored_records.jsonl')
    from scripts.llada_online_diagnostic import Diagnostics
    diagnostic=Diagnostics(root,leaf,h,a,obs,kernels);a.snapshots=diagnostic.capture
    for id_ in p['focused_ids'][suite]:
        diagnostic.reset(id_);a.parameter=p['thresholds'][suite+'/'+arm]
        pub,priv=generate(h,worker,a,obs,data[id_],suite,42)
        old=next(x for x in historic if (x['suite'],x['arm'],x['id'],x['seed'])==(suite,arm,id_,42))
        matches={f:pub[f]==old[f] for f in ('output_sha256','output_tokens','finished','prompt_tokens')}
        for f in ('denoising_forwards','canvases','eligible_tiles','kept_tiles'):matches[f]=pub['counts'][f]==old['counts'][f]
        pub['historical_replay']=matches;assert all(matches.values()),(arm,id_,matches)
        append(leaf/'records.jsonl',pub);append(leaf/'private/generation.private.jsonl',priv)
        append(leaf/'private/events.private.jsonl',dict(id=id_,seed=42,events=obs.events))
        diagnostic.finish()
        state(root/'private/progress.json',dict(stage='trace',suite=suite,arm=arm,id=id_,completed=id_))
        print(json.dumps({'trace':suite,'arm':arm,'id':id_,'N':pub['counts']['denoising_forwards'],'T':pub['output_tokens'],'replay':True}),flush=True)
    write(leaf/'final_complete.json',dict(status='complete',requests=len(data.keys()&set(p['focused_ids'][suite])),
        historical_output_counts_exact=True,root_protocol_sha256=sha(root/'protocol.json')))


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('mode',choices=['prepare','qualification','trace']);arg.add_argument('root',type=Path)
    arg.add_argument('--lease',type=Path);arg.add_argument('--arm');arg.add_argument('--suite',choices=CAPS);x=arg.parse_args();root=x.root.resolve()
    if x.mode=='prepare':prepare(root,x.lease.resolve())
    elif x.mode=='qualification':
        from scripts.llada_online_qualify import run
        run(root)
    else:trace(root,x.arm,x.suite)
