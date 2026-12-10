"""Frozen seven-arm LLaDA2.2-mini RULER4K experiment."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/ruler/global70")]
from cohort import cohort, scorer_identity, digest
from scripts.gpu_reservation import environment
from scripts.longbench_multimodel import read, sha, write, append
from scripts.ruler import llada4k_runtime as rt

STUDY = ROOT / "results/llada22_ruler4k130_s70_20261120"
LEASE = STUDY / "reservation/attempt001"
CAP = 8192
START = {rt.BLASST: 7., rt.V2: math.log(.08), rt.BOUND: math.log(.2)}
TOLERANCE = .005
MAX_TRIALS = 12
OFFSETS = (0., 1., -1., 2., -2., 4., -4., 8., -8., 12., -12.)


def source_paths():
    files = [Path(__file__), Path(rt.__file__), STUDY/"README.md",
             ROOT/"scripts/gpu_reservation.py", ROOT/"scripts/longbench_multimodel.py",
             ROOT/"scripts/llada_online_study.py", ROOT/"scripts/llada_value_compile_gate.py",
             ROOT/"scripts/ruler/global70/cohort.py", ROOT/"scripts/ruler/global70/review.py",
             ROOT/"scripts/ruler/llada4k_review.py"]
    files.extend((ROOT/"experiments/llada22_ruler4k_20261120").glob("*.py"))
    base = ROOT/"experiments/numerical_qk_reuse"
    files.extend(base/(name+".py") for name in ("llada_value_online", "llada_value_kv_pool",
                 "llada_online_investigation", "v2_current_tile_init", "multi_model_followup_selectors"))
    files.extend((rt.SNAPSHOT/"experiments/numerical_qk_reuse"/(name+".py")) for name in
                 ("multi_model_attention", "multi_model_runtime", "v31_value_kernels", "v31_value_selectors", "v31_value_summary", "v27_fa4"))
    files.append(rt.SNAPSHOT/"scripts/multi_model_worker.py")
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def env():
    os.environ.update(environment(LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    for key, folder in (("HF_MODULES_CACHE", "hf_modules"), ("TRITON_CACHE_DIR", "triton"),
                        ("CUDA_CACHE_PATH", "cuda_cache"), ("TORCHINDUCTOR_CACHE_DIR", "inductor")):
        os.environ[key] = str(LEASE/"private"/folder)


def identity():
    import importlib.metadata as meta
    import importlib.util as util
    old = read(rt.BASE/"llada22_model_identity.json")
    paths = {}
    for name, ref in old["files"].items():
        file = rt.MODEL/name
        st = file.stat()
        assert st.st_size == ref["bytes"], name
        paths[name] = {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": ref["sha256"]}
        if not name.endswith(".safetensors"):
            assert sha(file) == ref["sha256"], name
    vllm = Path(util.find_spec("vllm").origin).parent
    software = {name:meta.version(name) for name in ("torch","triton","transformers","vllm","tokenizers","nvidia-cutlass-dsl")}
    return dict(model_revision=old["revision"], model=old["repo_id"], files=paths, packages=software,
                python=sha(Path(sys.executable).resolve()), fa4={name:sha(vllm/"vllm_flash_attn/cute"/name)
                   for name in ("interface.py","flash_fwd_sm90.py","block_sparsity.py")}, scorer=scorer_identity())


def prepare(out):
    from transformers import AutoTokenizer
    private = out/"private"
    private.mkdir(parents=True, exist_ok=False, mode=0o700)
    os.environ["HF_MODULES_CACHE"] = str(private/"hf_modules")
    tok = AutoTokenizer.from_pretrained(rt.MODEL, trust_remote_code=True)
    report = {}
    seen = set()
    for split in ("development", "calibration", "final"):
        prepared = []
        for row in cohort(split):
            assert row["id"] not in seen and digest(row["prompt"].encode()) == row["prompt_hash"]
            seen.add(row["id"])
            # The archived prompt already includes the official answer cue.
            ids = tok.apply_chat_template([{"role":"user","content":row["prompt"]}],
                                          add_generation_prompt=True, tokenize=True)
            if hasattr(ids, "input_ids"):
                ids = ids.input_ids
            assert len(ids) + row["generation_budget"] + 32 <= CAP
            prepared.append(dict(id=row["id"], task=row["task"], prompt=row["prompt"], ids=ids,
                                 budget=row["generation_budget"], seed=42,
                                 prompt_sha256=row["prompt_hash"], input_sha256=digest(json.dumps(ids).encode())))
        path = private/(split+".json")
        write(path, prepared)
        report[split] = dict(n=len(prepared), split_sha256=sha(path), per_task=dict(Counter(r["task"] for r in prepared)),
                             minimum_tokens=min(len(x["ids"]) for x in prepared),
                             maximum_tokens=max(len(x["ids"]) for x in prepared))
    model = rt.MODEL
    write(out/"receipt.json", dict(splits=report, tokenizer_sha256=sha(model/"tokenizer.json"),
          template_sha256=sha(model/"chat_template.jinja"), prompt_cue="preserved in the archived prompt text",
          scorer=scorer_identity()))


def inputs(out, split):
    file = out/"private"/(split+".json")
    assert sha(file) == read(out/"receipt.json")["splits"][split]["split_sha256"]
    return read(file)


def request(h, a, row, mode):
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend

    a.audit, a.profile = mode != "clean", mode == "audit"
    torch.cuda.synchronize()
    start = time.perf_counter()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        result = h.generate(row["prompt"], row["budget"], row["seed"])
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    count, blocks = a.finish()
    tokens = result["tokens"]
    assert len(tokens) <= row["budget"]
    assert result["prompt_tokens"] == len(row["ids"])
    assert count["total_model_forwards"] == sum(count[k] for k in (
        "prefill_model_forwards","commit_model_forwards","denoising_forwards"))
    assert count["denoising_forwards"] > 0
    assert all(0 < x <= 1000 for x in blocks)
    spans, calls = Counter(), Counter()
    for phase, begin, end in a.events:
        spans[phase] += begin.elapsed_time(end)/1000
        calls[phase] += 1
    out = dict(id=row["id"],task=row["task"],arm=a.arm,seed=row["seed"],T=len(tokens),
               budget=row["budget"],input_sha256=row["input_sha256"],prompt_tokens=result["prompt_tokens"],
               output_sha256=digest(json.dumps(tokens).encode()),eos=result["finished"],
               counts=count,block_calls=blocks,mode=mode,seconds=seconds,generation_seconds=a.generation_seconds)
    if mode=="audit":
        out.update(attention_spans_seconds=dict(spans),attention_span_calls=dict(calls))
    return out, dict(id=row["id"],prediction=result["text"],tokens=tokens,output_sha256=out["output_sha256"])


def worker(out, stage_kv=True):
    env()
    private=out/"private"
    private.mkdir(parents=True,exist_ok=True,mode=0o700)
    (private/"models").symlink_to(rt.MODEL.parent, target_is_directory=True)
    h,a=rt.build(out,stage_kv=stage_kv)
    return h,a


def replay(a, b):
    assert all(a[k]==b[k] for k in ("id","T","output_sha256","eos","block_calls")), (
        a["id"],a["arm"], "trajectory mismatch", a["block_calls"], b["block_calls"])
    keys=("denoising_forwards","canvases","structural_edit_events","total_model_forwards")
    assert all(a["counts"][k]==b["counts"][k] for k in keys)


def audit_pair(h, a, row, gate, warmup=False):
    first, raw=request(h,a,row,"audit")
    if warmup:
        warm,_=request(h,a,row,"clean")
        replay(first,warm)
    for attempt in range(2):
        before=gate.snapshot()
        other,_=request(h,a,row,"clean")
        after=gate.snapshot()
        replay(first,other)
        if before==after:
            other["timed_compile_capture"]={k:after[k]-before[k] for k in after}
            other["discarded_compiling_replays"]=attempt
            return first,other,raw
    raise RuntimeError((a.arm,row["id"],"repeated compile or capture in clean replay"))


def qualify(out, data):
    from scripts.llada_value_compile_gate import Gate
    import statistics
    out.mkdir(parents=True,exist_ok=False)
    h,a=worker(out)
    dev=inputs(data,"development")
    for row in dev:
        assert h.encode(row["prompt"])==row["ids"]
    options={}
    controls={}
    with Gate() as gate:
        for arm in rt.ARMS:
            a.arm=arm
            a.parameter=START[arm] if arm==rt.BLASST else math.exp(START[arm]) if arm in START else 0.
            for i, row in enumerate(dev):
                audit,clean,_=audit_pair(h,a,row,gate,warmup=i==0)
                append(out/"records.jsonl",dict(audit=audit,clean=clean))
                if arm in rt.ADAPTIVE:
                    a.check_support=True
                    same_state,_=request(h,a,row,"audit")
                    a.check_support=False
                    mismatches=same_state["counts"]["different_reference_support_tiles"]
                    append(out/"support_check.jsonl",dict(arm=arm,id=row["id"],different_tiles=mismatches,
                           refresh_tiles=audit["counts"]["refresh_eligible_tiles"]))
                    assert mismatches==0,(arm,row["id"],mismatches)
                    key=arm+"_refresh"
                    for label,span in (("baseline","reference_discovery"),("optimized","complete_discovery")):
                        panel=same_state if label=="baseline" else audit
                        v=panel["attention_spans_seconds"][span]/panel["attention_span_calls"][span]
                        options.setdefault(key,{}).setdefault(label,[]).append(v)
                    replay(audit,same_state)
                elif arm==rt.DENSE:
                    h._llada_forward=a.original_forward
                    unmodified,_=request(h,a,row,"clean")
                    h._llada_forward=a.fast_forward
                    replay(clean,unmodified)
                    controls[row["id"]]=True
    write(out/"final_complete.json",dict(status="qualified",sources=source_paths(), environment=identity(),
          input_receipt_sha256=sha(data/"receipt.json"),records_sha256=sha(out/"records.jsonl"),
          support_check_sha256=sha(out/"support_check.jsonl"),native_forward_parity_requests=len(controls),
          arms=list(rt.ARMS),development_requests=13,
          optimized_refresh_mean_seconds={k:{name:statistics.mean(v) for name,v in x.items()} for k,x in options.items()},
          qualification="audit/clean token and trajectory replay, zero timed compile/capture, native forward parity and same-state threshold selector support parity"))


def freeze(root, data, qualification):
    q=read(qualification/"final_complete.json")
    assert q["sources"]==source_paths() and q["environment"]==identity()
    assert q["input_receipt_sha256"]==sha(data/"receipt.json")
    assert q["records_sha256"]==sha(qualification/"records.jsonl")
    assert q["support_check_sha256"]==sha(qualification/"support_check.jsonl")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    for path, digest_value in source_paths().items():
        if "/private/" not in path:
            assert digest(subprocess.check_output(["git","show",f"{commit}:{path}"]))==digest_value,path
    environment(LEASE)
    root.mkdir(parents=True,exist_ok=False)
    write(root/"protocol.json",dict(status="frozen", source_commit=commit, sources=source_paths(),
          environment=identity(), lease_sha256=sha(LEASE/"lease.json"), data=str(data.relative_to(ROOT)),
          qualification=str(qualification.relative_to(ROOT)), qualification_sha256=sha(qualification/"final_complete.json"),
          input_receipt_sha256=sha(data/"receipt.json"), stages=[rt.REFERENCE,rt.ADAPTIVE],
          sampler=dict(native=True,block=32,steps=32,m2t=.5,t2t=0,max_post_steps=16,temperature=0,eos_early_stop=True),
          model_scope=dict(layers=20,live_queries=32,logical_query=128,kv_tile=64,value_width=128,refresh=4,edit_reset=True),
          calibration=dict(requests_per_trial=26,starts=START,offsets=OFFSETS,max_trials=MAX_TRIALS,
                           tolerance=TOLERANCE,selection="min absolute distance to frozen mass sparsity; first tie"),
          primary_requests=910,clean_replays=910,seed=42))


def verify(root):
    p=read(root/"protocol.json")
    assert p["sources"]==source_paths() and p["environment"]==identity()
    assert p["lease_sha256"]==sha(LEASE/"lease.json")
    assert p["input_receipt_sha256"]==sha(ROOT/p["data"]/"receipt.json")
    assert p["qualification_sha256"]==sha(ROOT/p["qualification"]/"final_complete.json")
    return p


def pooled(counts):
    e=sum(x["eligible_tiles"] for x in counts);k=sum(x["kept_tiles"] for x in counts)
    assert 0<=k<=e and e
    return dict(eligible_tiles=e,kept_tiles=k,sparsity=1-k/e)


def next_point(trials, start, target):
    by_x=sorted(trials,key=lambda j:j["x"])
    bounds=[(b["x"]-a["x"],a["x"],b["x"]) for a,b in zip(by_x,by_x[1:])
            if (a["sparsity"]-target)*(b["sparsity"]-target)<0.]
    if bounds:
        _,lo,hi=min(bounds)
        return (lo+hi)/2
    used={x["x"] for x in by_x}
    return next((start+off for off in OFFSETS if start+off not in used),None)


def calibrate(root, h, a, data, arm):
    ref=read(root/"reference_work.json")
    out=root/"calibration"/arm
    out.mkdir(parents=True,exist_ok=False)
    a.arm=arm
    target=ref["sparsity"]
    trials=[]
    for i in range(MAX_TRIALS):
        x=next_point(trials,START[arm],target)
        if x is None:break
        a.parameter=x if arm==rt.BLASST else math.exp(x)
        records=[]
        for row in inputs(data,"calibration"):
            result,_=request(h,a,row,"calibration")
            count={k:result["counts"][k] for k in ("eligible_tiles","kept_tiles")}
            records.append(count)
            append(out/"counts.jsonl",dict(id=row["id"],trial=i,**count))
        trial=dict(index=i,x=x,parameter=a.parameter,**pooled(records))
        append(out/"trials.jsonl",trial);trials.append(trial)
        print(arm,trial,flush=True)
        if abs(trial["sparsity"]-target)<=TOLERANCE:break
    best=min(trials,key=lambda t:abs(t["sparsity"]-target))
    write(out/"selected.json",dict(**best,reference_sha256=sha(root/"reference_work.json"),
          counts_sha256=sha(out/"counts.jsonl"),trials_sha256=sha(out/"trials.jsonl"),
          requests=len(trials)*26,accuracy_used=False))


def shard(data,number):
    counter=Counter()
    for row in inputs(data,"final"):
        match = counter[row["task"]]%2==number
        counter[row["task"]]+=1
        if match:yield row


def panel(root,h,a,data,arm,number,gate):
    leaf=root/"panels"/arm/f"shard{number+1:03}"/"attempt001"
    (leaf/"private").mkdir(parents=True,exist_ok=False,mode=0o700)
    a.arm=arm
    if arm in rt.ADAPTIVE:
        parameter=root/"calibration"/arm/"selected.json"
        assert sha(parameter)==read(root/"threshold_barrier.json")[arm]
        a.parameter=read(parameter)["parameter"]
    else:a.parameter=0.
    write(leaf/"config.json",dict(arm=arm,shard=number,parameter=a.parameter,
          protocol_sha256=sha(root/"protocol.json")))
    for i, row in enumerate(shard(data,number)):
        audit,clean,raw=audit_pair(h,a,row,gate,warmup=i==0)
        append(leaf/"audit.jsonl", audit)
        append(leaf/"clean.jsonl", clean)
        append(leaf/"private/generations.jsonl",raw)
    write(leaf/"final_complete.json",dict(n=65,raw_sha256=sha(leaf/"private/generations.jsonl"),
          **{f"{p}_sha256":sha(leaf/f"{p}.jsonl") for p in ("audit","clean")}))
    print("complete",arm,number,flush=True)


def execute(root):
    p=verify(root)
    h,a=worker(root)
    data=ROOT/p["data"]
    from scripts.llada_value_compile_gate import Gate
    with Gate() as gate:
        for number in range(2):
            for i in range(4):
                panel(root,h,a,data,rt.REFERENCE[(i+number)%4],number,gate)
        from scripts.ruler.llada4k_review import review
        tables=review(root,data,rt.REFERENCE,root/"reference_review")
        mass=tables[rt.MASS]
        write(root/"reference_work.json",dict(n=130,**mass["physical"],
              review_sha256=sha(root/"reference_review/summary.json")))
        for arm in rt.ADAPTIVE:
            calibrate(root,h,a,data,arm)
        write(root/"threshold_barrier.json",{arm:sha(root/"calibration"/arm/"selected.json") for arm in rt.ADAPTIVE})
        for number in range(2):
            for i in range(3):
                panel(root,h,a,data,rt.ADAPTIVE[(i+number)%3],number,gate)
        review(root,data,rt.ARMS,root/"final_review")
    write(root/"final_complete.json",dict(status="complete", audit_requests=p["primary_requests"],
          clean_replays=p["clean_replays"],protocol_sha256=sha(root/"protocol.json"),
          review_sha256=sha(root/"final_review/final_complete.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","qualify","freeze","execute"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--data",type=Path,default=STUDY/"inputs/attempt001")
    parser.add_argument("--qualification",type=Path,default=STUDY/"qualification/attempt001")
    opt=parser.parse_args()
    os.umask(0o077)
    out,data,qualification=opt.root.resolve(),opt.data.resolve(),opt.qualification.resolve()
    if opt.mode=="prepare":prepare(out)
    elif opt.mode=="qualify":qualify(out,data)
    elif opt.mode=="freeze":freeze(out,data,qualification)
    else:execute(out)
