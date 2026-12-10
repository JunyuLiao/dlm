"""Task-scoped H100 reservation across sequential worker processes.

Exclusive-process mode is enforced by the driver. A private, persistent MPS
service owns the device, and authorized workers connect through its pipe.
No busy loop or GPU-memory filling is used. Release restores the saved mode.
The advisory host lock additionally coordinates launchers using this tool.
"""
import argparse,datetime,fcntl,hashlib,json,os,signal,subprocess,sys,tempfile,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj,indent=2)+'\n');temporary.replace(path)
def run(cmd,**kwargs):return subprocess.run(cmd,capture_output=True,text=True,check=True,timeout=30,**kwargs)
def control(command,env):return run(['nvidia-cuda-mps-control'],input=command+'\n',env=env).stdout.strip()
def apps(gpu):
    out=run(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader']).stdout
    return [int(v) for v in out.splitlines() if v.strip().isdigit()]
def start_ticks(pid):
    s=Path(f'/proc/{pid}/stat').read_text();return int(s[s.rindex(')')+2:].split()[19])

def hold(root,gpu,original_mode):
    root.mkdir(parents=True,exist_ok=True)
    lockpath=Path('/tmp')/('dllm_gpu_'+gpu+'.lock');lock=lockpath.open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # UNIX-domain sockets have a short pathname limit; result paths are longer.
    pipe=Path(tempfile.mkdtemp(prefix='dllm-mps-',dir='/tmp'))
    (root/'private').mkdir(exist_ok=True);(root/'private/mps_pipe').symlink_to(pipe,target_is_directory=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,CUDA_MPS_PIPE_DIRECTORY=str(pipe),CUDA_MPS_LOG_DIRECTORY=str(root/'private/mps_log'))
    for key in ('CUDA_MPS_PIPE_DIRECTORY','CUDA_MPS_LOG_DIRECTORY'):
        Path(env[key]).mkdir(parents=True,exist_ok=True,mode=0o700);Path(env[key]).chmod(0o700)
    release=threading.Event();keeper=None;started_mps=False;released=False
    def request_release(*unused):release.set()
    signal.signal(signal.SIGTERM,request_release);signal.signal(signal.SIGINT,request_release)
    started=time.time();lease=dict(status='acquiring',pid=os.getpid(),pid_start_ticks=start_ticks(os.getpid()),gpu_uuid=gpu,original_compute_mode=original_mode,advisory_lock=str(lockpath),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),owner='LLaDA value-kernel optimization',release_condition='explicit release after optimization, validation and reporting complete',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(root/'lease.json',lease)
    lock.seek(0);lock.truncate();lock.write(json.dumps({'owner':lease['owner'],'pid':os.getpid(),'gpu_uuid':gpu,'lease':str(root/'lease.json'),'release_condition':lease['release_condition']})+'\n');lock.flush()
    try:
        run(['sudo','-n','nvidia-smi','-i',gpu,'-c','EXCLUSIVE_PROCESS'])
        # Caller has let any positively identified own worker finish. Never
        # kill another CUDA process to acquire this lease.
        occupied=apps(gpu);assert not occupied,('GPU occupied before reservation',occupied)
        existing=Path('/tmp/nvidia-mps/nvidia-cuda-mps-control.pid')
        assert not existing.exists(),'another MPS daemon exists; do not alter it'
        run(['nvidia-cuda-mps-control','-d'],env=env);started_mps=True
        code='''import os,signal,time,torch
stop=False
def done(*a):
 global stop
 stop=True
signal.signal(signal.SIGTERM,done)
signal.signal(signal.SIGINT,done)
x=torch.empty(1,device="cuda");torch.cuda.synchronize()
print("READY",flush=True)
while not stop:time.sleep(.25)
torch.cuda.synchronize()
'''
        keeper=subprocess.Popen([sys.executable,'-c',code],env=env,stdout=subprocess.PIPE,stderr=(root/'private/keeper.log').open('x'),text=True)
        assert keeper.stdout.readline().strip()=='READY','reservation client failed CUDA initialization'
        servers=[int(v) for v in control('get_server_list',env).split() if v.isdigit()]
        assert len(servers)==1,('private MPS server count',servers)
        server=servers[0];assert server in apps(gpu),'MPS service does not own GPU'
        # CUDA_VISIBLE_DEVICES remapping is handled by the daemon. A private
        # pipe is sufficient for clients on this single-GPU host.
        client_env={k:env[k] for k in ('CUDA_MPS_PIPE_DIRECTORY','CUDA_MPS_LOG_DIRECTORY')}
        write(root/'private/client_environment.json',client_env)
        lease.update(status='held',mps_server_pid=server,mps_server_start_ticks=start_ticks(server),keeper_pid=keeper.pid,keeper_start_ticks=start_ticks(keeper.pid),enforcement='NVIDIA EXCLUSIVE_PROCESS plus private persistent MPS owner',client_environment_sha256=hashlib.sha256((root/'private/client_environment.json').read_bytes()).hexdigest())
        write(root/'lease.json',lease)
        last_health=0
        while not release.is_set():
            if (root/'release_requested.json').exists():release.set();break
            assert keeper.poll() is None,'GPU keeper exited'
            if time.time()-last_health>=900:
                record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),server_pid=server,clients=control('get_client_list '+str(server),env),nvidia_smi=run(['nvidia-smi']).stdout)
                with (root/'private/health.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                last_health=time.time()
            release.wait(1)
        # Wait for the actual workers to exit before stopping our service.
        while True:
            clients=[int(v) for v in control('get_client_list '+str(server),env).split() if v.isdigit()]
            if not [p for p in clients if p!=keeper.pid]:break
            write(root/'release_waiting.json',{'other_clients':clients,'reason':'finish clients before releasing GPU'})
            time.sleep(1)
        keeper.terminate();keeper.wait(timeout=30);keeper=None
        control('quit',env);started_mps=False
        run(['sudo','-n','nvidia-smi','-i',gpu,'-c',original_mode]);released=True
        write(root/'released.json',{'status':'released','elapsed_seconds':time.time()-started,'restored_compute_mode':original_mode,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
        lease['status']='released';write(root/'lease.json',lease)
    except BaseException as exc:
        write(root/'failure.json',{'error':str(exc),'stdout':getattr(exc,'stdout',None),'stderr':getattr(exc,'stderr',None),'time':time.time()});raise
    finally:
        if keeper is not None and keeper.poll() is None:keeper.terminate();keeper.wait(timeout=30)
        if started_mps:
            try:control('quit',env)
            except BaseException:pass
        if not released:
            try:run(['sudo','-n','nvidia-smi','-i',gpu,'-c',original_mode])
            except BaseException as exc:write(root/'restore_failed.json',{'error':str(exc)})
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()

def environment(root):
    lease=json.loads((root/'lease.json').read_text());assert lease['status']=='held' and not (root/'released.json').exists()
    assert start_ticks(lease['pid'])==lease['pid_start_ticks'],'stale reservation owner'
    assert start_ticks(lease['mps_server_pid'])==lease['mps_server_start_ticks'],'stale MPS service'
    path=root/'private/client_environment.json';assert hashlib.sha256(path.read_bytes()).hexdigest()==lease['client_environment_sha256']
    return json.loads(path.read_text())

def execute(root,command):
    assert command
    env=dict(os.environ,**environment(root));env.pop('CUDA_VISIBLE_DEVICES',None)
    return subprocess.call(command,env=env)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['hold','exec','release','status']);p.add_argument('root',type=Path);p.add_argument('--gpu',default='GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee');p.add_argument('--original-mode',default='DEFAULT');p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args();root=a.root.resolve()
    if a.mode=='hold':hold(root,a.gpu,a.original_mode)
    elif a.mode=='exec':sys.exit(execute(root,a.command[1:] if a.command[:1]==['--'] else a.command))
    elif a.mode=='release':write(root/'release_requested.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    else:print(json.dumps({'lease':json.loads((root/'lease.json').read_text()),'released':(root/'released.json').exists()},indent=2))
