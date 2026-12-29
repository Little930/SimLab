"""Restartable, single-host scheduler. The default action is read-only."""
import argparse,concurrent.futures,csv,math,os,shutil,signal,subprocess as sp,threading,time
from collections import Counter
from pathlib import Path
from inputs import HERE,ROOT,DEFAULT_COM,manifest,resolve,external,save,read

PY=str(ROOT / "runtime/omnigibson/bin/python")
HALT=threading.Event()
def args():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--physx',action='store_true',help='read assembly mass and COM at runtime, fit inertia from oscillations')
    p.add_argument('--inputs',type=Path,default=None)
    p.add_argument('--overrides',type=Path,help='supplement missing or rejected COM inputs with a measured SI JSON list')
    p.add_argument('--gpus',nargs='+',type=int,default=[int(os.getenv('GPU','0'))])
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--ids',nargs='+')
    p.add_argument('--limit-batches',type=int,help='per GPU')
    p.add_argument('--timeout',type=int,default=1800)
    p.add_argument('--reserve',type=int,default=2048,help='minimum free GPU MiB during sampling')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--run',action='store_true',help='start a new queue')
    mode.add_argument('--resume',action='store_true',help='resume existing queue and clear STOP')
    mode.add_argument('--status',action='store_true',help='read-only')
    mode.add_argument('--dry-run',action='store_true',help='read-only')
    p.add_argument('--retry-failed',action='store_true')
    a=p.parse_args()
    if a.status and not (Path(os.environ['INERTIA_OUT'])/'queue.json').is_file():p.error('missing queue.json')
    if len(set(a.gpus))!=len(a.gpus) or not all(0<=n<8 for n in a.gpus):p.error('invalid GPU list')
    if not (1<=a.batch<=256 and a.reserve>=2048 and a.timeout>=60):p.error('invalid batch/reserve/timeout')
    if a.limit_batches is not None and a.limit_batches<1:p.error('invalid limit')
    if a.retry_failed and not a.resume:p.error('retry requires --resume')
    a.out=Path(os.environ['INERTIA_OUT']).resolve()
    if a.out.parent!=ROOT/'runs' or not a.out.name.startswith('inertia_'):
        p.error('use scripts/inertia.sh with a run directory')
    if a.inputs:a.inputs=a.inputs.resolve()
    if a.overrides:a.overrides=a.overrides.resolve()
    return a

def distribute(items,gpus,batch):
    lanes={g:[] for g in gpus}
    # Group by radius (within a factor of two), spread whole batches across cards.
    bysize={}
    for a in items:bysize.setdefault(math.floor(math.log2(a['radius'])),[]).append(a)
    for size,group in sorted(bysize.items(),reverse=True):
        group.sort(key=lambda x:(-x['radius'],x['id']))
        for j in range(0,len(group),batch):
            g=min(lanes,key=lambda i:(len(lanes[i]),sum(map(len,lanes[i]))))
            lanes[g].append(group[j:j+batch])
    return lanes

def available(gpu):
    return int(sp.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free',
                                '--format=csv,noheader,nounits'],text=True,timeout=15).strip())

def capture(a,gpu,path):
    while available(gpu)<a.reserve+3200:
        if stopped(a):return False
        print('waiting for VRAM on GPU',gpu,flush=True)
        time.sleep(30)
    if shutil.disk_usage(path).free<12*2**30:raise RuntimeError('less than 12 GiB free on output device')
    start=time.monotonic()
    minimum=available(gpu)
    stop=None
    with (path/'capture.log').open('x') as log:
        proc=sp.Popen(['bash',str(HERE/'gpu.sh'),str(gpu),str(path)],start_new_session=True,
                      stdout=log,stderr=sp.STDOUT)
        try:
            while proc.poll() is None:
                minimum=min(minimum,available(gpu))
                if minimum<a.reserve:stop='GPU reserve'
                if time.monotonic()-start>a.timeout:stop='timeout'
                if stop:break
                time.sleep(1)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=6)
                except sp.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
            save(path/'monitor.json',dict(gpu=gpu,min_free_MiB=minimum,elapsed_s=time.monotonic()-start,
                exit_code=proc.returncode,stop=stop))
    if stop=='GPU reserve' and len(read(path/'items.json'))>1:return False
    if stop=='GPU reserve':raise RuntimeError('reserve reached for single model')
    log=(path/'capture.log').read_text(errors='replace')
    if 'out of memory' in log.lower() and len(read(path/'items.json'))>1:return False
    if 'out of memory' in log.lower():raise RuntimeError('memory exhausted, resume smaller')
    if any('[Error]' in line and ('physx' in line.lower() or 'cuda error' in line.lower()) and
           'UserWarning:' not in line for line in log.splitlines()):
        return False
    if 'Simulation App Startup Complete' not in log and 'LOADED' not in log:
        raise RuntimeError('simulator failed to launch: '+str(path))
    return not stop and proc.returncode==0 and (path/'complete.json').exists() and 'FINISHED' in log

def solve_batch(a,path):
    with (path/'fit.log').open('a') as log:
        sp.run([PY,'-B',str(HERE/'solve.py'),str(path),str(path)],env=dict(os.environ,OMP_NUM_THREADS='1',
            MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=log,stderr=sp.STDOUT,
            timeout=a.timeout,check=True)
    for item in read(path/'items.json'):
        key=item['id']
        r=read(path/(key+'.result.json'))
        assert r['id']==key and r['input']==item
        save(a.out/'results'/(key+'.json'),r)
        print(key,r['status'],r.get('reason',''),flush=True)

def stopped(a):return HALT.is_set() or (a.out/'STOP').exists()

def process(a,gpu,items):
    if stopped(a):return
    path=a.out/'batches'/f'g{gpu}_{time.time_ns()}'
    path.mkdir()
    save(path/'items.json',items)
    if a.physx:save(path/'requested.json',items)
    print(path.name,len(items),items[0]['id'],flush=True)
    if capture(a,gpu,path):
        save(path/'captured.json',dict(valid=True))
        solve_batch(a,path)
    elif stopped(a):return
    elif len(items)>1:
        mid=len(items)//2
        for sub in [items[:mid],items[mid:]]:process(a,gpu,sub)
    else:
        item=items[0]
        save(a.out/'results'/(item['id']+'.json'),dict(id=item['id'],input=item,
             batch=path.name,status='worker_error',reason='see capture.log and monitor.json'))

def lane(a,gpu,batches):
    for items in batches[:a.limit_batches]:
        if stopped(a):break
        process(a,gpu,items)

def plan(a,keys,m):
    src={} if a.physx else external(a.inputs)
    extra={}
    if a.overrides:
        if not a.overrides.is_file():raise FileNotFoundError(a.overrides)
        extra=external(a.overrides)
        if not extra.keys()<=m.keys():raise ValueError('unknown ID in overrides')
    work=[];rows=[]
    for key in keys:
        record=a.out/'results'/(key+'.json')
        r=read(record) if record.exists() else {}
        if a.physx:
            size=m[key]['size']
            item=dict(id=key,size=size,radius=math.sqrt(sum(x*x for x in size))*.5,source=dict(status='physx'))
            state='ready'
            if r and r['input']['source']['status']!='physx':raise ValueError('mixed input records')
        else:
            item,state=resolve(m[key],extra if key in extra else src)
        if key in extra and item:item['source']['file']=str(a.overrides)
        if r:
            if r.get('id')!=key:raise ValueError('wrong result ID '+key)
            if r['status']=='ok' or not a.retry_failed:
                if not a.physx and item!=r['input'] and r['status']=='ok':
                    raise ValueError('changed or missing inputs for completed ID '+key+'; start a new run')
                state=r['status']
        if state=='ready':work.append(item)
        cmp=r.get('comparison',{})
        rows.append(dict(id=key,state=state,batch=r.get('batch'),reason=r.get('reason'),
            near_degenerate=r.get('near_degenerate'),tensor_error_pct=cmp.get('tensor_pct'),
            heldout_max_pct=r.get('heldout_max_pct'),**dict(zip(['I1','I2','I3'],r.get('principal',[])))))
    lanes=distribute(work,a.gpus,a.batch)
    print('IDs',len(keys),dict(Counter(x['state'] for x in rows)),flush=True)
    if a.physx:
        # Start with familiar mug-sized models, progress towards the extremes.
        for lane_batches in lanes.values():
            lane_batches.sort(key=lambda b: (not any(x['id']=='mug-ppzttc' for x in b),
                abs(math.log2(b[0]['radius']/.15))))
    for g,b in lanes.items():print('GPU',g,'models',sum(map(len,b)),'batches',len(b),flush=True)
    return rows,lanes

def summary(a,rows):
    tmp=a.out/'summary.tmp'
    with tmp.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=['id','state','batch','reason','near_degenerate','tensor_error_pct',
                                       'heldout_max_pct','I1','I2','I3'])
        wr.writeheader()
        wr.writerows(rows)
    tmp.replace(a.out/'summary.csv')

def main():
    a=args()
    m=manifest()
    config=a.out/'queue.json'
    existing=read(config) if config.exists() else None
    if existing and existing.get('inputs')=='physx':a.physx=True
    if a.physx and (a.inputs or a.overrides):raise ValueError('cannot mix PhysX and external inputs')
    if a.physx:a.inputs='physx'
    elif not a.inputs:a.inputs=Path(existing['inputs']) if existing else DEFAULT_COM
    if existing and existing.get('overrides'):
        if a.overrides and str(a.overrides)!=existing['overrides']:
            raise ValueError('resume with the same overrides file')
        a.overrides=Path(existing['overrides'])
    keys=a.ids or (existing['ids'] if existing else list(m))
    if len(set(keys))!=len(keys) or not set(keys)<=m.keys():raise ValueError('invalid or duplicate IDs')
    spec=dict(ids=keys,inputs=str(a.inputs),version=1)
    if existing and any(existing.get(k)!=v for k,v in spec.items()):raise ValueError('queue input or selection mismatch')
    if a.overrides:spec['overrides']=str(a.overrides)
    if not (a.run or a.resume):
        plan(a,keys,m)
        return
    import fcntl
    if a.run and existing:raise FileExistsError(config)
    if a.resume and not existing:raise ValueError('cannot resume without queue.json')
    lock=(a.out/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (a.out/'results').mkdir(exist_ok=True)
    (a.out/'batches').mkdir(exist_ok=True)
    if a.run:save(config,spec)
    else:(a.out/'STOP').unlink(missing_ok=True)
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,lambda *args:HALT.set())
    # Finish analyses interrupted after successful capture without re-running physics.
    if a.resume:
        for marker in sorted((a.out/'batches').glob('*/captured.json')):
            path=marker.parent
            if any(not (a.out/'results'/(x['id']+'.json')).exists() for x in read(path/'items.json')):
                solve_batch(a,path)
    rows,lanes=plan(a,keys,m)
    if a.resume and existing!=spec:save(config,spec)
    summary(a,rows)
    save(a.out/'schedule.json',{str(g):[[v['id'] for v in b] for b in bs] for g,bs in lanes.items()})
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(lanes)) as pool:
            futures=[pool.submit(lane,a,g,b) for g,b in lanes.items()]
            for f in concurrent.futures.as_completed(futures):
                if f.exception():HALT.set()
                f.result()
    finally:
        a.retry_failed=False
        summary(a,plan(a,keys,m)[0])
if __name__=='__main__':main()
