"""Replay a completed batch. The fit and acceptance never consume engine properties."""
import sys
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from inputs import read,save,manifest
from layout import COUNT,HZ
from identify import tensor,signal,fit,metrics,quality,combine,R

def sample(a,r):
    if not np.isfinite(a).all():raise ValueError('nonfinite trace')
    p=a[:,:7]
    angles=signal(p)
    t=fit(angles,HZ)
    t['d']=0.
    if r['kind']!='empty':
        l=a[:,7:14]
        t.update(quality(p,l,r['com']))
        t['direction_error']=np.linalg.norm(t['n']-r['n'])
        delta=l[0,:3]+R(l[:1])[0]@r['com']-r['origin']
        t['d']=np.linalg.norm(delta[:2])
        t['mount_mm']=1000*np.linalg.norm(delta-[0,0,r['height']])
    t['ok']=bool(t['cycles']>=10 and t['nrmse']<.01 and t.get('direction_error',0)<1e-5 and
                 abs(angles[0]-np.deg2rad(5))<1e-5 and max(t.get(k,0) for k in
                 ['axis_deg','relative_deg','position_mm','tilt_deg','mount_mm'])<.1)
    return t

def window(a,r):
    # Use a fixed calibration interval. Extend a slow measurement only for
    # insufficient periods, never search for a window by reference or residual.
    short=18*HZ+1
    if len(a)<=short or r['kind'] not in ('train','test'):return min(short,len(a))
    angles=signal(a[:,:7])
    for n in range(short,len(a),3*HZ):
        y=angles[:n]
        if len(find_peaks(y,prominence=np.ptp(y)*.04,distance=HZ*.22)[0])>=12:return n
    return len(a)

def blind(rows,x):
    fits=[]
    for j,r in enumerate(rows):
        try:
            n=window(x[:,j],r)
            t=sample(x[:n,j],r)
            t['frames']=n
        except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as e:
            t=dict(ok=False,error=str(e))
        fits.append(dict(**t,index=j,kind=r['kind']))
    result=dict(status='rejected',fits=fits,frames=len(x))
    if not all(f['ok'] for f in fits[:2]):
        return dict(result,reason='calibration_trace')
    base=fits[0]['inv_w2']
    delta=fits[1]['inv_w2']-base
    if delta<=0:return dict(result,reason='calibration_order')
    factor=rows[0]['factor']
    k=.00016*factor/delta
    result.update(k=k,empty_J=k*base)
    for j,(r,b) in enumerate(zip(rows,fits)):
        if b['ok']:
            b['J']=k*(b['inv_w2']-base)-r['mass']*b['d']**2
            if j and b['J']<=0:b['ok']=False
    failed=[b['index'] for b in fits if not b['ok']]
    if failed:return dict(result,reason='trace_quality',failed=failed)
    B=tensor(fits[2:11])[0]
    result['box']=metrics(B,factor*np.diag([.0002,.0004,.00052]))
    if result['box']['tensor_pct']>1:return dict(result,reason='control_error')
    I,cond,rms=tensor(fits[11:38])
    val,Q=np.linalg.eigh(I)
    if np.linalg.det(Q)<0:Q[:,-1]*=-1
    errors=[]
    for b in fits[38:]:
        b['predicted']=b['n']@I@b['n']
        b['error_pct']=100*abs(b['predicted']/b['J']-1)
        errors.append(b['error_pct'])
    gaps=np.diff(val)<.01*val[-1]
    result.update(I=I,principal=val,axes_columns=Q,condition=cond,residual=rms,
        triangle_margin=float(val[0]+val[1]-val[2]),
        heldout_pct=np.mean(errors),heldout_max_pct=max(errors),
        near_degenerate=bool(gaps.any()),
        ambiguous_axes=[bool(gaps[0]),bool(gaps.any()),bool(gaps[1])])
    if val[0]<=0 or val[0]+val[1]<val[2]:return dict(result,reason='nonphysical_tensor')
    if max(errors)>5:return dict(result,reason='heldout')
    result['status']='ok'
    return result

def compare(result,links,slices,start):
    tensors=[]
    for j in range(start+11,start+COUNT):
        s=slices[j]
        ref={k:v[s] for k,v in links.items()}
        I,_,center=combine(ref)
        tensors.append(I)
        if j==start+11:
            result.update(link_count=len(ref['masses']),ref_com_m=center,ref_mass_kg=ref['masses'].sum())
    if not np.isfinite(tensors).all() or min(np.linalg.eigvalsh(tensors[0]))<=0:
        raise ValueError('invalid engine reference')
    result['replica_spread_pct']=100*max(np.linalg.norm(x-tensors[0]) for x in tensors)/np.linalg.norm(tensors[0])
    if 'I' in result:
        result['comparison']=metrics(np.asarray(result['I']),tensors[0])
        errors=result['comparison']['axes_deg']
        result['axis_errors_resolved_deg']=[None if unclear else err
            for unclear,err in zip(result['ambiguous_axes'],errors)]

def solve(folder,dest):
    info=read(folder/'complete.json')
    items=read(folder/'items.json')
    keys=[i['id'] for i in items]
    if len(set(keys))!=len(keys) or not set(keys)<=manifest().keys():raise ValueError('unexpected model IDs')
    setup=read(folder/'setup.json')
    raw=np.load(folder/'traces.npy',mmap_mode='r')
    assert info['hz']==HZ and raw.shape[1:]==(COUNT*len(items),15) and info['frames']<=len(raw)
    for g,item in enumerate(items):
        start=COUNT*g
        n=info['counts'].get(item['id'],info['frames'])
        assert 18*HZ+1<=n<=info['frames']
        rows=setup[start:start+COUNT]
        assert len(rows)==COUNT and all(r['id']==item['id'] for r in rows)
        out=dest/(item['id']+'.blind.json')
        try:
            res=blind(rows,raw[:n,start:start+COUNT].copy())
            save(out,res)
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as e:
            save(out,dict(status='rejected',reason='fit_exception',detail=str(e)))
    # Only now can reference data be used, solely for reporting.
    with np.load(folder/'links.npz') as ar:links={k:ar[k] for k in ar.files}
    links['poses']=links.pop('transforms')
    slices={}
    index=0
    for j,ps in read(folder/'paths.json').items():
        slices[int(j)]=slice(index,index+len(ps))
        index+=len(ps)
    assert all(len(x)==index for x in links.values())
    for g,item in enumerate(items):
        key=item['id']
        b=read(dest/(key+'.blind.json'))
        b.pop('fits',None)
        try:compare(b,links,slices,g*COUNT)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as e:b['reference_error']=str(e)
        if item['source']['status']=='physx':
            if 'ref_mass_kg' not in b or 'reference_error' in b:
                b.update(status='rejected',reason='missing_physx_reference')
            else:
                b['input_mass_diff_kg']=float(abs(b['ref_mass_kg']-item['mass']))
                b['input_com_diff_m']=float(np.linalg.norm(b['ref_com_m']-item['com']))
                if b['input_mass_diff_kg']>1e-5*item['mass'] or b['input_com_diff_m']>max(.0001,item['radius']*1e-5):
                    b.update(status='rejected',reason='physx_input_mismatch')
        result=dict(**b,id=key,input=item,batch=folder.name,group=g)
        save(dest/(key+'.result.json'),result)
        print(key,b['status'],b.get('reason',''),b.get('failed',''),b.get('comparison',{}).get('tensor_pct'))
    save(dest/'solved.json',dict(count=len(items)))
if __name__=='__main__':solve(Path(sys.argv[1]),Path(sys.argv[2]))
