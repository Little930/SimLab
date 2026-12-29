"""Offline blind identification from rig transforms. SI / xyzw."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.signal import find_peaks
from scipy.optimize import least_squares
def R(x):
    return Rot.from_quat(x[...,3:]).as_matrix()
def signal(plate):
    rot=R(plate)
    return np.unwrap(np.arctan2(rot[:,1,0],rot[:,0,0]))
def quality(board,load,c):
    U=R(board);V=R(load)
    rel=U.transpose(0,2,1)@V
    relpos=np.einsum('tji,tj->ti',U,load[:,:3]-board[:,:3])
    def spread(x):return float(np.linalg.norm(x-x[0],axis=1).max())
    n=V[:,2,:]
    axis=np.degrees(2*np.arcsin(min(1.,spread(n)/2)))
    da=np.degrees(Rot.from_matrix(rel[0].T@rel).magnitude().max())
    return dict(n=n[0],axis_deg=axis,position_mm=spread(relpos)*1000,relative_deg=da,
                tilt_deg=np.degrees(np.arccos(np.clip(U[:,2,2],-1,1))).max())
def row(n):
    x,y,z=n
    return [x*x,y*y,z*z,2*x*y,2*x*z,2*y*z]
def tensor(rows):
    A=np.array([row(u['n']) for u in rows])
    b=np.array([u['J'] for u in rows])
    params,_,rank,s=np.linalg.lstsq(A,b,rcond=None)
    if rank!=6:raise RuntimeError('unobservable tensor')
    x,y,z,u,v,w=params
    I=np.array([[x,u,v],[u,y,w],[v,w,z]])
    return I,s[0]/s[-1],np.sqrt(np.mean((A@params-b)**2))

def fit(angle,hz):
    t=np.arange(len(angle))/hz
    baseline=(angle.max()+angle.min())/2
    peaks=find_peaks(angle,prominence=np.ptp(angle)*.04,distance=hz*.22)[0]
    # Peaks set only the starting guess. Fit the raw, unfiltered samples.
    valid=peaks[angle[peaks]>baseline+.03*np.ptp(angle)]
    if len(valid)<4:raise ValueError('not enough oscillations')
    T=np.median(np.diff(t[valid]))
    beta=max(0.,-np.polyfit(t[valid],np.log(angle[valid]-baseline),1)[0])
    def err(p):
        A,B,w,phi,b=p
        return A*np.exp(-B*t)*np.cos(w*t+phi)+b-angle
    res=least_squares(err,[angle[0]-baseline,beta,2*np.pi/T,0.,baseline],
        bounds=([0,0,0,-np.pi,-np.inf],[np.inf,np.inf,np.inf,np.pi,np.inf]),ftol=1e-11)
    if not res.success:raise ValueError('fit failed')
    amp,beta,w,phi,b=res.x
    return dict(amp=amp,beta=beta,w=w,phi=phi,bias=b,T=2*np.pi/w,
        rmse_rad=np.mean(res.fun**2)**.5,nrmse=np.mean(res.fun**2)**.5/abs(amp),
        cycles=len(valid)-1,inv_w2=1/(w*w+beta*beta))

def metrics(I,ref):
    val,V=np.linalg.eigh(I)
    if np.linalg.det(V)<0:V[:,-1]*=-1
    target,Q=np.linalg.eigh(ref)
    deg=np.rad2deg(np.arccos(np.clip(abs(np.sum(V*Q,axis=0)),0,1)))
    return dict(measured=I,reference=ref,principal=val,axes_columns=V,
        quat_xyzw=Rot.from_matrix(V).as_quat(),reference_principal=target,
        principal_pct=100*abs(val-target)/target,axes_deg=deg,
        tensor_pct=100*np.linalg.norm(I-ref)/np.linalg.norm(ref),
        physically_valid=bool(0<val[0] and val[0]+val[1]>=val[2]))
def combine(ref):
    # PhysX tensor API get_inertias() already expresses each link in its own prim axes.
    poses=np.array(ref['poses'])
    U=R(poses)
    rel=U[0].T@U
    c=np.array(ref['coms'])[:,:3]
    pos=(poses[:,:3]-poses[0,:3])@U[0]+np.einsum('tij,tj->ti',rel,c)
    m=np.array(ref['masses']).ravel()
    center=np.average(pos,axis=0,weights=m)
    I=np.array(ref['inertias']).reshape(-1,3,3).transpose(0,2,1)
    total=sum(q@j@q.T+w*((d@d)*np.eye(3)-np.outer(d,d)) for q,j,w,d in zip(rel,I,m,pos-center))
    return total,I[0],center
