"""PhysX torque-driven torsion experiment. All channels use SI, xyzw."""
import argparse, json, os, time, traceback
boot=time.monotonic()
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import torch as th
import omnigibson as og
from omnigibson.macros import gm
gm.ENABLE_OBJECT_STATES=True
gm.ENABLE_TRANSITION_RULES=True
gm.USE_GPU_DYNAMICS=True
gm.RENDER_VIEWER_CAMERA=False
gm.DEFAULT_VIEWER_WIDTH=gm.DEFAULT_VIEWER_HEIGHT=128
gm.GPU_AGGR_PAIRS_CAPACITY=524288
gm.GPU_MAX_PARTICLE_CONTACTS=65536
gm.GPU_MAX_RIGID_CONTACT_COUNT=262144
gm.GPU_MAX_RIGID_PATCH_COUNT=65536
import sys
from layout import layout,pose,START,COUNT,HZ
out=Path(sys.argv[1])
items=json.loads((out/'items.json').read_text())
def save(name,obj):
    (out/name).write_text(json.dumps(obj,allow_nan=False,default=lambda x:x.tolist()))
def physx_inputs(sim,objs):
    # Free space, separated models, root frame. Read mass/COM only; no inertia lookup.
    from inputs import extents,DATA
    spacing=4*max(a['radius'] for a in items)+.5
    width=int(np.ceil(np.cbrt(len(items))))
    for i,o in enumerate(objs.values()):
        pos=spacing*(np.array([i%width,i//width%width,i//width**2])-(width-1)*.5)
        o.set_position_orientation(position=th.Tensor(pos),orientation=th.Tensor([0,0,0,1]))
    sim.play()
    with sim.render_on_step(False):sim.step()
    names=[]
    for obj in objs.values():
        root=obj.root_link.prim_path
        names.append([root]+[l.prim_path for l in obj.links.values() if l.prim_path!=root])
    flat=[k for group in names for k in group]
    v=sim.physics_sim_view.create_rigid_body_view(pattern=flat)
    idx={x:i for i,x in enumerate(v.prim_paths)}
    if set(idx)!=set(flat):raise ValueError('missing PhysX link')
    masses=v.get_masses().detach().cpu().numpy().astype(float).reshape(-1)
    poses=v.get_transforms().detach().cpu().numpy().astype(float)
    coms=v.get_coms().detach().cpu().numpy().astype(float)[:,:3]
    for a,paths in zip(items,names):
        ii=[idx[x] for x in paths]
        w=masses[ii]
        t=poses[ii]
        Q=Rot.from_quat(t[:,3:]).as_matrix()
        local=(t[:,:3]-t[0,:3])@Q[0]+np.einsum('nij,nj->ni',Q[0].T@Q,coms[ii])
        if not np.isfinite(w).all() or (w<0).any() or w.sum()<=0 or not np.isfinite(local).all():
            raise ValueError('invalid PhysX mass or COM '+a['id'])
        c=np.average(local,weights=w,axis=0)
        a.update(mass=float(w.sum()),com=c.tolist(),radius=extents(a,c,DATA),
                 source=dict(status='physx',frame='root_link',links=paths,masses_kg=w.tolist(),
                             link_centers_m=local.tolist()))
    del v
    sim.stop()
    save('items.json',items)
    print('PHYSX_INPUTS',len(items),time.monotonic()-boot)

def main():
    from omnigibson.objects.dataset_object import DatasetObject
    env=og.Environment(configs=dict(scene=dict(type='Scene',use_floor_plane=False),
        env=dict(physics_frequency=HZ),objects=[]))
    env.reset()
    from pxr import UsdGeom as G,UsdPhysics as P,PhysxSchema as X,Gf,Sdf
    sim=og.sim
    sim.stop()
    def quat(q):return Gf.Quatf(float(q[3]),*map(float,q[:3]))
    def vec(v):return Gf.Vec3f(*map(float,v))
    objs={}
    for i,a in enumerate(items):
        category,model=a['id'].rsplit('-',1)
        objs[COUNT*i+11]=DatasetObject(name=f'source{i}',category=category,model=model)
    sim.batch_add_objects(objs=list(objs.values()),scenes=[env.scene]*len(objs))
    if items[0]['source']['status']=='physx':
        physx_inputs(sim,objs)
    setup=layout(items)
    save('setup.json',setup)
    for i,o in objs.items():
        x,q=pose(setup[i])
        o.set_position_orientation(position=th.Tensor(x),orientation=th.Tensor(q.as_quat()))
    print('LOADED',list(objs),time.monotonic()-boot)
    def body(path,pos,q,m,J,shape,s):
        x=G.Xform.Define(sim.stage,path)
        x.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
        x.AddOrientOp(G.XformOp.PrecisionFloat).Set(quat(q))
        prim=x.GetPrim()
        P.RigidBodyAPI.Apply(prim)
        api=X.PhysxRigidBodyAPI.Apply(prim)
        api.CreateSleepThresholdAttr(0.)
        api.CreateAngularDampingAttr(0.)
        api.CreateSolverPositionIterationCountAttr(32)
        api.CreateSolverVelocityIterationCountAttr(8)
        ma=P.MassAPI.Apply(prim)
        ma.CreateMassAttr(m)
        ma.CreateDiagonalInertiaAttr(vec(J))
        ma.CreatePrincipalAxesAttr(Gf.Quatf(1))
        ma.CreateCenterOfMassAttr(vec([0,0,0]))
        if shape=='box':
            g=G.Cube.Define(sim.stage,path+'/shape')
            g.CreateSizeAttr(1.);g.AddScaleOp().Set(vec(s*np.array([.12,.08,.04])))
        else:
            g=G.Cylinder.Define(sim.stage,path+'/shape')
            g.CreateAxisAttr('Z');g.CreateRadiusAttr(s*(.05 if shape=='plate' else .04))
            g.CreateHeightAttr(s*(.006 if shape=='plate' else .05))
        P.CollisionAPI.Apply(g.GetPrim())
    plates=[];loads=[];paths={}
    start=START
    with sim.editing_usd():
        for i,r in enumerate(setup):
            j0=i%COUNT
            s=r['scale'];u=r['mass_scale'];f=r['factor']
            plate=f'/World/rotor{i}'
            plates.append(plate)
            body(plate,r['origin'],start.as_quat(),.08*u,f*np.array([.00005024,.00005024,.0001]),'plate',s)
            j=P.RevoluteJoint.Define(sim.stage,f'/World/pivot{i}')
            j.CreateAxisAttr('Z')
            j.GetBody1Rel().SetTargets([plate])
            j.CreateLocalPos0Attr(vec(r['origin']))
            j.CreateLocalRot0Attr(Gf.Quatf(1))
            j.CreateLocalPos1Attr(vec([0]*3))
            j.CreateLocalRot1Attr(Gf.Quatf(1))
            j.CreateExcludeFromArticulationAttr(True)
            if j0==0:continue
            if j0<11:
                target=f'/World/reference{i}'
                J=[.0002,.0004,.00052] if r['kind']=='box' else [.000121666667]*2+[.00016]
                x,q=pose(r)
                body(target,x,q.as_quat(),r['mass'],f*np.array(J),r['kind'],s)
            else:
                b=i-j0+11
                obj=objs[b]
                root=obj.prim_path
                links=[obj.root_link.prim_path]+[l.prim_path for l in obj.links.values() if l.prim_path!=obj.root_link.prim_path]
                dest=root
                if i!=b:
                    x,q=pose(r)
                    x0,q0=pose(setup[b])
                    delta=q*q0.inv()
                    parent=f'/World/copy{i}'
                    xf=G.Xform.Define(sim.stage,parent)
                    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float,x-delta.apply(x0))))
                    xf.AddOrientOp(G.XformOp.PrecisionFloat).Set(quat(delta.as_quat()))
                    dest=parent+'/object'
                    sim.stage.DefinePrim(dest).GetReferences().AddInternalReference(Sdf.Path(root))
                paths[i]=[dest+name[len(root):] for name in links]
                target=paths[i][0]
            loads.append(target)
            j=P.FixedJoint.Define(sim.stage,f'/World/grip{i}')
            j.CreateExcludeFromArticulationAttr(True)
            j.GetBody0Rel().SetTargets([plate]);j.GetBody1Rel().SetTargets([target])
            j.CreateLocalPos0Attr(vec(r['offset']))
            j.CreateLocalRot0Attr(quat(r['q']))
            j.CreateLocalPos1Attr(vec([0]*3))
            j.CreateLocalRot1Attr(Gf.Quatf(1))
    print('BUILT',len(plates),time.monotonic()-boot)
    sim.play()
    with sim.render_on_step(False):sim.step()
    assert abs(sim.get_physics_dt()*HZ-1)<1e-6
    def view(names):
        v=sim.physics_sim_view.create_rigid_body_view(pattern=names)
        order={n:i for i,n in enumerate(v.prim_paths)}
        if len(order)!=len(names) or set(order)!=set(names):raise ValueError('incomplete rigid body view')
        return v,np.array([order[n] for n in names])
    pv,ip=view(plates)
    lv,il=view(loads)
    ids=np.array([i for i in range(len(plates)) if i%COUNT])
    def reset(v,order,data):
        dev=v.get_transforms().device
        t=np.empty((len(order),7),np.float32)
        t[order]=data
        ix=th.arange(len(t),device=dev,dtype=th.int32)
        v.set_transforms(th.as_tensor(t,device=dev),ix)
        v.set_velocities(th.zeros_like(v.get_velocities()),ix)
    reset(pv,ip,[np.r_[r['origin'],start.as_quat()] for r in setup])
    reset(lv,il,[np.r_[x,q.as_quat()] for x,q in map(pose,[setup[i] for i in ids])])
    dev=pv.get_transforms().device
    N=len(plates)
    ix=th.arange(N,dtype=th.int32,device=dev)
    tau=th.zeros((N,3),device=dev)
    def coeff(key):return th.tensor([setup[i][key] for i in np.argsort(ip)],dtype=tau.dtype,device=dev)
    k,c=coeff('k'),coeff('damping')
    def cpu(t):return t.detach().cpu().numpy()
    before=time.monotonic()
    print('READY',before-boot)
    # Keep the entire trace. Stop at the first checkpoint with enough observed periods.
    start_s=18
    max_s=36
    frames=np.lib.format.open_memmap(out/'traces.npy','w+',dtype='float32',shape=(max_s*HZ+1,N,15))
    from scipy.signal import find_peaks
    done={}
    for step in range(max_s*HZ+1):
        tr=pv.get_transforms()
        ang=th.atan2(2*(tr[:,6]*tr[:,5]+tr[:,3]*tr[:,4]),1-2*(tr[:,4]**2+tr[:,5]**2))
        tau[:,2]=-k*ang-c*pv.get_velocities()[:,5]
        frames[step,:,:7]=cpu(tr)[ip]
        frames[step,ids,7:14]=cpu(lv.get_transforms())[il]
        frames[step,:,14]=cpu(tau)[ip,2]
        if step%HZ==0:
            print('STEP',step,time.monotonic()-before)
            if step>=start_s*HZ and step%(3*HZ)==0:
                for g,item in enumerate(items):
                    if item['id'] in done:continue
                    # Quaternions may flip signs. Use yaw, never a single quaternion component.
                    q=frames[:step+1,g*COUNT+11:(g+1)*COUNT,3:7]
                    yaw=np.unwrap(np.arctan2(2*(q[...,3]*q[...,2]+q[...,0]*q[...,1]),
                               1-2*(q[...,1]**2+q[...,2]**2)),axis=0)
                    if all(len(find_peaks(y,prominence=np.ptp(y)*.04,distance=HZ*.22)[0])>=12 for y in yaw.T):
                        done[item['id']]=step+1
                if len(done)==len(items):break
        if step==max_s*HZ:break
        pv.apply_forces_and_torques_at_position(None,tau,None,ix,True)
        sim.step_physics()
    frames.flush()
    del frames
    # Reference readback strictly after data collection, for all fixed links of each replica.
    flat=[p for ps in paths.values() for p in ps]
    av,ia=view(flat)
    data={key:cpu(getattr(av,'get_'+key)())[ia] for key in ['transforms','coms','inertias','masses']}
    np.savez(out/'links.npz',**data)
    save('paths.json',paths)
    save('complete.json',dict(frames=step+1,hz=HZ,counts=done,ready_s=before-boot,
        total_s=time.monotonic()-boot))
    print('FINISHED',step)
try:main()
except Exception:
    traceback.print_exc()
    os._exit(1)
og.shutdown()
