"""Parallel horizontal pulls on native BEHAVIOR rigid objects. SI, xyzw."""

import json, os, traceback, time

zero = time.perf_counter()


def mark(stage):
    t = time.perf_counter() - zero
    with open("marks.csv", "a") as f:
        print(stage, t, time.time(), sep=",", file=f)
    print("TIMING", stage, round(t, 3), flush=True)


from pathlib import Path

groups = (len(json.loads(Path("queue.json").read_text())) + 10) // 8
import numpy as np
from scipy.spatial.transform import Rotation
import torch as th
import omnigibson as og
from omnigibson.macros import gm

gm.ENABLE_OBJECT_STATES = True
gm.ENABLE_TRANSITION_RULES = True
gm.USE_GPU_DYNAMICS = True
gm.RENDER_VIEWER_CAMERA = False
gm.DEFAULT_VIEWER_WIDTH = gm.DEFAULT_VIEWER_HEIGHT = 128
gm.GPU_AGGR_PAIRS_CAPACITY = 524288
gm.GPU_MAX_PARTICLE_CONTACTS = gm.GPU_MAX_RIGID_PATCH_COUNT = 65536
gm.GPU_MAX_RIGID_CONTACT_COUNT = 262144

DT = 1 / 120
CONTROLS = [(0.0, 0.0), (0.5, 0.5), (0.6, 0.4)]


def cpu(t):
    return t.detach().cpu().numpy().astype(float)


def setup():
    from omnigibson.objects.dataset_object import DatasetObject

    mark("env_start")
    env = og.Environment(
        configs=dict(
            scene=dict(type="Scene", use_floor_plane=False), env=dict(physics_frequency=120), objects=[]
        )
    )
    env.reset()
    mark("env_ready")
    from pxr import UsdGeom as G, UsdPhysics as P, UsdShade as S, PhysxSchema as X, Gf

    sim = og.sim
    sim.stop()
    table = "/World/PullPlate"
    data = {r["id"]: r for r in json.loads(Path("queue.json").read_text())}
    keys = list(data)
    assert 1 <= len(keys) <= 509
    items = [dict(id="cube" + str(i), mass_kg=0.2, com_m=[0, 0, 0], size_m=[0.08] * 3) for i in range(3)]
    nc = len(items)
    objects = []
    for i, k in enumerate(keys):
        cat, model = k.rsplit("-", 1)
        items.append(data[k])
        objects.append(DatasetObject(name="sample" + str(i), category=cat, model=model))
    mark("constructed")
    sim.batch_add_objects(objs=objects, scenes=[env.scene] * len(objects))
    mark("added")
    # Preserve all existing positions when a larger batch adds more stations.
    slots = [(i % 3 - 1, i // 3 - 1) for i in range(8)]
    slots += sorted(
        [(x, y) for x in range(-32, 33) for y in range(-32, 33) if (x, y) not in slots],
        key=lambda p: (max(map(abs, p)), p),
    )
    order = list(range(len(items)))
    xy = np.array(slots, dtype=float)[order] * 8.0
    Path("stations.json").write_text(json.dumps(dict(zip([r["id"] for r in items], xy.tolist()))))
    roots = []
    by_item = []

    def block(path, pos, scale, pair, plate=False):
        cube = G.Cube.Define(sim.stage, path)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        cube.AddScaleOp().Set(Gf.Vec3f(*scale))
        p = cube.GetPrim()
        P.CollisionAPI.Apply(p)
        P.RigidBodyAPI.Apply(p).CreateKinematicEnabledAttr(plate)
        if not plate:
            P.MassAPI.Apply(p).CreateMassAttr(0.2)
            X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
        mat = S.Material.Define(sim.stage, path + "Mat")
        a = P.MaterialAPI.Apply(mat.GetPrim())
        a.CreateStaticFrictionAttr(pair[0])
        a.CreateDynamicFrictionAttr(pair[1])
        a.CreateRestitutionAttr(0.0)
        if plate:
            X.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr("max")
        S.MaterialBindingAPI.Apply(p).Bind(mat, S.Tokens.strongerThanDescendants, "physics")
        assert S.MaterialBindingAPI(p).ComputeBoundMaterial("physics")[0].GetPath() == mat.GetPath()

    with sim.editing_usd():
        block(table, [0, 0, -0.05], [264.0, 264.0, 0.1], (0.0, 0.0), True)
        for i, pair in enumerate(CONTROLS):
            path = "/World/Standard" + str(i)
            block(path, [*xy[i], 0.10], [0.08] * 3, pair)
            roots.append(path)
            by_item.append([path])
    for i, o in enumerate(objects, nc):
        o.set_position_orientation(
            position=th.Tensor([*xy[i], items[i]["size_m"][2] / 2 + 0.08])
            - o.scaled_bbox_center_in_base_frame.cpu(),
            orientation=th.Tensor([0.0, 0.0, 0.0, 1.0]),
        )
        roots.append(o.root_link.prim_path)
        solids = [l.prim_path for l in o.links.values() if len(l.collision_meshes)]
        if not solids:
            raise ValueError("no colliders for " + items[i]["id"])
        by_item.append(solids)
        items[i]["contact_links"] = solids
    mark("positioned")
    sim.play()
    with sim.render_on_step(False):
        sim.step()
    assert abs(sim.get_physics_dt() - DT) < 1e-8 and abs(float(sim.gravity) - 9.81) < 1e-5
    print("SETUP", roots)
    mark("loaded")
    return Rig(sim, items, roots, table, by_item)


class Rig:
    def __init__(self, sim, items, roots, table, by_item):
        self.sim, self.items = sim, items
        self.n = len(items)
        self.mass = np.array([r["mass_kg"] for r in items])
        self.com = np.array([r["com_m"] for r in items])
        self.body = sim.physics_sim_view.create_rigid_body_view(pattern=roots)
        self.by_item = by_item
        paths = [p for ps in by_item for p in ps]
        self.owner = np.repeat(np.arange(self.n), [len(ps) for ps in by_item])
        self.multi = np.array([ps != [root] for ps, root in zip(by_item, roots)])
        self.ct = sim.physics_sim_view.create_rigid_contact_view(
            pattern=paths, filter_patterns=[[table] for _ in paths], max_contact_data_count=512 * groups
        )
        print("VIEWS", self.body.prim_paths, self.ct.sensor_paths)
        assert set(self.ct.sensor_paths) == set(paths) and set(self.body.prim_paths) == set(roots)
        self.bi = np.array([list(self.body.prim_paths).index(p) for p in roots])
        self.ci = np.array([list(self.ct.sensor_paths).index(p) for p in paths])
        self.dev = self.body.get_transforms().device
        self.ix = th.arange(self.n, dtype=th.int32, device=self.dev)
        if os.getenv("FRICTION_REF_ONLY"):
            return
        # Settle freely once. Only reset roots: articulation children follow their parent.
        for step in range(2400):
            self.sim.step_physics()
            if step % 120 == 119:
                speed = cpu(self.body.get_velocities())
                if (
                    np.max(np.linalg.norm(speed[:, :3], axis=1)) < 0.001
                    and np.max(np.linalg.norm(speed[:, 3:], axis=1)) < 0.02
                ):
                    break
        print("SETTLED", step + 1, speed.round(6))
        self.initial = self.body.get_transforms().clone()
        self.reset()

    def reset(self):
        self.body.set_transforms(self.initial.clone(), self.ix)
        self.body.set_velocities(th.zeros_like(self.body.get_velocities()), self.ix)
        for _ in range(96):
            self.sim.step_physics()
        self.pose = cpu(self.body.get_transforms())[self.bi]
        return self.state()

    def centers(self):
        return self.pose[:, :3] + Rotation.from_quat(self.pose[:, 3:]).apply(self.com)

    def state(self, previous=None):
        vel = cpu(self.body.get_velocities())[self.bi]
        f, p, normal, _, count, idx = self.ct.get_contact_data(DT)
        cnt = cpu(count).reshape(-1)[self.ci].astype(int)
        start = cpu(idx).reshape(-1)[self.ci].astype(int)
        f, p, normal = cpu(f).reshape(-1), cpu(p), cpu(normal)
        assert cnt.sum() < 512 * groups and np.all(cnt >= 0)
        load = np.zeros(self.n)
        center = self.centers()
        # Accumulate every normal contact once. Do not read tangential impulses.
        cop = center.copy()
        if previous is not None:
            vel[self.multi, :3] = (center[self.multi] - previous[self.multi]) / DT
        take = np.repeat(np.arange(len(cnt)), cnt)
        if take.size:
            ix = start[take] + np.arange(len(take)) - (np.cumsum(cnt) - cnt)[take]
            assert ix.min() >= 0 and ix.max() < len(f)
            w = np.abs(f[ix] * normal[ix, 2])
            own = self.owner[take]
            load = np.bincount(own, weights=w, minlength=self.n)
            totals = np.stack(
                [np.bincount(own, weights=w * p[ix, j], minlength=self.n) for j in range(3)], axis=1
            )
            hit = load > 0
            cop[hit] = totals[hit] / load[hit, None]
        cnt = np.bincount(self.owner, weights=cnt, minlength=self.n)
        slip = vel[:, :3] + np.cross(vel[:, 3:], cop - center)
        return np.c_[center, self.pose[:, 3:], vel, load, cop, slip[:, :2], cnt]

    def step(self, lam, d):
        force = (self.mass * 9.81 * lam)[:, None] * d

        def pack(a):
            return th.as_tensor(a[np.argsort(self.bi)], device=self.dev, dtype=th.float32)

        previous = self.centers()
        self.body.apply_forces_and_torques_at_position(pack(force), None, pack(previous), self.ix, True)
        self.sim.step_physics()
        self.pose = cpu(self.body.get_transforms())[self.bi]
        return self.state(previous)

    def reference(self):
        result = {}
        for i, r in enumerate(self.items):
            rows, issues = [], []
            for path in self.by_item[i]:
                try:
                    # Keep the view alive until its backing tensor has been copied.
                    v = self.sim.physics_sim_view.create_rigid_body_view(pattern=[path])
                    if v.count != 1 or v.max_shapes == 0:
                        raise ValueError("actor or collision shapes missing")
                    props = cpu(v.get_material_properties()).reshape(-1, 3)
                    if not len(props) or not np.isfinite(props).all():
                        raise ValueError("invalid material properties")
                    rows.extend(props.tolist())
                except Exception as error:
                    print("MATERIAL_UNAVAILABLE",r["id"],path,str(error),flush=True)
                    issues.append(dict(path=path,error=str(error)))
            result[r["id"]] = dict(count=len(rows),
               materials=np.unique(np.array(rows),axis=0).tolist() if rows and not issues else [],
               issues=issues,source="reload" if os.getenv("FRICTION_REF_ONLY") else "post_trial")
        table = self.sim.physics_sim_view.create_rigid_body_view(pattern=["/World/PullPlate"])
        result["plate"] = dict(
            materials=cpu(table.get_material_properties()).reshape(-1, 3).tolist(),
            combine=str(
                self.sim.stage.GetPrimAtPath("/World/PullPlateMat")
                .GetAttribute("physxMaterial:frictionCombineMode")
                .Get()
            ),
        )
        return result


DIRECTIONS = {
    "+X": [1.0, 0.0, 0.0],
    "-X": [-1.0, 0.0, 0.0],
    "+Y": [0.0, 1.0, 0.0],
    "-Y": [0.0, -1.0, 0.0],
}


def acquire(rig, label, direction, plan, steps, release=False):
    d = np.array(DIRECTIONS[direction])
    frames = [rig.reset()]
    levels = [np.zeros(rig.n)]
    done = np.zeros(rig.n, dtype=bool)
    for j in range(steps):
        lam = np.where(done, 0.0, plan(j))
        state = rig.step(lam, d)
        if not np.isfinite(state).all():
            raise ValueError("nonfinite physics data")
        levels.append(lam)
        frames.append(state)
        if label == "ramp" and done.all():
            break
        if release:
            done |= (state[:, 7:10] @ d >= 1.0) | (j >= 40)
        if label == "ramp":
            done |= state[:, 7:10] @ d > 0.08
        done |= np.linalg.norm(state[:, :2] - frames[0][:, :2], axis=1) > 0.55
    trace = np.stack(frames).transpose(1, 0, 2)
    loads = np.stack(levels).T
    np.savez_compressed(direction + label + ".npz", state=trace, lam=loads)
    return trace, loads


def collect(rig, direction):
    d = np.array(DIRECTIONS[direction])

    def trial(name, force):
        x, u = acquire(rig, name, direction, lambda j: force, 60)
        return np.array([changed(a, d) is not None for a in x])

    ramp, u = acquire(rig, "ramp", direction, lambda j: (j + 1) / 240, 300)
    low = np.zeros(rig.n)
    high = np.minimum(1.25, u.max(axis=1) + 0.10)
    baseline = trial("zero", low)
    ok = trial("upper", high)
    if not ok.all():
        high[~ok] = 1.25
        ok = trial("upper2", high)
    print("RAMP", direction, u.max(axis=1), ok, baseline)
    for k in range(9):
        mid = (low + high) / 2
        moved = trial("bisect" + str(k), mid)
        low = np.where(moved, low, mid)
        high = np.where(moved, mid, high)
    print("BRACKET", direction, low, high)
    acquire(rig, "confirm", direction, lambda j: np.minimum(high + 0.08, 1.25), 96)
    for force in [0.42, 0.50, 0.58]:
        trial("check" + str(round(force * 100)), np.full(rig.n, force))
    for j in range(3):
        trial("low" + str(j), low)
        trial("high" + str(j), high)
    acquire(rig, "free", direction, lambda j: 1.15, 100, True)
    print("CAPTURED", direction)


def changed(a, d):
    forward = a[:, 7:10] @ d
    far = (a[:, :3] - a[0, :3]) @ d > 0.0005
    ix = np.flatnonzero(np.convolve(((forward > 0.005) & far).astype(int), np.ones(6), mode="valid") == 6)
    return int(ix[0]) if len(ix) else None


def main():
    rig = setup()
    if os.getenv("FRICTION_REF_ONLY"):
        orig=json.loads(Path("items.json").read_text())
        assert [x["id"] for x in orig]==[x["id"] for x in rig.items]
        assert all(x.get("contact_links")==y.get("contact_links") for x,y in zip(orig,rig.items))
        Path("reference.json").write_text(json.dumps(rig.reference(),allow_nan=False))
        print("FINISHED reference recovery",flush=True)
        return
    Path("channels.json").write_text(
        json.dumps(
            dict(
                hz=120,
                gravity=9.81,
                units="SI",
                state="com_xyz quat_xyzw v_xyz omega_xyz normal_N cop_xyz slip_xy contact_count",
                lam="force / (measured_mass * gravity), frame 0 before pull",
                axes="asset,step,channel",
                directions=DIRECTIONS,
                control_pairs=CONTROLS,
            )
        )
    )
    Path("items.json").write_text(json.dumps(rig.items))
    mark("ready")
    for direction in DIRECTIONS:
        collect(rig, direction)
        mark(direction)
    ref = rig.reference()
    Path("reference.json").write_text(json.dumps(ref))
    mark("complete")
    print("FINISHED", ref)


try:
    main()
except Exception:
    traceback.print_exc()
    os._exit(1)
og.shutdown()
