"""Four-direction horizontal pulls using measured local COM and mass."""

import numpy as np
import sapien as s
from fixture import Dynamic, load, pose, rot, save, scene, vertices, Rot
from pull_reduce import DIRECTIONS, G, HZ, changed, static, dynamic


def materials(body):
    return np.unique(
        [
            [m.static_friction, m.dynamic_friction, m.restitution]
            for shape in body.collision_shapes
            for m in [shape.physical_material]
        ],
        axis=0,
    )


class Rig:
    def __init__(self, spec, item, control=None):
        sc = self.sc = scene(HZ)
        self.mass = item["mass"]
        self.com = np.asarray(item["com"])
        self.weight = self.mass * G
        builder = sc.create_actor_builder()
        builder.add_box_collision(
            half_size=[2, 2, 0.05], material=sc.default_physical_material
        )
        builder.initial_pose = s.Pose([0, 0, -0.05])
        self.plate = builder.build_static().find_component_by_type(
            s.physx.PhysxRigidStaticComponent
        )
        if control is None:
            self.body = load(sc, spec, s.Pose([0, 0, 1]))
            r = Rot.from_euler("x", 90, degrees=True)
            v = r.apply(vertices(self.body) - self.com)
            self.start = pose([0, 0, 0.001 - v[:, 2].min()] - r.apply(self.com), r)
        else:
            box = sc.create_actor_builder()
            box.add_box_collision(
                half_size=[0.05, 0.05, 0.01],
                material=sc.create_physical_material(*control, 0),
            )
            box.initial_pose = self.start = s.Pose([0, 0, 0.011])
            self.body = box.build().find_component_by_type(Dynamic)
            self.body.mass = self.mass
        self.entity = self.body.entity
        self.entity.pose = self.start
        for _ in range(2000):
            sc.step()
        self.rest = self.entity.pose
        # The plate is horizontal with its upper face at z=0.
        if not np.isfinite(self.rest.p).all() or self.rest.p[2] < -1:
            raise ValueError("invalid resting pose")

    def reset(self):
        # Clear persistent contact caches. No joint, pose lock, friction or damping override.
        self.sc.remove_entity(self.entity)
        self.entity.pose = self.rest
        b = self.body
        self.sc.add_entity(self.entity)
        b.linear_velocity = np.zeros(3)
        b.angular_velocity = np.zeros(3)
        b.wake_up()
        for _ in range(HZ):
            self.sc.step()
        return self.state()

    def state(self):
        b = self.body
        p = self.entity.pose
        center = p.p + rot(p).apply(self.com)
        v, w = b.linear_velocity, b.angular_velocity
        normal = 0.0
        moment = np.zeros(3)
        count = 0
        for c in self.sc.get_contacts():
            sign = 1 if c.bodies[0] == b else -1
            for point in c.points:
                impulse = sign * float(point.impulse[2])
                if impulse > 0:
                    normal += impulse
                    moment += impulse * point.position
                    count += 1
        cop = moment / normal if normal else center
        x, y, z = cop - center
        sx = v[0] + w[1] * z - w[2] * y
        sy = v[1] + w[2] * x - w[0] * z
        return np.array(
            [*center, *p.q[1:], p.q[0], *v, *w, normal * HZ, *cop, sx, sy, count]
        )

    def step(self, force, center):
        if force.any():
            self.body.add_force_at_point(force, center)
        self.sc.step()
        return self.state()


def collect(rig, d, path):
    data = {}

    def trial(name, level, duration=0.5):
        states = [rig.reset()]
        levels = [0.0]
        released = False
        for j in range(round(duration * HZ)):
            lam = (j + 1) / (2 * HZ) if name == "ramp" else level
            if released:
                lam = 0.0
            a = rig.step(d * (rig.weight * lam), states[-1][:3])
            levels.append(lam)
            states.append(a)
            v = a[7:10] @ d
            if name == "ramp" and v > 0.08:
                break
            if name == "free" and (v >= 1.0 or (j + 1) / HZ >= 41 / 120):
                released = True
            if np.linalg.norm(a[:2] - states[0][:2]) > 0.55:
                released = True
        x = np.stack(states)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite physics data")
        data[name] = x, np.array(levels)
        return changed(x, d) is not None

    trial("ramp", 0, 2.5)
    lo, hi = 0.0, min(1.25, data["ramp"][1].max() + 0.10)
    trial("zero", lo)
    if not trial("upper", hi):
        hi = 1.25
        trial("upper2", hi)
    for k in range(9):
        mid = (lo + hi) / 2
        if trial(f"bisect{k}", mid):
            hi = mid
        else:
            lo = mid
    trial("confirm", min(hi + 0.08, 1.25), 0.8)
    for k in (42, 50, 58):
        trial(f"check{k}", k / 100)
    for j in range(3):
        trial(f"low{j}", lo)
        trial(f"high{j}", hi)
    trial("free", 1.15, 100 / 120)
    if path:
        np.savez_compressed(
            path, **{name: np.column_stack([x, u]) for name, (x, u) in data.items()}
        )
    return dict(static=static(data, d, rig.mass), dynamic=dynamic(data, d, rig.mass))


def measure(spec, item, out, control=None):
    if not 0 < item["mass"] <= 20 or max(item["size"]) > 2.25:
        raise ValueError("out of measurement range")
    rig = Rig(spec, item, control)
    results = {}
    for key, d in DIRECTIONS.items():
        results[key] = collect(rig, np.array(d), out / (key + ".npz") if out else None)
    obj, plate = materials(rig.body), materials(rig.plate)
    pair = (obj[0, :2] + plate[0, :2]) / 2 if len(obj) == len(plate) == 1 else None
    report = dict(
        status="ok",
        item=item,
        hz=HZ,
        rest_q_wxyz=rig.rest.q,
        material=obj,
        plate=plate,
        reference_average=pair,
        directions=results,
    )
    if out:
        save(out / "friction.json", report)
    return report
