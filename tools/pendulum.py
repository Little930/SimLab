"""43-position torsion measurement. Store xyzw poses for the existing solver."""

import math
import numpy as np
import sapien as s
from scipy.signal import find_peaks
from fixture import scene, pose, build, load, reference, save
from layout import layout, COUNT, HZ, START, pose as load_pose
from solve import blind
from identify import metrics


def station(sc, r, spec):
    f, u = r["factor"], r["mass_scale"]
    origin = r["origin"]
    board = build(
        sc.create_actor_builder(),
        pose(origin, START),
        0.08 * u,
        f * np.array([0.00005024, 0.00005024, 0.0001]),
    )
    # Two world points on the vertical axle allow only rotation about Z.
    for z in [0, 0.12]:
        joint = sc.create_drive(
            None, s.Pose(origin + [0, 0, z]), board, s.Pose([0, 0, z])
        )
        for lock in [joint.set_limit_x, joint.set_limit_y, joint.set_limit_z]:
            lock(0, 0)
    if r["kind"] == "empty":
        return board, None
    at = pose(*load_pose(r))
    if r["kind"] in ("box", "cal"):
        J = (
            [0.0002, 0.0004, 0.00052]
            if r["kind"] == "box"
            else [0.000121666667] * 2 + [0.00016]
        )
        body = build(sc.create_actor_builder(), at, r["mass"], f * np.array(J))
    else:
        body = load(sc, spec, at)
    # A symmetric clamp about the measured mass centre. Specify the same
    # world points in the two local frames. No joint to the world on the load.
    rad = 0.055 * r["scale"]
    for dx, dy in ((rad, 0), (-rad, 0), (0, rad), (0, -rad)):
        q = s.Pose([dx, dy, r["height"]])
        child = at.inv() * pose(origin, START) * q
        d = sc.create_drive(board, q, body, child)
        for fn in (d.set_limit_x, d.set_limit_y, d.set_limit_z):
            fn(0, 0)
    return board, body


def read(p, buf):
    buf[:3] = p.p
    w, x, y, z = p.q
    buf[3:7] = x, y, z, w
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def record(sc, rigs, rows, limit):
    data = np.zeros((limit * HZ + 1, COUNT, 15), np.float32)
    for i, frame in enumerate(data):
        for (plate, payload), r, sample in zip(rigs, rows, frame):
            theta = read(plate.entity.pose, sample)
            tau = -r["k"] * theta - r["damping"] * plate.angular_velocity[2]
            sample[14] = tau
            if payload is not None:
                read(payload.entity.pose, sample[7:14])
            plate.add_force_torque([0.0, 0.0, 0.0], [0.0, 0.0, tau])
        if i >= 18 * HZ and i % (3 * HZ) == 0:
            if all(
                len(find_peaks(y, prominence=np.ptp(y) * 0.04, distance=HZ * 0.22)[0])
                >= 12
                for y in data[: i + 1, 11:, 5].T
            ):
                break
        sc.step()
    return data[: i + 1]


def measure(spec, item, out, limit, cuda=False):
    rows = layout([item])
    for r in rows:
        r["k"] *= 3
    save(out / "setup.json", rows)
    sc = scene(HZ)
    rigs = [station(sc, r, spec) for r in rows]
    frames = record(sc, rigs, rows, limit)
    np.save(out / "traces.npy", frames)
    res = blind(rows, frames, cuda)
    res["quality_backend"] = "cuda" if cuda else "cpu"
    save(out / "inertia.blind.json", res)
    m, c, I = reference(rigs[11][1])
    res.update(
        id=item["id"],
        frames=len(frames),
        hz=HZ,
        reference_kg=m,
        reference_com=c,
        reference_inertia=I,
    )
    if "I" in res:
        res["comparison"] = metrics(res["I"], I)
    save(out / "inertia.json", res)
    return res
