"""Native RoboTwin actors. No robot, rendering, dynamics patch or world mount on the payload."""

import csv
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import sapien as s
from sapien import physx as px
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
# Avoid envs/__init__.py importing planning/rendering dependencies.
pkg = types.ModuleType("rt_utils")
pkg.__path__ = [str(ROOT / "evaluation/envs/utils")]
sys.modules[pkg.__name__] = pkg
create_actor = importlib.import_module("rt_utils.create_actor").create_actor
Dynamic = px.PhysxRigidDynamicComponent


def targets():
    with (ROOT / "dataset/targets.csv").open() as f:
        return {
            f"{c}-{i}-{g}g": (c, int(i), int(g)) for c, i, g in list(csv.reader(f))[1:]
        }


def save(path, data):
    def encode(x):
        return x.tolist()

    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=encode, allow_nan=False, indent=2))
    tmp.replace(path)


def scene(hz):
    sc = s.Scene(systems=[px.PhysxCpuSystem()])
    sc.set_timestep(1 / hz)
    sc.default_physical_material = sc.create_physical_material(0.5, 0.5, 0)
    return sc


def pose(x, r=Rot.identity()):
    return s.Pose(x, np.roll(r.as_quat(), 1))


def rot(p):
    return Rot.from_quat(np.roll(p.q, -1))


def load(sc, spec, at):
    category, model, grams = spec
    # Suppress the visual call in this isolated, CPU-only measurement worker.
    cls = type(sc.create_actor_builder())
    add = cls.add_visual_from_file
    try:
        cls.add_visual_from_file = lambda *args, **kwargs: None
        actor = create_actor(sc, at, category, convex=True, model_id=model)
    finally:
        cls.add_visual_from_file = add
    if grams != 10:
        actor.set_mass(grams / 1000)
    body = actor.actor.find_component_by_type(Dynamic)
    if not body.collision_shapes:
        raise ValueError("missing collision shapes")
    return body


def vertices(body):
    return np.vstack(
        [
            rot(j.local_pose).apply(j.vertices * j.scale) + j.local_pose.p
            for j in body.collision_shapes
        ]
    )


def build(builder, at, mass, inertia):
    builder.set_mass_and_inertia(mass, s.Pose(), inertia)
    builder.initial_pose = at
    b = builder.build().find_component_by_type(Dynamic)
    b.solver_position_iterations = 32
    b.solver_velocity_iterations = 8
    b.sleep_threshold = 0
    b.angular_damping = 0
    return b


def attach(sc, board, body):
    # Joint frame at the origin of the load, with its initial relative pose.
    rel = board.entity.pose.inv() * body.entity.pose
    # Three non-collinear ball joints fix the relative orientation as well.
    for anchor in ([0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]):
        q = s.Pose(anchor)
        d = sc.create_drive(board, rel * q, body, q)
        for fn in (d.set_limit_x, d.set_limit_y, d.set_limit_z):
            fn(0, 0)


def reference(b):
    R = rot(b.cmass_local_pose).as_matrix()
    return b.mass, b.cmass_local_pose.p.astype(float), R @ np.diag(b.inertia) @ R.T
