"""Resident multi-scene mass and CoM measurement. Run via scripts/mass_com.sh."""

import argparse, json, os, sys, time, traceback
import subprocess
from bench import plan, read_range
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("edge", type=float)
parser.add_argument("keys", nargs="+")
parser.add_argument(
    "--micro", action="store_true", help="60 mm, 10 g bench for small rigid samples"
)
parser.add_argument(
    "--num-envs",
    type=int,
    default=json.loads((here / "com_config.json").read_text())["num_envs"],
)
args = parser.parse_args()
out, envelope, keys = args.out, args.edge, args.keys
if not 1 <= args.num_envs <= 32 or len(set(keys)) != len(keys):
    parser.error("expected 1..32 scenes and unique asset IDs")
n = min(args.num_envs, len(keys))
out.mkdir(exist_ok=True, parents=True)


def mark(batch, phase):
    atomic(
        out / "progress.json",
        dict(keys=batch, phase=phase, time=time.time(), pid=os.getpid(), num_envs=n),
    )


def atomic(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, default=lambda x: x.tolist(), allow_nan=False))
    tmp.replace(path)


groups, rejected = plan(keys, args.micro)
for key, why in rejected.items():
    atomic(
        out / (key + ".json"),
        dict(id=key, status="unsupported", failures={"geometry": why}, trials=[]),
    )
if len(groups) != 1:
    failed_groups = []
    for spec, members in groups.items():
        if (out / "STOP").exists() or (out.parent / "STOP").exists():
            sys.exit(1)
        child = subprocess.run(
            [
                sys.executable,
                "-B",
                "-u",
                __file__,
                str(out),
                str(spec.edge),
                *members,
                "--num-envs",
                str(args.num_envs),
            ],
        )
        if child.returncode:
            failed_groups.extend(members)
    if failed_groups:
        mark(failed_groups, "group_error")
        sys.exit(1)
    mark([], "done")
    sys.exit(0)
spec, sizes = next(iter(groups.items()))
keys = list(sizes)
n = min(args.num_envs, len(keys))
envelope = spec.edge
if envelope > 5:
    n = 1
print("BENCH", spec, len(keys), flush=True)
mark(keys[:n], "start")
import numpy as np
from replay_resident import mass_check, projection
import torch as th
from scipy.spatial.transform import Rotation
import omnigibson as og
from omnigibson.macros import gm

gm.ENABLE_OBJECT_STATES = True
gm.ENABLE_TRANSITION_RULES = True
gm.USE_GPU_DYNAMICS = True
gm.RENDER_VIEWER_CAMERA = False
gm.DEFAULT_VIEWER_WIDTH = 128
gm.DEFAULT_VIEWER_HEIGHT = 128
gm.GPU_AGGR_PAIRS_CAPACITY = 524288
gm.GPU_MAX_PARTICLE_CONTACTS = 65536
gm.GPU_MAX_RIGID_CONTACT_COUNT = 262144
gm.GPU_MAX_RIGID_PATCH_COUNT = 65536
from digital_scale import ContactWeightSensor

edge, board_mass, standard_mass, initial_range = spec
micro = edge < 0.46
# Large decks increase the lever arms, not the radii of the contact pads.
span = edge / 0.46
ratio = 1.0 if edge > 1.2 else span
standard_tol = 0.00005 if micro else 0.005
standard_size = 0.008 if micro else 0.05 * max(1.0, edge / 5)
threshold = 1e-6
plate_z = 0.8774
board_z = plate_z + 0.030 * ratio
start_z = board_z + (0.0001 if edge > 1.2 else 0.0006 * ratio)
top_z = board_z + 0.010 * ratio
feet = np.array([[-0.15, -0.13], [0.15, -0.13], [0, 0.17]]) * span


def tensor(x):
    return th.as_tensor(x, dtype=th.float32)


def pose(obj):
    p, q = obj.get_position_orientation()
    return (
        p.cpu().numpy().astype(float),
        Rotation.from_quat(q.cpu().numpy()).as_matrix(),
    )


def relative_links(obj):
    """Snapshot fixed link transforms while the measured pose is still live."""
    p, R = pose(obj)
    frames = {}
    for link in obj.links.values():
        t, Q = pose(link)
        frames[link.name] = dict(offset=R.T @ (t - p), rotation=R.T @ Q)
    return frames


def solve(rows):
    A = np.vstack([r["R"][:2] for r in rows])
    b = np.concatenate([r["xy"] - r["p"][:2] for r in rows])
    c, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank != 3 or np.linalg.cond(A) > 10:
        raise ValueError("Insufficient independent poses")
    return c, np.linalg.norm((A @ c - b).reshape(-1, 2), axis=1)


angles = (0, 90, -90, 180)
parking = [0, 3 * envelope + 2, envelope + 2]


class Rig:
    def __init__(self, scene, i):
        from scale_bridge import DigitalScale
        from pxr import UsdGeom, UsdPhysics, Gf

        self.scene = scene
        self.i = i
        self.origin = scene.get_position_orientation()[0].cpu().numpy().astype(float)
        self.board = scene.object_registry("name", "tabletop")
        self.ref = scene.object_registry("name", "standard")
        self.scales = []
        for j, (x, y) in enumerate(feet):
            scale = DigitalScale(name="balance" + str(j))
            # The original scale positions the plate 39.3 mm to the left.
            scale.add_to_scene(scene, [float(x + 0.0393), float(y), plate_z - 0.0774])
            if ratio != 1:
                # Scale only the test fixture. Keep DigitalScale's contact
                # filters, sensor and original BEHAVIOR samples unchanged.
                for part in (scale.body, scale.plate):
                    part.scale = part.scale * ratio
                for part, dx, dz in (
                    (scale.body, 0.0393, -0.0442),
                    (scale.plate, 0, -0.0025),
                ):
                    part.set_position_orientation(
                        position=tensor([x + ratio * dx, y, plate_z + ratio * dz]),
                        frame="scene",
                    )
            self.scales.append(scale)
        self.root = self.board.root_link
        if edge > 1.2:
            self.root.solver_position_iteration_count = 16
            self.root.solver_velocity_iteration_count = 8
        with og.sim.editing_usd():
            for j, (x, y) in enumerate(feet):
                tip = UsdGeom.Sphere.Define(
                    og.sim.stage, self.root.prim_path + "/tip" + str(j)
                )
                tip.CreateRadiusAttr(0.02 * ratio / edge)
                tip.AddTranslateOp().Set(
                    Gf.Vec3d(float(x / edge), float(y / edge), -0.5)
                )
                UsdPhysics.CollisionAPI.Apply(tip.GetPrim())

    def put(self, obj, pos, q=(0, 0, 0, 1)):
        obj.set_position_orientation(
            position=tensor(self.origin + pos), orientation=tensor(q)
        )
        obj.keep_still()
        obj.wake()

    def reset_views(self, first=False):
        for s in self.scales:
            if first:
                s.initialize()
            else:
                s.reset()
            if self.obj.root_link.prim_path not in s._paths:
                raise RuntimeError("missing object")
            if not all(
                z.startswith(self.root.prim_path.split("/tabletop/")[0] + "/")
                for z in s._paths
            ):
                raise RuntimeError("cross-scene sensor")
        self.idx = [s._paths.index(self.root.prim_path) for s in self.scales]

    def bind(self, obj, key, first):
        self.obj = obj
        self.key = key
        self.board.root_link.mass = float(board_mass)
        self.ref.root_link.mass = float(standard_mass)
        self.reset_views(first)
        self.put(obj, parking)
        self.put(self.ref, [-2 - edge, 0, 1])
        self.traces = {}
        self.trials = []
        self.issues = {}
        self.initial_links = relative_links(obj)

    def prepare(self, label):
        self.label = label
        self.mount = label.startswith("mount_")
        if label == "empty":
            load = None
        elif label == "standard":
            load = self.ref
            self.put(
                load,
                [
                    0.04 * span,
                    -0.04 * span,
                    top_z
                    + standard_size / 2
                    + (0.005 if edge > 1.2 else 0.0476 * ratio),
                ],
            )
        else:
            load = self.obj
            if label == "pose_0":
                self.put(self.ref, [-2 - edge, 0, 1])
            q = Rotation.from_euler(
                "y", int(label.split("_")[1]), degrees=True
            ).as_quat()
            self.put(load, [0, 0, envelope + 2], q)
            lo, hi = [t.cpu().numpy().astype(float) for t in load.aabb]
            p, _ = pose(load)
            if not np.isfinite([lo, hi]).all() or max(hi - lo) > edge:
                raise ValueError("outside platform")
            target = p - (lo + hi) * 0.5
            target[2] = p[2] - lo[2] + top_z + 0.015 * min(1, ratio)
            if self.mount:
                target[2] += 0.02 * ratio
                self.target = target
                self.rotation = Rotation.from_quat(q).as_matrix()
            self.put(load, target, q)
        self.put(self.board, [0, 0, start_z])
        for s in self.scales:
            s.reset()
        self.bodies = [self.board] + ([load] if load else [])
        self.data = []
        self.live = []
        self.hist = []
        self.done = False

    def sample(self):
        if any(not s._pending or s._pending[-1] is None for s in self.scales):
            raise RuntimeError("missing physics substep")
        row = [float(s._pending[-1][j]) for s, j in zip(self.scales, self.idx)]
        for s in self.scales:
            s.update()
        self.data.append(row)
        self.live.append(
            not any(o.root_link.is_asleep for o in self.bodies)
            and np.allclose(row, [s.raw_force_n for s in self.scales], atol=1e-6)
        )

    def inspect(self, g):
        if self.done:
            return
        self.hist.append([pose(o) for o in self.bodies])
        if len(self.hist) < 7 or not all(self.live[-600:]):
            return
        f = np.array(self.data[-600:])
        if self.label in ("empty", "standard") and edge > 1.2:
            print(
                "CHECK",
                self.label,
                len(self.data),
                f.mean(0) / g,
                "delta_N",
                max(abs(f[:300].mean(0) - f[300:].mean(0))),
                "z",
                self.hist[-1][0][0][2] - self.origin[2],
                "expected",
                board_z,
                flush=True,
            )
        if (
            not np.isfinite(f).all()
            or min(f.mean(0)) <= (0.001 if micro else 0.05)
            or max(abs(f[:300].mean(0) - f[300:].mean(0)))
            >= (0.0005 if micro else 0.005)
        ):
            return
        for j, (p, R) in enumerate(self.hist[-1]):
            for prev in self.hist[-6:]:
                t, Q = prev[j]
                if not (
                    np.linalg.norm(t - p) < 0.00005
                    and np.arccos(np.clip((np.trace(Q @ R.T) - 1) / 2, -1, 1)) < 0.001
                ):
                    return
        p, R = self.hist[-1][0]
        if abs(p[2] - self.origin[2] - board_z) >= 0.01 * ratio:
            return
        self.done = True
        L = (p - self.origin + np.c_[feet, [-0.01 * ratio] * 3] @ R.T)[:, :2]
        F = f.mean(0)
        meter = read_range(
            np.asarray(self.data),
            g,
            og.sim.get_physics_dt(),
            initial_range,
            ContactWeightSensor,
        )
        meter["stock_overload"] = any(s.is_overloaded for s in self.scales)
        if self.label == "empty":
            if abs(F.sum() / g - board_mass) > standard_tol:
                raise ValueError("tare")
            self.tare = F
            self.base = L
            self.empty_meter = meter
            return
        mass = (F - self.tare).sum() / g
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError("net load")
        xy, shift, moved = projection(F, L, self.tare, self.base, threshold)
        p, R = self.hist[-1][1]
        p = p - self.origin
        info = dict(
            label=self.label, mass=mass, p=p, R=R, F=F, tips=L, xy=xy, meter=meter
        )
        info.update(
            board_shift=shift,
            dynamic_tare=moved,
            xy_static=(F @ L - self.tare @ self.base) / (mass * g),
        )
        if self.label == "standard":
            print(
                "STANDARD",
                self.key,
                mass * 1000,
                "g, offset mm",
                (xy - p[:2]) * 1000,
                flush=True,
            )
            if abs(mass - standard_mass) > standard_tol or np.linalg.norm(
                xy - p[:2]
            ) > (0.0005 if micro else 0.005):
                raise ValueError("calibration")
            self.cal = info
        else:
            if self.mount:
                if (
                    np.linalg.norm(p - self.target) > 0.002
                    or np.linalg.norm(R - self.rotation) > 0.01
                ):
                    raise ValueError("fixture moved")
            elif not (
                top_z - 0.0174 * ratio
                <= float(self.obj.aabb[0][2]) - self.origin[2]
                <= top_z + 0.0326 * ratio
            ):
                raise ValueError("off platform")
            info["frames"] = relative_links(self.obj)
            self.trials.append(info)

    def attach(self, sim):
        from pxr import UsdPhysics, Gf

        t, Q = pose(self.obj.root_link)
        rel = Q.T @ (self.origin + [0, 0, start_z] - t)
        quat = Rotation.from_matrix(Q.T).as_quat()
        path = f"/World/test_mount_{self.i}"
        j = UsdPhysics.FixedJoint.Define(sim.stage, path)
        j.CreateExcludeFromArticulationAttr(True)
        j.CreateBody0Rel().SetTargets([self.root.prim_path])
        j.CreateBody1Rel().SetTargets([self.obj.root_link.prim_path])
        j.CreateLocalPos0Attr(Gf.Vec3f(0))
        j.CreateLocalPos1Attr(Gf.Vec3f(*rel.tolist()))
        j.CreateLocalRot0Attr(Gf.Quatf(1))
        j.CreateLocalRot1Attr(Gf.Quatf(*quat[[3, 0, 1, 2]].tolist()))

        return path

    def needs_mount(self):
        if len(self.trials) < 2:
            return True
        try:
            solve(self.trials)
        except ValueError:
            self.rank_failure = True
            return True
        return False

    def finish(self, rep, tic):
        rows, failures, obj, key, traces = (
            self.trials,
            self.issues,
            self.obj,
            self.key,
            self.traces,
        )
        result = dict(
            id=key,
            bbox_size=sizes[key],
            initial_range_kg=initial_range,
            empty_meter=self.empty_meter,
            envelope=envelope,
            edge=edge,
            board_kg=board_mass,
            foot_radius_m=0.02 * ratio,
            board_iterations=[
                int(self.root.solver_position_iteration_count),
                int(self.root.solver_velocity_iteration_count),
            ],
            standard_kg=standard_mass,
            standard_tol=standard_tol,
            tare_threshold_m=threshold,
            dt=og.sim.get_physics_dt(),
            g=float(og.sim.gravity),
            pid=os.getpid(),
            num_envs=n,
            env_index=self.i,
            batch=rep,
            origin=self.origin,
            trials=rows,
            failures=failures,
            status="failed",
            tare=self.tare,
            base=self.base,
            calibration=self.cal,
            free_pose_count=self.free_count,
            free_rank_deficient=self.rank_failure,
            **mass_check(rows),
        )
        if rows:
            result.update(
                mass_g=1000 * np.mean([r["mass"] for r in rows]), status="mass_only"
            )
        if len(rows) >= 2:
            try:
                c, res = solve(rows)
                result.update(
                    com_mm=c * 1000,
                    residual_mm=res * 1000,
                    status=(
                        "mounted"
                        if any(r["label"].startswith("mount") for r in rows)
                        else ("ok" if len(rows) == 4 else "partial")
                    ),
                )
            except ValueError as err:
                failures["solve"] = str(err)
        # Read engine parameters only after the measurement is complete.
        if result["mass_consistent"] is False:
            print("MASS SPREAD", key, result["mass_spread_g"], "g", flush=True)
        final = relative_links(obj)
        params = [
            (l.name, float(l.mass), l.center_of_mass.cpu().numpy().reshape(3).copy())
            for l in obj.links.values()
        ]
        total = sum(m for _, m, _ in params)
        if total > 0:

            def reference(frames):
                return np.array(
                    [
                        frames[k]["offset"] + frames[k]["rotation"] @ c
                        for k, _, c in params
                    ]
                )

            masses = [m for _, m, _ in params]

            def combined(locations):
                return 1000 * np.average(locations, axis=0, weights=masses)

            loaded = reference(self.initial_links)
            at_save = reference(final)
            observed = (
                np.array([reference(t["frames"]) for t in rows])
                if rows
                else loaded[None]
            )
            mean = observed.mean(axis=0)
            links = [
                dict(name=k, mass=m, local_com=c, com=loc)
                for (k, m, c), loc in zip(params, mean)
            ]
            spread = float(1000 * np.linalg.norm(observed - loaded, axis=2).max())
            result.update(
                engine_g=total * 1000,
                links=links,
                initial_links=self.initial_links,
                save_links=final,
                initial_mm=combined(loaded),
                save_mm=combined(at_save),
                reference_delta_mm=spread,
                reference_source="accepted" if rows else "initial",
            )
            # Never choose the reference closest to the measured answer.
            # Fixed links must agree with the original assembly to 0.1 mm.
            if spread <= 0.1:
                result["engine_mm"] = combined(mean)
                if "com_mm" in result:
                    result["error_mm"] = np.linalg.norm(
                        result["com_mm"] - result["engine_mm"]
                    )
            else:
                result["reference_issue"] = "inconsistent fixed-link transforms"
        result["elapsed"] = time.monotonic() - tic

        tmp = out / (key + ".npz.tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **traces)
        tmp.replace(out / (key + ".npz"))
        atomic(out / (key + ".json"), result)
        print(
            "FINISHED",
            key,
            result["status"],
            result.get("mass_g"),
            result.get("error_mm"),
            failures,
            flush=True,
        )


def isolate(sim, rigs):
    # Scenes share a PhysX world. Exclude other stations even for oversize assets.
    from pxr import UsdPhysics

    with sim.editing_usd():
        paths = [f"/World/balance_group_{r.i}" for r in rigs]
        for r, path in zip(rigs, paths):
            group = UsdPhysics.CollisionGroup.Define(sim.stage, path)
            root = r.root.prim_path.split("/tabletop/")[0]
            group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets([root])
            group.CreateFilteredGroupsRel().SetTargets([p for p in paths if p != path])


def phase(sim, rigs, selected, label):
    if not selected:
        return
    mark([r.key for r in selected], label)
    active = []
    for r in selected:
        try:
            r.prepare(label)
        except ValueError as e:
            r.issues[label] = str(e)
        else:
            active.append(r)
    if not active:
        return
    mounts = []
    try:
        if label.startswith("mount_"):
            with sim.editing_usd():
                for r in active:
                    mounts.append(r.attach(sim))
            sim.render()
            for r in rigs:
                r.reset_views()
        steps = 3600 if edge > 1.2 else 1440
        for step in range(steps):
            if step % 12 == 0:
                for r in active:
                    # A faster station still advances while its peers settle.
                    # Keep it awake but freeze its accepted sample window.
                    for o in r.bodies:
                        o.wake()
            sim.step_physics()
            # Capture instantaneous support before update() drains each buffer.
            for r in rigs:
                if r in active and not r.done:
                    r.sample()
                else:
                    for scale in r.scales:
                        scale.update()
            if (step + 1) % 120:
                continue
            sim.render()
            for r in active:
                try:
                    r.inspect(float(sim.gravity))
                except ValueError as err:
                    r.issues[label] = str(err)
                    r.done = True
            if all(r.done for r in active):
                break
        for r in active:
            if not r.done:
                r.issues[label] = "unstable"
            r.traces[label] = np.array(r.data, dtype=np.float32)
            r.traces[label + "_live"] = np.asarray(r.live)
        print(
            label,
            step + 1,
            "active",
            len(active),
            "failures",
            sum(label in r.issues for r in selected),
            flush=True,
        )
    finally:
        if mounts:
            with sim.editing_usd():
                for path in mounts:
                    sim.stage.RemovePrim(path)
            sim.render()
            sim.update_handles()
            for r in rigs:
                r.reset_views()


def main():
    env = og.Environment(
        configs=dict(
            scene=dict(type="Scene", use_floor_plane=False),
            env=dict(physics_frequency=120, num_envs=n),
            objects=[
                dict(
                    type="PrimitiveObject",
                    name="tabletop",
                    primitive_type="Cube",
                    scale=[edge, edge, 0.02 * ratio],
                    position=[0, 0, 1],
                ),
                dict(
                    type="PrimitiveObject",
                    name="standard",
                    primitive_type="Cube",
                    scale=[standard_size] * 3,
                    position=[2, 0, 1],
                ),
            ],
        )
    )
    env.reset()
    sim = og.sim
    from omnigibson.objects.dataset_object import DatasetObject

    sim.stop()
    rigs = [Rig(scene, i) for i, scene in enumerate(env.scenes)]
    assert len(rigs) == n and len({r.root.prim_path for r in rigs}) == n

    isolate(sim, rigs)
    sim.play()
    sim.step()
    assert abs(sim.get_physics_dt() - 1 / 120) < 1e-8
    current = []
    previous = []
    for start in range(0, len(keys), n):
        if (out.parent / "STOP").exists() or (out / "STOP").exists():
            break
        rep = start // n
        batch = keys[start : start + n]
        current = rigs[: len(batch)]
        tic = time.monotonic()
        mark(batch, "load")
        sim.stop()
        if previous:
            sim.batch_remove_objects(objs=previous)
        objects = []
        for key in batch:
            cat, model = key.rsplit("-", 1)
            objects.append(DatasetObject(name="sample", category=cat, model=model))
        sim.batch_add_objects(objs=objects, scenes=env.scenes[: len(batch)])
        previous = objects
        for r, o in zip(current, objects):
            o.set_position_orientation(position=tensor(r.origin + parking))
        sim.play()
        sim.step()
        for r, o, key in zip(current, objects, batch):
            r.bind(o, key, rep == 0)
            r.rank_failure = False
        for r in rigs[len(batch) :]:
            for s in r.scales:
                s.close()
        print("LOADED", rep, batch, flush=True)
        phase(sim, current, current, "empty")
        if rep == 0:
            phase(sim, current, [r for r in current if not r.issues], "standard")
        good = [r for r in current if not r.issues]
        for angle in angles:
            phase(sim, current, good, "pose_" + str(angle))
        for r in good:
            r.free_count = len(r.trials)
        for angle in (90, 0, -90, 180):
            phase(
                sim,
                current,
                [r for r in good if r.needs_mount()],
                "mount_" + str(angle),
            )
        mark(batch, "save")
        for r in good:
            r.finish(rep, tic)
        if len(good) != len(current):
            bad = {r.key: r.issues for r in current if r not in good}
            for r in current:
                if r not in good:
                    np.savez_compressed(out / (r.key + ".calibration.npz"), **r.traces)
            mark(list(bad), "calibration")
            raise RuntimeError(f"platform check failed: {bad}")
    for r in current:
        for s in r.scales:
            s.close()
    mark([], "done")


try:
    main()
except Exception:
    traceback.print_exc()
    sys.stderr.flush()
    sys.stdout.flush()
    os._exit(1)
og.shutdown()
