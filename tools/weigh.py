"""Three supported feet, free placement first, plate-mounted fallback."""

import numpy as np
import sapien as s
from scipy.spatial.transform import Rotation as Rot
from bench import choose, read_range
from meter import ContactWeightSensor
from replay_resident import projection, solve, mass_check, replay
from fixture import load, build, scene, vertices, pose, rot, attach, reference, save

HZ = 120
G = 9.81


def station(sc, cfg):
    edge, mass = cfg.edge, cfg.board
    ratio = min(1.2, edge) / 0.46
    tips = np.array([[-0.15, -0.13, 0], [0.15, -0.13, 0], [0, 0.17, 0]]) * (edge / 0.46)
    tips[:, 2] = -0.01 * ratio
    h = 0.03 * ratio
    pads = {}
    b = sc.create_actor_builder()
    b.add_box_collision(half_size=[edge / 2, edge / 2, 0.01 * ratio])
    for i, v in enumerate(tips):
        pad = sc.create_actor_builder()
        pad.add_box_collision(half_size=[0.035 * ratio, 0.035 * ratio, 0.005 * ratio])
        pad.initial_pose = s.Pose([*v[:2], -0.005 * ratio])
        pads[pad.build_static()] = i
        b.add_sphere_collision(s.Pose(v), radius=0.02 * ratio)
    I = mass / 12 * np.array([edge**2 + (0.02 * ratio) ** 2] * 2 + [2 * edge**2])
    board = build(b, s.Pose([0, 0, h + 0.0006 * ratio]), mass, I)
    return board, pads, tips, 0.04 * ratio, ratio


def observe(sc, cfg, body, traces, label):
    board, pads, feet, top, ratio = station(sc, cfg)
    micro = cfg.edge < 0.46
    if label == "standard":
        b = sc.create_actor_builder()
        side = 0.008 if micro else 0.05
        b.add_box_collision(half_size=[side / 2] * 3)
        body = build(
            b,
            s.Pose([0, 0, top + side / 2 + 0.001]),
            cfg.standard,
            [cfg.standard * side**2 / 6] * 3,
        )
    elif body is not None:
        r = Rot.from_euler("y", int(label.split("_")[1]), degrees=True)
        v = r.apply(vertices(body))
        p = -(v.min(0) + v.max(0)) / 2
        p[2] = top - v[:, 2].min() + 0.015 * min(1, ratio)
        body.entity.pose = pose(p, r)
        if label.startswith("mount"):
            attach(sc, board, body)
    values, live, positions = [], [], []
    for j in range(12 * HZ):
        if j % 12 == 0:
            board.wake_up()
            if body is not None:
                body.wake_up()
        sc.step()
        F, seen = np.zeros(3), np.zeros(3, bool)
        for pair in sc.get_contacts():
            a, b = pair.bodies
            if a == board or b == board:
                pad = (b if a == board else a).entity
                if pad in pads and pair.points:
                    i = pads[pad]
                    F[i] += (
                        (1 if a == board else -1)
                        * HZ
                        * sum(pt.impulse[2] for pt in pair.points)
                    )
                    seen[i] = True
        values.append(F)
        live.append(seen.all())
        if (j + 1) % HZ:
            continue
        positions.append([x.entity.pose for x in (board, body) if x is not None])
        if len(positions) < 7 or not all(live[-600:]):
            continue
        f = np.array(values[-600:])
        if f.mean(0).min() <= (0.001 if micro else 0.05):
            continue
        if abs(f[:300].mean(0) - f[300:].mean(0)).max() >= (0.0005 if micro else 0.005):
            continue
        if all(
            np.linalg.norm(a.p - b.p) < 0.00005
            and (rot(a).inv() * rot(b)).magnitude() < 0.001
            for earlier in positions[-6:]
            for a, b in zip(earlier, positions[-1])
        ):
            break
    else:
        traces[label] = np.asarray(values)
        traces[label + "_live"] = np.array(live)
        raise ValueError(f"unstable {label}: {np.mean(values[-600:],0)}")
    traces[label] = np.asarray(values)
    traces[label + "_live"] = np.array(live)
    actual = positions[-1][0]
    t = (rot(actual).apply(feet) + actual.p)[:, :2]
    meter = read_range(traces[label], G, 1 / HZ, cfg.initial_range, ContactWeightSensor)
    row = dict(F=f.mean(0), tips=t, label=label, meter=meter)
    if body is not None:
        actual = positions[-1][1]
        row.update(p=actual.p.astype(float), R=rot(actual).as_matrix())
    return row


def measure(key, spec, out):
    tmp = scene(HZ)
    v = vertices(load(tmp, spec, s.Pose([0, 0, 1])))
    size = np.ptp(v, axis=0).tolist()
    cfg = choose(size)
    tol = 0.00005 if cfg.edge < 0.46 else 0.005
    rows, fail, traces = [], {}, {}
    r = dict(
        id=key,
        dt=1 / HZ,
        g=G,
        trials=rows,
        failures=fail,
        status="failed",
        bbox_size=size,
        standard_kg=cfg.standard,
        standard_tol=tol,
        board_kg=cfg.board,
        initial_range_kg=cfg.initial_range,
        tare_threshold_m=1e-6,
    )
    try:
        e = observe(scene(HZ), cfg, None, traces, "empty")
        r.update(tare=e["F"], base=e["tips"], empty_meter=e["meter"])
        if abs(e["F"].sum() / G - cfg.board) > tol:
            raise ValueError("tare")
        cal = observe(scene(HZ), cfg, None, traces, "standard")
        r["calibration"] = cal
        if abs((cal["F"] - e["F"]).sum() / G - cfg.standard) > tol:
            raise ValueError("standard")
        for mode in ("pose", "mount"):
            for angle in (0, 90, -90, 180):
                label = f"{mode}_{angle}"
                sc = scene(HZ)
                body = load(sc, spec, s.Pose([0, 0, 1]))
                try:
                    t = observe(sc, cfg, body, traces, label)
                    xy, shift, moved = projection(t["F"], t["tips"], e["F"], e["tips"])
                    t.update(
                        xy=xy,
                        board_shift=shift,
                        dynamic_tare=moved,
                        mass=(t["F"] - e["F"]).sum() / G,
                    )
                    rows.append(t)
                except ValueError as err:
                    fail[label] = str(err)
            if len(rows) >= 2:
                try:
                    c, res = solve(rows)
                except ValueError:
                    continue
                break
        else:
            raise ValueError("no independent stable poses")
        m = np.mean([t["mass"] for t in rows])
        r.update(
            mass_g=m * 1000,
            com_mm=c * 1000,
            residual_mm=res * 1000,
            mode=mode,
            **mass_check(rows),
        )
        save(out / "mass.blind.json", dict(r, status="measured"))
        ref, center, _ = reference(body)
        r.update(
            status="ok",
            engine_g=ref * 1000,
            engine_mm=center * 1000,
            error_mm=np.linalg.norm(c - center) * 1000,
            mass_pct=100 * abs(m / ref - 1),
        )
        return dict(
            id=key, mass=m, com=c, size=size, radius=np.linalg.norm(v - c, axis=1).max()
        )
    except Exception as err:
        r.update(status="failed", reason=str(err))
        raise
    finally:
        np.savez_compressed(out / "mass.npz", **traces)
        save(out / "mass.json", r)
        if r["status"] == "ok":
            replay(out / "mass.json")
