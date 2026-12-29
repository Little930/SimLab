"""Opt-in simulation changes for BEHAVIOR-1K weighing. No sensor or force edits."""

import numpy as np


def cap_cloth_vertices(limit=96):
    # Configure before constructing the environment, in a per-test process.
    from omnigibson.prims.cloth_prim import m

    with m.unlocked():
        m.MAX_CLOTH_PARTICLES = int(limit)


def union_surface(parts, grid=144):
    """Approximate the union of the object's authored convex collision shapes."""
    from scipy.spatial import ConvexHull
    from skimage.measure import marching_cubes
    import trimesh

    points = np.concatenate(parts)
    lo = points.min(0)
    hi = points.max(0)
    dx = float((hi - lo).max() / grid)
    origin = lo - 3.23 * dx
    size = np.ceil((hi - origin) / dx).astype(int) + 4
    field = np.full(size, 4 * dx, dtype=np.float32)
    for part in parts:
        h = ConvexHull(part).equations
        a = np.maximum(np.floor((part.min(0) - origin) / dx).astype(int) - 2, 0)
        b = np.minimum(np.ceil((part.max(0) - origin) / dx).astype(int) + 3, size)
        x, y, z = [
            (origin[k] + dx * np.arange(a[k], b[k])).astype(np.float32)
            for k in range(3)
        ]
        inside = np.full((len(x), len(y), len(z)), -1, dtype=np.float32)
        for r, s, t, d in h.astype(np.float32):
            np.maximum(
                inside,
                (
                    r * x[:, None, None]
                    + s * y[None, :, None]
                    + t * z[None, None, :]
                    + d
                ),
                out=inside,
            )
        view = field[tuple(slice(i, j) for i, j in zip(a, b))]
        np.minimum(view, inside, out=view)
    v, f, _, _ = marching_cubes(field, 0.0, spacing=(dx,) * 3, allow_degenerate=False)
    mesh = trimesh.Trimesh(vertices=v + origin, faces=f, process=False)
    # Only for a single connected shell. Reject unintended disconnected pieces.
    if not mesh.is_watertight or mesh.body_count != 1:
        raise ValueError(
            f"Surface check failed {mesh.is_watertight=} {mesh.body_count=}"
        )
    if mesh.volume < 0:
        mesh.invert()
    if not mesh.is_volume:
        raise ValueError("Check shell winding")
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def single_sdf(body, resolution=128, grid=144):
    """Call with simulation stopped. Only modify the session's physics representation."""
    import omnigibson as og
    from omnigibson import lazy

    px = lazy.pxr
    time = px.Usd.TimeCode.Default()
    inv = px.UsdGeom.Xformable(body).ComputeLocalToWorldTransform(time).GetInverse()
    hulls = [
        p
        for p in px.Usd.PrimRange(body)
        if p.HasAPI(px.UsdPhysics.CollisionAPI)
        and px.UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
    ]
    if not hulls or any(p.GetTypeName() != "Mesh" for p in hulls):
        raise ValueError("Expected a compound mesh collider")
    parts = []
    for p in hulls:
        m = px.UsdGeom.Xformable(p).ComputeLocalToWorldTransform(time) * inv
        points = p.GetAttribute("points").Get()
        parts.append(np.array([m.Transform(tuple(pt)) for pt in points]))
    vertices, faces = union_surface(parts, grid)
    with og.sim.editing_usd():
        mesh = px.UsdGeom.Mesh.Define(
            og.sim.stage, str(body.GetPath()) + "/WeighingShell"
        )
        mesh.CreatePointsAttr(
            px.Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertices, dtype=np.float32))
        )
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateVisibilityAttr("invisible")
        v = mesh.GetPrim()
        px.UsdPhysics.CollisionAPI.Apply(v).CreateCollisionEnabledAttr(True)
        px.UsdPhysics.MeshCollisionAPI.Apply(v).CreateApproximationAttr("sdf")
        px.PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(v).CreateSdfResolutionAttr(
            int(resolution)
        )
        px.PhysxSchema.PhysxCollisionAPI.Apply(v).CreateContactOffsetAttr(0.001)
        for h in hulls:
            px.UsdPhysics.CollisionAPI(h).CreateCollisionEnabledAttr(False)
    return dict(
        original_colliders=len(hulls),
        resolution=resolution,
        grid=grid,
        vertices=len(vertices),
        triangles=len(faces),
        bounds=[vertices.min(0).tolist(), vertices.max(0).tolist()],
    )


def check_trial(path):
    import json

    meta = json.loads((path / "meta.json").read_text())
    if meta["mode"].startswith("cloth"):
        return (
            "check deformation separately"
            if meta["mode"].startswith("clothcap")
            else "baseline"
        )
    xyz = np.load(path / "points.npy")
    pose = np.load(path / "poses.npy")
    # Gross escape / motion screen specific to the wryghu bowl. Not proof of containment.
    rad = np.linalg.norm(xyz[:, :, :2] - pose[:, None, :2], axis=2)
    dz = xyz[:, :, 2] - pose[:, None, 2]
    moved = np.linalg.norm(pose[:, :2] - pose[0, :2], axis=1)
    if (
        not np.isfinite(xyz).all()
        or xyz.shape[1] != meta["count"]
        or not np.isfinite(pose).all()
    ):
        return "EXCLUDE missing particles or nonfinite positions"
    if (
        (rad[-50:, :] > 0.066).any()
        or (dz[-50:, :] < -0.036).any()
        or (dz[-50:, :] > 0.035).any()
        or moved.max() > 0.02
    ):
        return "EXCLUDE possible spill or displaced bowl"
    return "position screen passed"


if __name__ == "__main__":
    import csv, sys
    from pathlib import Path
    from weighing_stats import summarize

    root = Path(sys.argv[1]).resolve()
    rows = summarize(root)
    for r in rows:
        r["note"] = check_trial(root / r["scenario"])
        print(r["scenario"], round(r["measured_g"], 4), "g", r["note"])
    with (root / "weighing_stats.csv").open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if any(r["note"].startswith("EXCLUDE") for r in rows):
        raise SystemExit(1)
