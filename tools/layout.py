"""One independently calibrated 43-position torsion experiment per model."""

import numpy as np
from scipy.spatial.transform import Rotation as R

Z = np.array([0.0, 0.0, 1.0])
D = np.array(
    [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, -1, 0],
        [1, 0, 1],
        [1, 0, -1],
        [0, 1, 1],
        [0, 1, -1],
    ],
    float,
)
D /= np.linalg.norm(D, axis=1)[:, None]
START = R.from_euler("z", 5, degrees=True)
HZ = 240
COUNT = 43


def layout(items):
    rows = []
    rng = np.random.default_rng(77)
    test = rng.normal(size=(5, 3))
    test /= np.linalg.norm(test, axis=1)[:, None]
    dirs = [("empty", Z, 0), ("cal", Z, 0)] + [("box", n, 0) for n in D]
    dirs += [("train", n, roll) for roll in (0, 120, 240) for n in D]
    dirs += [("test", n, 17) for n in test]
    for a in items:
        size = np.array(a["size"])
        m = a["mass"]
        c = np.array(a["com"])
        # Scale the known fixtures, torque and damping together. No engine inertia input.
        scale = np.linalg.norm(size) / 0.16
        mass_scale = m / 0.12
        factor = mass_scale * scale**2
        radius = max(a["radius"], 0.08 * scale)
        height = radius + 0.02 * scale + 0.025
        for j, (kind, n, roll) in enumerate(dirs):
            rot = (
                R.from_euler("z", roll, degrees=True)
                * R.align_vectors(Z[None], n[None])[0]
            )
            com = c if j >= 11 else np.zeros(3)
            mass = m if j >= 11 else (0.3 if kind == "box" else 0.2) * mass_scale
            rows.append(
                dict(
                    id=a["id"],
                    kind=kind,
                    n=n,
                    q=rot.as_quat(),
                    com=com,
                    mass=mass,
                    offset=height * Z - rot.apply(com),
                    scale=scale,
                    mass_scale=mass_scale,
                    factor=factor,
                    k=0.01 * factor,
                    damping=0.000018 * factor,
                    radius=radius,
                    height=height,
                )
            )
    # Bounds include the plate and the object at any rotation about the input COM.
    pitch = max(r["height"] + r["radius"] + 0.06 * r["scale"] for r in rows) + 0.08
    w = int(np.ceil(np.cbrt(len(rows))))
    for i, r in enumerate(rows):
        r["origin"] = pitch * (np.array([i % w, (i // w) % w, i // w**2]) - (w - 1) / 2)
    return rows


def pose(r):
    return r["origin"] + START.apply(r["offset"]), START * R.from_quat(r["q"])
