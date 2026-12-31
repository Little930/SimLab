"""Reduction of the captured 250 Hz horizontal pull trials, without reference materials."""

import numpy as np
from scipy.spatial.transform import Rotation


HZ = 250
G = 9.81
DIRECTIONS = {
    "+X": [1.0, 0.0, 0.0],
    "-X": [-1.0, 0.0, 0.0],
    "+Y": [0.0, 1.0, 0.0],
    "-Y": [0.0, -1.0, 0.0],
}


# state: measured COM xyz, link quaternion xyzw, v xyz, omega xyz,
# normal N, pressure center xyz, contact velocity xy, contact count.
def first_run(condition, n=13):
    if len(condition) < n:
        return None
    ix = np.flatnonzero(
        np.convolve(condition.astype(int), np.ones(n), mode="valid") == n
    )
    return int(ix[0]) if len(ix) else None


def changed(a, d):
    v = a[:, 7:10] @ d
    dx = (a[:, :3] - a[0, :3]) @ d
    return first_run((v > 0.005) & (dx > 0.0005))


def motion(a, d):
    v = a[:, 7:10] @ d
    q = Rotation.from_quat(a[:, 3:7])
    turn = q * q[0].inv()
    tilt = np.arccos(np.clip(turn.as_matrix()[:, 2, 2], -1, 1))
    yaw = np.abs(turn.as_rotvec()[:, 2])
    travel = (a[:, :3] - a[0, :3]) @ d
    hit = a[:, 13] > 0
    h = a[0, 2]
    if h <= 0:
        return "ambiguous"
    slipping = np.linalg.norm(a[:, 17:19], axis=1)
    active = hit & (v > 0.025)
    if tilt.max() > 0.55 and a[:, 2].min() < 0.75 * h:
        return "tipping"
    if tilt.max() > 0.06:
        if (
            active.sum() >= 11
            and np.median(slipping[active] / v[active]) < 0.2
            and np.ptp(a[:, 2]) < 0.20 * h
        ):
            return "rolling"
        return "roll_slide"
    if yaw.max() > 0.06:
        return "spinning"
    if len(a) >= 12 and first_run(~hit[1:], 11) is not None:
        return "lost_contact"
    if (
        first_run((v > 0.005) & (travel > 0.0005) & hit & (slipping > 0.004))
        is not None
    ):
        return "sliding"
    return "no_slip"


def level(a, d):
    return bool(changed(a, d) is not None)


def stable(a):
    return bool(
        np.linalg.norm(a[0, 7:10]) < 0.005 and np.linalg.norm(a[0, 10:13]) < 0.05
    )


def describe(a, d):
    q = Rotation.from_quat(a[:, 3:7])
    return dict(
        rotation_deg=float(np.rad2deg((q * q[0].inv()).magnitude().max())),
        height_min_ratio=float(a[:, 2].min() / a[0, 2]) if a[0, 2] > 0 else None,
        travel_m=float(((a[:, :3] - a[0, :3]) @ d).max()),
    )


def static(data, d, m):
    def get(key):
        return data[key][0]

    a = get("confirm")
    low = [get("low" + str(j)) for j in range(3)]
    high = [get("high" + str(j)) for j in range(3)]
    lo, hi = [float(data[key][1][1]) for key in ["low0", "high0"]]
    lcount = sum(level(x, d) for x in low)
    hcount = sum(level(x, d) for x in high)
    kind = motion(a, d)
    info = dict(
        onset_bracket=[lo, hi],
        low_moves=lcount,
        high_moves=hcount,
        confirm=kind,
        checks={str(k): motion(get("check" + str(k)), d) for k in [42, 50, 58]},
        **describe(a, d)
    )

    def reject(reason, mode="ambiguous"):
        return dict(info, motion=mode, reason=reason)

    if not all(stable(x) for x in [*low, *high, a, get("zero")]) or level(
        get("zero"), d
    ):
        return reject("unsettled")
    slips = [motion(x, d) for x in high]
    info["high_motion"] = slips
    if kind in ("rolling", "tipping", "roll_slide") and slips.count("sliding") < 2:
        return reject("non_sliding_onset", kind)
    if not level(get("upper2" if "upper2" in data else "upper"), d):
        return reject("no_upper_bound", "no_slip")
    if lcount > 0 or hcount < 3:
        return reject("inconsistent_repeats")
    if slips.count("sliding") < 3:
        return reject(
            "onset_not_pure",
            slips[0] if len(set(slips)) == 1 and slips[0] != "no_slip" else "ambiguous",
        )
    load = float(np.mean([x[1:, 13].mean() for x in high]) / (m * G))
    info["normal_ratio"] = load
    if abs(load - 1) > 0.05:
        return reject("load_unstable")
    return dict(
        info,
        motion="sliding",
        mu=(lo + hi) / 2,
        critical_N=(lo + hi) / 2 * m * G,
        quantity="effective_onset_F_over_mg",
        onset_rotation_deg=max(describe(x, d)["rotation_deg"] for x in high),
    )


def dynamic(data, d, m):
    a, u = data["free"]
    ix = np.flatnonzero(u > 0)
    end = int(ix[-1])
    v = a[:, 7:10] @ d
    info = dict(release_index=end, release_m_s=float(v[end]), **describe(a, d))

    def reject(reason, mode="ambiguous"):
        return dict(info, motion=mode, reason=reason)

    if not stable(a):
        return reject("unsettled")
    mode = motion(a, d)
    if mode != "sliding":
        return reject("not_pure_translation", mode)
    if v[end] < 0.9:
        return reject("short_acceleration")
    # Drop transitions at force release and near rest. Use the first uninterrupted segment.
    I = np.arange(end + 3, len(a))
    bad = np.flatnonzero((v[I] < 0.08) | (a[I, 13] <= 0))
    if len(bad):
        I = I[: bad[0]]
    if len(I) < 17:
        return reject("insufficient_samples")
    t = (I - end) / HZ
    slope, b = np.polyfit(t, v[I], 1)
    err = float(np.sqrt(np.mean((v[I] - b - slope * t) ** 2)))
    ratio = float(a[I, 13].mean() / (m * G))
    delta = float((a[I[-1], :3] - a[I[0], :3]) @ d)
    # Endpoint velocities and displacement on the same interval. Semi-implicit step correction.
    dx = delta + (v[I[0]] - v[I[-1]]) / (2 * HZ)
    if dx <= 0:
        return reject("no_forward_travel")
    info.update(
        samples=len(I),
        normal_ratio=ratio,
        rmse_m_s=err,
        accel=float(slope),
        mu_distance=float((v[I[0]] ** 2 - v[I[-1]] ** 2) / (2 * G * dx)),
    )
    if abs(ratio - 1) > 0.05 or err > 0.015 or slope > 0.001:
        return reject("unstable_deceleration")
    return dict(
        info,
        motion="sliding",
        quantity="free_deceleration_over_g",
        mu=max(0.0, float(-slope / G)),
    )
