"""Reduction of the captured 120 Hz horizontal pull trials, without reference materials."""

import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pipeline import route, report

HZ = 120
G = 9.81
DIRECTIONS = {
    "+X": [1.0, 0.0, 0.0],
    "-X": [-1.0, 0.0, 0.0],
    "+Y": [0.0, 1.0, 0.0],
    "-Y": [0.0, -1.0, 0.0],
}


# state: measured COM xyz, link quaternion xyzw, v xyz, omega xyz,
# normal N, pressure center xyz, contact velocity xy, contact count.
def first_run(condition, n=6):
    ix = np.flatnonzero(np.convolve(condition.astype(int), np.ones(n), mode="valid") == n)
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
            active.sum() >= 5
            and np.median(slipping[active] / v[active]) < 0.2
            and np.ptp(a[:, 2]) < 0.20 * h
        ):
            return "rolling"
        return "roll_slide"
    if yaw.max() > 0.06:
        return "spinning"
    if len(a) >= 6 and first_run(~hit[1:], 5) is not None:
        return "lost_contact"
    if first_run((v > 0.005) & (travel > 0.0005) & hit & (slipping > 0.004)) is not None:
        return "sliding"
    return "no_slip"


def level(a, d):
    return bool(changed(a, d) is not None)


def stable(a):
    return bool(np.linalg.norm(a[0, 7:10]) < 0.005 and np.linalg.norm(a[0, 10:13]) < 0.05)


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

    if not all(stable(x) for x in [*low, *high, a, get("zero")]) or level(get("zero"), d):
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
            "onset_not_pure", slips[0] if len(set(slips)) == 1 and slips[0] != "no_slip" else "ambiguous"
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
    I = np.arange(end + 2, len(a))
    bad = np.flatnonzero((v[I] < 0.08) | (a[I, 13] <= 0))
    if len(bad):
        I = I[: bad[0]]
    if len(I) < 8:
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
        info, motion="sliding", quantity="free_deceleration_over_g", mu=max(0.0, float(-slope / G))
    )


def main(src, out):
    import csv

    items = json.loads((src / "items.json").read_text())
    events, controls = [], []
    stations = json.loads((src / "stations.json").read_text()) if (src / "stations.json").exists() else {}
    for label, axis in DIRECTIONS.items():
        d = np.array(axis)
        trials = {}
        for path in sorted(src.glob(label + "*.npz")):
            with np.load(path) as f:
                trials[path.stem[2:]] = (f["state"], f["lam"])
        for i, item in enumerate(items):
            data = {k: (x[i], u[i]) for k, (x, u) in trials.items()}
            center = np.asarray(stations.get(item["id"], data["free"][0][0, :2]))
            for fn in [static, dynamic]:
                rec = route(
                    dict(
                        id=item["id"], direction=label, phase=fn.__name__, **fn(data, d, item["mass_kg"])
                    )
                )
                use = (
                    [data["free"][0]] if fn is dynamic else [v[0] for k, v in data.items() if k != "free"]
                )
                hmin = min(float(t[0, 2]) for t in use)
                span = max(float(np.max(np.abs(t[:, :2] - center))) for t in use)
                rec.update(
                    start_height_min_m=hmin,
                    max_offset_m=span,
                    contact_link_count=len(item.get("contact_links", [0])),
                )
                if hmin <= 0 or span > 2.5:
                    rec["raw_motion"] = rec["motion"]
                    rec["raw_mu"] = rec["mu"]
                    rec.update(
                        reason="com_below_plate" if hmin <= 0 else "station_excursion",
                        mu=None,
                        motion="ambiguous",
                        status="motion",
                    )
                    rec.pop("critical_N", None)
                (controls if i < 3 else events).append(rec)
    # Reference is used only after all estimates and motion decisions have been made.
    ref = json.loads((src / "reference.json").read_text())
    if ref["plate"]["combine"] != "max" or ref["plate"]["materials"][0][:2] != [0.0, 0.0]:
        raise ValueError("incorrect plate material")
    for e in events + controls:
        materials = ref[e["id"]]["materials"]
        if len(materials) == 1:
            e["reference"] = materials[0][int(e["phase"] == "dynamic")]
            if e["mu"] is not None:
                e["delta"] = e["mu"] - e["reference"]
    for name, records in [("events", events), ("controls", controls)]:
        (out / (name + ".jsonl")).write_text(
            "".join(json.dumps(e, allow_nan=False) + "\n" for e in records)
        )
    stats = report(out / "events.jsonl", {i["id"] for i in items[3:]}, out)
    for phase in ["static", "dynamic"]:
        ctrl = [e for e in controls if e["phase"] == phase]
        errors = [abs(e["delta"]) for e in ctrl if "delta" in e]
        stats[phase + "_controls"] = dict(
            measured=len(errors), total=len(ctrl), max_abs_delta=max(errors, default=None)
        )
    stats["source"] = str(src.resolve())
    (out / "measurement.json").write_text(json.dumps(stats, indent=2))
    cols = [
        "id",
        "direction",
        "start_height_min_m",
        "max_offset_m",
        "contact_link_count",
        "phase",
        "status",
        "motion",
        "quantity",
        "mu",
        "reference",
        "delta",
        "reason",
        "onset_bracket",
        "low_moves",
        "high_moves",
        "critical_N",
        "normal_ratio",
        "release_m_s",
        "samples",
        "accel",
        "rmse_m_s",
        "mu_distance",
        "onset_rotation_deg",
        "confirm",
        "rotation_deg",
        "height_min_ratio",
        "travel_m",
    ]
    with (out / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(events)
    print(stats)
    for item in items:
        rows = [r for r in events + controls if r["id"] == item["id"]]
        print(
            item["id"],
            " ".join(
                "%.5f" % e["mu"] if e["mu"] is not None else e["motion"] + "(" + e["reason"] + ")"
                for e in rows
            ),
        )


if __name__ == "__main__":
    import sys

    main(*map(Path, sys.argv[1:]))
