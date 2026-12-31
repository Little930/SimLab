"""Replay last five seconds of all accepted trials and report CSV metrics."""

import csv, json, sys
from pathlib import Path
import numpy as np


def solve(rows):
    A = np.vstack([r["R"][:2] for r in rows])
    b = np.concatenate([r["xy"] - r["p"][:2] for r in rows])
    c, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank != 3 or np.linalg.cond(A) > 10:
        raise ValueError("Insufficient independent poses")
    return c, np.linalg.norm((A @ c - b).reshape(-1, 2), axis=1)


def projection(F, tips, tare, base, threshold_m=1e-6):
    """Transport the empty board's measured load centre with its three feet.

    The empty reactions are barycentric weights for the unloaded board.
    A change smaller than the deadband leaves the original moment untouched.
    """
    F, tips, tare, base = (np.asarray(a, dtype=float) for a in (F, tips, tare, base))
    net = (F - tare).sum()
    if net <= 0 or tare.sum() <= 0:
        raise ValueError("non-positive net load or tare")
    shift = tare @ (tips - base) / tare.sum()
    moved = bool(np.linalg.norm(shift) > threshold_m)
    xy = (F @ tips - tare @ (tips if moved else base)) / net
    return xy, shift, moved


def mass_check(trials):
    """Flag a disagreement larger than one scale division, without filtering."""
    if len(trials) < 2:
        return dict(mass_spread_g=None, mass_consistent=None)
    values = [t["mass"] * 1000 for t in trials]
    spread = float(max(values) - min(values))
    return dict(mass_spread_g=spread, mass_consistent=spread <= 1.0)


def replay(p):
    r = json.loads(p.read_text())
    status = r["status"]
    result = dict(
        id=r["id"],
        status=status,
        mass_g=r.get("mass_g"),
        engine_g=r.get("engine_g"),
        error_mm=r.get("error_mm"),
        issues=json.dumps(r.get("failures", {})),
    )
    result.update(mass_check(r.get("trials", [])))
    if status in ("worker_error", "unsupported"):
        return result
    if "initial_links" in r:

        def reference(frames):
            return np.array(
                [
                    frames[l["name"]]["offset"]
                    + np.array(frames[l["name"]]["rotation"]) @ l["local_com"]
                    for l in r["links"]
                ]
            )

        loaded = reference(r["initial_links"])
        live = np.array([reference(t["frames"]) for t in r["trials"]] or [loaded])
        delta = np.linalg.norm(live - loaded, axis=2).max() * 1000
        np.testing.assert_allclose(delta, r["reference_delta_mm"], atol=1e-8)
        if "reference_issue" in r:
            assert "error_mm" not in r and "engine_mm" not in r
        else:
            engine = (
                np.average(
                    live.mean(axis=0), axis=0, weights=[l["mass"] for l in r["links"]]
                )
                * 1000
            )
            np.testing.assert_allclose(engine, r["engine_mm"], atol=1e-8)
            if "com_mm" in r:
                np.testing.assert_allclose(
                    np.linalg.norm(engine - r["com_mm"]), r["error_mm"], atol=1e-8
                )
    n = round(5 / r["dt"])

    def check_meter(F, record):
        if "initial_range_kg" not in r:
            return
        from bench import RANGES

        limit = record["range_kg"]
        assert limit in RANGES and limit >= r["initial_range_kg"]
        np.testing.assert_allclose(record["gain"] * limit, 5)
        np.testing.assert_allclose(record["mean_peak_kg"], max(F) / r["g"], atol=1e-7)
        assert max(record["mean_peak_kg"], record["filtered_peak_kg"]) <= limit

    with np.load(p.with_suffix(".npz")) as z:

        def force(key):
            a = z[key][-n:].astype(float)
            assert len(z[key]) >= round(7 / r["dt"]) and a.shape == (n, 3)
            assert z[key + "_live"][-n:].all() and np.isfinite(a).all()
            return a.mean(axis=0)

        tare = force("empty")
        check_meter(tare, r.get("empty_meter"))
        np.testing.assert_allclose(tare, r["tare"], atol=1e-7)
        if "standard" in z:
            F = force("standard")
            check_meter(F, r["calibration"].get("meter"))
            np.testing.assert_allclose(F, r["calibration"]["F"], atol=1e-7)
            assert abs((F - tare).sum() / r["g"] - r.get("standard_kg", 0.2)) <= r.get(
                "standard_tol", 0.005
            )
        A = []
        b = []
        mass = []
        for t in r["trials"]:
            F = force(t["label"])
            check_meter(F, t.get("meter"))
            np.testing.assert_allclose(F, t["F"], atol=1e-7)
            m = (F - tare).sum() / r["g"]
            np.testing.assert_allclose(m, t["mass"], atol=1e-8)
            mass.append(m)
            if "tare_threshold_m" in r:
                xy, shift, moved = projection(
                    F, t["tips"], tare, r["base"], r["tare_threshold_m"]
                )
                assert moved == t["dynamic_tare"]
                np.testing.assert_allclose(shift, t["board_shift"], atol=1e-9)
                np.testing.assert_allclose(xy, t["xy"], atol=1e-7)
            else:
                xy = (F @ t["tips"] - tare @ r["base"]) / (m * r["g"])
            A.extend(t["R"][:2])
            b.extend(xy - t["p"][:2])
        if mass:
            np.testing.assert_allclose(np.mean(mass) * 1000, r["mass_g"], atol=1e-5)
        if "com_mm" in r:
            assert np.linalg.matrix_rank(A) == 3 and np.linalg.cond(A) <= 10
            np.testing.assert_allclose(
                np.linalg.lstsq(A, b, rcond=None)[0] * 1000, r["com_mm"], atol=1e-4
            )
    return result


if __name__ == "__main__":
    w = None
    for name in sys.argv[1:]:
        for p in sorted(Path(name).glob("*.json")):
            if p.name == "progress.json":
                continue
            row = replay(p)
            if w is None:
                w = csv.DictWriter(sys.stdout, fieldnames=row)
                w.writeheader()
            w.writerow(row)
