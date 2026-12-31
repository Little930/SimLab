"""Replay a completed batch. The fit and acceptance never consume engine properties."""

import numpy as np
from scipy.signal import find_peaks
from layout import COUNT, HZ
from identify import tensor, signal, fit, metrics, quality, R


def sample(a, r, checked=None):
    if not np.isfinite(a).all():
        raise ValueError("nonfinite trace")
    p = a[:, :7]
    angles = signal(p)
    t = fit(angles, HZ)
    t["d"] = 0.0
    if r["kind"] != "empty":
        l = a[:, 7:14]
        t.update(checked if checked is not None else quality(p, l, r["com"]))
        t["direction_error"] = np.linalg.norm(t["n"] - r["n"])
        delta = l[0, :3] + R(l[:1])[0] @ r["com"] - r["origin"]
        t["d"] = np.linalg.norm(delta[:2])
        t["mount_mm"] = 1000 * np.linalg.norm(delta - [0, 0, r["height"]])
    t["ok"] = bool(
        t["cycles"] >= 10
        and t["nrmse"] < 0.01
        and t.get("direction_error", 0) < 1e-5
        and abs(angles[0] - np.deg2rad(5)) < 1e-5
        and max(
            t.get(k, 0)
            for k in ["axis_deg", "relative_deg", "position_mm", "tilt_deg", "mount_mm"]
        )
        < 0.1
    )
    return t


def window(a, r):
    # Use a fixed calibration interval. Extend a slow measurement only for
    # insufficient periods, never search for a window by reference or residual.
    short = 18 * HZ + 1
    if len(a) <= short or r["kind"] not in ("train", "test"):
        return min(short, len(a))
    angles = signal(a[:, :7])
    for n in range(short, len(a), 3 * HZ):
        y = angles[:n]
        if len(find_peaks(y, prominence=np.ptp(y) * 0.04, distance=HZ * 0.22)[0]) >= 12:
            return n
    return len(a)


def blind(rows, x, cuda=False):
    lengths = [window(x[:, j], r) for j, r in enumerate(rows)]
    checks = {}
    if cuda:
        from cuda_check import evaluate

        checks = evaluate(x, lengths)
    fits = []
    for j, r in enumerate(rows):
        try:
            n = lengths[j]
            t = sample(x[:n, j], r, checks.get(j))
            t["frames"] = n
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as e:
            t = dict(ok=False, error=str(e))
        fits.append(dict(**t, index=j, kind=r["kind"]))
    result = dict(status="rejected", fits=fits, frames=len(x))
    if not all(f["ok"] for f in fits[:2]):
        return dict(result, reason="calibration_trace")
    base = fits[0]["inv_w2"]
    delta = fits[1]["inv_w2"] - base
    if delta <= 0:
        return dict(result, reason="calibration_order")
    factor = rows[0]["factor"]
    k = 0.00016 * factor / delta
    result.update(k=k, empty_J=k * base)
    for j, (r, b) in enumerate(zip(rows, fits)):
        if b["ok"]:
            b["J"] = k * (b["inv_w2"] - base) - r["mass"] * b["d"] ** 2
            if j and b["J"] <= 0:
                b["ok"] = False
    failed = [b["index"] for b in fits if not b["ok"]]
    if failed:
        return dict(result, reason="trace_quality", failed=failed)
    B = tensor(fits[2:11])[0]
    result["box"] = metrics(B, factor * np.diag([0.0002, 0.0004, 0.00052]))
    if result["box"]["tensor_pct"] > 1:
        return dict(result, reason="control_error")
    I, cond, rms = tensor(fits[11:38])
    val, Q = np.linalg.eigh(I)
    if np.linalg.det(Q) < 0:
        Q[:, -1] *= -1
    errors = []
    for b in fits[38:]:
        b["predicted"] = b["n"] @ I @ b["n"]
        b["error_pct"] = 100 * abs(b["predicted"] / b["J"] - 1)
        errors.append(b["error_pct"])
    gaps = np.diff(val) < 0.01 * val[-1]
    result.update(
        I=I,
        principal=val,
        axes_columns=Q,
        condition=cond,
        residual=rms,
        triangle_margin=float(val[0] + val[1] - val[2]),
        heldout_pct=np.mean(errors),
        heldout_max_pct=max(errors),
        near_degenerate=bool(gaps.any()),
        ambiguous_axes=[bool(gaps[0]), bool(gaps.any()), bool(gaps[1])],
    )
    if val[0] <= 0 or val[0] + val[1] < val[2]:
        return dict(result, reason="nonphysical_tensor")
    if max(errors) > 5:
        return dict(result, reason="heldout")
    result["status"] = "ok"
    return result
