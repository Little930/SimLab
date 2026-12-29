"""Prepare horizontal pulls and route phase results. No simulation or PhysX reference reads."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

G = 9.81
MAX_MASS_KG = 20.0
MAX_EDGE_M = 2.25
BASE = (Path(__file__).resolve().parents[2] / "dataset/com_full")
MOTIONS = {"rolling", "tipping", "roll_slide", "spinning", "lost_contact", "no_slip", "ambiguous"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def vector(v):
    return isinstance(v, list) and len(v) == 3 and all(
        type(x) in (float, int) and math.isfinite(x) for x in v)


def measurements(root, ids):
    # A later complete retest replaces an older result. Never mix mass and COM across files.
    run = root / "runs"
    sources = [(BASE, "[0-7]/*-*.json"),
               (run / "mass_com_1225/normal3", "*-*.json"),
               (run / "mass_com_1225/micro3", "*-*.json"),
               (run / "mass_com_retry_20261225_2018/run", "*/*-*.json"),
               (run / "mass_com_20kg_225cm_20261225_2041/run", "*/*-*.json")]
    found = {}
    for directory, pattern in sources:
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in sorted(directory.glob(pattern)):
            key = path.stem
            if key not in ids:
                continue
            r = read(path)
            if r.get("id") != key:
                raise ValueError(str(path))
            status = r.get("status")
            mass = r.get("mass_g")
            if (status not in {"ok", "partial", "mounted", "mass_only"}
                    or r.get("mass_consistent") is False or type(mass) not in (float, int)
                    or not math.isfinite(mass) or mass <= 0):
                continue
            c = r.get("com_mm")
            com = [x / 1000 for x in c] if status != "mass_only" and vector(c) else None
            if com is not None or not found.get(key, {}).get("com_m"):
                found[key] = dict(mass_kg=mass / 1000, com_m=com, source=str(path),
                                  mass_consistent=r.get("mass_consistent"), source_status=status)
    return found


def screen(asset, measurement):
    size = asset["size"]
    row = dict(id=asset["id"], size_m=size, **measurement)
    mass = row.get("mass_kg")
    # Planar models may have a zero thickness and still exceed the edge limit.
    edge = max(size) if vector(size) and min(size) >= 0 and max(size) > 0 else None
    row.update(longest_m=edge, weight_N=mass * G if mass is not None else None)
    limits, missing = [], []
    if edge is None:
        missing.append("size")
    elif edge > MAX_EDGE_M:
        limits.append("oversize")
    if mass is None:
        missing.append("mass")
    elif mass > MAX_MASS_KG:
        limits.append("overweight")
    if row.get("com_m") is None:
        missing.append("com")
    row.update(limits=limits, missing=missing,
               status="excluded" if limits else "needs_input" if missing else "ready")
    return row


def route(event):
    """One record per direction, trial and phase. Never reuse a rejected phase's coefficient."""
    phase = event["phase"]
    if phase not in ("static", "dynamic") or not event["direction"]:
        raise ValueError("expected a pull direction and static or dynamic phase")
    motion = event.get("motion")
    if motion in MOTIONS:
        return dict(event, status="motion", mu=None)
    if event.get("error"):
        return dict(event, status="failed", mu=None)
    mu = event.get("mu")
    if motion != "sliding" or type(mu) not in (int, float) or not math.isfinite(mu) or mu < 0:
        raise ValueError("expected measured sliding, a motion outcome, or an explicit error")
    return dict(event, status="measured")


def report(events, eligible, out):
    counts, modes, seen = Counter(), Counter(), set()
    with events.open(encoding="utf-8-sig") as src, (out/"results.jsonl").open("x") as all_rows, \
            (out/"motion.jsonl").open("x") as motions:
        for line in src:
            r = route(json.loads(line))
            if r["id"] not in eligible:
                raise ValueError("ineligible ID " + r["id"])
            counts[r["status"]] += 1
            text = json.dumps(r, allow_nan=False) + "\n"
            all_rows.write(text)
            if r["status"] == "motion":
                motions.write(text)
                modes[r["motion"]] += 1
                seen.add(r["id"])
    return dict(phase_counts=dict(counts), motion_counts=dict(modes), motion_assets=sorted(seen))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--events", type=Path, help="phase results in JSONL")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    assets = read(root/"tools/inertia/pure_manifest.json")
    ids = {a["id"] for a in assets}
    if len(ids) != len(assets) or len(ids) != 7670:
        raise ValueError("invalid pure rigid manifest")
    data = measurements(root, ids)
    rows = [screen(a, data.get(a["id"], {})) for a in assets]
    ready = [r for r in rows if r["status"] == "ready"]
    summary = dict(total=len(rows), gravity=G, max_mass_kg=MAX_MASS_KG, max_edge_m=MAX_EDGE_M,
                   status=Counter(r["status"] for r in rows),
                   excluded_by=Counter("+".join(r["limits"]) for r in rows if r["limits"]),
                   missing_by=Counter("+".join(r["missing"]) for r in rows if r["status"]=="needs_input"))
    out = args.out
    with (out/"selection.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id","status","limits","missing","mass_kg","weight_N",
                           "longest_m","size_m","com_m","source_status","mass_consistent","source"])
        w.writeheader()
        w.writerows(rows)
    (out/"queue.json").write_text(json.dumps(ready, allow_nan=False))
    if args.events:
        summary.update(report(args.events, {r["id"] for r in ready}, out))
    (out/"summary.json").write_text(json.dumps(summary, indent=2))
    print(out)
    print(json.dumps({k:v for k,v in summary.items() if k != "motion_assets"}))


if __name__ == "__main__":
    main()
