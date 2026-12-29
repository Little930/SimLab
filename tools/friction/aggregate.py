from pathlib import Path
from collections import Counter, defaultdict
import json, csv, re, statistics as st, math


def read(p):
    return json.loads(Path(p).read_text())


def write(name, records, cols=None):
    path = Path("reports") / (name + ".csv")
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols or list(records[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(records)
    temp.replace(path)


def describe(values):
    v = sorted(values)
    if not v:
        return {"n": 0}
    return dict(
        n=len(v), mean=st.mean(v), median=st.median(v), p95=v[math.ceil(0.95 * len(v)) - 1], max=v[-1]
    )


def mean(v):
    return st.mean(v) if v else None


def events(d, key):
    return list(map(json.loads, (d / (key + ".jsonl")).read_text().splitlines()))


def main():
    Path("reports").mkdir(exist_ok=True)
    queue = read("queue.json")
    lookup = {r["id"]: r for r in queue}
    assert len(queue) == len(lookup) == 4742
    index = read("index.json")
    state = read("status.json")
    results = defaultdict(list)
    controls = []
    materials = {}
    warnings = []
    batches = []
    for folder in sorted(set(index.values())):
        d = Path(folder)
        obs = events(d, "results")
        ctl = events(d, "controls")
        ref = read(d / "reference.json")
        recs = read(d / "queue.json")
        log = (d / "worker.log").read_text(errors="replace")
        if (d / "recovered_from.txt").exists():
            original = d.parent / Path((d / "recovered_from.txt").read_text().strip()).name
            if (original / "worker.log").is_file():
                log = (original / "worker.log").read_text(errors="replace")
        defaults = set(re.findall(r"Category ([^ ]+) not found in average object specs", log))
        for r in recs:
            if r["id"].rsplit("-", 1)[0] in defaults:
                warnings.append(dict(id=r["id"], batch=d.name, warning="unit mass or density fallback"))
        assert len(ctl) == 24 and len(obs) == 8 * len(recs)
        for r in recs:
            k = r["id"]
            assert lookup[k] == r and index[k] == folder and k not in materials
            materials[k] = ref[k]
            if not ref[k].get("materials"):
                warnings.append(dict(id=k, batch=d.name, warning="reference unavailable"))
        for e in obs:
            assert index[e["id"]] == folder
            assert (e.get("mu") != None) == (e["status"] == "measured")
            if e.get("mu") != None:
                assert math.isfinite(e["mu"]) and e["mu"] >= 0 and e["motion"] == "sliding"
                assert e["start_height_min_m"] > 0 and e["max_offset_m"] <= 2.5
            results[e["id"]].append(dict(batch=d.name, **e))
        controls.extend(dict(batch=d.name, **e) for e in ctl)
        nfiles = len(list(d.glob("*.npz")))
        assert nfiles >= 92
        md = read(d / "measurement.json")
        batches.append(
            dict(
                batch=d.name,
                assets=len(recs),
                traces=nfiles,
                dyn_controls=md["dynamic_controls"]["measured"],
                dyn_max_delta=md["dynamic_controls"]["max_abs_delta"],
                static_controls=md["static_controls"]["measured"],
                static_max_delta=md["static_controls"]["max_abs_delta"],
            )
        )
    assert set(results) == set(index)
    objs = []
    allrows = []
    motion = []
    keys = ["+X", "-X", "+Y", "-Y"]
    for k in sorted(results):
        raw = results[k]
        assert len(raw) == 8 and {(e["phase"], e["direction"]) for e in raw} == {
            (p, d) for p in ["static", "dynamic"] for d in keys
        }
        q = lookup[k]
        ref = materials[k]
        a = dict(
            id=k,
            mass_kg=q["mass_kg"],
            weight_N=q["weight_N"],
            longest_m=q["longest_m"],
            contact_links=raw[0]["contact_link_count"],
            colliders=ref["count"],
            materials=ref["materials"],
            reference_source=ref.get("source", "post_trial") if ref["materials"] else "unavailable",
            batch=raw[0]["batch"],
        )
        for p in ["static", "dynamic"]:
            group = [e for e in raw if e["phase"] == p]
            v = [e["mu"] for e in group if e["status"] == "measured"]
            a[p + "_count"] = len(v)
            a[p + "_mean"] = mean(v)
            a[p + "_spread"] = max(v) - min(v) if len(v) >= 2 else None
            for e in group:
                a[p + e["direction"]] = e["mu"] if e["mu"] != None else e.get("motion", "failed")
                if e["status"] == "motion":
                    motion.append(e)
                allrows.append(e)
        objs.append(a)
    cols = [
        "id",
        "batch",
        "direction",
        "phase",
        "status",
        "motion",
        "reason",
        "quantity",
        "mu",
        "reference",
        "delta",
        "critical_N",
        "normal_ratio",
        "onset_bracket",
        "low_moves",
        "high_moves",
        "confirm",
        "onset_rotation_deg",
        "rotation_deg",
        "travel_m",
        "height_min_ratio",
        "start_height_min_m",
        "max_offset_m",
        "release_m_s",
        "samples",
        "accel",
        "rmse_m_s",
        "mu_distance",
        "contact_link_count",
        "raw_motion",
        "raw_mu",
    ]
    write("warnings", warnings, ["id", "batch", "warning"])
    write("objects", objs)
    write("phases", allrows, cols)
    write("motion", motion, cols)
    write("controls", controls, cols)
    write("batches", batches)
    write(
        "pending",
        [
            {"id": k, "status": "failed" if k in state["failed"] else "pending"}
            for k in lookup
            if k not in index
        ],
        ["id", "status"],
    )
    stats = dict(
        total=len(queue),
        default_spec_assets=sum(a["warning"].startswith("unit") for a in warnings),
        missing_reference=sum(not v["materials"] for v in materials.values()),
        reloaded_reference=sum(
            v.get("source") == "reload" and bool(v["materials"]) for v in materials.values()
        ),
        tested=len(results),
        remaining=len(queue) - len(results),
        records=len(allrows),
        batches=len(batches),
        traces=sum(b["traces"] for b in batches),
        multiple_links=sum(a["contact_links"] > 1 for a in objs),
        with_static=sum(a["static_count"] > 0 for a in objs),
        with_dynamic=sum(a["dynamic_count"] > 0 for a in objs),
        with_both=sum(a["static_count"] > 0 and a["dynamic_count"] > 0 for a in objs),
        same_direction_both=sum(
            any(
                isinstance(a["static" + k], (int, float)) and isinstance(a["dynamic" + k], (int, float))
                for k in keys
            )
            for a in objs
        ),
        all_eight=sum(a["static_count"] == a["dynamic_count"] == 4 for a in objs),
        common_05=sum(
            bool(v["materials"]) and all(r[0] == r[1] == 0.5 for r in v["materials"])
            for v in materials.values()
        ),
        modes=Counter(e["motion"] for e in motion),
        reasons=Counter(e.get("reason", "") for e in motion),
        statuses=Counter(e["status"] for e in allrows),
        distinct_tipping=len({e["id"] for e in motion if e["motion"] == "tipping"}),
        distinct_rolling=len({e["id"] for e in motion if e["motion"] in ["rolling", "roll_slide"]}),
    )
    for phase in ["static", "dynamic"]:
        measured = [e for e in allrows if e["phase"] == phase and e["mu"] != None]
        stats[phase] = dict(
            valid=len(measured),
            abs_delta=describe([abs(e["delta"]) for e in measured if "delta" in e]),
            coeff=describe([e["mu"] for e in measured]),
            controls=describe(
                [abs(e["delta"]) for e in controls if e["phase"] == phase and "delta" in e]
            ),
        )
    print(stats, flush=True)
    Path("reports/summary.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
