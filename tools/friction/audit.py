"""Offline verification of complete friction batches. Does not query PhysX or edit trajectories."""

from pathlib import Path
import json, csv, sys
import numpy as np


def audit(d, cache):
    items = json.loads((d / "items.json").read_text())
    stations = json.loads((d / "stations.json").read_text())
    n = len(items)
    paths = sorted(d.glob("*.npz"))
    names = {p.stem for p in paths}
    for k in ("+X", "-X", "+Y", "-Y"):
        expected = (
            ["zero", "ramp", "upper", "confirm", "free", "check42", "check50", "check58"]
            + ["bisect" + str(i) for i in range(9)]
            + [s + str(i) for i in range(3) for s in ("low", "high")]
        )
        assert all(k + t in names for t in expected)
    start = np.full(n, np.inf)
    max_load = np.zeros(n)
    count = np.zeros(n, int)
    frames = 0
    high = np.zeros(n)
    peak = 0
    pos = np.array([stations[a["id"]] for a in items])
    # Broad-phase only. A COM can be off-center, so use the full box diagonal as a generous radius.
    radius = np.linalg.norm(np.asarray([a["size_m"] for a in items]), axis=1)
    radii = radius[:, None] + radius[None, :]
    sep = np.max(np.abs(pos[:, None, :] - pos[None, :, :]), axis=2)
    near = [{} for _ in range(n)]
    for file in paths:
        with np.load(file) as f:
            state = f["state"]
            u = f["lam"]
            assert (
                state.shape == (n, u.shape[1], 20)
                and len(u) == n
                and np.isfinite(state).all()
                and np.isfinite(u).all()
            )
            assert (state[:, :, 13] >= 0).all() and (state[:, :, 19] >= 0).all() and (u >= 0).all()
            assert np.max(u) <= 1.25001
            frames += u.shape[1] - 1
            start = np.minimum(start, state[:, 0, 2])
            max_load = np.maximum(max_load, np.max(state[:, :, 13], axis=1))
            count += np.sum(state[:, 1:, 13] > 0, axis=1)
            shift = np.max(np.abs(state[:, :, :2] - pos[:, None]), axis=(1, 2))
            high = np.maximum(high, shift)
            ii, jj = np.where(np.triu(sep <= shift[:, None] + shift[None, :] + radii, 1))
            if len(ii):
                distance = np.linalg.norm(state[ii, :, :3] - state[jj, :, :3], axis=2).min(axis=1)
                for i, j, dist in zip(ii, jj, distance):
                    if dist <= radii[i, j]:
                        for x, y in [(i, j), (j, i)]:
                            key = items[y]["id"]
                            if key not in near[x] or dist < near[x][key][0]:
                                near[x][key] = [float(dist), file.stem]
            peak = max(peak, int(state[:, :, 19].sum(axis=0).max()))
    assert peak < 512 * ((n + 7) // 8)
    data = [
        dict(
            id=a["id"],
            batch=d.name,
            files=len(paths),
            frames=frames,
            min_start_z_m=start[i],
            max_support_N=max_load[i],
            support_frames=int(count[i]),
            max_axis_excursion_m=high[i],
            peak_batch_contacts=peak,
            possible_neighbors=json.dumps(near[i], sort_keys=True),
        )
        for i, a in enumerate(items)
        if i >= 3
    ]
    p = cache / (d.name + ".json")
    p.with_suffix(".tmp").write_text(json.dumps(data))
    p.with_suffix(".tmp").replace(p)
    print(
        d.name,
        len(data),
        "no force",
        sum(v["max_support_N"] == 0 for v in data),
        "below",
        sum(v["min_start_z_m"] <= 0 for v in data),
        flush=True,
    )


def main():
    root = Path(sys.argv[1]).resolve()
    cache = root / "reports" / "audit_cache"
    cache.mkdir(exist_ok=True, parents=True)
    out = []
    index = json.loads((root / "index.json").read_text())
    for folder in sorted(set(index.values())):
        d = root / folder
        p = cache / (d.name + ".json")
        if not p.exists() or "--refresh" in sys.argv:
            audit(d, cache)
        out += json.loads(p.read_text())
    assert len({a["id"] for a in out}) == len(out) and set(index) == {a["id"] for a in out}
    assert all(Path(index[a["id"]]).name == a["batch"] for a in out)
    with (cache.parent / "trajectory_checks.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("checked", len(out))


if __name__ == "__main__":
    main()
