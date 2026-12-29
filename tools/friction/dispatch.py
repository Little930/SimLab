"""Run one isolated OmniGibson batch per GPU. Resume from verified complete batches only."""

import os, sys, time, json, csv, subprocess as sp, fcntl, signal, math, collections, random, traceback
from pathlib import Path

here = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve()
limit = int(sys.argv[2])
cards = list(map(int, sys.argv[3:]))
if not cards or len(set(cards)) != len(cards) or not set(cards) <= set(range(8)) or not 1 <= limit <= 509:
    raise ValueError("invalid configuration")
if not (root / "batches").is_dir() or not (root / "queue.json").exists():
    raise FileNotFoundError("Not a friction queue")
os.chdir(root)
os.umask(0o077)
lock = open("run.lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def load(p):
    return json.loads(Path(p).read_text())


def save(p, x):
    t = Path(str(p) + ".tmp")
    t.write_text(json.dumps(x, allow_nan=False, indent=1))
    t.replace(p)


def readrows(p):
    return list(map(json.loads, p.read_text().splitlines()))


def inspect(d):
    if not (d / "measurement.json").exists():
        return None
    assert len(list(d.glob("*.npz"))) >= 92
    ids = {x["id"] for x in load(d / "queue.json")}
    rows = readrows(d / "results.jsonl")
    controls = readrows(d / "controls.jsonl")
    assert len(controls) == 24 and len(rows) == 8 * len(ids)
    assert {(x["id"], x["phase"], x["direction"]) for x in rows} == {
        (i, p, k) for i in ids for p in ["static", "dynamic"] for k in ["+X", "-X", "+Y", "-Y"]
    }
    assert all((x["status"] == "measured") == (x["mu"] != None) for x in rows)
    refs = load(d / "reference.json")
    assert ids <= set(refs) and refs["plate"]["combine"] == "max"
    assert all(refs[k]["materials"] or refs[k].get("issues") for k in ids)
    assert all(refs["cube"+str(i)]["materials"] for i in range(3))
    assert "FINISHED" in (d / "worker.log").read_text(errors="ignore")
    return rows


def cardfree():
    out = sp.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    )
    return {int(s.split(",")[0]): int(s.split(",")[1]) for s in out.splitlines()}


def log(*x):
    print(time.strftime("%F %T"), *x, flush=True)


source = load("queue.json")
assets = {v["id"]: v for v in source}
assert len(assets) == len(source) == 4742
valid = {}
failed = {}
pending = collections.deque()
running = {}


def accept(d):
    rows = inspect(d)
    if rows is None:
        raise ValueError("Missing measurement.json")
    found = {x["id"] for x in rows}
    assert found <= set(assets) and not found & set(valid)
    for k in found:
        valid[k] = str(d)
    return len(found)


for d in sorted(Path("batches").iterdir()):
    if d.name == "valid":
        stats = load(d / "measurement.json")
        ctl = stats["dynamic_controls"]
        if ctl["measured"] != 12 or ctl["max_abs_delta"] > 0.005:
            raise ValueError("pilot controls failed")
        checks = readrows(d / "results.jsonl")
        if (
            sum(
                e["phase"] == "dynamic"
                and e["id"].startswith(("hardback-", "cutting_board-"))
                and e["mu"] != None
                and abs(e["mu"] - 0.5) < 0.01
                for e in checks
            )
            < 6
        ):
            raise ValueError("pilot slip check")
        for key, count in [("jar_of_peppercorns-gkakwk", 2), ("bottle_of_champagne-pxaayf", 3)]:
            if sum(r["id"] == key and r["contact_link_count"] == count for r in checks) != 8:
                raise ValueError("multi-link pilot")
    if d.name == "valid" or (d / "accepted.json").exists():
        log("VERIFIED", str(d), accept(d))
if not (Path("batches") / "valid" / "measurement.json").exists():
    raise RuntimeError("no pilot")
ids = [x for x in assets if x not in valid]
random.Random(8709).shuffle(ids)


# Distribute the largest USDs evenly while keeping groups balanced.
def bytes_usd(k):
    cat, mid = k.rsplit("-", 1)
    f = (
        (Path(os.environ.get("OMNIGIBSON_DATA_PATH", Path(__file__).resolve().parents[2] / "BEHAVIOR-1K/datasets")) / "behavior-1k-assets/objects")
        / cat
        / mid
        / "usd"
        / (mid + ".encrypted.usd")
    )
    return f.stat().st_size if f.is_file() else 0


ids.sort(key=bytes_usd, reverse=True)
num = math.ceil(len(ids) / limit)
if num > len(cards):
    num = len(cards) * math.ceil(num / len(cards))
for i in range(num):
    slot = ids[i::num]
    random.Random(111 + i).shuffle(slot)
    pending.append(slot)


def dispatch(g, job):
    path = Path("batches") / ("g%d_%d_%d" % (g, len(job), time.time_ns()))
    path.mkdir()
    save(path / "queue.json", [assets[k] for k in job])
    with (path / "job.log").open("w") as f:
        proc = sp.Popen(
            ["bash", str(here / "gpu.sh"), str(root / path), str(g)],
            stdout=f,
            stderr=sp.STDOUT,
            start_new_session=True,
        )
    running[g] = dict(proc=proc, path=path, ids=job, start=time.time(), low=0, minimum=100000, reason="")
    log("START", g, len(job), path, proc.pid)


def finish(g):
    a = running.pop(g)
    p = a["proc"]
    d = a["path"]
    job = a["ids"]
    info = dict(
        pid=p.pid,
        gpu=g,
        exit_code=p.returncode,
        elapsed=round(time.time() - a["start"], 1),
        min_free=a["minimum"],
        reason=a["reason"],
    )
    save(d / "execution.json", info)
    try:
        if p.returncode or a["reason"]:
            raise RuntimeError("capture exited")
        if any(
            "buffer overflow" in l.lower() or "gpu collision stack overflow" in l.lower()
            for l in (d / "worker.log").read_text(errors="replace").splitlines()
        ):
            raise RuntimeError("physics overflow")
        size = accept(d)
        save(d / "accepted.json", info)
        log("OK", g, size, d, len(valid), "of", len(assets), info)
    except Exception as e:
        log("REJECT", d, str(e), info)
        if a["reason"] == "GPU headroom":
            cooldown[g] = time.time() + 120
        if len(job) > 1:
            split = len(job) // 2
            pending.extend([job[:split], job[split:]])
        else:
            failed[job[0]] = str(d)


def status():
    busy = {}
    for g, a in running.items():
        d = a["path"]
        marker = d / "marks.csv"
        busy[g] = dict(
            size=len(a["ids"]),
            path=str(d),
            pid=a["proc"].pid,
            elapsed=round(time.time() - a["start"]),
            traces=len(list(d.glob("*.npz"))),
            stage=(
                marker.read_text().splitlines()[-1].split(",")[0]
                if marker.exists() and marker.stat().st_size
                else "boot"
            ),
        )
    wait = sum(len(j) for j in pending)
    assert len(valid) + len(failed) + wait + sum(b["size"] for b in busy.values()) == len(assets)
    save(
        "status.json",
        dict(
            gpus=cards,
            batch_limit=limit,
            time=time.strftime("%F %T"),
            done=len(valid),
            total=len(assets),
            failed=failed,
            queued=wait,
            active=busy,
        ),
    )
    save("index.json", valid)


nextlog = 0
cooldown = {g: 0 for g in cards}
while running or (pending and not Path("STOP").exists()):
    try:
        free = cardfree()
    except Exception:
        traceback.print_exc()
        time.sleep(3)
        continue
    for g, a in list(running.items()):
        p = a["proc"]
        if p.poll() != None:
            finish(g)
            continue
        a["minimum"] = min(free[g], a["minimum"])
        a["low"] = a["low"] + 1 if free[g] < 1400 else 0
        if a["low"] >= 2 or free[g] < 900 or time.time() - a["start"] > 2700:
            a["reason"] = "GPU headroom" if free[g] < 1400 else "timeout"
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
    for g in cards:
        if (
            pending
            and g not in running
            and time.time() > cooldown[g]
            and free.get(g, 0) >= 5600
            and not Path("STOP").exists()
        ):
            dispatch(g, pending.popleft())
            time.sleep(1)
    status()
    if time.time() >= nextlog:
        log("PROGRESS", len(valid), len(failed), "active", list(running), "pending", len(pending))
        nextlog = time.time() + 60
    if running or pending:
        time.sleep(3)
status()
log("END", len(valid), len(failed))
