"""Entry point for one GPU pilot, the four-GPU queue, and read-only progress checks."""

import argparse, json, os, shutil, subprocess, sys, tempfile, datetime
from pathlib import Path
from pipeline import main as screen, read, G, MAX_MASS_KG, MAX_EDGE_M, vector
import math

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv.pop(1)).resolve()
PY = str(ROOT / "runtime/omnigibson/bin/python")
DEFAULT = [
    "mug-ppzttc",
    "hardback-gyfnow",
    "cutting_board-wagwoy",
    "soccer_ball-ikagkc",
    "bottle_of_champagne-mjpyvh",
]
PILOT = DEFAULT + [
    "jar_of_peppercorns-gkakwk",
    "bottle_of_champagne-pxaayf",
    "postage_stamp-yszkpy",
    "magazine_stand-apfdcj",
    "mirror-kglofh",
]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", nargs="*", metavar="MODEL")
    for k in ("status", "resume", "report", "replay", "events", "recover", "audit"):
        mode.add_argument("--" + k, type=Path)
    p.add_argument("--gpus", nargs="+", type=int)
    p.add_argument("--queue", type=Path, help="Use a frozen measured input list")
    p.add_argument(
        "--batch", type=int, default=509, help="maximum real assets per batch, plus three controls"
    )
    a = p.parse_args()
    a.gpus = a.gpus if a.gpus is not None else ([0] if a.run is not None or a.recover else [0, 1, 2, 3])
    if len(set(a.gpus)) != len(a.gpus) or not set(a.gpus) <= set(range(8)) or not 1 <= a.batch <= 509:
        p.error("GPU IDs must be unique in 0..7 and batch must be 1..509")
    if (a.run is not None or a.recover) and len(a.gpus) != 1:
        p.error("--run and --recover take one GPU")
    return a


def run(*cmd, cwd=None):
    subprocess.run([str(x) for x in cmd], check=True, cwd=cwd)


def schedule(path, a):
    run(sys.executable, "-B", HERE / "dispatch.py", path, a.batch, *a.gpus)
    run(sys.executable, "-B", HERE / "aggregate.py", cwd=path)
    state = read(path / "status.json")
    if state["done"] != state["total"]:
        raise SystemExit("incomplete; review status.json and use --resume")


def newdir():
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    d = Path(
        tempfile.mkdtemp(prefix=datetime.datetime.now().strftime("friction_%Y%m%d_%H%M%S_"), dir=runs)
    )
    print(d, flush=True)
    return d


def main():
    a = arguments()
    if a.audit:
        run(PY, "-B", HERE / "audit.py", a.audit.resolve(), "--refresh")
        return
    if a.recover:
        run(sys.executable, "-B", HERE / "recover.py", a.recover.resolve(), a.gpus[0])
        return
    if a.status:
        print(json.dumps(read(a.status / "status.json"), indent=2))
        return
    if a.report:
        run(sys.executable, "-B", HERE / "aggregate.py", cwd=a.report.resolve())
        return
    if a.resume:
        schedule(a.resume.resolve(), a)
        return
    out = newdir()
    if a.replay:
        run(PY, "-B", HERE / "reduce.py", a.replay.resolve(), out)
        return
    if a.queue:
        if a.events:
            raise ValueError("events requires standard screening")
        shutil.copy(a.queue, out / "queue.json")
    elif (ROOT / "dataset/friction/queue.json").is_file() and not a.events:
        shutil.copy(ROOT / "dataset/friction/queue.json", out / "queue.json")
    else:
        sys.argv = ["pipeline.py", str(out)]
        if a.events:
            sys.argv += ["--events", str(a.events)]
        screen()
    items = read(out / "queue.json")
    data = {r["id"]: r for r in items}
    if len(data) != len(items) or not items:
        raise ValueError("empty or duplicate inputs")
    for r in items:
        if not (
            r["status"] == "ready"
            and vector(r["size_m"])
            and vector(r["com_m"])
            and min(r["size_m"]) >= 0
            and 0 < max(r["size_m"]) <= MAX_EDGE_M
            and 0 < r["mass_kg"] <= MAX_MASS_KG
            and math.isclose(r["weight_N"], G * r["mass_kg"])
        ):
            raise ValueError(r["id"])
    print(len(items), "eligible assets", flush=True)
    if a.run is None and not a.full:
        return
    if a.full and len(items) != 4742:
        raise ValueError("expected the 4742 asset cohort")
    selected = PILOT if a.full else (a.run or DEFAULT)
    if len(selected) > 509 or len(set(selected)) != len(selected) or not set(selected) <= data.keys():
        raise ValueError("select unique eligible model IDs, up to 509")
    d = out
    if a.full:
        d = out / "batches/valid"
        d.mkdir(parents=True)
    (d / "queue.json").write_text(json.dumps([data[k] for k in selected]))
    gpu = a.gpus[0]
    free = int(
        subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        )
    )
    if free < 5600:
        raise RuntimeError("insufficient GPU headroom for pilot")
    run("bash", HERE / "gpu.sh", d, gpu)
    if a.full:
        schedule(out, a)


if __name__ == "__main__":
    main()
