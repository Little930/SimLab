"""Recover complete four-direction trials interrupted only during material readback."""

import os, sys, json, time, subprocess as sp, signal
from pathlib import Path

here = Path(__file__).resolve().parent
src = Path(sys.argv[1]).resolve()
gpu = int(sys.argv[2])
if not 0 <= gpu <= 7:
    raise ValueError("GPU")
if any((copy / "accepted.json").exists() for copy in src.parent.glob("recover_" + src.name + "_*")):
    raise ValueError("already recovered")
if (src / "accepted.json").exists() or (src / "measurement.json").exists():
    raise ValueError("already processed")
assert "Failed to get rigid body material properties" in (src / "worker.log").read_text(
    errors="replace"
)
assert all(d in (src / "marks.csv").read_text() for d in ("+X,", "-X,", "+Y,", "-Y,"))
keys = {r["id"] for r in json.loads((src / "queue.json").read_text())}
files = list(src.glob("*.npz"))
assert len(files) >= 92
for sign in ["+X", "-X", "+Y", "-Y"]:
    for suffix in (
        ["ramp", "zero", "upper", "confirm", "free", "check42", "check50", "check58"]
        + ["bisect" + str(j) for j in range(9)]
        + [s + str(j) for s in ["high", "low"] for j in range(3)]
    ):
        assert (src / (sign + suffix + ".npz")).is_file()


def free():
    return int(
        sp.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        )
    )


if free() < 5600:
    raise RuntimeError("insufficient GPU headroom")
dest = src.parent / ("recover_" + src.name + "_" + str(time.time_ns()))
dest.mkdir(mode=0o700)
print(dest, flush=True)
for file in files + [src / n for n in ["items.json", "channels.json", "queue.json"]]:
    os.link(file, dest / file.name)
(dest / "recovered_from.txt").write_text(str(src))
with (dest / "job.log").open("w") as log:
    proc = sp.Popen(
        ["bash", str(here / "gpu.sh"), str(dest), str(gpu)],
        env=dict(os.environ, FRICTION_REF_ONLY="1"),
        stdout=log,
        stderr=sp.STDOUT,
        start_new_session=True,
    )
    while proc.poll() == None:
        if free() < 1450 and proc.poll() == None:
            os.killpg(proc.pid, signal.SIGTERM)
            raise RuntimeError("GPU headroom")
        time.sleep(3)
    if proc.returncode:
        raise RuntimeError("readback failed: " + str(dest))
assert (dest / "stations.json").read_text() == (src / "stations.json").read_text()
obs = [json.loads(l) for l in (dest / "results.jsonl").read_text().splitlines()]
assert len(obs) == 8 * len(keys) and set(e["id"] for e in obs) == keys
assert json.loads((dest / "measurement.json").read_text())["dynamic_controls"]["measured"] >= 10
ref = json.loads((dest / "reference.json").read_text())
assert all(ref["cube" + str(i)]["materials"] for i in range(3))
(dest / "accepted.json").write_text(
    json.dumps(dict(gpu=gpu, source=src.name, n=len(keys), reference_only=True))
)
print("RESTORED", len(keys), "missing material", sum(not ref[k]["materials"] for k in keys))
