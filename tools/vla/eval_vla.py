"""Run the RLC VLA and BEHAVIOR 2026 evaluation on one shared simulator stack."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import csv
import hashlib
import importlib.metadata as md
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess as sp
import sys
import tempfile
import threading
import time

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
HOME = Path(os.environ["B1K2026_HOME"])
REPO = HOME / "BEHAVIOR-1K"
RLC = ROOT / "rlc-vla"
RLC_CACHE = ROOT / "runs/_cache/rlc/cache"
MODEL = ROOT / "models/behavior2026_vla"
FRICTION = ROOT / "method/friction_patch"
CPU = FRICTION / "cpu"
PY = [sys.executable, "-Bu", str(HERE)]


def save(p, data):
    p.write_text(json.dumps(data, indent=2, default=str, ensure_ascii=False) + "\n")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def git(p):
    return sp.check_output(["git", "-C", p, "rev-parse", "HEAD"], text=True).strip()


def stack():
    paths = {
        k: Path(importlib.util.find_spec(k).origin).resolve()
        for k in ("omnigibson", "bddl", "gello", "isaacsim", "torch", "numpy", "websockets")
    }
    for name, directory in [("omnigibson", "OmniGibson"), ("bddl", "bddl3"), ("gello", "joylo")]:
        require(paths[name].is_relative_to(REPO / directory), f"Unexpected source: {paths[name]}")
    versions = {n: md.version(n) for n in ("omnigibson", "bddl", "isaacsim", "torch", "numpy", "websockets")}
    return dict(
        python=sys.executable,
        repo=git(REPO),
        modules=paths,
        versions=versions,
        data=Path(os.environ["OMNIGIBSON_DATA_PATH"]).resolve(),
        evaluator_sha256=hashlib.sha256(
            (REPO / "OmniGibson/omnigibson/eval/evaluator.py").read_bytes()
        ).hexdigest(),
    )


def add_rlc_paths():
    # Keep simulator packages first. SlotEvaluator also imports the RLC policy types.
    sys.path.extend(
        str(RLC / p)
        for p in (
            "src",
            "openpi/src",
            "openpi/packages/openpi-client/src",
            ROOT / "runtime/rlc/lib/python3.11/site-packages",
            ROOT / "runtime/bin",
        )
    )


def policy(out, check):
    os.chdir(RLC)
    add_rlc_paths()
    import jax
    from localhost import LocalServer, server

    require(server._net.__file__.startswith(str(REPO) + "/"), "Incorrect WebSocket implementation")
    cfg = server.Checkpoint("configs/train_b1k_2026.yaml", str(MODEL))
    args = server.Args(policy=cfg, port=0)
    save(out / "policy_env.json", stack())
    save(
        out / "model.json",
        dict(
            rlc=git(RLC),
            openpi=git(RLC / "openpi"),
            weights=MODEL,
            jax=jax.__version__,
            device=jax.default_backend(),
            network=server._net.__file__,
            chunk_steps=args.wrapper.execute_in_n_steps,
        ),
    )
    require((MODEL / "params").is_dir(), "Missing policy checkpoint")
    require(jax.default_backend() == "gpu", "Expected CUDA policy")
    if check:
        return
    # Log action dimensions without altering the tensor or the evaluator.
    infer = server.act_batched

    def log_action(policies, obs):
        action = infer(policies, obs)
        print(
            "VLA_STEP",
            policies[0].step_count,
            "predictions",
            policies[0].prediction_count,
            "shape",
            tuple(action.shape),
            "rgb",
            sum(k.endswith("::rgb") for k in obs),
        )
        return action

    server.act_batched = log_action
    server.MultiSessionPolicyServer = LocalServer
    logging.basicConfig(level=logging.INFO, force=True)
    server.main(args)


def simulation(out, check):
    config = json.loads((out / "config.json").read_text())
    env = stack()
    save(out / "sim_env.json", env)
    require(
        json.loads((out / "sim_env.json").read_text()) == json.loads((out / "policy_env.json").read_text()),
        "Policy and simulator environments differ",
    )
    lib = Path(config["syslib"])
    expected = config["inode"]
    require(lib.stat().st_ino == expected, "PhysX override missing inside simulation")
    mapped = []
    if config["inertia_report"]:
        report = Path(os.environ["B1K_INERTIA_PATCH"])
        changes = json.loads(report.read_text())
        for item, fields in changes["original_values"].items():
            if fields:
                category, model = item.rsplit("-", 1)
                rel = Path("objects") / category / model / "usd" / (model + ".encrypted.usd")
                require(
                    (report.parent / rel).samefile(env["data"] / "behavior-1k-assets" / rel),
                    "Missing USD overlay: " + item,
                )
                mapped.append(item)
        require(mapped, "No eligible auxiliary inertia in selection. See inertia.json")
    save(out / "mounts.json", dict(friction=config["friction"], inode=expected, inertia=mapped))
    import omnigibson.eval.eval as official
    from omnigibson.eval.evaluator import resolve_instance_ids
    from omnigibson.macros import gm
    from gpu_wrapper import VerifiedDynamicsWrapper

    # Configure only this process, after official imports and before scene creation.
    gpu = config["dynamics"] == "gpu"
    with gm.unlocked():
        gm.USE_GPU_DYNAMICS = gpu
    require(gm.USE_GPU_DYNAMICS == gpu, "Physics backend configuration rejected")
    VerifiedDynamicsWrapper.output_dir = out

    ids = resolve_instance_ids(config["task"], config["indices"], mode="public_test")
    require(ids == config["instance_ids"], "Unexpected public test split")
    print("Checked instance IDs", ids, "PhysX inode", expected, "inertia", mapped)
    add_rlc_paths()
    import omnigibson as og
    from b1k.shared.slot_evaluator import SlotEvaluator

    # fe66cc745 forces ten extra renders. Use the RLC checkout's three from the
    # first reset, including the one performed by the environment constructor.
    class EvaluationEnvironment(og.Environment):
        def __init__(self, configs):
            configs["env"]["num_rerenders_on_reset"] = config["num_rerenders_on_reset"]
            super().__init__(configs=configs)

    class ResidentEvaluator(SlotEvaluator):
        def __init__(self, cfg):
            super().__init__(cfg, output_dir=out)
            print("Scene snapshots", len(self._boot_scenes), "reset renders",
                  self.env.env._num_rerenders_on_reset, flush=True)

        def _load_instance_state(self, instance_id, instance_eval_state):
            slot = instance_eval_state.env_accessor.env_idx
            reused = self._scene_used[slot]
            # RLC releases grasps, restores the boot scene and RNG on reuse,
            # then calls the installed BEHAVIOR evaluator's instance loader.
            super()._load_instance_state(instance_id, instance_eval_state)
            print("Loaded instance", instance_id, "slot", slot, "restored", reused, flush=True)

        def run(self, instances_to_run, **kwargs):
            # Keep the installed evaluator's deadlines, scoring and per-step camera path.
            results = {}
            for start in range(0, len(ids), self.num_envs):
                batch = ids[start : start + self.num_envs]
                print("Resident batch", os.getpid(), batch, flush=True)
                results.update(super().run(batch, **kwargs))
            return results

    require(ResidentEvaluator._apply_actions is official.BatchedEvaluator._apply_actions,
            "Expected the official per-step renderer")
    if check:
        return
    sys.argv = ["eval.py", *config["arguments"]]
    original = official.BatchedEvaluator, og.Environment
    try:
        official.BatchedEvaluator, og.Environment = ResidentEvaluator, EvaluationEnvironment
        run_with_budget(official.main, config["time_multiplier"])
    finally:
        official.BatchedEvaluator, og.Environment = original


def gpu_command(index):
    uuid = sp.check_output(
        ["nvidia-smi", "-i", str(index), "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    files = [p.read_text() for p in Path("/proc/driver/nvidia/gpus").glob("*/information")]
    minor = next(
        line.split()[-1]
        for f in files
        if uuid in f
        for line in f.splitlines()
        if line.startswith("Device Minor:")
    )
    cmd = [
        "bwrap",
        "--die-with-parent",
        "--bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--dev-bind",
        "/dev/shm",
        "/dev/shm",
    ]
    for suffix in (minor, "ctl", "-modeset", "-uvm", "-uvm-tools"):
        path = "/dev/nvidia" + suffix
        cmd += ["--dev-bind", path, path]
    visible = sp.check_output(
        cmd + ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    require(visible == uuid, "GPU isolation failed")
    return cmd, uuid


def positive(v):
    if int(v) < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return int(v)


def fabric_overlays(scratch):
    """Adapt two Isaac Sim 5.1 call sites for Warp 1.12 only inside the simulation."""
    ext = Path(os.environ["CONDA_PREFIX"]) / "lib/python3.11/site-packages/isaacsim/exts"
    expected = {
        "isaacsim.core.utils/isaacsim/core/utils/fabric.py":
            "715b1fe6d6b82a7f49a641ebead1a2693fc5d50ac99ecb7a430271b2fc433043",
        "isaacsim.core.experimental.prims/isaacsim/core/experimental/prims/impl/_fabric.py":
            "d50b6a5e7ab073e5a79d0d59b8e0da838e90e2d38b17dae118cd0832984e54ab",
    }
    mounts = []
    for rel, digest in expected.items():
        src = ext / rel
        text = src.read_text()
        patched = text.replace("wp.matrix(position, rotation, scale)",
                               "wp.transform_compose(position, rotation, scale)")
        require(hashlib.sha256(patched.encode()).hexdigest() == digest,
                f"Unexpected Isaac Sim Fabric version: {src}")
        if text != patched:
            tmp = scratch / src.name
            tmp.write_text(patched)
            mounts.append((tmp, src))
    return mounts


def prepare_experiment(args, out, scratch, gpus):
    """Produce shared, read-only inputs once, before any worker starts."""
    exts = Path(os.environ["CONDA_PREFIX"]) / "lib/python3.11/site-packages/isaacsim/extscache"
    if args.dynamics == "cpu":
        lib = exts / "omni.physx-107.3.26+107.3.3.lx64.r.cp311.u353/bin/libomni.physx.plugin.so"
        installed = "03fbf17e6f0dc3f9006c8c00aa0ca572a72fd69498874df6dd900dac726c9909"
    else:
        lib = exts / "omni.physx.foundation-107.3.26+107.3.3.lx64.r.cp311.u353/bin/libPhysXGpu_64.so"
        installed = "c79411ebb67351828aeb1c48d5ebdcc9fbb5dc9f7dc8c96f8178999a59b9c6a9"
    build = report = None
    target = lib
    with lib.open("rb") as f:
        stock_hash = hashlib.file_digest(f, "sha256").hexdigest()
    require(
        stock_hash == installed,
        "Unexpected installed PhysX library. Check the Isaac Sim build and any active overlays.",
    )
    if args.dynamics == "cpu" and args.friction == "no_floor":
        build = (CPU / "builds" / args.friction).resolve(strict=True)
        target = (build / lib.name).resolve(strict=True)
        require(build.parent == (CPU / "builds").resolve() and target.parent == build,
                "Unexpected CPU plugin location")
        info = json.loads((build / "build.json").read_text())
        require(info["mode"] == args.friction and info["installed_sha256"] == installed
                and info["kit"] == "107.3.3+isaac.229672.69cbf6ad.gl"
                and info["source_sha256"] == "d0ab8ca8d732a2584d5ec522ac948dac2f13c96227f5e8df2c87038b03bc090a",
                "CPU plugin build does not match this experiment")
        require(info["patch_sha256"] ==
                "245dbeab134882ff3d966ec7b2d4090660670b0cc4c2ce4e33f8191b4c089145",
                "Unexpected CPU friction patch")
        require(info["compat_sha256"] == "ce3cd3b1ea2c5fe74fc7f44b883487165d7325503af0a2ddbe9f70361449bd57",
                "Wrong Kit compatibility patch")
        for name, key in [("kit_compat.patch", "compat_sha256"), ("cpu_no_floor.patch", "patch_sha256")]:
            digest = hashlib.sha256((CPU / name).read_bytes()).hexdigest()
            require(digest == info[key],
                    f"CPU source checksum mismatch: {name}")
        save(out / "cpu_build.json", info)
    elif args.friction == "no_floor":
        build_log = out / "build.path"
        with build_log.open("w") as log:
            proc = sp.run(
                [FRICTION / "build.sh", args.friction],
                stdout=log,
                env=dict(os.environ, VLA_BUILD_PARENT=str(scratch), VLA_BUILD_GPUS=",".join(map(str, gpus))),
            )
        build = Path(build_log.read_text().strip()).resolve(strict=True)
        require(build.parent == scratch.resolve(), "Unexpected build location")
        shutil.copyfile(build / "build.log", out / "build.log")
        proc.check_returncode()
        require((build / "mode").read_text().strip() == args.friction, "Wrong build variant")
        target = build / "bin/bin/linux.x86_64/profile/libPhysXGpu_64.so"
    if args.inertia or args.inertia_file:
        ids = args.inertia + (["--file", args.inertia_file] if args.inertia_file else [])
        with (out / "inertia.log").open("w") as log:
            sp.run(
                [ROOT / "method/inertia_patch/run.sh", *ids],
                check=True,
                env=dict(os.environ, VLA_BUILD_PARENT=str(scratch)),
                stdout=log,
                stderr=sp.STDOUT,
            )
        (report,) = scratch.glob("inertia_patch_*/report.json")
        shutil.copyfile(report, out / "inertia.json")
        require(
            any(json.loads(report.read_text())["original_values"].values()), "No eligible auxiliary inertia"
        )
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if build and args.dynamics == "cpu":
        require(digest == info["sha256"] and digest != installed, "CPU plugin hash mismatch")
    shared = dict(
        fabric=fabric_overlays(scratch),
        syslib=lib,
        build=build,
        build_library=target,
        library_sha256=digest,
        inode=target.stat().st_ino,
        inertia_report=report,
        friction=args.friction,
        dynamics=args.dynamics,
    )
    save(out / "patches.json", shared)
    return shared


def select(values, allowed, allow_all=True):
    if allow_all and values == ["all"]:
        return list(allowed)
    items = [token for value in values for token in value.split(",")]
    if len(set(items)) != len(items) or not set(items).issubset(map(str, allowed)):
        raise ValueError(f"Invalid or duplicate selection: {values}")
    return items


def scene_assets(obj):
    if isinstance(obj, dict):
        if obj.get("category") and obj.get("model"):
            yield f"{obj['category']}-{obj['model']}"
        for value in obj.values():
            yield from scene_assets(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from scene_assets(value)


def read_subset(path, official):
    # The task and public instance number are a pair. Never form a Cartesian product.
    pairs = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = {"task", "instance", "cli_index", "state_sha256", "template_sha256"}
        if not fields.issubset(reader.fieldnames or ()):
            raise ValueError(f"Subset CSV requires {sorted(fields)}")
        for row in reader:
            task = row["task"]
            if task not in official or row["instance"] not in {str(i) for i in range(301, 321)}:
                raise ValueError(f"Invalid public task or instance on line {reader.line_num}")
            index = int(row["instance"]) - 301
            entries = pairs.setdefault(task, {})
            if index in entries or row["cli_index"] != str(index):
                raise ValueError(f"Duplicate pair or incorrect CLI index on line {reader.line_num}")
            entries[index] = row
    if not pairs:
        raise ValueError("Empty subset")
    return pairs


def make_plan(args):
    data = Path(os.environ["OMNIGIBSON_DATA_PATH"]) / "2026-challenge-task-instances"
    with (data / "metadata/B100_task_misc.csv").open(newline="") as f:
        official = [row["Task"] for row in csv.DictReader(f)]
    require(len(set(official)) == len(official) == 100, "Unexpected task manifest")
    if args.subset:
        if args.instances:
            raise ValueError("Choose --subset or --instances, not both")
        pairs = read_subset(args.subset, official)
        tasks = list(pairs)
    else:
        pairs = None
        tasks = select(args.tasks, official)
        selected = args.instances or (["all"] if args.tasks == ["all"] else ["0"])
        indices = list(map(int, select(selected, range(20))))
    gpus = list(map(int, select(args.gpus, range(8), False)))
    auto = args.inertia in (["on"], ["auto"])
    if (set(args.inertia) & {"on", "auto"}) and (not auto or args.inertia_file):
        raise ValueError("Use --inertia auto alone or supply explicit model IDs")
    assets = set()
    jobs = []
    for task_idx, task in enumerate(tasks):
        stem = f"_task_{task}_0_0_template-partial_rooms.json"
        (template,) = (data / "scene_test/public").glob("*/json/*" + stem)
        scene = template.parent.parent.name
        if pairs:
            indices = list(pairs[task])
            template_sha = hashlib.sha256(template.read_bytes()).hexdigest()
        if auto:
            assets.update(scene_assets(json.loads(template.read_text())))
        for i in indices:
            state = (
                template.parent
                / f"{scene}_task_{task}_instances/{scene}_task_{task}_0_{301+i}_template-tro_state.json"
            )
            require(state.is_file(), f"Missing instance: {state}")
            if pairs:
                row = pairs[task][i]
                if (template_sha != row["template_sha256"] or
                        hashlib.sha256(state.read_bytes()).hexdigest() != row["state_sha256"]):
                    raise ValueError(f"Subset asset mismatch for {task} instance {301+i}")
        # Split a task only for extra GPUs or a final batch with fewer environments.
        parts = max(1, len(gpus[task_idx::len(tasks)]))
        full = len(indices) // args.num_envs
        cuts = [i * full // parts * args.num_envs for i in range(parts + 1)] + [len(indices)]
        for start, end in zip(cuts, cuts[1:]):
            if start < end:
                batch = indices[start:end]
                jobs.append(dict(task=task, indices=batch, instance_ids=[301 + i for i in batch],
                                 width=min(args.num_envs, len(batch))))
    if auto:
        require(assets, "No assets found in selected scenes")
    return jobs, gpus[: len(jobs)], sorted(assets)


def sim_command(gpu_cmd, shared):
    cmd = list(gpu_cmd)
    for tmp, src in shared["fabric"]:
        cmd.extend(["--ro-bind", tmp, src])
    report = shared["inertia_report"]
    if report:
        data = Path(os.environ["OMNIGIBSON_DATA_PATH"]).resolve() / "behavior-1k-assets"
        for key, changes in json.loads(report.read_text())["original_values"].items():
            if changes:
                category, model = key.rsplit("-", 1)
                rel = Path("objects") / category / model / "usd" / (model + ".encrypted.usd")
                cmd.extend(["--ro-bind", report.parent / rel, data / rel])
    if shared["build"] and shared["dynamics"] == "cpu":
        cmd.extend(["--ro-bind", shared["build_library"], shared["syslib"]])
    elif shared["build"]:
        cmd.extend([FRICTION / "run.sh", shared["build"]])
    return cmd + PY + ["_sim"]


@contextmanager
def child(command, env, log):
    with log.open("w") as f:
        proc = sp.Popen(command, env=env, cwd=REPO, stdout=f, stderr=sp.STDOUT, start_new_session=True)
    try:
        yield proc
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=12)
            except sp.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def wait_for_policy(proc, path, check, stop):
    deadline = time.monotonic() + 600
    while not stop.is_set():
        status = proc.poll()
        if check and status == 0:
            return None
        require(status is None, f"Policy startup failed: {path}")
        match = re.search(r"server listening on 127\.0\.0\.1:(\d+)", path.read_text(errors="replace"))
        if not check and match:
            return match[1]
        require(time.monotonic() < deadline, f"Policy startup timeout: {path}")
        stop.wait(1)
    return None


GPU_OOM = re.compile(
    r"CUDA(?: error 2:)? out of memory|CUDA_ERROR_OUT_OF_MEMORY|OutOfMemoryError|"
    r"Failed to allocate [0-9]+ bytes on device .cuda:|VK_ERROR_OUT_OF_DEVICE_MEMORY|vkAllocateMemory failed|"
    r"Out of GPU memory allocating|RESOURCE_EXHAUSTED: Failed to allocate request .*on device ordinal",
    re.I,
)


class DeviceOutOfMemory(RuntimeError):
    pass


def evaluate(job, args, out, shared, gpu, uuid, cmd, port, stop, policy_log):
    out.mkdir(parents=True, exist_ok=True)
    options = [
        "--mode",
        "public_test",
        "--task-name",
        job["task"],
        "--instance-indices",
        *map(str, job["indices"][:job["width"]]),
        "--num-envs",
        str(job["width"]),
        "--num-rollouts",
        "1",
        "--env-wrapper",
        "gpu_wrapper.VerifiedDynamicsWrapper",
        "--output-dir",
        str(out),
        "--policy",
        "websocket",
        "--host",
        "127.0.0.1",
    ]
    if port:
        options.extend(["--port", port])
    if args.max_steps:
        options.extend(["--max-steps", str(args.max_steps)])
    if args.video:
        options.append("--write-video")
    config = dict(
        **shared,
        **job,
        render_every=1,
        num_rerenders_on_reset=3,
        scene_restore="rlc.SlotEvaluator",
        gpu=gpu,
        uuid=uuid,
        arguments=options,
        instance=job["indices"][0],
        max_steps=args.max_steps,
        time_multiplier=args.time_multiplier,
        check=args.check,
    )
    save(out / "config.json", config)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, OMNIGIBSON_GPU_ID="0")
    if shared["inertia_report"]:
        env["B1K_INERTIA_PATCH"] = str(shared["inertia_report"])
    print("Start", gpu, job["task"], job["instance_ids"])
    with tempfile.TemporaryDirectory(dir=ROOT / "runs", prefix="vla_s_") as tmp:
        env["TMPDIR"] = tmp
        with child(cmd + [out, str(int(args.check))], env, out / "sim.log") as sim:
            # Retire the worker on device OOM before a failed model is reused by the next scene.
            with policy_log.open(errors="replace") as policy_stream, (out / "sim.log").open(errors="replace") as sim_stream:
                while True:
                    status = sim.poll()
                    for stream in (policy_stream, sim_stream):
                        failure = GPU_OOM.search(stream.read())
                        if failure:
                            raise DeviceOutOfMemory(f"{stream.name}: {failure.group()}")
                    if status is not None or stop.wait(1):
                        break
                if stop.is_set():
                    return
    require(sim.returncode == 0 and (out / "mounts.json").exists(), f"Simulation failed: {out}/sim.log")
    if not args.check:
        require((out / "dynamics.json").is_file(), f"Missing physics backend verification: {out}")
        for iid in job["instance_ids"]:
            row = read_result(out, job["task"], iid)
            # Official failures, including timeouts, are completed episodes. Never reroll.
            print(
                "Result",
                gpu,
                row["task"],
                iid,
                row["success"],
                row["q_score"]["final"],
                row.get("failure_reason"),
            )
    print("Done", gpu, out)


def job_path(root, job, single):
    return root if single else root / "jobs" / job["task"] / str(job["instance_ids"][0])


def read_result(out, task, iid):
    path = out / "json" / f"{task}_{iid}_0.json"
    row = json.loads(path.read_text())
    if (
        (row["task"], row["instance_id"], row["rollout_id"]) != (task, iid, 0)
        or not isinstance(row["success"], bool)
        or not isinstance(row["q_score"]["final"], (int, float))
    ):
        raise ValueError(f"Unexpected evaluator output: {path}")
    return row


def recover(job, out, pending, gpu, exc):
    # Preserve the original log and never repeat a scored or physically divergent episode.
    log = (out / "sim.log").read_text(errors="replace")
    oom = isinstance(exc, DeviceOutOfMemory) or bool(GPU_OOM.search(log))
    diverged = re.search(r"\bnan\b|non-finite|illegal memory access|CUDA error 700", log[-65536:], re.I)
    reason = "oom" if oom else "simulation_error" if diverged else "unclassified"
    missing = [i for i in job["instance_ids"] if not (out / "json" / f"{job['task']}_{i}_0.json").exists()]
    started = {int(i) for i in re.findall(r"Resident batch \d+ \[(\d+)\]", log)}
    retry = [] if "retry_of" in job else [
        i for i in missing if (oom and not diverged) or (started and i not in started)
    ]
    save(out / "incident.json", dict(gpu=gpu, reason=reason, error=str(exc), missing=missing, queued=retry))
    print("Incident", gpu, job["task"], reason, "missing", missing, "queued", retry)
    if retry:
        pending.append(dict(job, instance_ids=retry, indices=[i - 301 for i in retry], retry_of=str(out)))
    return bool(oom)


def worker(args, root, shared, device, cores, pending, stop, single):
    gpu, gpu_cmd, uuid = device
    cmd = sim_command(gpu_cmd, shared)
    work = root if single else root / f"gpu{gpu}"
    (work / "tmp").mkdir(parents=True, exist_ok=True)
    policy_env = dict(
        os.environ,
        TMPDIR=str(work / "tmp"),
        CUDA_VISIBLE_DEVICES=uuid,
        JAX_PLATFORMS="cuda",
        HF_HUB_OFFLINE="1",
        HF_HOME=str(RLC_CACHE / "hf"),
        XDG_CACHE_HOME=str(RLC_CACHE),
        RLC_HOME=str(ROOT / "runtime/rlc"),
        RLC_REPO=str(RLC),
        RLC_MODEL=str(MODEL),
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
    )
    policy_cmd = ["taskset", "-c", ",".join(map(str, cores)), *PY, "_policy", work, str(int(args.check))]
    log = work / "policy.log"
    with child(policy_cmd, policy_env, log) as model:
        port = wait_for_policy(model, log, args.check, stop)
        while not stop.is_set():
            require(args.check or model.poll() is None, f"Policy stopped: {log}")
            try:
                job = pending.popleft()
            except IndexError:
                return
            base = Path(job["retry_of"]) if "retry_of" in job else job_path(root, job, single)
            out = base / "retry" if "retry_of" in job else base
            if not single:
                out.mkdir(parents=True)
                shutil.copyfile(work / "policy_env.json", out / "policy_env.json")
            try:
                evaluate(job, args, out, shared, gpu, uuid, cmd, port, stop, log)
            except (RuntimeError, FileNotFoundError) as exc:
                if single or args.check or job["width"] != 1 or not (out / "sim.log").exists():
                    raise
                if recover(job, out, pending, gpu, exc):
                    return  # release policy memory on OOM, remaining cards drain the queue
            finally:
                if out != base:
                    for result in (out / "json").glob("*.json"):
                        (base / "json").mkdir(exist_ok=True)
                        (base / "json" / result.name).symlink_to(result)
            if args.check:
                return


def summarize(root, jobs):
    completed = wins = failures = 0
    missing = []
    scores = []
    for job in jobs:
        out = job_path(root, job, len(jobs) == 1)
        for iid in job["instance_ids"]:
            try:
                row = read_result(out, job["task"], iid)
            except (OSError, KeyError, TypeError, ValueError):
                missing.append([job["task"], iid])
                continue
            completed += 1
            wins += int(row["success"])
            failures += int(bool(row.get("failure_reason")))
            scores.append(row["q_score"]["final"])
    summary = dict(
        expected=completed + len(missing),
        completed=completed,
        successes=wins,
        official_errors=failures,
        missing=missing,
    )
    if not missing and completed:
        summary.update(success_rate=wins / completed, mean_episode_q=sum(scores) / completed)
    save(root / "summary.json", summary)
    print("Completed", completed, "missing", len(missing), "successes", wins)
    if missing and sys.exc_info()[0] is None:
        raise RuntimeError(f"Incomplete evaluation: see {root}/summary.json")


def run_experiment(args, out, scratch, jobs, gpus):
    devices = [(g, *gpu_command(g)) for g in gpus]
    shared = prepare_experiment(args, out, scratch, gpus)
    n = len(devices)
    cpus = sorted(os.sched_getaffinity(0))
    require(len(cpus) >= n, "Not enough CPU cores for policy workers")
    pending = deque(jobs)
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=n) as pool:
        try:
            futures = []
            for i, device in enumerate(devices):
                cores = cpus[i::n][:16]
                futures.append(
                    pool.submit(
                        worker, args, out, shared, device, cores, pending, stop, len(jobs) == 1
                    )
                )
            errors = []
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    print("Worker error", repr(exc))
                    errors.append(exc)
            if errors:
                raise errors[0]
            require(args.check or not pending, f"Unassigned jobs: {len(pending)}")
        finally:
            stop.set()


def launch():
    parser = argparse.ArgumentParser(prog="eval_vla.sh", description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--subset", type=Path, help="CSV of task-specific public instances and file hashes")
    source.add_argument(
        "--task",
        "--task-name",
        "--tasks",
        dest="tasks",
        nargs="+",
        help="Public task names, or all",
    )
    source.add_argument("--subset-110", action="store_true", help="All 110 reference pairs")
    source.add_argument("--shard-110", type=int, choices=range(1, 5),
                        help="One fixed partition of the 110 reference pairs")
    parser.add_argument("--instance", "--instances", dest="instances", nargs="+", help="Indices 0..19 or all")
    parser.add_argument("--gpu", "--gpus", dest="gpus", nargs="+", default=[os.environ.get("GPU", "2")])
    parser.add_argument("--dynamics", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--num-envs", type=positive, default=1)
    parser.add_argument(
        "--dry-run", action=argparse.BooleanOptionalAction, default=False, help="Validate and list jobs only, without starting workers"
    )
    parser.add_argument(
        "--friction",
        choices=("stock", "no_floor"),
        default="stock",
        help="Use the installed library (stock, default) or the no_floor friction patch",
    )
    parser.add_argument(
        "--inertia",
        nargs="+",
        action="extend",
        default=[],
        metavar="CATEGORY-MODEL",
        help="Explicit category-model IDs, or auto for assets from the selected scene templates",
    )
    parser.add_argument("--inertia-file", type=lambda s: Path(s).resolve(strict=True))
    parser.add_argument("--max-steps", type=positive)
    parser.add_argument(
        "--time-multiplier",
        type=positive,
        default=1,
        help="WebSocket wall-clock multiplier (1 = official, does not change the step cap)",
    )
    parser.add_argument("--video", "--write-video", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify imports and mounts without starting Kit or loading weights",
    )
    args = parser.parse_args()
    if args.friction != "stock" and (args.inertia or args.inertia_file):
        if args.dynamics != "cpu":
            parser.error("Dual patches require CPU physics. Use --dynamics cpu; GPU inference is unchanged.")
    if args.subset_110 or args.shard_110:
        args.subset = ROOT / "dataset/rlc_vla_success_110/instances.csv"
        if args.shard_110:
            args.subset = ROOT / "config/vla_110" / f"part{args.shard_110}.csv"
        hashes = json.loads((ROOT / "config/vla_110/sha256.json").read_text())
        require(hashlib.sha256(args.subset.read_bytes()).hexdigest() == hashes[args.subset.name],
                "The fixed 110 subset or shard changed")
    try:
        jobs, gpus, assets = make_plan(args)
    except ValueError as exc:
        parser.error(str(exc))
    require(Path(sys.executable) == ROOT / "runtime/omnigibson/bin/python", "Use scripts/eval_vla.sh")
    require(not os.getenv("B1K_INERTIA_PATCH"), "Launch outside any previous inertia overlay")
    require(git(REPO) == "fe66cc74538f7eba3c57255da0ee88e8ce113c87", "BEHAVIOR checkout changed")
    out = Path(tempfile.mkdtemp(dir=ROOT / "runs", prefix=time.strftime("vla_%Y%m%d_%H%M%S_")))
    print("Output:", out)
    save(out / "manifest.json", dict(options=vars(args), jobs=jobs, active_gpus=gpus))
    if args.subset:
        shutil.copyfile(args.subset, out / "subset.csv")
    if assets:
        args.inertia = []
        args.inertia_file = out / "assets.txt"
        args.inertia_file.write_text("\n".join(assets) + "\n")
    print("Plan", len(jobs), "jobs,", sum(len(j["indices"]) for j in jobs), "episodes, GPUs", gpus)
    if args.dry_run:
        return
    (out / "tmp").mkdir()
    os.environ["TMPDIR"] = str(out / "tmp")

    def interrupt(sig, frame):
        raise SystemExit(128 + sig)

    signal.signal(signal.SIGTERM, interrupt)
    try:
        with tempfile.TemporaryDirectory(dir=out, prefix="build_") as scratch:
            run_experiment(args, out, Path(scratch), jobs, gpus)
    finally:
        if not args.check:
            summarize(out, jobs)
    if args.check:
        print("Check passed for GPUs", gpus)


def run_with_budget(main, multiplier):
    """Scale the single-port WebSocket batch deadline only in this simulator process."""
    if multiplier == 1:
        return main()

    from omnigibson.eval import evaluator

    original = evaluator.evaluate_instances_batched

    def scaled_batch(*args, time_limit_seconds, **kwargs):
        require(time_limit_seconds is not None, "Expected a WebSocket wall-clock budget")
        seconds = time_limit_seconds * multiplier
        print(f"Custom wall-clock budget: {seconds}s ({multiplier}x, non-official)", flush=True)
        return original(*args, time_limit_seconds=seconds, **kwargs)

    evaluator.evaluate_instances_batched = scaled_batch
    try:
        return main()
    finally:
        evaluator.evaluate_instances_batched = original


if __name__ == "__main__":
    if sys.argv[1:2] == ["_policy"]:
        policy(Path(sys.argv[2]), bool(int(sys.argv[3])))
    elif sys.argv[1:2] == ["_sim"]:
        simulation(Path(sys.argv[2]), bool(int(sys.argv[3])))
    else:
        launch()
