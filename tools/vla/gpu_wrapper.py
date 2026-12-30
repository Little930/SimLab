"""Verify the simulation context once, using the official camera and action interface."""

import json
from pathlib import Path

import omnigibson as og
from omnigibson.eval.wrappers import DefaultWrapper


class VerifiedDynamicsWrapper(DefaultWrapper):
    output_dir: Path

    def __init__(self, env):
        super().__init__(env=env)
        out = type(self).output_dir
        ctx = og.sim.get_physics_context()
        state = dict(
            gpu=bool(ctx.is_gpu_dynamics_enabled()),
            broadphase=ctx.get_broadphase_type(),
            solver=ctx.get_solver_type(),
        )
        (out / "dynamics.json").write_text(json.dumps(state, indent=2) + "\n")
        config = json.loads((out / "config.json").read_text())
        gpu = config["dynamics"] == "gpu"
        if state["gpu"] != gpu or state["broadphase"].upper() != ("GPU" if gpu else "MBP"):
            raise RuntimeError(f"Wrong physics backend for {config['dynamics']}: {state}")
        if not gpu and state["solver"].upper() != "TGS":
            raise RuntimeError("CPU experiment requires TGS")
        lib = Path(config["syslib"])
        expected = config["inode"]
        mappings = [
            line for line in Path("/proc/self/maps").read_text().splitlines()
            if line.endswith("/" + lib.name)
        ]
        (out / "physx.map").write_text("\n".join(mappings) + "\n")
        if not mappings or any(int(line.split()[4]) != expected for line in mappings):
            raise RuntimeError(f"Unexpected PhysX library: {lib.name}")
        if not gpu:
            import hashlib
            import os
            stat = lib.stat()
            for line in mappings:
                major, minor = (int(x, 16) for x in line.split()[3].split(":"))
                if os.makedev(major, minor) != stat.st_dev:
                    raise RuntimeError("CPU plugin mapped from an unexpected device")
            with lib.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != config["library_sha256"]:
                    raise RuntimeError("CPU plugin changed during evaluation")
