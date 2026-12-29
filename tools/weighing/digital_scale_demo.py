"""Run python digital_scale_demo.py in the OmniGibson environment."""

import sys
sys.dont_write_bytecode = True
from datetime import datetime
import csv
import math
from contextlib import ExitStack
from pathlib import Path

import torch as th

import omnigibson as og
import omnigibson.utils.transform_utils as T
if __package__:
    from .digital_scale import DigitalScale
else:
    from digital_scale import DigitalScale

FPS = 30
TABLE_Z = 0.8
BLOCK_SIDE = 0.035
PARKING = {"red": [0.0, -0.45, 0.83], "blue": [0.0, 0.45, 0.83], "bowl": [-0.61, 0.0, 0.84]}


def set_block_mass(block, kg):
    """Set a uniform test cube's mass and inertia. PhysX leaves inertia unchanged on mass edits."""
    block.root_link.mass = kg
    view = og.sim.physics_sim_view.create_rigid_body_view(pattern=block.root_link.prim_path)
    inertia = th.eye(3, device=og.sim.device) * (kg * BLOCK_SIDE**2 / 6)
    view.set_inertias(inertia.reshape(1, 9), th.tensor([0], dtype=th.int32, device=og.sim.device))


def build_scene(container=("bowl", "adciys"), extra_objects=(), fps=FPS):
    """Set known reference masses on the test fixtures only. The scale does not receive them."""
    objects = [
        dict(
            type="PrimitiveObject",
            primitive_type="Cube",
            fixed_base=True,
            name="bench",
            position=[0, 0, TABLE_Z - 0.025],
            scale=[1.5, 1.4, 0.05],
            rgba=(0.27, 0.20, 0.15, 1.0),
        ),
        dict(type="DatasetObject", name="bowl", category=container[0], model=container[1], position=PARKING["bowl"]),
        *extra_objects,
    ]
    for name, color in (("red", (0.8, 0.09, 0.035)), ("blue", (0.02, 0.24, 0.7))):
        objects.append(
            dict(
                type="PrimitiveObject",
                primitive_type="Cube",
                name=name,
                position=PARKING[name],
                scale=[BLOCK_SIDE] * 3,
                rgba=(*color, 1.0),
            )
        )
    env = og.Environment(
        configs={
            "env": {"action_frequency": fps, "rendering_frequency": fps, "physics_frequency": 120},
            "render": {"viewer_width": 1280, "viewer_height": 720},
            "scene": {"type": "Scene"},
            "objects": objects,
        }
    )
    scale = DigitalScale()
    og.sim.stop()
    scale.add_to_scene(env.scene, [0, 0, TABLE_Z])
    og.sim.play()
    og.sim.step()
    for name, kg in (("red", 0.1), ("blue", 0.2)):
        set_block_mass(env.scene.object_registry("name", name), kg)
    env.scene.object_registry("name", "bowl").root_link.mass = 0.25
    env.scene.update_initial_file()
    scale.initialize()
    scale.calibrate_empty()
    return env, scale


def place(scene, name, position=None):
    """Release a dynamic body at rest. A missing position moves it back to the side table."""
    obj = scene.object_registry("name", name)
    obj.set_position_orientation(
        position=th.tensor(PARKING[name] if position is None else position, dtype=th.float32),
        orientation=th.tensor([0.0, 0.0, 0.0, 1.0]),
        frame="scene",
    )
    obj.keep_still()


def run_demo(env, scale, output_dir=None):
    """Run the same physical sequence with or without video capture."""
    camera = og.sim.viewer_camera
    if output_dir is not None:
        import imageio.v2 as imageio

        output_dir.mkdir(parents=True, exist_ok=True)
        camera.set_position_orientation(
            position=th.tensor([0.39, 0.0, 1.224]),
            orientation=T.euler2quat(th.tensor([math.pi / 4, 0.0, math.pi / 2])),
        )
        for _ in range(10):
            og.sim.render()

    with ExitStack() as stack:
        if output_dir is not None:
            video = stack.enter_context(
                imageio.get_writer(
                    str(output_dir / "digital_scale_demo.mp4"),
                    fps=FPS,
                    codec="libx264",
                    pixelformat="yuv420p",
                    output_params=["-threads", "3", "-preset", "veryfast", "-crf", "17"],
                )
            )
            csv_file = stack.enter_context((output_dir / "digital_scale_results.csv").open("w", newline=""))
            writer = csv.writer(csv_file)
            writer.writerow(["stage", "expected_g", "display_g", "error_g", "gross_g", "force_n", "stable", "empty_n", "container_n", "mechanical_g"])

            trace = csv.writer(stack.enter_context((output_dir / "support.csv").open("w", newline="")))
            trace.writerow(["stage", "step", "substep", "tray_base_n", "empty_n", "container_n"])

        def measure(stage, expected):
            steps = 2 * FPS if output_dir is not None else 45
            for step in range(steps):
                og.sim.step()
                scale.update()
                if output_dir is not None:
                    for k, force in enumerate(scale.batch_n):
                        trace.writerow([stage, step, k, force, scale.empty_n, scale.container_n])
                    if step == steps - 1:
                        # Let the RTX renderer consume the final USD change without advancing physics.
                        og.sim.render()
                        og.sim.render()
                    frame = camera.get_obs()[0]["rgb"][..., :3].cpu().numpy()
                    video.append_data(frame)
            error = scale.weight_g - expected
            print(f"{stage}: expected {expected} g, measured {scale.weight_g} g, stable={scale.is_stable}")
            if output_dir is not None:
                imageio.imwrite(output_dir / f"digital_scale_{stage}.png", frame)
                writer.writerow(
                    [
                        stage,
                        expected,
                        scale.display.text,
                        error,
                        scale.gross_weight_g,
                        scale.raw_force_n,
                        scale.is_stable, scale.empty_n, scale.container_n, scale.mechanical_g,
                    ]
                )
            assert scale.is_stable and abs(scale.mechanical_g - expected) <= 5 and abs(error) <= 5 and scale.display.text == str(scale.weight_g), stage

        measure("01_empty", 0)
        place(env.scene, "red", [-0.04, -0.044, 0.945])
        measure("02_red", 100)
        place(env.scene, "blue", [-0.04, 0.044, 0.945])
        measure("03_both", 300)
        place(env.scene, "red")
        place(env.scene, "blue")
        measure("04_removed", 0)
        place(env.scene, "bowl", [-0.04, 0, 0.935])
        measure("05_bowl", 250)
        scale.tare()
        measure("06_tared", 0)
        place(env.scene, "red", [-0.04, -0.021, 0.965])
        measure("07_net_red", 100)
        place(env.scene, "blue", [-0.04, 0.021, 0.965])
        measure("08_net_both", 300)
        for name in PARKING:
            place(env.scene, name)
        scale.reset()
        measure("09_reset", 0)


def main(random_selection=False, headless=False, short_exec=False):
    env, scale = build_scene()
    try:
        output = None if short_exec else Path(__file__).resolve().parents[2] / "runs" / datetime.now().strftime("demo_%Y%m%d_%H%M%S_%f")
        run_demo(env, scale, output)
    finally:
        scale.close()
    og.shutdown()


if __name__ == "__main__":
    main()
