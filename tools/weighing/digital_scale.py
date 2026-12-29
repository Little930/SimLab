"""A fixed ecdsib scale with a PhysX weighing plate and a camera-visible gram display."""

import math
from collections import deque
from statistics import median

import torch as th

import omnigibson as og
import omnigibson.lazy as lazy
from omnigibson.objects.dataset_object import DatasetObject
from omnigibson.objects.primitive_object import PrimitiveObject
from omnigibson.prims.rigid_dynamic_prim import RigidDynamicPrim



class _LegacyBackend:
    @property
    def physics_sim_view(self):
        return og.sim.physics_sim_view

    def in_warmup(self):
        return lazy.isaacsim.core.simulation_manager.SimulationManager._warmup_needed


_legacy = _LegacyBackend()


def _backend():
    return getattr(og.sim, "physics_backend", _legacy)


class ContactWeightSensor:
    """Convert vertical support force in N to a filtered reading in grams, using simulation time."""

    def __init__(self, dt, gravity, max_weight_g=5000, resolution_g=1):
        if dt <= 0 or gravity <= 0 or not 0 < resolution_g <= max_weight_g <= 9999:
            raise ValueError("Expected positive dt, gravity and resolution, and a capacity of at most 9999 g")
        self.gravity = gravity
        self.max_weight_g = max_weight_g
        self.resolution_g = resolution_g
        self._samples = deque(maxlen=5)
        self._filtered = deque(maxlen=max(1, round(0.3 / dt)))
        self._history = deque(maxlen=max(1, round(0.5 / dt)))
        self.reset()

    def reset(self):
        self._samples.clear()
        self._filtered.clear()
        self._history.clear()
        self.raw_force_n = self.gross_weight_g = self._tare_g = 0.0

    def sample(self, force_n):
        if not math.isfinite(force_n):
            raise ValueError("Invalid contact force")
        self.raw_force_n = force_n
        self._samples.append(force_n * 1000 / self.gravity)
        # Replace isolated impacts only. Taking the median unconditionally biases
        # the time integral of the alternating support forces under a rocking bowl.
        middle = self._samples[len(self._samples) // 2]
        typical = median(self._samples)
        self._filtered.append(typical if abs(middle - typical) > max(10, abs(typical) * 0.2) else middle)
        self.gross_weight_g = max(0.0, sum(self._filtered) / len(self._filtered))
        self._history.append(self.gross_weight_g)

    @property
    def weight_g(self):
        net = self._reading_g - self._tare_g
        return 0 if abs(net) <= 2 + 1e-9 else round(net / self.resolution_g) * self.resolution_g

    @property
    def _reading_g(self):
        return sum(self._history) / len(self._history) if self.is_stable else self.gross_weight_g

    @property
    def is_overloaded(self):
        # A tare never increases physical capacity. Allow half a division for floating-point noise.
        return self.gross_weight_g > self.max_weight_g + self.resolution_g / 2

    @property
    def is_stable(self):
        return (
            len(self._history) == self._history.maxlen
            and max(self._history) - min(self._history) <= 3
            and not self.is_overloaded
        )

    def tare(self):
        if not self.is_stable:
            raise RuntimeError("Wait for a stable, in-range measurement before taring")
        self._tare_g = self._reading_g


class SevenSegmentDisplay:
    """Non-colliding USD geometry mounted on the sloping face of ecdsib."""

    SEGMENTS = {
        " ": "",
        "0": "abcdef",
        "1": "bc",
        "2": "abdeg",
        "3": "abcdg",
        "4": "bcfg",
        "5": "acdfg",
        "6": "acdefg",
        "7": "abc",
        "8": "abcdefg",
        "9": "abcdfg",
        "O": "abcdef",
        "L": "def",
        "E": "adefg",
        "r": "eg",
    }

    def __init__(self, parent):
        self.path = parent + "/GramDisplay"
        self._segments = {}
        self._lit = set()
        self.text = ""
        with og.sim.editing_usd():
            self._build()
        self.show("0", False)

    def _material(self, name, color, emission=0.0):
        usd = lazy.pxr
        mat = usd.UsdShade.Material.Define(og.sim.stage, f"{self.path}/{name}")
        shader = usd.UsdShade.Shader.Define(og.sim.stage, f"{self.path}/{name}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        types = usd.Sdf.ValueTypeNames
        shader.CreateInput("diffuseColor", types.Color3f).Set(usd.Gf.Vec3f(*color))
        shader.CreateInput("roughness", types.Float).Set(0.82)
        shader.CreateInput("emissiveColor", types.Color3f).Set(usd.Gf.Vec3f(*color) * emission)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    def _polygon(self, name, points, z, material, switchable=False):
        # Screen coordinates in mm, +x right and +y up as seen from the front.
        usd = lazy.pxr
        mesh = usd.UsdGeom.Mesh.Define(og.sim.stage, f"{self.path}/{name}")
        mesh.CreatePointsAttr([(x * 0.001, y * 0.001, z * 0.001) for x, y in points])
        mesh.CreateFaceVertexCountsAttr([len(points)])
        mesh.CreateFaceVertexIndicesAttr(list(range(len(points))))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        usd.UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        if switchable:
            self._segments[name] = mesh.CreateVisibilityAttr()
            self._segments[name].Set("invisible")

    def _build(self):
        usd = lazy.pxr
        plane = usd.UsdGeom.Xform.Define(og.sim.stage, self.path)
        # The original asset faces 1 degree off +X. Its display slopes down towards the viewer.
        plane.AddTranslateOp().Set((0.1056, 0.0020, 0.0084))
        plane.AddRotateXYZOp().Set((26.2, 0.0, 91.0))
        rim = self._material("Rim", (0.11, 0.14, 0.15))
        glass = self._material("Glass", (0.003, 0.009, 0.008))
        led = self._material("LED", (0.035, 0.95, 0.44), 4.0)
        for name, w, h, z, mat in (("Bezel", 62, 22, 0, rim), ("Screen", 60, 20, 0.25, glass)):
            self._polygon(name, [(-w, -h), (w, -h), (w, h), (-w, h)], z, mat)

        def bar(name, x, y, horizontal):
            shape = [(-5.6, 0), (-4.2, -1.4), (4.2, -1.4), (5.6, 0), (4.2, 1.4), (-4.2, 1.4)]
            if not horizontal:
                shape = [(-v, u) for u, v in shape]
            self._polygon(name, [(x + u, y + v) for u, v in shape], 0.55, led, True)

        for i, x in enumerate((-30, -11, 8, 27)):
            for segment, (dx, dy) in zip("abcdefg", [(0, 12), (6, 6), (6, -6), (0, -12), (-6, -6), (-6, 6), (0, 0)]):
                bar(f"d{i}{segment}", x + dx, dy, segment in "adg")
        bar("minus", -49, 0, True)
        angles = [i * math.pi / 8 for i in range(16)]
        dot = [(47 + 2 * math.cos(a), 10 + 2 * math.sin(a)) for a in angles]
        self._polygon("stable", dot, 0.55, led, True)
        # A lowercase g with a descender. Separate strips leave the counter open.
        for i, (x, y, w, h) in enumerate(
            ((47, 0, 9, 2), (43, -4, 2, 8), (47, -8, 9, 2), (51, -6.5, 2, 15), (47, -14, 9, 2))
        ):
            self._polygon(
                f"unit{i}", [(x + a * w / 2, y + b * h / 2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 0.55, led
            )

    def show(self, text, stable):
        lit = {"stable"} if stable else set()
        if text.startswith("-"):
            lit.add("minus")
        for i, char in enumerate(text.lstrip("-").rjust(4)):
            lit.update(f"d{i}{segment}" for segment in self.SEGMENTS[char])
        if lit != self._lit:
            with og.sim.editing_usd():
                for name in self._lit ^ lit:
                    self._segments[name].Set("inherited" if name in lit else "invisible")
            self._lit = lit
        self.text = text


class DigitalScale:
    """Fixed, level ecdsib assembly. Position is the center of the base at tabletop height.

    Mount once while setting up the scene. For a scene whose table is 0.8 m high::

        scale = DigitalScale()
        og.sim.stop()
        scale.add_to_scene(env.scene, [0, 0, 0.8])
        og.sim.play()
        og.sim.step()
        env.scene.update_initial_file()  # Include the scale in future hard resets.
        scale.initialize()
        scale.calibrate_empty()  # advances simulation; tray must be empty

    Call update() after every env.step(), reset() after env.reset() and close() before
    discarding the scene. RGB observations reflect display changes on subsequent renders.
    A supported container transmits its contents' load. Other supports, e.g. a gripper
    still holding an object, will change the reading.
    """

    def __init__(self, name="kitchen_scale", model="ecdsib", max_weight_g=5000, resolution_g=1):
        if model != "ecdsib":
            raise ValueError("The plate and display are calibrated for ecdsib")
        if not isinstance(resolution_g, int) or not 1 <= resolution_g <= max_weight_g <= 9999:
            raise ValueError("Use whole-gram resolution and a capacity up to 9999 g")
        self.name = name
        self.model = model
        self.max_weight_g = max_weight_g
        self.resolution_g = resolution_g
        self._subscription = None
        self._physics_view = self._view = None
        self._pending = []
        self.empty_n = None
        self.container_n = 0.0
        self.batch_n = []
        self._window = deque(maxlen=1)
        self._error = None

    def add_to_scene(self, scene, position, yaw=0.0):
        """Mount at scene coordinates, facing +X by default. Yaw is in radians."""
        self.scene = scene
        self.body = DatasetObject(name=self.name, category="digital_scale", model=self.model, fixed_base=True)
        self.plate = PrimitiveObject(
            name=f"{self.name}_plate",
            primitive_type="Cube",
            fixed_base=True,
            scale=[0.18, 0.25, 0.005],
            rgba=(0.56, 0.61, 0.63, 1.0),
        )
        self.tray = PrimitiveObject(
            name=f"{self.name}_tray", primitive_type="Cube", fixed_base=False,
            scale=[0.17, 0.24, 0.006], rgba=(0.33, 0.46, 0.55, 1.0),
        )
        x, y, z = position
        og.sim.batch_add_objects(objs=[self.body, self.plate, self.tray], scenes=[scene] * 3)
        for obj, offset, height, angle in (
            (self.body, 0, 0.0332, yaw - math.radians(1)),
            (self.plate, -0.0393, 0.0749, yaw),
            (self.tray, -0.0393, 0.0814, yaw),  # release 1 mm above support
        ):
            obj.set_position_orientation(
                position=th.tensor([x + offset * math.cos(yaw), y + offset * math.sin(yaw), z + height]),
                orientation=th.tensor([0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)]),
                frame="scene",
            )

    def initialize(self):
        if not og.sim.is_playing():
            raise RuntimeError("Call initialize after og.sim.play()")
        if self._subscription is not None:
            raise RuntimeError("Scale already initialized")
        self.sensor = ContactWeightSensor(og.sim.get_physics_dt(), og.sim.gravity, self.max_weight_g, self.resolution_g)
        self._window = deque(maxlen=round(0.5 / og.sim.get_physics_dt()))
        self.display = SevenSegmentDisplay(self.body.root_link.prim_path)
        self._bind()
        self._subscription = lazy.omni.physx.get_physx_interface().subscribe_physics_on_step_events(
            self._sample, pre_step=False, order=1
        )
        self.reset()

    def _bind(self):
        self._pending.clear()
        self._physics_view = _backend().physics_sim_view
        link = self.tray.root_link
        if not isinstance(link, RigidDynamicPrim) or not link.contact_reporting_enabled:
            raise RuntimeError("Dynamic tray must have contact reporting enabled")
        self._view = self._physics_view.create_rigid_contact_view(
            pattern=[link.prim_path], filter_patterns=[[self.plate.root_link.prim_path]])
        if list(self._view.sensor_paths) != [link.prim_path]:
            raise RuntimeError("Unexpected tray sensor")
        self._error = None

    def _sample(self, dt):
        if self._error is not None or _backend().in_warmup():
            return
        if self._physics_view is not _backend().physics_sim_view:
            return
        try:
            read = getattr(self._view, "get_normal_contact_force_matrix", None)
            if read is None:
                read = self._view.get_contact_force_matrix
            self._pending.append(read(dt=dt)[0, 0, 2].clone())
        except Exception as exc:
            self._error = exc

    def _consume(self):
        self.batch_n = th.stack(self._pending).cpu().tolist()
        self._pending.clear()
        for force in self.batch_n:
            self._window.append(force)
            self.sensor.sample(force - (self.empty_n or 0.0))
        return len(self.batch_n)

    @property
    def support_ok(self):
        return len(self._window) == self._window.maxlen and min(self._window) > 0

    @property
    def mechanical_g(self):
        if self.empty_n is None or not self.support_ok:
            return float("nan")
        return (sum(self._window)/len(self._window) - self.empty_n - self.container_n) * 1000 / self.sensor.gravity

    def calibrate_empty(self, timeout=5.0):
        """Explicit zero with no payload. Never recalibrate on a loaded reset."""
        self.empty_n = None
        self.reset()
        for _ in range(math.ceil(timeout / og.sim.get_physics_dt())):
            og.sim.step()
            self.update()
            if self.support_ok and self.sensor.is_stable:
                self.empty_n = sum(self._window)/len(self._window)
                self.reset()
                return self.empty_n
        raise RuntimeError("No stable positive support for empty tray")

    def update(self):
        """Drain substeps and refresh the physical display at 10 Hz, outside the physics callback."""
        if self._subscription is None:
            raise RuntimeError("Scale is not initialized")
        # update_handles() replaces the entire physics view on play and scene edits.
        if self._physics_view is not _backend().physics_sim_view:
            self._bind()
        if self._error is not None:
            self.display.show("Err", False)
            raise RuntimeError("Scale contact sampling failed") from self._error
        self.tray.root_link.wake()
        self.batch_n = []
        if self._pending:
            self._elapsed += self._consume() * og.sim.get_physics_dt()
        if self._elapsed >= 0.1 - 1e-8:
            self._elapsed = (self._elapsed + 1e-8) % 0.1
            self._refresh()

    def _refresh(self):
        if self.empty_n is None or not self.support_ok:
            self.display.show("Err", False)
            return
        self.display.show("OL" if self.is_overloaded else str(self.weight_g), self.is_stable)

    def reset(self):
        if self._error or self._physics_view is not _backend().physics_sim_view:
            self._bind()
        self.tray.root_link.wake()
        self._pending.clear()
        self._window.clear()
        self.batch_n = []
        self.container_n = 0.0
        self._elapsed = 0.0
        self.sensor.reset()
        self._refresh()

    def tare(self):
        if not self.is_stable:
            raise RuntimeError("Unstable tray or missing support")
        self.container_n = sum(self._window)/len(self._window) - self.empty_n
        self.sensor.tare()
        self._refresh()

    @property
    def weight_g(self):
        return self.sensor.weight_g

    @property
    def gross_weight_g(self):
        return self.sensor.gross_weight_g

    @property
    def raw_force_n(self):
        return self._window[-1] if self._window else float("nan")

    @property
    def is_stable(self):
        return self.empty_n is not None and self.support_ok and self._error is None and self.sensor.is_stable

    @property
    def is_overloaded(self):
        return self.sensor.is_overloaded

    def close(self):
        if self._subscription is not None:
            self._subscription = None
            self._physics_view = self._view = None
            self._pending.clear()
