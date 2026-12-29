"""Interface names only: run the original DigitalScale on OG v3.9.4/PhysX 107."""
import omnigibson as og
import omnigibson.lazy as lazy
import digital_scale as source

class _Contact:
    def __init__(self, view):
        self.view = view
    @property
    def sensor_paths(self):
        return self.view.sensor_paths
    def get_normal_contact_force_matrix(self, dt):
        return self.view.get_contact_force_matrix(dt=dt)

class _View:
    def __init__(self, view):
        self.view = view
    def create_rigid_contact_view(self, **kw):
        view = self.view.create_rigid_contact_view(**kw)
        return view if hasattr(view, 'get_normal_contact_force_matrix') else _Contact(view)

class _Backend:
    view = None
    @property
    def physics_sim_view(self):
        current = og.sim.physics_sim_view
        if self.view is None or self.view.view is not current:
            self.view = _View(current)
        return self.view
    def in_warmup(self):
        return lazy.isaacsim.core.simulation_manager.SimulationManager._warmup_needed

class _Simulator:
    physics_backend = _Backend()
    def __getattr__(self, key):
        return getattr(og.sim, key)

class _OG:
    sim = _Simulator()
    def __getattr__(self, key):
        return getattr(og,key)

if not hasattr(og.sim, 'physics_backend'):
    source.og = _OG()
DigitalScale = source.DigitalScale
