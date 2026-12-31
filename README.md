# SimLab · TurboVLA / RoboTwin 2.0

The parent commit 218bd1f contains the BEHAVIOR experiments. This tree runs the
RoboTwin measurements in place, with no changes to the shared simulator or task data.
Use git clone --recurse-submodules. The five lab hosts use their own untracked
activate.sh and sim-python in ~/ex-turbo VLA. For another host, set ROBOTWIN_PATH
to the RoboTwin directory with the unpacked official assets and ROBOTWIN_PYTHON
to a Python 3.10 interpreter with SAPIEN 3.0.0b1, NumPy, SciPy and transforms3d.
CUDA checks also require a compatible PyTorch. Use separate environments for
the simulator and policy.

## Measurement

    bash scripts/robotwin.sh both --ids 001_bottle-13-10g 020_hammer-0-1g
    bash scripts/mass_com.sh --full --workers 4
    bash scripts/inertia.sh --inputs /path/to/mass_run --full --workers 4
    CUDA_VISIBLE_DEVICES=0 bash scripts/robotwin.sh both --full --shards 5 --shard 0 --workers 2 --cuda

Shard indices start at zero. Use the same IDs when running a second stage.
RUN_DIR selects a new result directory. Otherwise each call creates a fresh run/
subdirectory. In each process the SAPIEN CPU solver advances physics, just like
the native task setup. CUDA batches the mount, tilt and rotation drift checks on
42 loaded stations. Keep one or two workers per available GPU when memory is limited.
No images or policy weights are used for these measurements.

* dataset/targets.csv enumerates 242 combinations of 178 movable target models
  and task-level masses across 34 categories. Mass is only used in scene loading.
  Static-only actors, procedural shapes, background clutter and articulations
  do not enter this free-body protocol. The local dataset includes original
  model_data JSON and multi-convex GLBs for these models. The upstream loader
  also validates the existence of visual files, linked from ROBOTWIN_PATH.
* Weighing uses three contact impulse channels at 120 Hz, an empty plate, a
  known calibration mass and a five-second stable window. Four free poses
  precede optional three-point mounting on the moving plate. The fitted COM
  is in the actor frame. Check mass.json for rejected poses and mount usage.
  mass.npz holds raw support forces in N and their validity flags. Replay with
  python tools/replay_resident.py followed by the individual mass.json paths.
* The 43-station rig uses the measured mass and COM. A vertical two-point axle
  and a symmetric four-point clamp constrain the experiment. All stations use
  three times the legacy torsional stiffness, re-calibrated with the same
  empty plate and reference, at 240 Hz for 18 to 180 simulated seconds.
  Only the jig changes. The original box accuracy, fit quality, 27-direction
  fit and 5-direction holdout checks are retained. A rejected fit is not a
  passing sample. Inspect inertia.blind.json before comparing to engine values.
  Reproduce the fit with solve.blind(json.load(open('setup.json')), np.load('traces.npy'))
  from the individual result directory with tools on PYTHONPATH.
* Reference mass, COM and actor-frame inertia are simulator values, not
  real-world measurements. Small errors verify consistency with the solver.
  A successful measurement does not certify physical realism.

## Evaluation

    bash scripts/eval_vla.sh /absolute/path/to/checkpoint.pt --mode clean adjust_bottle

src pins H-EmbodVis/TurboVLA 34b8b94 including its RoboTwin adapter. Follow
src/experiments/robotwin/README.md for STARVLA_PYTHON, BERT, DINOv3, checkpoint
and policy dependencies. evaluation/ contains the original RoboTwin-Platform/RoboTwin
c364c8e task scripts, evaluator, instructions and configs (evaluation/LICENSE).
The wrapper uses an isolated run workspace and links the installed full assets
(objects, embodiments and background_texture). The download helper is
evaluation/assets/_download.py from the same revision. Unpack the three
archives under ROBOTWIN_PATH/assets. No weights or training corpus are bundled.

Original object subset from TianxingChen/RoboTwin2.0 objects.zip (upstream
objects README specifies MIT). Retain evaluation/LICENSE with the assets.
The scripts in tools reuse SimLab 218bd1f meter, projection, fits and checks.
